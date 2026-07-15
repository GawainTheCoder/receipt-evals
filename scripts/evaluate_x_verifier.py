from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from receipt_review.config import load_settings
from receipt_review.llm.openai_client import get_client
from receipt_review.schemas import (
    XMarkRegion,
    XMarkType,
    XVerificationDecision,
    XVerificationResult,
)
from receipt_review.steps.x_verification import (
    X_VERIFIER_INSTRUCTIONS,
    X_VERIFIER_POLICY_VERSION,
    X_VERIFIER_PROMPT_VERSION,
    InputLayout,
    apply_x_verification_risk_policy,
    reconcile_x_verifications,
    verify_handwritten_x,
)

if __package__:
    from scripts.evaluate_x_boundary import (
        evaluate_boundary_gate,
        print_gate,
        repeat_count_for,
        select_boundary_examples,
    )
    from scripts.evaluate_x_recall import (
        ImageExample,
        base_receipt_stem,
        compute_metrics,
        copy_number_from_stem,
        examples_by_unique_stem,
        load_all_examples,
        print_summary,
        read_json,
        write_json,
        write_records_jsonl,
    )
else:
    from evaluate_x_boundary import (
        evaluate_boundary_gate,
        print_gate,
        repeat_count_for,
        select_boundary_examples,
    )
    from evaluate_x_recall import (
        ImageExample,
        base_receipt_stem,
        compute_metrics,
        copy_number_from_stem,
        examples_by_unique_stem,
        load_all_examples,
        print_summary,
        read_json,
        write_json,
        write_records_jsonl,
    )


DEFAULT_MANIFEST = Path("data/x_verifier_focus.json")
DEFAULT_OUTPUT_DIR = Path("outputs/x_verifier")
POSITIVE_MARK_TYPES = {
    XMarkType.CIRCLED_HANDWRITTEN_X,
    XMarkType.STANDALONE_HANDWRITTEN_X,
}
NEGATIVE_MARK_TYPES = {
    XMarkType.PRINTED_FIELD_X,
    XMarkType.SIGNATURE_OR_SCRIBBLE,
    XMarkType.NO_CANDIDATE,
}


def verification_output_path_for(image_path: Path, output_dir: Path) -> Path:
    verification_dir = output_dir / "verification"
    verification_dir.mkdir(parents=True, exist_ok=True)
    copy_number: int | None = None
    while True:
        suffix = f" ({copy_number})" if copy_number is not None else ""
        candidate = verification_dir / f"{image_path.stem}{suffix}.json"
        if not candidate.exists():
            return candidate
        copy_number = 1 if copy_number is None else copy_number + 1


def decision_flag(result: XVerificationResult) -> bool | None:
    if result.decision == XVerificationDecision.PRESENT:
        return True
    if result.decision == XVerificationDecision.ABSENT:
        return False
    return None


def is_semantically_consistent(result: XVerificationResult) -> bool:
    if result.decision == XVerificationDecision.PRESENT:
        return result.mark_type in POSITIVE_MARK_TYPES and result.region != XMarkRegion.NONE
    if result.decision == XVerificationDecision.ABSENT:
        if result.mark_type not in NEGATIVE_MARK_TYPES:
            return False
        return not (
            result.mark_type == XMarkType.NO_CANDIDATE
            and result.region != XMarkRegion.NONE
        )
    return result.mark_type == XMarkType.AMBIGUOUS_MARK


def record_for_verification(
    example: ImageExample,
    result: XVerificationResult,
    repeat_index: int,
    verification_path: Path,
) -> dict[str, Any]:
    flag = decision_flag(result)
    return {
        "file": example.file_name,
        "split": example.split,
        "ground_truth": example.ground_truth,
        "flag_value": flag,
        "predicted": flag is True,
        "decision": result.decision.value,
        "mark_type": result.mark_type.value,
        "region": result.region.value,
        "semantically_consistent": is_semantically_consistent(result),
        "repeat_index": repeat_index,
        "verification_path": verification_path.as_posix(),
    }


def records_from_verifications(
    run_dir: Path,
    examples: list[ImageExample],
) -> list[dict[str, Any]]:
    verification_dir = run_dir / "verification"
    if not verification_dir.is_dir():
        raise FileNotFoundError(f"Verification directory not found: {verification_dir}")

    examples_by_stem = examples_by_unique_stem(examples)
    records: list[dict[str, Any]] = []
    for verification_path in sorted(verification_dir.glob("*.json")):
        stem = base_receipt_stem(verification_path.stem)
        if stem not in examples_by_stem:
            raise ValueError(
                f"No dataset image found for verification {verification_path.name} "
                f"with base stem {stem!r}."
            )
        result = XVerificationResult.model_validate(read_json(verification_path))
        record = record_for_verification(
            examples_by_stem[stem],
            result,
            copy_number_from_stem(verification_path.stem),
            verification_path,
        )
        primary_path = run_dir / "attempts" / "primary" / verification_path.name
        if primary_path.is_file():
            primary = XVerificationResult.model_validate(read_json(primary_path))
            record["primary"] = {
                "decision": primary.decision.value,
                "mark_type": primary.mark_type.value,
                "region": primary.region.value,
                "verification_path": primary_path.as_posix(),
            }
            confirmation_path = (
                run_dir / "attempts" / "confirmation" / verification_path.name
            )
            if confirmation_path.is_file():
                confirmation = XVerificationResult.model_validate(
                    read_json(confirmation_path)
                )
                record["confirmation"] = {
                    "decision": confirmation.decision.value,
                    "mark_type": confirmation.mark_type.value,
                    "region": confirmation.region.value,
                    "verification_path": confirmation_path.as_posix(),
                }
            else:
                record["confirmation"] = None
        records.append(record)
    return records


def result_from_record(record: dict[str, Any]) -> XVerificationResult:
    return XVerificationResult.model_validate(
        {
            "decision": record["decision"],
            "mark_type": record["mark_type"],
            "region": record["region"],
        }
    )


def apply_risk_policy_to_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    adjusted: list[dict[str, Any]] = []
    for record in records:
        result = apply_x_verification_risk_policy(result_from_record(record))
        flag = decision_flag(result)
        adjusted.append(
            {
                **record,
                "flag_value": flag,
                "predicted": flag is True,
                "decision": result.decision.value,
                "mark_type": result.mark_type.value,
                "region": result.region.value,
                "semantically_consistent": is_semantically_consistent(result),
            }
        )
    return adjusted


def pair_key(record: dict[str, Any]) -> tuple[str, str, int]:
    return record["split"], record["file"], int(record["repeat_index"])


def reconcile_paired_records(
    primary_records: list[dict[str, Any]],
    confirmation_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    confirmations = {pair_key(record): record for record in confirmation_records}
    if len(confirmations) != len(confirmation_records):
        raise ValueError("Confirmation run contains duplicate image-repeat records.")

    reconciled: list[dict[str, Any]] = []
    for primary_record in primary_records:
        key = pair_key(primary_record)
        if key not in confirmations:
            raise ValueError(f"Confirmation run is missing {key}.")
        confirmation_record = confirmations.pop(key)
        for field in ("ground_truth",):
            if primary_record[field] != confirmation_record[field]:
                raise ValueError(f"Paired verifier records disagree on {field}: {key}.")

        primary = result_from_record(primary_record)
        confirmation = result_from_record(confirmation_record)
        screened_primary = apply_x_verification_risk_policy(primary)
        final = reconcile_x_verifications(
            primary,
            confirmation
            if screened_primary.decision == XVerificationDecision.PRESENT
            else None,
        )
        flag = decision_flag(final)
        reconciled.append(
            {
                "file": primary_record["file"],
                "split": primary_record["split"],
                "ground_truth": primary_record["ground_truth"],
                "flag_value": flag,
                "predicted": flag is True,
                "decision": final.decision.value,
                "mark_type": final.mark_type.value,
                "region": final.region.value,
                "semantically_consistent": is_semantically_consistent(final),
                "repeat_index": primary_record["repeat_index"],
                "verification_path": primary_record["verification_path"],
                "primary": {
                    "decision": primary.decision.value,
                    "mark_type": primary.mark_type.value,
                    "region": primary.region.value,
                    "verification_path": primary_record["verification_path"],
                },
                "confirmation": {
                    "decision": confirmation.decision.value,
                    "mark_type": confirmation.mark_type.value,
                    "region": confirmation.region.value,
                    "verification_path": confirmation_record["verification_path"],
                }
                if screened_primary.decision == XVerificationDecision.PRESENT
                else None,
            }
        )

    if confirmations:
        raise ValueError(
            "Confirmation run contains unmatched records: "
            + ", ".join(map(str, sorted(confirmations)))
        )
    return reconciled


def run_verifications(
    run_dir: Path,
    selection: list[ImageExample],
    config: dict[str, Any],
    *,
    model: str,
    layout: InputLayout,
    confirm_positives: bool = False,
    completed_repeats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    settings = load_settings()
    # Keep long batch runs resumable instead of allowing one request to occupy
    # the process for the SDK's much longer default timeout.
    client = get_client(settings).with_options(timeout=120.0, max_retries=2)
    records: list[dict[str, Any]] = []
    for example in selection:
        start_index = (completed_repeats or {}).get(example.stem, 0)
        target_repeats = repeat_count_for(config, example.stem)
        if start_index > target_repeats:
            raise ValueError(
                f"Run already has {start_index} repeats for {example.stem}, "
                f"above the configured {target_repeats}."
            )
        for repeat_index in range(start_index, target_repeats):
            primary = verify_handwritten_x(
                example.path,
                client=client,
                model=model,
                layout=layout,
            )
            screened_primary = apply_x_verification_risk_policy(primary)
            confirmation = None
            if (
                confirm_positives
                and screened_primary.decision == XVerificationDecision.PRESENT
            ):
                confirmation = verify_handwritten_x(
                    example.path,
                    client=client,
                    model=model,
                    layout=layout,
                )
                result = reconcile_x_verifications(primary, confirmation)
            else:
                result = screened_primary
            verification_path = verification_output_path_for(example.path, run_dir)
            verification_path.write_text(
                result.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            record = record_for_verification(
                example,
                result,
                repeat_index,
                verification_path,
            )
            if confirm_positives:
                primary_path = run_dir / "attempts" / "primary" / verification_path.name
                primary_path.parent.mkdir(parents=True, exist_ok=True)
                primary_path.write_text(primary.model_dump_json(indent=2) + "\n", encoding="utf-8")
                record["primary"] = {
                    "decision": primary.decision.value,
                    "mark_type": primary.mark_type.value,
                    "region": primary.region.value,
                    "verification_path": primary_path.as_posix(),
                }
                if confirmation is not None:
                    confirmation_path = (
                        run_dir / "attempts" / "confirmation" / verification_path.name
                    )
                    confirmation_path.parent.mkdir(parents=True, exist_ok=True)
                    confirmation_path.write_text(
                        confirmation.model_dump_json(indent=2) + "\n",
                        encoding="utf-8",
                    )
                    record["confirmation"] = {
                        "decision": confirmation.decision.value,
                        "mark_type": confirmation.mark_type.value,
                        "region": confirmation.region.value,
                        "verification_path": confirmation_path.as_posix(),
                    }
                else:
                    record["confirmation"] = None
            records.append(record)
            print(f"Wrote {verification_path}")
    return records


def verifier_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    confirmation_records = [record for record in records if record.get("confirmation")]
    return {
        "decision_distribution": dict(sorted(Counter(row["decision"] for row in records).items())),
        "mark_type_distribution": dict(sorted(Counter(row["mark_type"] for row in records).items())),
        "region_distribution": dict(sorted(Counter(row["region"] for row in records).items())),
        "semantic_inconsistencies": [
            row for row in records if not row["semantically_consistent"]
        ],
        "confirmation_calls": len(confirmation_records),
        "confirmation_disagreements": sum(
            record["decision"] == XVerificationDecision.UNCERTAIN.value
            for record in confirmation_records
        ),
    }


def new_run_dir(output_dir: Path, layout: InputLayout) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"x-verifier-{layout}-{timestamp}"
    copy_number = 1
    while run_dir.exists():
        run_dir = output_dir / f"x-verifier-{layout}-{timestamp}-{copy_number}"
        copy_number += 1
    run_dir.mkdir(parents=True)
    return run_dir


def new_paired_run_dir(output_dir: Path) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"x-verifier-confirmed-{timestamp}"
    copy_number = 1
    while run_dir.exists():
        run_dir = output_dir / f"x-verifier-confirmed-{timestamp}-{copy_number}"
        copy_number += 1
    run_dir.mkdir(parents=True)
    return run_dir


def build_metadata(
    *,
    data_dir: Path,
    manifest: Path,
    config: dict[str, Any],
    selection: list[ImageExample],
    model: str,
    layout: InputLayout,
    confirm_positives: bool = False,
) -> dict[str, Any]:
    prompt_hash = hashlib.sha256(X_VERIFIER_INSTRUCTIONS.encode("utf-8")).hexdigest()
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": data_dir.as_posix(),
        "manifest": manifest.as_posix(),
        "verifier_model": model,
        "input_layout": layout,
        "confirm_positives": confirm_positives,
        "prompt_version": X_VERIFIER_PROMPT_VERSION,
        "policy_version": X_VERIFIER_POLICY_VERSION,
        "prompt_sha256": prompt_hash,
        "repeats": int(config["repeats"]),
        "repeat_overrides": config.get("repeat_overrides", {}),
        "thresholds": config["thresholds"],
        "selection": [example.metadata() for example in selection],
    }


def print_verifier_diagnostics(diagnostics: dict[str, Any]) -> None:
    print("\nVerifier diagnostics")
    for name in ("decision_distribution", "mark_type_distribution", "region_distribution"):
        values = diagnostics[name]
        rendered = ", ".join(f"{key}={value}" for key, value in values.items())
        print(f"{name}: {rendered}")
    print(f"semantic inconsistencies: {len(diagnostics['semantic_inconsistencies'])}")
    print(f"confirmation calls: {diagnostics['confirmation_calls']}")
    print(f"confirmation disagreements: {diagnostics['confirmation_disagreements']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the blind shadow handwritten-X verifier against fixed boundary cases."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Dataset root containing train/ and test/.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Focused or full boundary cases and thresholds JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root for new verifier runs.",
    )
    parser.add_argument(
        "--layout",
        choices=("whole", "contextual"),
        default="contextual",
        help="Whole receipt only, or whole receipt plus overlapping contextual crops.",
    )
    parser.add_argument(
        "--model",
        help="Verifier model. Defaults to the configured extraction model without changing config.",
    )
    parser.add_argument(
        "--confirm-positives",
        action="store_true",
        help=(
            "Run a second blind verification after every positive primary verdict; "
            "disagreement becomes uncertain."
        ),
    )
    parser.add_argument(
        "--score-only",
        type=Path,
        help="Existing verifier run with a verification/ subdirectory; makes no API calls.",
    )
    parser.add_argument(
        "--pair-runs",
        type=Path,
        nargs=2,
        metavar=("PRIMARY_RUN", "CONFIRMATION_RUN"),
        help=(
            "Score adaptive positive confirmation by pairing two existing runs; "
            "makes no API calls."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(args.manifest)
    examples = load_all_examples(args.data_dir)
    selection = select_boundary_examples(examples, config)
    settings = load_settings()
    model = args.model or settings.extraction_model
    layout: InputLayout = args.layout

    if args.score_only and args.pair_runs:
        raise ValueError("Use either --score-only or --pair-runs, not both.")

    if args.pair_runs:
        primary_run, confirmation_run = args.pair_runs
        run_dir = new_paired_run_dir(args.output_dir)
        records = reconcile_paired_records(
            records_from_verifications(primary_run, examples),
            records_from_verifications(confirmation_run, examples),
        )
        metadata = build_metadata(
            data_dir=args.data_dir,
            manifest=args.manifest,
            config=config,
            selection=selection,
            model=model,
            layout=layout,
            confirm_positives=True,
        )
        metadata["paired_runs"] = {
            "primary": primary_run.as_posix(),
            "confirmation": confirmation_run.as_posix(),
            "policy": "confirm_positive_else_uncertain",
        }
    elif args.score_only:
        run_dir = args.score_only
        records = records_from_verifications(run_dir, examples)
        metadata_path = run_dir / "metadata.json"
        metadata = (
            read_json(metadata_path)
            if metadata_path.exists()
            else build_metadata(
                data_dir=args.data_dir,
                manifest=args.manifest,
                config=config,
                selection=selection,
                model=model,
                layout=layout,
                confirm_positives=args.confirm_positives,
            )
        )
        metadata["score_only"] = True
        metadata["rescored_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    else:
        run_dir = new_run_dir(args.output_dir, layout)
        metadata = build_metadata(
            data_dir=args.data_dir,
            manifest=args.manifest,
            config=config,
            selection=selection,
            model=model,
            layout=layout,
            confirm_positives=args.confirm_positives,
        )
        write_json(run_dir / "metadata.json", metadata)
        records = run_verifications(
            run_dir,
            selection,
            config,
            model=model,
            layout=layout,
            confirm_positives=args.confirm_positives,
        )

    summary = compute_metrics(records)
    diagnostics = verifier_diagnostics(records)
    expected_positive_stems = {
        example.stem for example in selection if example.ground_truth
    }
    gate = evaluate_boundary_gate(
        summary,
        config,
        expected_positive_stems=expected_positive_stems,
    )
    summary["metadata"] = metadata
    summary["verifier_diagnostics"] = diagnostics
    summary["gate"] = gate
    write_records_jsonl(run_dir / "records.jsonl", records)
    write_json(run_dir / "summary.json", summary)
    print_summary(summary)
    print_verifier_diagnostics(diagnostics)
    print_gate(gate)
    print(f"\nWrote {run_dir / 'records.jsonl'}")
    print(f"Wrote {run_dir / 'summary.json'}")

    if not gate["passed"]:
        print("X verifier boundary gate failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
