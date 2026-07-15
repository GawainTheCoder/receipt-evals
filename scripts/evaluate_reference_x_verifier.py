from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

from receipt_review.config import load_settings
from receipt_review.steps.x_verification import (
    X_VERIFIER_INSTRUCTIONS,
    X_VERIFIER_POLICY_VERSION,
    X_VERIFIER_PROMPT_VERSION,
    InputLayout,
)

if __package__:
    from scripts.build_repeat_metrics_viewer import (
        DEFAULT_REFERENCES,
        Source,
        load_references,
        parse_source,
    )
    from scripts.evaluate_x_recall import (
        ImageExample,
        compute_metrics,
        print_summary,
        read_json,
        write_json,
        write_records_jsonl,
    )
    from scripts.evaluate_x_verifier import (
        apply_risk_policy_to_records,
        new_run_dir,
        print_verifier_diagnostics,
        records_from_verifications,
        run_verifications,
        verifier_diagnostics,
    )
else:
    from build_repeat_metrics_viewer import (
        DEFAULT_REFERENCES,
        Source,
        load_references,
        parse_source,
    )
    from evaluate_x_recall import (
        ImageExample,
        compute_metrics,
        print_summary,
        read_json,
        write_json,
        write_records_jsonl,
    )
    from evaluate_x_verifier import (
        apply_risk_policy_to_records,
        new_run_dir,
        print_verifier_diagnostics,
        records_from_verifications,
        run_verifications,
        verifier_diagnostics,
    )


DEFAULT_OUTPUT_DIR = Path("outputs/x_verifier_reference")


def new_policy_run_dir(output_dir: Path) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"x-verifier-policy-{timestamp}"
    copy_number = 1
    while run_dir.exists():
        run_dir = output_dir / f"x-verifier-policy-{timestamp}-{copy_number}"
        copy_number += 1
    run_dir.mkdir(parents=True)
    return run_dir


def reference_examples(
    reference_sources: list[Source],
    image_dirs: list[Path],
) -> list[ImageExample]:
    cases = load_references(reference_sources, image_dirs)
    return [
        ImageExample(
            split=case.source.label,
            file_name=case.image_path.name,
            path=case.image_path,
            ground_truth=case.ground_truth,
        )
        for case in cases.values()
    ]


def build_metadata(
    *,
    reference_sources: list[Source],
    image_dirs: list[Path],
    selection: list[ImageExample],
    model: str,
    layout: InputLayout,
    repeats: int,
    confirm_positives: bool,
) -> dict:
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reference_sources": [
            {"label": source.label, "path": source.path.as_posix()}
            for source in reference_sources
        ],
        "image_dirs": [path.as_posix() for path in image_dirs],
        "verifier_model": model,
        "input_layout": layout,
        "confirm_positives": confirm_positives,
        "prompt_version": X_VERIFIER_PROMPT_VERSION,
        "policy_version": X_VERIFIER_POLICY_VERSION,
        "prompt_sha256": hashlib.sha256(
            X_VERIFIER_INSTRUCTIONS.encode("utf-8")
        ).hexdigest(),
        "repeats": repeats,
        "selection": [example.metadata() for example in selection],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the shadow handwritten-X verifier over the 46 reference receipts."
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=None,
        help="Reference source as label=path; repeat for multiple sources.",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        action="append",
        default=None,
        help="Directory containing source receipt images; defaults to data/train and data/test.",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--layout",
        choices=("whole", "contextual"),
        default="contextual",
    )
    parser.add_argument("--model")
    parser.add_argument(
        "--confirm-positives",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Independently confirm positive primary verdicts; enabled by default.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--score-only",
        type=Path,
        help="Existing reference-verifier run with verification/; makes no API calls.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an interrupted run, preserving completed image repeats.",
    )
    parser.add_argument(
        "--policy-score-run",
        type=Path,
        help=(
            "Re-score an existing run with the current deterministic risk policy "
            "into a new output directory; makes no API calls."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1.")
    references = [
        parse_source(value) for value in (args.reference or DEFAULT_REFERENCES)
    ]
    image_dirs = args.image_dir or [Path("data/train"), Path("data/test")]
    selection = reference_examples(references, image_dirs)
    settings = load_settings()
    model = args.model or settings.extraction_model
    layout: InputLayout = args.layout
    config = {"repeats": args.repeats}

    selected_modes = sum(
        value is not None
        for value in (args.score_only, args.resume, args.policy_score_run)
    )
    if selected_modes > 1:
        raise ValueError(
            "Use only one of --score-only, --resume, or --policy-score-run."
        )

    if args.policy_score_run:
        source_run = args.policy_score_run
        run_dir = new_policy_run_dir(args.output_dir)
        records = apply_risk_policy_to_records(
            records_from_verifications(source_run, selection)
        )
        source_metadata_path = source_run / "metadata.json"
        metadata = (
            read_json(source_metadata_path) if source_metadata_path.exists() else {}
        )
        metadata["policy_scored_from"] = source_run.as_posix()
        metadata["policy_version"] = X_VERIFIER_POLICY_VERSION
        metadata["policy_scored_at"] = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
    elif args.resume:
        run_dir = args.resume
        metadata_path = run_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Resume metadata not found: {metadata_path}")
        metadata = read_json(metadata_path)
        existing_repeats = metadata.get("repeats")
        if not isinstance(existing_repeats, int) or args.repeats < existing_repeats:
            raise ValueError(
                f"Cannot resume with fewer repeats: requested {args.repeats!r}, "
                f"run has {existing_repeats!r}."
            )
        for name, expected, actual in (
            ("input_layout", layout, metadata.get("input_layout")),
            ("verifier_model", model, metadata.get("verifier_model")),
            ("confirm_positives", args.confirm_positives, metadata.get("confirm_positives")),
        ):
            if expected != actual:
                raise ValueError(
                    f"Cannot resume with changed {name}: requested {expected!r}, "
                    f"run has {actual!r}."
                )
        metadata["repeats"] = args.repeats
        existing_records = records_from_verifications(run_dir, selection)
        completed = Counter(Path(record["file"]).stem for record in existing_records)
        new_records = run_verifications(
            run_dir,
            selection,
            config,
            model=model,
            layout=layout,
            confirm_positives=args.confirm_positives,
            completed_repeats=dict(completed),
        )
        records = existing_records + new_records
        metadata["resumed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        write_json(metadata_path, metadata)
    elif args.score_only:
        run_dir = args.score_only
        records = records_from_verifications(run_dir, selection)
        metadata_path = run_dir / "metadata.json"
        metadata = read_json(metadata_path) if metadata_path.exists() else {}
        metadata["score_only"] = True
        metadata["rescored_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    else:
        run_dir = new_run_dir(args.output_dir, layout)
        metadata = build_metadata(
            reference_sources=references,
            image_dirs=image_dirs,
            selection=selection,
            model=model,
            layout=layout,
            repeats=args.repeats,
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
    summary["metadata"] = metadata
    summary["verifier_diagnostics"] = diagnostics
    write_records_jsonl(run_dir / "records.jsonl", records)
    write_json(run_dir / "summary.json", summary)
    print_summary(summary)
    print_verifier_diagnostics(diagnostics)
    print(f"\nWrote {run_dir / 'records.jsonl'}")
    print(f"Wrote {run_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
