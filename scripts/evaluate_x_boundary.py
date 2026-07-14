from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from receipt_review.config import load_settings

if __package__:
    from scripts.evaluate_x_recall import (
        ImageExample,
        compute_metrics,
        examples_by_unique_stem,
        load_all_examples,
        partition_examples,
        print_summary,
        read_json,
        records_from_extractions,
        run_extractions,
        write_json,
        write_records_jsonl,
    )
else:
    from evaluate_x_recall import (
        ImageExample,
        compute_metrics,
        examples_by_unique_stem,
        load_all_examples,
        partition_examples,
        print_summary,
        read_json,
        records_from_extractions,
        run_extractions,
        write_json,
        write_records_jsonl,
    )


DEFAULT_MANIFEST = Path("data/x_boundary_gate.json")
DEFAULT_OUTPUT_DIR = Path("outputs/x_boundary")


def negative_specs_by_stem(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    for spec in config["hard_negatives"]:
        stem = Path(spec["path"]).stem
        if stem in specs:
            raise ValueError(f"Duplicate hard-negative stem in manifest: {stem}")
        if spec["role"] not in {"critical_negative", "mixed_negative"}:
            raise ValueError(f"Unknown hard-negative role for {stem}: {spec['role']}")
        specs[stem] = spec
    return specs


def select_boundary_examples(
    examples: list[ImageExample], config: dict[str, Any]
) -> list[ImageExample]:
    """Select configured positives (all by default) plus exact hard negatives."""

    by_stem = examples_by_unique_stem(examples)
    positives, _ = partition_examples(examples)
    selected_negatives: list[ImageExample] = []

    for stem, spec in negative_specs_by_stem(config).items():
        if stem not in by_stem:
            raise ValueError(f"Hard-negative image is absent from COCO data: {spec['path']}")
        example = by_stem[stem]
        if example.ground_truth:
            raise ValueError(f"Hard-negative image is COCO X-positive: {spec['path']}")

        manifest_path = Path(spec["path"])
        if len(manifest_path.parts) < 2:
            raise ValueError(f"Hard-negative path must include a split: {spec['path']}")
        manifest_split = manifest_path.parts[-2]
        if manifest_split != example.split or manifest_path.name != example.file_name:
            raise ValueError(
                f"Hard-negative path disagrees with COCO data: {spec['path']} "
                f"!= {example.split}/{example.file_name}"
            )
        selected_negatives.append(example)

    critical_positive_stems = set(config["critical_positive_stems"])
    positive_stems = {example.stem for example in positives}
    missing_critical = critical_positive_stems - positive_stems
    if missing_critical:
        raise ValueError(
            "Critical-positive images are not COCO X-positive: "
            + ", ".join(sorted(missing_critical))
        )

    requested_positive_stems = set(config.get("positive_stems", positive_stems))
    unknown_requested = requested_positive_stems - positive_stems
    if unknown_requested:
        raise ValueError(
            "Requested positive images are not COCO X-positive: "
            + ", ".join(sorted(unknown_requested))
        )
    unselected_critical = critical_positive_stems - requested_positive_stems
    if unselected_critical:
        raise ValueError(
            "Critical-positive images must be selected: "
            + ", ".join(sorted(unselected_critical))
        )
    selected_positives = [
        example for example in positives if example.stem in requested_positive_stems
    ]

    return selected_positives + sorted(
        selected_negatives, key=lambda example: (example.file_name, example.split)
    )


def repeat_count_for(config: dict[str, Any], stem: str) -> int:
    repeats = config.get("repeat_overrides", {}).get(stem, config["repeats"])
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"Repeat count for {stem} must be a positive integer, got {repeats!r}.")
    return repeats


def evaluate_boundary_gate(
    summary: dict[str, Any],
    config: dict[str, Any],
    *,
    expected_positive_stems: set[str] | None = None,
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    negative_specs = negative_specs_by_stem(config)
    critical_positives = set(config["critical_positive_stems"])

    repeat = summary["repeat_level"]
    image = summary["image_level"]
    checks = [
        metric_check(
            "repeat_recall",
            repeat["recall"],
            minimum=float(thresholds["repeat_recall_min"]),
        ),
        metric_check(
            "repeat_false_positive_rate",
            repeat["false_positive_rate"],
            maximum=float(thresholds["repeat_false_positive_rate_max"]),
        ),
        metric_check(
            "majority_image_recall",
            image["majority_repeat_recall"],
            minimum=float(thresholds["majority_image_recall_min"]),
        ),
    ]

    per_image_checks: list[dict[str, Any]] = []
    seen_positive_stems: set[str] = set()
    seen_negative_stems: set[str] = set()
    for row in summary["per_image"]:
        stem = Path(row["file"]).stem
        detection_rate = row["detected"] / row["repeats"] if row["repeats"] else None
        repeat_check = metric_check(
            f"{stem}:repeat_count",
            row["repeats"],
            minimum=repeat_count_for(config, stem),
            maximum=repeat_count_for(config, stem),
        )

        if row["ground_truth"]:
            seen_positive_stems.add(stem)
            if stem in critical_positives:
                role = "critical_positive"
                boundary_check = metric_check(
                    f"{stem}:detection_rate",
                    detection_rate,
                    minimum=float(thresholds["critical_positive_detection_rate_min"]),
                )
            else:
                role = "positive"
                boundary_check = metric_check(
                    f"{stem}:detection_rate",
                    detection_rate,
                    minimum=float(thresholds["positive_detection_rate_min"]),
                )
        else:
            if stem not in negative_specs:
                raise ValueError(f"Run includes an unconfigured X-negative image: {row['file']}")
            seen_negative_stems.add(stem)
            role = negative_specs[stem]["role"]
            ceiling_key = (
                "critical_negative_detection_rate_max"
                if role == "critical_negative"
                else "mixed_negative_detection_rate_max"
            )
            boundary_check = metric_check(
                f"{stem}:detection_rate",
                detection_rate,
                maximum=float(thresholds[ceiling_key]),
            )

        per_image_checks.append(
            {
                "file": row["file"],
                "split": row["split"],
                "role": role,
                "detected": row["detected"],
                "repeats": row["repeats"],
                "detection_rate": detection_rate,
                "flag_values": row["flag_values"],
                "passed": repeat_check["passed"] and boundary_check["passed"],
                "checks": [repeat_check, boundary_check],
            }
        )

    expected_positives = (
        expected_positive_stems
        if expected_positive_stems is not None
        else {
            Path(row["file"]).stem
            for row in summary["per_image"]
            if row["ground_truth"]
        }
    )
    configured_negative_stems = set(negative_specs)
    missing_positives = expected_positives - seen_positive_stems
    if missing_positives:
        raise ValueError(
            "Run is missing COCO X-positive images: "
            + ", ".join(sorted(missing_positives))
        )
    unexpected_positives = seen_positive_stems - expected_positives
    if unexpected_positives:
        raise ValueError(
            "Run includes unexpected COCO X-positive images: "
            + ", ".join(sorted(unexpected_positives))
        )
    missing_negatives = configured_negative_stems - seen_negative_stems
    if missing_negatives:
        raise ValueError(
            "Run is missing configured hard negatives: "
            + ", ".join(sorted(missing_negatives))
        )
    missing_critical_positives = critical_positives - seen_positive_stems
    if missing_critical_positives:
        raise ValueError(
            "Run is missing critical positives: "
            + ", ".join(sorted(missing_critical_positives))
        )

    failures = [check for check in checks if not check["passed"]]
    failures.extend(
        {
            "name": row["file"],
            "role": row["role"],
            "detected": row["detected"],
            "repeats": row["repeats"],
            "failed_checks": [check for check in row["checks"] if not check["passed"]],
        }
        for row in per_image_checks
        if not row["passed"]
    )
    return {
        "passed": not failures,
        "checks": checks,
        "per_image_checks": per_image_checks,
        "failures": failures,
    }


def metric_check(
    name: str,
    value: float | int | None,
    *,
    minimum: float | int | None = None,
    maximum: float | int | None = None,
) -> dict[str, Any]:
    passed = value is not None
    if passed and minimum is not None:
        passed = value >= minimum
    if passed and maximum is not None:
        passed = value <= maximum
    return {
        "name": name,
        "value": value,
        "minimum": minimum,
        "maximum": maximum,
        "passed": passed,
    }


def new_run_dir(output_dir: Path) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"x-boundary-{timestamp}"
    copy_number = 1
    while run_dir.exists():
        run_dir = output_dir / f"x-boundary-{timestamp}-{copy_number}"
        copy_number += 1
    run_dir.mkdir(parents=True)
    return run_dir


def print_gate(gate: dict[str, Any]) -> None:
    print(f"\nX boundary gate: {'PASS' if gate['passed'] else 'FAIL'}")
    for check in gate["checks"]:
        print(format_check(check))
    print("\nPer-image boundary checks")
    for row in gate["per_image_checks"]:
        status = "PASS" if row["passed"] else "FAIL"
        flags = ", ".join(row["flag_values"])
        print(
            f"{status} {row['role']} {row['split']}/{row['file']}: "
            f"{row['detected']}/{row['repeats']} [{flags}]"
        )


def format_check(check: dict[str, Any]) -> str:
    status = "PASS" if check["passed"] else "FAIL"
    bounds = []
    if check["minimum"] is not None:
        bounds.append(f">={check['minimum']}")
    if check["maximum"] is not None:
        bounds.append(f"<={check['maximum']}")
    return f"{status} {check['name']}: {check['value']} ({' and '.join(bounds)})"


def build_metadata(
    *,
    data_dir: Path,
    manifest: Path,
    config: dict[str, Any],
    selection: list[ImageExample],
    extraction_model: str,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": data_dir.as_posix(),
        "manifest": manifest.as_posix(),
        "extraction_model": extraction_model,
        "repeats": int(config["repeats"]),
        "repeat_overrides": config.get("repeat_overrides", {}),
        "thresholds": config["thresholds"],
        "selection": [example.metadata() for example in selection],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the variance-aware handwritten-X boundary regression gate."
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
        help="Boundary cases and thresholds JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root for new boundary-gate runs.",
    )
    parser.add_argument(
        "--score-only",
        type=Path,
        help="Existing boundary run with an extraction/ subdirectory; makes no API calls.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(args.manifest)
    examples = load_all_examples(args.data_dir)
    selection = select_boundary_examples(examples, config)
    settings = load_settings()

    if args.score_only:
        run_dir = args.score_only
        records = records_from_extractions(run_dir, examples)
        metadata_path = run_dir / "metadata.json"
        metadata = (
            read_json(metadata_path)
            if metadata_path.exists()
            else build_metadata(
                data_dir=args.data_dir,
                manifest=args.manifest,
                config=config,
                selection=selection,
                extraction_model=settings.extraction_model,
            )
        )
        metadata["score_only"] = True
        metadata["rescored_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    else:
        run_dir = new_run_dir(args.output_dir)
        metadata = build_metadata(
            data_dir=args.data_dir,
            manifest=args.manifest,
            config=config,
            selection=selection,
            extraction_model=settings.extraction_model,
        )
        write_json(run_dir / "metadata.json", metadata)
        records = []
        for example in selection:
            records.extend(
                run_extractions(run_dir, [example], repeat_count_for(config, example.stem))
            )

    summary = compute_metrics(records)
    expected_positive_stems = {
        example.stem for example in selection if example.ground_truth
    }
    gate = evaluate_boundary_gate(
        summary,
        config,
        expected_positive_stems=expected_positive_stems,
    )
    summary["metadata"] = metadata
    summary["gate"] = gate
    write_records_jsonl(run_dir / "records.jsonl", records)
    write_json(run_dir / "summary.json", summary)
    print_summary(summary)
    print_gate(gate)
    print(f"\nWrote {run_dir / 'records.jsonl'}")
    print(f"Wrote {run_dir / 'summary.json'}")

    if not gate["passed"]:
        print("X boundary gate failed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
