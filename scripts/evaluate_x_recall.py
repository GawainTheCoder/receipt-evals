from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from receipt_review.config import load_settings
from receipt_review.llm.openai_client import get_client
from receipt_review.steps.extraction import extract_receipt_details


X_CATEGORY_NAMES = frozenset({"hand_X", "hand_circleX"})
SPLITS = ("train", "test")


@dataclass(frozen=True)
class ImageExample:
    split: str
    file_name: str
    path: Path
    ground_truth: bool

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem

    def metadata(self) -> dict[str, Any]:
        return {
            "file": self.file_name,
            "split": self.split,
            "path": self.path.as_posix(),
            "ground_truth": self.ground_truth,
        }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_coco(split: str, data_dir: Path = Path("data")) -> dict[str, Any]:
    return read_json(data_dir / split / "_annotations.coco.json")


def x_category_ids(coco: dict[str, Any]) -> set[int]:
    """Return all category ids named as an X class; names may appear more than once."""

    return {
        int(category["id"])
        for category in coco.get("categories", [])
        if category.get("name") in X_CATEGORY_NAMES
    }


def positive_image_ids(coco: dict[str, Any]) -> set[int]:
    ids = x_category_ids(coco)
    return {
        int(annotation["image_id"])
        for annotation in coco.get("annotations", [])
        if int(annotation.get("category_id")) in ids
    }


def examples_from_coco(
    split: str,
    *,
    data_dir: Path = Path("data"),
    coco: dict[str, Any] | None = None,
    check_files: bool = True,
) -> list[ImageExample]:
    split_dir = data_dir / split
    coco_data = coco if coco is not None else load_coco(split, data_dir)
    positives = positive_image_ids(coco_data)
    examples: list[ImageExample] = []

    for image in coco_data.get("images", []):
        file_name = image["file_name"]
        path = split_dir / file_name
        if check_files and not path.exists():
            raise FileNotFoundError(
                f"Annotated image is missing: {path} (split={split}, image_id={image.get('id')})"
            )
        examples.append(
            ImageExample(
                split=split,
                file_name=file_name,
                path=path,
                ground_truth=int(image["id"]) in positives,
            )
        )

    return examples


def load_all_examples(data_dir: Path = Path("data")) -> list[ImageExample]:
    examples: list[ImageExample] = []
    for split in SPLITS:
        examples.extend(examples_from_coco(split, data_dir=data_dir))
    return examples


def partition_examples(examples: list[ImageExample]) -> tuple[list[ImageExample], list[ImageExample]]:
    positives = sorted(
        [example for example in examples if example.ground_truth],
        key=lambda example: (example.file_name, example.split),
    )
    negatives = sorted(
        [example for example in examples if not example.ground_truth],
        key=lambda example: (example.file_name, example.split),
    )
    return positives, negatives


def select_examples(
    examples: list[ImageExample],
    *,
    negatives: int | None = None,
    seed: int = 0,
) -> list[ImageExample]:
    positives, negative_candidates = partition_examples(examples)
    negative_count = len(positives) if negatives is None else negatives
    if negative_count > len(negative_candidates):
        raise ValueError(
            f"Requested {negative_count} negative examples, but only {len(negative_candidates)} are available."
        )

    shuffled_negatives = negative_candidates.copy()
    random.Random(seed).shuffle(shuffled_negatives)
    return positives + shuffled_negatives[:negative_count]


def base_receipt_stem(stem: str) -> str:
    return re.sub(r" \(\d+\)$", "", stem)


def copy_number_from_stem(stem: str) -> int:
    match = re.search(r" \((\d+)\)$", stem)
    return int(match.group(1)) if match else 0


def extraction_output_path_for(image_path: Path, output_dir: Path) -> Path:
    extraction_dir = output_dir / "extraction"
    extraction_dir.mkdir(parents=True, exist_ok=True)
    copy_number: int | None = None
    while True:
        suffix = f" ({copy_number})" if copy_number is not None else ""
        candidate = extraction_dir / f"{image_path.stem}{suffix}.json"
        if not candidate.exists():
            return candidate
        copy_number = 1 if copy_number is None else copy_number + 1


def predicts_x(extraction: dict[str, Any]) -> bool:
    """Production extraction predicts X only when the structured flag is true."""

    return extraction.get("handwritten_x_present") is True


def flag_label(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    return "other"


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def records_from_extractions(run_dir: Path, examples: list[ImageExample]) -> list[dict[str, Any]]:
    extraction_dir = run_dir / "extraction"
    if not extraction_dir.is_dir():
        raise FileNotFoundError(f"Extraction directory not found: {extraction_dir}")

    examples_by_stem = examples_by_unique_stem(examples)
    records: list[dict[str, Any]] = []
    for extraction_path in sorted(extraction_dir.glob("*.json")):
        stem = base_receipt_stem(extraction_path.stem)
        if stem not in examples_by_stem:
            raise ValueError(
                f"No COCO image found for extraction {extraction_path.name} with base stem {stem!r}."
            )
        example = examples_by_stem[stem]
        extraction = read_json(extraction_path)
        records.append(record_for_extraction(example, extraction, copy_number_from_stem(extraction_path.stem), extraction_path))
    return records


def examples_by_unique_stem(examples: list[ImageExample]) -> dict[str, ImageExample]:
    grouped: dict[str, list[ImageExample]] = defaultdict(list)
    for example in examples:
        grouped[example.stem].append(example)

    duplicates = {stem: values for stem, values in grouped.items() if len(values) > 1}
    if duplicates:
        duplicate_list = ", ".join(sorted(duplicates))
        raise ValueError(f"COCO image stems are not unique across splits: {duplicate_list}")
    return {stem: values[0] for stem, values in grouped.items()}


def record_for_extraction(
    example: ImageExample,
    extraction: dict[str, Any],
    repeat_index: int,
    extraction_path: Path,
) -> dict[str, Any]:
    flag_value = extraction.get("handwritten_x_present")
    return {
        "file": example.file_name,
        "split": example.split,
        "ground_truth": example.ground_truth,
        "flag_value": flag_value,
        "predicted": predicts_x(extraction),
        "repeat_index": repeat_index,
        "extraction_path": extraction_path.as_posix(),
    }


def write_records_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    positive_records = [record for record in records if record["ground_truth"]]
    negative_records = [record for record in records if not record["ground_truth"]]
    true_positive = sum(1 for record in positive_records if record["predicted"])
    false_negative = len(positive_records) - true_positive
    false_positive = sum(1 for record in negative_records if record["predicted"])
    true_negative = len(negative_records) - false_positive

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(record["split"], record["file"])].append(record)

    per_image = []
    positive_image_rows = []
    for (split, file_name), image_records in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        image_records = sorted(image_records, key=lambda record: record["repeat_index"])
        detected_count = sum(1 for record in image_records if record["predicted"])
        flag_values = [flag_label(record["flag_value"]) for record in image_records]
        row = {
            "file": file_name,
            "split": split,
            "ground_truth": bool(image_records[0]["ground_truth"]),
            "detected": detected_count,
            "repeats": len(image_records),
            "flag_values": flag_values,
            "flaky": len(set(flag_values)) > 1,
        }
        per_image.append(row)
        if row["ground_truth"]:
            positive_image_rows.append(row)

    null_distribution = {
        "positive": label_counts(positive_records),
        "negative": label_counts(negative_records),
    }

    any_repeat_detected = sum(1 for row in positive_image_rows if row["detected"] > 0)
    majority_detected = sum(1 for row in positive_image_rows if row["detected"] > row["repeats"] / 2)

    return {
        "repeat_level": {
            "positive_extractions": len(positive_records),
            "negative_extractions": len(negative_records),
            "true_positive": true_positive,
            "false_negative": false_negative,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "recall": ratio(true_positive, len(positive_records)),
            "false_positive_rate": ratio(false_positive, len(negative_records)),
            "precision": ratio(true_positive, true_positive + false_positive),
        },
        "image_level": {
            "positive_images": len(positive_image_rows),
            "any_repeat_recall": ratio(any_repeat_detected, len(positive_image_rows)),
            "majority_repeat_recall": ratio(majority_detected, len(positive_image_rows)),
        },
        "null_distribution": null_distribution,
        "per_image": per_image,
        "flaky_images": [row for row in per_image if row["flaky"]],
    }


def label_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(flag_label(record["flag_value"]) for record in records)
    return {label: counts.get(label, 0) for label in ("true", "false", "null", "other")}


def run_extractions(run_dir: Path, selection: list[ImageExample], repeats: int) -> list[dict[str, Any]]:
    settings = load_settings()
    client = get_client(settings)
    records: list[dict[str, Any]] = []
    for example in selection:
        for repeat_index in range(repeats):
            receipt_details = extract_receipt_details(
                example.path,
                client=client,
                model=settings.extraction_model,
            )
            extraction_path = extraction_output_path_for(example.path, run_dir)
            extraction_json = receipt_details.model_dump(mode="json")
            extraction_path.write_text(receipt_details.model_dump_json(indent=2) + "\n", encoding="utf-8")
            records.append(record_for_extraction(example, extraction_json, repeat_index, extraction_path))
            print(f"Wrote {extraction_path}")
    return records


def new_run_dir(output_dir: Path) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"x-recall-{timestamp}"
    copy_number = 1
    while run_dir.exists():
        run_dir = output_dir / f"x-recall-{timestamp}-{copy_number}"
        copy_number += 1
    run_dir.mkdir(parents=True)
    return run_dir


def score_and_write(run_dir: Path, records: list[dict[str, Any]], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    summary = compute_metrics(records)
    if metadata is not None:
        summary["metadata"] = metadata
    write_records_jsonl(run_dir / "records.jsonl", records)
    write_json(run_dir / "summary.json", summary)
    print_summary(summary)
    print(f"\nWrote {run_dir / 'records.jsonl'}")
    print(f"Wrote {run_dir / 'summary.json'}")
    return summary


def print_metric(label: str, value: float | None) -> str:
    if value is None:
        return f"{label}: n/a"
    return f"{label}: {value:.3f}"


def print_summary(summary: dict[str, Any]) -> None:
    repeat = summary["repeat_level"]
    image = summary["image_level"]
    print("\nX recall summary")
    print(f"repeat extractions: +{repeat['positive_extractions']} / -{repeat['negative_extractions']}")
    print(print_metric("repeat recall", repeat["recall"]))
    print(print_metric("repeat false-positive rate", repeat["false_positive_rate"]))
    print(print_metric("repeat precision", repeat["precision"]))
    print(print_metric("image recall, any repeat", image["any_repeat_recall"]))
    print(print_metric("image recall, majority repeat", image["majority_repeat_recall"]))
    print("\nNull distribution")
    for group in ("positive", "negative"):
        counts = summary["null_distribution"][group]
        print(f"{group}: true={counts['true']} false={counts['false']} null={counts['null']}")
    print("\nPer-image")
    for row in summary["per_image"]:
        truth = "X" if row["ground_truth"] else "-"
        flags = ", ".join(row["flag_values"])
        flaky = " flaky" if row["flaky"] else ""
        print(
            f"{truth} {row['split']}/{row['file']}: "
            f"detected {row['detected']}/{row['repeats']} [{flags}]{flaky}"
        )


def build_metadata(
    *,
    data_dir: Path,
    seed: int,
    negatives: int | None,
    repeats: int,
    selection: list[ImageExample],
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": data_dir.as_posix(),
        "seed": seed,
        "negatives": negatives,
        "repeats": repeats,
        "x_category_names": sorted(X_CATEGORY_NAMES),
        "selection": [example.metadata() for example in selection],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate handwritten_x_present recall against COCO X annotations."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset root containing train/ and test/.")
    parser.add_argument(
        "--negatives",
        type=int,
        default=None,
        help="Number of X-negative images to sample. Defaults to the number of positives.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic negative sampling seed.")
    parser.add_argument("--repeats", type=int, default=3, help="Extraction repeats per selected image.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/x_recall"), help="Root for new eval runs.")
    parser.add_argument("--score-only", type=Path, help="Existing run directory with an extraction/ subdirectory.")
    parser.add_argument("--fail-under", type=float, help="Exit 1 if repeat-level recall is below this threshold.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    examples = load_all_examples(args.data_dir)

    if args.score_only:
        run_dir = args.score_only
        records = records_from_extractions(run_dir, examples)
        metadata = {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "data_dir": args.data_dir.as_posix(),
            "score_only": True,
            "run_dir": run_dir.as_posix(),
            "x_category_names": sorted(X_CATEGORY_NAMES),
        }
    else:
        selection = select_examples(examples, negatives=args.negatives, seed=args.seed)
        run_dir = new_run_dir(args.output_dir)
        metadata = build_metadata(
            data_dir=args.data_dir,
            seed=args.seed,
            negatives=args.negatives,
            repeats=args.repeats,
            selection=selection,
        )
        write_json(run_dir / "metadata.json", metadata)
        records = run_extractions(run_dir, selection, args.repeats)

    summary = score_and_write(run_dir, records, metadata)
    recall = summary["repeat_level"]["recall"]
    if args.fail_under is not None and (recall is None or recall < args.fail_under):
        print(
            f"Repeat-level recall {recall if recall is not None else 'n/a'} "
            f"is below --fail-under {args.fail_under}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
