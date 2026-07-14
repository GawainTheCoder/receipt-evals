from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path

from scripts.evaluate_x_boundary import (
    evaluate_boundary_gate,
    repeat_count_for,
    select_boundary_examples,
)
from scripts.evaluate_x_recall import ImageExample, compute_metrics


def gate_config() -> dict:
    return {
        "repeats": 5,
        "thresholds": {
            "repeat_recall_min": 0.9,
            "repeat_false_positive_rate_max": 0.05,
            "majority_image_recall_min": 1.0,
            "positive_detection_rate_min": 0.8,
            "critical_positive_detection_rate_min": 1.0,
            "mixed_negative_detection_rate_max": 0.2,
            "critical_negative_detection_rate_max": 0.0,
        },
        "critical_positive_stems": ["positive-critical"],
        "hard_negatives": [
            {
                "path": "data/train/negative-critical-a.jpg",
                "role": "critical_negative",
                "reason": "printed X",
            },
            {
                "path": "data/train/negative-critical-b.jpg",
                "role": "critical_negative",
                "reason": "printed X",
            },
            {
                "path": "data/test/negative-mixed-a.jpg",
                "role": "mixed_negative",
                "reason": "mixed",
            },
            {
                "path": "data/test/negative-mixed-b.jpg",
                "role": "mixed_negative",
                "reason": "mixed",
            },
            {
                "path": "data/test/negative-mixed-c.jpg",
                "role": "mixed_negative",
                "reason": "mixed",
            },
        ],
    }


def examples() -> list[ImageExample]:
    return [
        ImageExample("train", "positive-ordinary.jpg", Path("data/train/positive-ordinary.jpg"), True),
        ImageExample("train", "positive-critical.jpg", Path("data/train/positive-critical.jpg"), True),
        ImageExample("train", "negative-critical-a.jpg", Path("data/train/negative-critical-a.jpg"), False),
        ImageExample("train", "negative-critical-b.jpg", Path("data/train/negative-critical-b.jpg"), False),
        ImageExample("test", "negative-mixed-a.jpg", Path("data/test/negative-mixed-a.jpg"), False),
        ImageExample("test", "negative-mixed-b.jpg", Path("data/test/negative-mixed-b.jpg"), False),
        ImageExample("test", "negative-mixed-c.jpg", Path("data/test/negative-mixed-c.jpg"), False),
        ImageExample("test", "unselected-negative.jpg", Path("data/test/unselected-negative.jpg"), False),
    ]


def repeated_records(detections: dict[str, int], all_examples: list[ImageExample]) -> list[dict]:
    by_stem = {example.stem: example for example in all_examples}
    records = []
    for stem, detected_count in detections.items():
        example = by_stem[stem]
        for repeat_index in range(5):
            flag = repeat_index < detected_count
            records.append(
                {
                    "file": example.file_name,
                    "split": example.split,
                    "ground_truth": example.ground_truth,
                    "flag_value": flag,
                    "predicted": flag,
                    "repeat_index": repeat_index,
                    "extraction_path": f"extraction/{stem}-{repeat_index}.json",
                }
            )
    return records


class XBoundaryEvalTest(unittest.TestCase):
    def test_selection_is_all_positives_plus_exact_manifest_negatives(self) -> None:
        selection = select_boundary_examples(examples(), gate_config())

        self.assertEqual(len(selection), 7)
        self.assertEqual(
            {example.stem for example in selection if example.ground_truth},
            {"positive-ordinary", "positive-critical"},
        )
        self.assertNotIn("unselected-negative", {example.stem for example in selection})

    def test_probe_can_select_a_positive_subset_and_override_repeats(self) -> None:
        config = deepcopy(gate_config())
        config["positive_stems"] = ["positive-critical"]
        config["repeat_overrides"] = {"negative-critical-a": 10}

        selection = select_boundary_examples(examples(), config)

        self.assertEqual(
            {example.stem for example in selection if example.ground_truth},
            {"positive-critical"},
        )
        self.assertEqual(repeat_count_for(config, "negative-critical-a"), 10)
        self.assertEqual(repeat_count_for(config, "positive-critical"), 5)

    def test_gate_passes_boundary_rates_at_the_declared_limits(self) -> None:
        detections = {
            "positive-ordinary": 4,
            "positive-critical": 5,
            "negative-critical-a": 0,
            "negative-critical-b": 0,
            "negative-mixed-a": 1,
            "negative-mixed-b": 0,
            "negative-mixed-c": 0,
        }
        summary = compute_metrics(repeated_records(detections, examples()))

        gate = evaluate_boundary_gate(
            summary,
            gate_config(),
            expected_positive_stems={"positive-ordinary", "positive-critical"},
        )

        self.assertTrue(gate["passed"])
        self.assertAlmostEqual(summary["repeat_level"]["recall"], 0.9)
        self.assertAlmostEqual(summary["repeat_level"]["false_positive_rate"], 0.04)

    def test_critical_positive_must_be_detected_five_out_of_five(self) -> None:
        detections = {
            "positive-ordinary": 5,
            "positive-critical": 4,
            "negative-critical-a": 0,
            "negative-critical-b": 0,
            "negative-mixed-a": 0,
            "negative-mixed-b": 0,
            "negative-mixed-c": 0,
        }
        summary = compute_metrics(repeated_records(detections, examples()))

        gate = evaluate_boundary_gate(
            summary,
            gate_config(),
            expected_positive_stems={"positive-ordinary", "positive-critical"},
        )

        critical = next(
            row for row in gate["per_image_checks"] if row["role"] == "critical_positive"
        )
        self.assertFalse(gate["passed"])
        self.assertFalse(critical["passed"])
        self.assertEqual(critical["detected"], 4)

    def test_critical_negative_fails_even_when_aggregate_fpr_passes(self) -> None:
        detections = {
            "positive-ordinary": 5,
            "positive-critical": 5,
            "negative-critical-a": 1,
            "negative-critical-b": 0,
            "negative-mixed-a": 0,
            "negative-mixed-b": 0,
            "negative-mixed-c": 0,
        }
        summary = compute_metrics(repeated_records(detections, examples()))

        gate = evaluate_boundary_gate(
            summary,
            gate_config(),
            expected_positive_stems={"positive-ordinary", "positive-critical"},
        )

        aggregate_fpr = next(
            check for check in gate["checks"] if check["name"] == "repeat_false_positive_rate"
        )
        critical = next(
            row
            for row in gate["per_image_checks"]
            if row["file"] == "negative-critical-a.jpg"
        )
        self.assertTrue(aggregate_fpr["passed"])
        self.assertAlmostEqual(summary["repeat_level"]["false_positive_rate"], 0.04)
        self.assertFalse(gate["passed"])
        self.assertFalse(critical["passed"])


if __name__ == "__main__":
    unittest.main()
