from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_repeat_metrics_viewer import Source, build_manifest, render_html


class RepeatMetricsViewerTests(unittest.TestCase):
    def test_manifest_scores_reference_truth_across_repeat_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / "reference"
            image_dir = root / "images"
            output = root / "viewer" / "index.html"
            image_dir.mkdir()

            cases = {"positive": True, "negative": False}
            for stem, truth in cases.items():
                (reference / "extraction").mkdir(parents=True, exist_ok=True)
                (reference / "audit_results").mkdir(parents=True, exist_ok=True)
                (reference / "extraction" / f"{stem}.json").write_text(
                    json.dumps({"handwritten_x_present": None}), encoding="utf-8"
                )
                (reference / "audit_results" / f"{stem}.json").write_text(
                    json.dumps({"handwritten_x": truth}), encoding="utf-8"
                )
                (image_dir / f"{stem}.jpg").write_bytes(b"image")

            run_flags = [
                {"positive": True, "negative": False},
                {"positive": False, "negative": True},
                {"positive": None, "negative": False},
            ]
            runs = []
            for repeat, flags in enumerate(run_flags, start=1):
                run = root / f"repeat-{repeat}"
                runs.append(Source(f"repeat-{repeat}", run))
                for stem, flag in flags.items():
                    (run / "extraction").mkdir(parents=True, exist_ok=True)
                    (run / "audit_results").mkdir(parents=True, exist_ok=True)
                    (run / "extraction" / f"{stem}.json").write_text(
                        json.dumps({"handwritten_x_present": flag}), encoding="utf-8"
                    )
                    (run / "audit_results" / f"{stem}.json").write_text("{}", encoding="utf-8")

            manifest = build_manifest(
                [Source("reference", reference)],
                runs,
                [image_dir],
                output,
            )

            self.assertEqual(manifest["receipt_count"], 2)
            self.assertEqual(manifest["repeat_count"], 3)
            self.assertAlmostEqual(manifest["headline"]["repeat_recall"], 1 / 3)
            self.assertEqual(manifest["headline"]["image_any_recall"], 1.0)
            self.assertEqual(manifest["headline"]["image_majority_recall"], 0.0)
            self.assertEqual(manifest["headline"]["precision"], 0.5)
            self.assertEqual(manifest["headline"]["false_positive_repeats"], 1)
            self.assertEqual(manifest["headline"]["false_positive_images"], 1)
            self.assertEqual(manifest["headline"]["null_flags"], 1)
            self.assertEqual(manifest["headline"]["positives_detected"], 1)
            self.assertEqual(manifest["headline"]["flaky_images"], 2)

    def test_rendered_viewer_contains_requested_metric_labels(self) -> None:
        manifest = {
            "generated_at": "2026-07-16T00:00:00+05:00",
            "receipt_count": 0,
            "repeat_count": 0,
            "headline": {
                "repeat_recall": None,
                "image_any_recall": None,
                "image_majority_recall": None,
                "precision": None,
                "false_positive_repeats": 0,
                "false_positive_images": 0,
                "null_flags": 0,
                "positive_null_flags": 0,
                "negative_null_flags": 0,
                "positives_detected": 0,
                "positive_opportunities": 0,
                "flaky_images": 0,
            },
            "repeat_rows": [],
            "images": [],
        }

        html = render_html(manifest)
        for label in (
            "Repeat-level recall",
            "Image recall (any repeat)",
            "Image recall (majority)",
            "Precision",
            "False positives",
            "Null flags",
            "Positives detected",
            "Flaky images",
        ):
            self.assertIn(label, html)


if __name__ == "__main__":
    unittest.main()
