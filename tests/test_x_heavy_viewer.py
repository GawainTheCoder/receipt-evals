from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_x_heavy_viewer import build_html, display_name, load_receipts


class XHeavyViewerTest(unittest.TestCase):
    def test_display_name_removes_dataset_suffix(self) -> None:
        self.assertEqual(
            display_name("Nissan_20250205_Raven_Scan_3_jpeg.rf.c6781dcbf6755687c9e59f62a8a47ac3"),
            "Nissan 20250205 Raven Scan 3",
        )

    def test_loads_one_sided_batch_and_marks_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            batch = root / "outputs" / "x-heavy-batch"
            image = root / "data" / "train" / "receipt.jpg"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"image")
            (batch / "extraction").mkdir(parents=True)
            (batch / "audit_results").mkdir()
            (batch / "extraction" / "receipt.json").write_text(
                json.dumps({"merchant": "Example", "handwritten_x_present": True}),
                encoding="utf-8",
            )
            (batch / "audit_results" / "receipt.json").write_text(
                json.dumps({"handwritten_x": True, "needs_audit": True}),
                encoding="utf-8",
            )
            manifest = batch / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "selection": [
                            {
                                "image_path": "data/train/receipt.jpg",
                                "coco_x_positive": False,
                                "selection_reason": "Adversarial negative",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            receipts = load_receipts(
                batch_dir=batch,
                manifest_path=manifest,
                output_file=batch / "viewer.html",
                project_root=root,
            )

            self.assertEqual(len(receipts), 1)
            self.assertFalse(receipts[0]["xMatches"])
            html = build_html(receipts, generated_at="2026-07-13T22:00:00+05:00")
            self.assertIn("Unreviewed model outputs", html)
            self.assertIn("COCO supplies only the X-positive/X-negative label", html)
            self.assertIn("no manually curated extraction or audit reference", html)
            self.assertNotIn("Train reference", html)


if __name__ == "__main__":
    unittest.main()
