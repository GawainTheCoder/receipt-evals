from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.build_repeat_metrics_viewer import Source
from scripts.evaluate_reference_x_verifier import reference_examples


class ReferenceXVerifierTest(unittest.TestCase):
    def test_reference_examples_use_authoritative_audit_truth(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            reference = root / "reference"
            extraction_dir = reference / "extraction"
            audit_dir = reference / "audit_results"
            image_dir = root / "images"
            extraction_dir.mkdir(parents=True)
            audit_dir.mkdir(parents=True)
            image_dir.mkdir()
            stem = "receipt-a"
            (extraction_dir / f"{stem}.json").write_text(
                json.dumps({"handwritten_x_present": False}),
                encoding="utf-8",
            )
            (audit_dir / f"{stem}.json").write_text(
                json.dumps({"handwritten_x": True}),
                encoding="utf-8",
            )
            Image.new("RGB", (10, 10), "white").save(image_dir / f"{stem}.jpg")

            examples = reference_examples(
                [Source("reference-a", reference)],
                [image_dir],
            )

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].split, "reference-a")
        self.assertTrue(examples[0].ground_truth)


if __name__ == "__main__":
    unittest.main()
