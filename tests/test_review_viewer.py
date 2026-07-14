from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.build_receipt_review_viewer import (
    default_reference_sources,
    default_review_sources,
    html_document,
    parse_reference_source,
)


class ReviewViewerSourceDiscoveryTest(unittest.TestCase):
    def test_viewer_labels_the_selected_reference_source(self) -> None:
        html = html_document({"receipts": [], "generatedAt": "test"})

        self.assertIn("Reference: ${receipt.referenceSource}", html)
        self.assertNotIn("<th>Train reference</th>", html)
        self.assertNotIn("No train references found.", html)

    def test_parse_reference_source_derives_batch_label_from_path(self) -> None:
        self.assertEqual(
            parse_reference_source("outputs/test-batch-10-reference"),
            ("test-batch-10", Path("outputs/test-batch-10-reference")),
        )
        self.assertEqual(
            parse_reference_source("holdout=outputs/test-batch-10-reference"),
            ("holdout", Path("outputs/test-batch-10-reference")),
        )

    def test_default_sources_include_batch_references_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            outputs_dir = Path(tmp_dir) / "outputs"
            for path in (
                outputs_dir / "train_reference" / "extraction",
                outputs_dir / "test-batch-10-reference" / "extraction",
                outputs_dir / "test-batch-10-reference" / "audit_results",
                outputs_dir / "test-batch-10" / "extraction",
                outputs_dir / "test-batch-10" / "audit_results",
                outputs_dir / "runs" / "snapshot" / "audit_results",
            ):
                path.mkdir(parents=True)

            self.assertEqual(
                default_reference_sources(outputs_dir),
                [
                    ("train", outputs_dir / "train_reference"),
                    ("test-batch-10", outputs_dir / "test-batch-10-reference"),
                ],
            )
            self.assertEqual(
                default_review_sources(runs_dir=outputs_dir / "runs", outputs_dir=outputs_dir),
                [
                    ("current", outputs_dir / "reviews"),
                    ("snapshot", outputs_dir / "runs" / "snapshot"),
                    ("test-batch-10", outputs_dir / "test-batch-10"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
