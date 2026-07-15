from __future__ import annotations

import base64
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

from receipt_review.schemas import XVerificationResult
from receipt_review.steps.x_verification import (
    apply_x_verification_risk_policy,
    contextual_crop_data_urls,
    reconcile_x_verifications,
    verifier_user_content,
)
from scripts.evaluate_x_recall import ImageExample
from scripts.evaluate_x_verifier import (
    apply_risk_policy_to_records,
    decision_flag,
    is_semantically_consistent,
    reconcile_paired_records,
    record_for_verification,
)


def verification(decision: str, mark_type: str, region: str) -> XVerificationResult:
    return XVerificationResult.model_validate(
        {
            "decision": decision,
            "mark_type": mark_type,
            "region": region,
        }
    )


class XVerifierTest(unittest.TestCase):
    def test_contextual_crops_are_overlapping_vertical_views(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "receipt.png"
            Image.new("RGB", (20, 100), color="white").save(image_path)

            crops = contextual_crop_data_urls(image_path)

        self.assertEqual([label for label, _ in crops], ["top", "middle", "bottom"])
        sizes = []
        for _, data_url in crops:
            encoded = data_url.split(",", 1)[1]
            with Image.open(BytesIO(base64.b64decode(encoded))) as crop:
                sizes.append(crop.size)
        self.assertEqual(sizes, [(20, 20), (20, 55), (20, 40)])

    def test_whole_layout_has_one_image_and_contextual_has_four(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "receipt.jpg"
            Image.new("RGB", (20, 100), color="white").save(image_path)

            whole = verifier_user_content(image_path, layout="whole")
            contextual = verifier_user_content(image_path, layout="contextual")

        self.assertEqual(sum(item["type"] == "input_image" for item in whole), 1)
        self.assertEqual(sum(item["type"] == "input_image" for item in contextual), 4)
        self.assertEqual(
            [item["text"] for item in contextual if item["type"] == "input_text"][1:],
            [
                "Contextual top view of the same receipt:",
                "Contextual middle view of the same receipt:",
                "Contextual bottom view of the same receipt:",
            ],
        )

    def test_decision_maps_to_shadow_flag_without_reinterpreting_uncertainty(self) -> None:
        self.assertIs(
            decision_flag(verification("present", "circled_handwritten_x", "top")),
            True,
        )
        self.assertIs(
            decision_flag(verification("absent", "printed_field_x", "bottom")),
            False,
        )
        self.assertIsNone(
            decision_flag(verification("uncertain", "ambiguous_mark", "middle"))
        )

    def test_semantic_consistency_is_reported_separately(self) -> None:
        self.assertTrue(
            is_semantically_consistent(
                verification("present", "standalone_handwritten_x", "top")
            )
        )
        self.assertTrue(
            is_semantically_consistent(
                verification("absent", "signature_or_scribble", "bottom")
            )
        )
        self.assertFalse(
            is_semantically_consistent(
                verification("present", "printed_field_x", "bottom")
            )
        )
        self.assertFalse(
            is_semantically_consistent(
                verification("absent", "no_candidate", "top")
            )
        )

    def test_record_keeps_verifier_evidence_for_review(self) -> None:
        example = ImageExample(
            split="train",
            file_name="receipt.jpg",
            path=Path("data/train/receipt.jpg"),
            ground_truth=True,
        )
        result = verification("present", "circled_handwritten_x", "top")

        record = record_for_verification(
            example,
            result,
            repeat_index=2,
            verification_path=Path("outputs/run/verification/receipt (2).json"),
        )

        self.assertTrue(record["predicted"])
        self.assertEqual(record["decision"], "present")
        self.assertEqual(record["mark_type"], "circled_handwritten_x")
        self.assertEqual(record["region"], "top")
        self.assertTrue(record["semantically_consistent"])

    def test_saved_records_can_be_rescored_with_current_risk_policy(self) -> None:
        example = ImageExample(
            split="train",
            file_name="receipt.jpg",
            path=Path("receipt.jpg"),
            ground_truth=False,
        )
        record = record_for_verification(
            example,
            verification("present", "standalone_handwritten_x", "middle"),
            0,
            Path("verification/receipt.json"),
        )

        adjusted = apply_risk_policy_to_records([record])[0]

        self.assertIsNone(adjusted["flag_value"])
        self.assertFalse(adjusted["predicted"])
        self.assertEqual(adjusted["decision"], "uncertain")
        self.assertTrue(adjusted["semantically_consistent"])

    def test_positive_confirmation_disagreement_becomes_uncertain(self) -> None:
        primary = verification("present", "standalone_handwritten_x", "top")
        confirmation = verification("absent", "signature_or_scribble", "bottom")

        final = reconcile_x_verifications(primary, confirmation)

        self.assertEqual(final.decision.value, "uncertain")
        self.assertEqual(final.mark_type.value, "ambiguous_mark")
        self.assertEqual(final.region.value, "top")

    def test_uncircled_non_header_candidates_route_to_uncertain(self) -> None:
        for region in ("middle", "bottom"):
            with self.subTest(region=region):
                result = verification("present", "standalone_handwritten_x", region)

                screened = apply_x_verification_risk_policy(result)

                self.assertEqual(screened.decision.value, "uncertain")
                self.assertEqual(screened.mark_type.value, "ambiguous_mark")
                self.assertEqual(screened.region.value, region)

    def test_uncircled_header_candidate_remains_eligible(self) -> None:
        result = verification("present", "standalone_handwritten_x", "top")

        self.assertIs(apply_x_verification_risk_policy(result), result)

    def test_circled_bottom_candidate_is_not_silently_suppressed(self) -> None:
        result = verification("present", "circled_handwritten_x", "bottom")

        self.assertIs(apply_x_verification_risk_policy(result), result)

    def test_ambiguous_absent_result_becomes_explicit_uncertainty(self) -> None:
        result = verification("absent", "ambiguous_mark", "middle")

        screened = apply_x_verification_risk_policy(result)

        self.assertEqual(screened.decision.value, "uncertain")
        self.assertEqual(screened.mark_type.value, "ambiguous_mark")

    def test_two_positive_verdicts_remain_positive(self) -> None:
        primary = verification("present", "standalone_handwritten_x", "top")
        confirmation = verification("present", "circled_handwritten_x", "top")

        final = reconcile_x_verifications(primary, confirmation)

        self.assertEqual(final.decision.value, "present")
        self.assertEqual(final.mark_type.value, "circled_handwritten_x")

    def test_paired_records_only_require_confirmation_for_primary_positives(self) -> None:
        positive_example = ImageExample("train", "positive.jpg", Path("positive.jpg"), True)
        negative_example = ImageExample("train", "negative.jpg", Path("negative.jpg"), False)
        primary_positive = record_for_verification(
            positive_example,
            verification("present", "standalone_handwritten_x", "top"),
            0,
            Path("primary/positive.json"),
        )
        primary_negative = record_for_verification(
            negative_example,
            verification("absent", "printed_field_x", "bottom"),
            0,
            Path("primary/negative.json"),
        )
        confirmation_positive = record_for_verification(
            positive_example,
            verification("present", "circled_handwritten_x", "top"),
            0,
            Path("confirmation/positive.json"),
        )
        confirmation_negative = record_for_verification(
            negative_example,
            verification("present", "standalone_handwritten_x", "bottom"),
            0,
            Path("confirmation/negative.json"),
        )

        records = reconcile_paired_records(
            [primary_positive, primary_negative],
            [confirmation_positive, confirmation_negative],
        )

        self.assertTrue(records[0]["predicted"])
        self.assertIsNotNone(records[0]["confirmation"])
        self.assertFalse(records[1]["predicted"])
        self.assertIsNone(records[1]["confirmation"])


if __name__ == "__main__":
    unittest.main()
