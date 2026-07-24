from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from receipt_review.cost_model import (
    ConfusionMatrix,
    CostAssumptions,
    ErrorRates,
    calculate_expected_cost,
    wilson_interval,
)
from scripts.build_business_cost_report import (
    build_manifest,
    fused_needs_audit,
    render_html,
)


class CostModelTests(unittest.TestCase):
    def test_cookbook_manual_baseline_cost_is_380_thousand(self) -> None:
        cost = calculate_expected_cost(
            ErrorRates(false_positive_rate=0.02, false_negative_rate=0.03),
            CostAssumptions(
                receipt_count=1_000_000,
                audit_prevalence=0.05,
                processing_cost_per_receipt=0.20,
                review_cost=2.00,
                missed_audit_cost=30.00,
            ),
        )

        self.assertEqual(cost.processing_cost, 200_000)
        self.assertEqual(cost.review_cost, 135_000)
        self.assertEqual(cost.missed_audit_cost, 45_000)
        self.assertEqual(cost.total_cost, 380_000)

    def test_confusion_matrix_rates_use_positive_and_negative_denominators(self) -> None:
        matrix = ConfusionMatrix(
            true_positive=174,
            false_positive=1,
            true_negative=54,
            false_negative=1,
        )

        self.assertAlmostEqual(matrix.false_negative_rate, 1 / 175)
        self.assertAlmostEqual(matrix.false_positive_rate, 1 / 55)
        self.assertEqual(matrix.review_count, 175)
        self.assertEqual(matrix.total, 230)

    def test_zero_observed_errors_still_has_nonzero_wilson_upper_bound(self) -> None:
        lower, upper = wilson_interval(0, 175)

        self.assertEqual(lower, 0.0)
        self.assertGreater(upper, 0.0)
        self.assertLess(upper, 0.03)


class FusionPolicyTests(unittest.TestCase):
    def base_audit(self, **updates: bool) -> dict[str, bool]:
        audit = {
            "not_travel_related": False,
            "amount_over_limit": False,
            "math_error": False,
            "handwritten_x": False,
            "handwritten_x_uncertain": False,
            "needs_audit": False,
        }
        audit.update(updates)
        return audit

    def test_clear_requires_no_non_x_flag_and_both_x_checks_absent(self) -> None:
        self.assertFalse(fused_needs_audit(self.base_audit(), "absent"))

    def test_verifier_positive_or_uncertain_routes_to_review(self) -> None:
        self.assertTrue(fused_needs_audit(self.base_audit(), "present"))
        self.assertTrue(fused_needs_audit(self.base_audit(), "uncertain"))

    def test_extraction_positive_or_uncertain_routes_to_review(self) -> None:
        self.assertTrue(
            fused_needs_audit(self.base_audit(handwritten_x=True), "absent")
        )
        self.assertTrue(
            fused_needs_audit(
                self.base_audit(handwritten_x_uncertain=True),
                "absent",
            )
        )

    def test_non_x_flag_is_preserved(self) -> None:
        self.assertTrue(
            fused_needs_audit(
                self.base_audit(amount_over_limit=True),
                "absent",
            )
        )


class CostReportTests(unittest.TestCase):
    def make_args(self) -> argparse.Namespace:
        return argparse.Namespace(
            receipt_count=1_000_000,
            audit_prevalence=0.05,
            review_cost=2.00,
            missed_audit_cost=30.00,
            manual_processing_cost=0.20,
            manual_false_positive_rate=0.02,
            manual_false_negative_rate=0.03,
            extraction_cost=0.0023,
            audit_model_cost=0.0010,
            primary_verifier_cost=0.0029,
            confirmation_cost=0.0010,
        )

    def test_manifest_compares_current_and_fused_costs(self) -> None:
        evidence = json.loads(
            Path("data/business_cost_evidence.json").read_text(encoding="utf-8")
        )

        manifest = build_manifest(evidence, self.make_args())

        self.assertEqual(
            manifest["projections"]["manual"]["total_cost"],
            380_000,
        )
        self.assertLess(
            manifest["projections"]["current"]["total_cost"],
            manifest["projections"]["manual"]["total_cost"],
        )
        self.assertLess(
            manifest["projections"]["fused"]["total_cost"],
            manifest["projections"]["current"]["total_cost"],
        )
        self.assertGreater(
            manifest["break_even"][
                "maximum_primary_verifier_cost_with_confirmation_fixed"
            ],
            self.make_args().primary_verifier_cost,
        )

    def test_rendered_report_contains_controls_and_all_three_systems(self) -> None:
        evidence = json.loads(
            Path("data/business_cost_evidence.json").read_text(encoding="utf-8")
        )
        html = render_html(build_manifest(evidence, self.make_args()))

        for label in (
            "Manual baseline",
            "Current AI",
            "AI + fused verifier",
            "Missed audit loss",
            "Primary verifier / receipt",
            "Confirmation / triggered call",
            "Live API measurement by stage",
            "Evidence behind the rates",
        ):
            self.assertIn(label, html)

    def test_rendered_report_is_self_contained(self) -> None:
        evidence = json.loads(
            Path("data/business_cost_evidence.json").read_text(encoding="utf-8")
        )
        html = render_html(build_manifest(evidence, self.make_args()))

        with tempfile.TemporaryDirectory() as temp_dir:
            report = Path(temp_dir) / "index.html"
            report.write_text(html, encoding="utf-8")
            self.assertGreater(report.stat().st_size, 10_000)
            self.assertNotIn("<script src=", html)


if __name__ == "__main__":
    unittest.main()
