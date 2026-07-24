from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class ConfusionMatrix:
    """Observed binary routing outcomes for a receipt-review system."""

    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    def __post_init__(self) -> None:
        for name, value in (
            ("true_positive", self.true_positive),
            ("false_positive", self.false_positive),
            ("true_negative", self.true_negative),
            ("false_negative", self.false_negative),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")

    @property
    def positive_count(self) -> int:
        return self.true_positive + self.false_negative

    @property
    def negative_count(self) -> int:
        return self.true_negative + self.false_positive

    @property
    def total(self) -> int:
        return self.positive_count + self.negative_count

    @property
    def false_negative_rate(self) -> float:
        return (
            self.false_negative / self.positive_count
            if self.positive_count
            else 0.0
        )

    @property
    def false_positive_rate(self) -> float:
        return (
            self.false_positive / self.negative_count
            if self.negative_count
            else 0.0
        )

    @property
    def review_count(self) -> int:
        return self.true_positive + self.false_positive

    def as_dict(self) -> dict[str, int | float | list[float]]:
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "true_negative": self.true_negative,
            "false_negative": self.false_negative,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "total": self.total,
            "review_count": self.review_count,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "false_positive_rate_wilson_95": list(
                wilson_interval(self.false_positive, self.negative_count)
            ),
            "false_negative_rate_wilson_95": list(
                wilson_interval(self.false_negative, self.positive_count)
            ),
        }


@dataclass(frozen=True)
class ErrorRates:
    false_positive_rate: float
    false_negative_rate: float

    def __post_init__(self) -> None:
        for name, value in (
            ("false_positive_rate", self.false_positive_rate),
            ("false_negative_rate", self.false_negative_rate),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")

    @classmethod
    def from_confusion_matrix(cls, matrix: ConfusionMatrix) -> ErrorRates:
        return cls(
            false_positive_rate=matrix.false_positive_rate,
            false_negative_rate=matrix.false_negative_rate,
        )


@dataclass(frozen=True)
class CostAssumptions:
    receipt_count: float
    audit_prevalence: float
    processing_cost_per_receipt: float
    review_cost: float
    missed_audit_cost: float
    fixed_annual_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.receipt_count < 0:
            raise ValueError("receipt_count must be non-negative.")
        if not 0.0 <= self.audit_prevalence <= 1.0:
            raise ValueError("audit_prevalence must be between 0 and 1.")
        for name, value in (
            ("processing_cost_per_receipt", self.processing_cost_per_receipt),
            ("review_cost", self.review_cost),
            ("missed_audit_cost", self.missed_audit_cost),
            ("fixed_annual_cost", self.fixed_annual_cost),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")


@dataclass(frozen=True)
class CostBreakdown:
    processing_cost: float
    review_cost: float
    missed_audit_cost: float
    fixed_cost: float
    total_cost: float
    review_count: float
    missed_audit_count: float

    def as_dict(self) -> dict[str, float]:
        return {
            "processing_cost": self.processing_cost,
            "review_cost": self.review_cost,
            "missed_audit_cost": self.missed_audit_cost,
            "fixed_cost": self.fixed_cost,
            "total_cost": self.total_cost,
            "review_count": self.review_count,
            "missed_audit_count": self.missed_audit_count,
        }


def calculate_expected_cost(
    rates: ErrorRates,
    assumptions: CostAssumptions,
) -> CostBreakdown:
    """Project annual cost from conditional error rates and business assumptions.

    A true-positive review incurs the same review cost as a false-positive
    review. A false negative avoids that review but incurs the missed-audit cost.
    """

    positive_receipts = assumptions.receipt_count * assumptions.audit_prevalence
    negative_receipts = assumptions.receipt_count - positive_receipts
    missed_audits = positive_receipts * rates.false_negative_rate
    reviews = (
        positive_receipts * (1.0 - rates.false_negative_rate)
        + negative_receipts * rates.false_positive_rate
    )
    processing_cost = (
        assumptions.receipt_count * assumptions.processing_cost_per_receipt
    )
    review_cost = reviews * assumptions.review_cost
    missed_audit_cost = missed_audits * assumptions.missed_audit_cost
    total_cost = (
        processing_cost
        + review_cost
        + missed_audit_cost
        + assumptions.fixed_annual_cost
    )
    return CostBreakdown(
        processing_cost=processing_cost,
        review_cost=review_cost,
        missed_audit_cost=missed_audit_cost,
        fixed_cost=assumptions.fixed_annual_cost,
        total_cost=total_cost,
        review_count=reviews,
        missed_audit_count=missed_audits,
    )


def wilson_interval(
    successes: int,
    trials: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial rate."""

    if successes < 0 or trials < 0 or successes > trials:
        raise ValueError("Expected 0 <= successes <= trials.")
    if trials == 0:
        return (0.0, 1.0)

    rate = successes / trials
    z_squared = z * z
    denominator = 1.0 + z_squared / trials
    center = (rate + z_squared / (2.0 * trials)) / denominator
    margin = (
        z
        * sqrt(
            rate * (1.0 - rate) / trials
            + z_squared / (4.0 * trials * trials)
        )
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))
