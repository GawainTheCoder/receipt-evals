from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Mapping


OPENAI_PRICING_SOURCE = "https://developers.openai.com/api/docs/pricing"


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    source: str = OPENAI_PRICING_SOURCE
    observed_at: str = "2026-07-23"

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


# Standard processing prices. Keep this explicit and dated so historical
# measurements remain reproducible if the public price changes later.
MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-5.4-mini": ModelPrice(
        input_per_million=0.75,
        cached_input_per_million=0.075,
        output_per_million=4.50,
    ),
}


@dataclass(frozen=True)
class TokenCost:
    uncached_input_cost: float
    cached_input_cost: float
    output_cost: float
    total_cost: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def calculate_token_cost(
    *,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    price: ModelPrice,
) -> TokenCost:
    uncached_input_tokens = max(input_tokens - cached_input_tokens, 0)
    uncached_input_cost = (
        uncached_input_tokens * price.input_per_million / 1_000_000
    )
    cached_input_cost = (
        cached_input_tokens * price.cached_input_per_million / 1_000_000
    )
    output_cost = output_tokens * price.output_per_million / 1_000_000
    return TokenCost(
        uncached_input_cost=uncached_input_cost,
        cached_input_cost=cached_input_cost,
        output_cost=output_cost,
        total_cost=uncached_input_cost + cached_input_cost + output_cost,
    )


@dataclass(frozen=True)
class ApiCallTelemetry:
    stage: str
    requested_model: str
    response_model: str | None
    service_tier: str | None
    latency_ms: float
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    uncached_input_cost: float | None
    cached_input_cost: float | None
    output_cost: float | None
    total_cost: float | None
    success: bool
    error_type: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_field(value: object | None, name: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


class TelemetryCollector:
    """Collect per-call Responses API usage without changing step return values."""

    def __init__(
        self,
        *,
        prices: Mapping[str, ModelPrice] | None = None,
    ) -> None:
        self.prices = dict(prices or MODEL_PRICES)
        self.records: list[ApiCallTelemetry] = []

    def record_response(
        self,
        *,
        stage: str,
        requested_model: str,
        response: object,
        latency_ms: float,
    ) -> ApiCallTelemetry:
        usage = _read_field(response, "usage")
        input_details = _read_field(usage, "input_tokens_details")
        output_details = _read_field(usage, "output_tokens_details")
        input_tokens = int(_read_field(usage, "input_tokens", 0) or 0)
        cached_input_tokens = int(
            _read_field(input_details, "cached_tokens", 0) or 0
        )
        cache_write_tokens = int(
            _read_field(input_details, "cache_write_tokens", 0)
            or _read_field(usage, "cache_write_tokens", 0)
            or 0
        )
        output_tokens = int(_read_field(usage, "output_tokens", 0) or 0)
        reasoning_tokens = int(
            _read_field(output_details, "reasoning_tokens", 0) or 0
        )
        total_tokens = int(
            _read_field(usage, "total_tokens", input_tokens + output_tokens)
            or input_tokens + output_tokens
        )
        response_model = _read_field(response, "model")
        pricing_model = str(response_model or requested_model)
        price = self.prices.get(pricing_model) or self.prices.get(requested_model)
        cost = (
            calculate_token_cost(
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                price=price,
            )
            if price is not None
            else None
        )
        record = ApiCallTelemetry(
            stage=stage,
            requested_model=requested_model,
            response_model=str(response_model) if response_model else None,
            service_tier=_read_field(response, "service_tier"),
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            uncached_input_cost=cost.uncached_input_cost if cost else None,
            cached_input_cost=cost.cached_input_cost if cost else None,
            output_cost=cost.output_cost if cost else None,
            total_cost=cost.total_cost if cost else None,
            success=True,
        )
        self.records.append(record)
        return record

    def record_error(
        self,
        *,
        stage: str,
        requested_model: str,
        latency_ms: float,
        error: BaseException,
    ) -> ApiCallTelemetry:
        record = ApiCallTelemetry(
            stage=stage,
            requested_model=requested_model,
            response_model=None,
            service_tier=None,
            latency_ms=latency_ms,
            input_tokens=0,
            cached_input_tokens=0,
            cache_write_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            uncached_input_cost=None,
            cached_input_cost=None,
            output_cost=None,
            total_cost=None,
            success=False,
            error_type=type(error).__name__,
        )
        self.records.append(record)
        return record

    def summarize(self) -> dict[str, Any]:
        stages: dict[str, dict[str, Any]] = {}
        for stage in sorted({record.stage for record in self.records}):
            records = [record for record in self.records if record.stage == stage]
            successful = [record for record in records if record.success]
            priced = [
                record for record in successful if record.total_cost is not None
            ]

            def total(field: str) -> float:
                return float(sum(getattr(record, field) for record in successful))

            def average(field: str) -> float:
                return total(field) / len(successful) if successful else 0.0

            stages[stage] = {
                "call_count": len(records),
                "successful_call_count": len(successful),
                "failed_call_count": len(records) - len(successful),
                "input_tokens": int(total("input_tokens")),
                "cached_input_tokens": int(total("cached_input_tokens")),
                "cache_write_tokens": int(total("cache_write_tokens")),
                "output_tokens": int(total("output_tokens")),
                "reasoning_tokens": int(total("reasoning_tokens")),
                "total_tokens": int(total("total_tokens")),
                "average_input_tokens": average("input_tokens"),
                "average_cached_input_tokens": average("cached_input_tokens"),
                "average_output_tokens": average("output_tokens"),
                "average_reasoning_tokens": average("reasoning_tokens"),
                "average_total_tokens": average("total_tokens"),
                "total_latency_ms": total("latency_ms"),
                "average_latency_ms": average("latency_ms"),
                "minimum_latency_ms": (
                    min(record.latency_ms for record in successful)
                    if successful
                    else 0.0
                ),
                "maximum_latency_ms": (
                    max(record.latency_ms for record in successful)
                    if successful
                    else 0.0
                ),
                "total_cost": float(
                    sum(record.total_cost or 0.0 for record in priced)
                ),
                "average_cost": (
                    float(sum(record.total_cost or 0.0 for record in priced))
                    / len(priced)
                    if priced
                    else None
                ),
            }

        successful = [record for record in self.records if record.success]
        priced = [
            record for record in successful if record.total_cost is not None
        ]
        return {
            "generated_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "call_count": len(self.records),
            "successful_call_count": len(successful),
            "failed_call_count": len(self.records) - len(successful),
            "total_latency_ms": sum(record.latency_ms for record in successful),
            "total_cost": sum(record.total_cost or 0.0 for record in priced),
            "stages": stages,
            "pricing": {
                model: price.as_dict() for model, price in self.prices.items()
            },
        }
