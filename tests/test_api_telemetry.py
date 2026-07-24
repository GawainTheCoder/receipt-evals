from __future__ import annotations

import unittest
from types import SimpleNamespace

from pydantic import BaseModel

from receipt_review.llm.openai_client import create_structured_response
from receipt_review.llm.telemetry import (
    ModelPrice,
    TelemetryCollector,
    calculate_token_cost,
)


class DummyResult(BaseModel):
    value: str


class FakeResponses:
    def __init__(self, response: object) -> None:
        self.response = response

    def parse(self, **_: object) -> object:
        return self.response


class FakeClient:
    def __init__(self, response: object) -> None:
        self.responses = FakeResponses(response)


class TelemetryTests(unittest.TestCase):
    def test_calculated_cost_separates_cached_input(self) -> None:
        cost = calculate_token_cost(
            input_tokens=1_000,
            cached_input_tokens=400,
            output_tokens=100,
            price=ModelPrice(
                input_per_million=1.0,
                cached_input_per_million=0.1,
                output_per_million=10.0,
            ),
        )

        self.assertAlmostEqual(cost.uncached_input_cost, 0.0006)
        self.assertAlmostEqual(cost.cached_input_cost, 0.00004)
        self.assertAlmostEqual(cost.output_cost, 0.001)
        self.assertAlmostEqual(cost.total_cost, 0.00164)

    def test_structured_response_captures_usage_and_stage(self) -> None:
        parsed = DummyResult(value="ok")
        response = SimpleNamespace(
            output_parsed=parsed,
            model="gpt-5.4-mini",
            service_tier="default",
            usage=SimpleNamespace(
                input_tokens=1_200,
                input_tokens_details=SimpleNamespace(
                    cached_tokens=200,
                    cache_write_tokens=0,
                ),
                output_tokens=80,
                output_tokens_details=SimpleNamespace(reasoning_tokens=20),
                total_tokens=1_280,
            ),
        )
        collector = TelemetryCollector()

        result = create_structured_response(
            client=FakeClient(response),  # type: ignore[arg-type]
            model="gpt-5.4-mini",
            schema_name="dummy",
            schema_model=DummyResult,
            instructions="Return a value.",
            user_content=[{"type": "input_text", "text": "Test."}],
            telemetry=collector,
            telemetry_stage="audit",
        )

        self.assertEqual(result, parsed)
        self.assertEqual(len(collector.records), 1)
        record = collector.records[0]
        self.assertEqual(record.stage, "audit")
        self.assertEqual(record.input_tokens, 1_200)
        self.assertEqual(record.cached_input_tokens, 200)
        self.assertEqual(record.output_tokens, 80)
        self.assertEqual(record.reasoning_tokens, 20)
        self.assertGreater(record.latency_ms, 0)
        self.assertAlmostEqual(record.total_cost or 0.0, 0.001125)

    def test_summary_keeps_stages_separate(self) -> None:
        collector = TelemetryCollector()
        usage = SimpleNamespace(
            input_tokens=100,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens=20,
            output_tokens_details=SimpleNamespace(reasoning_tokens=5),
            total_tokens=120,
        )
        response = SimpleNamespace(
            model="gpt-5.4-mini",
            service_tier="default",
            usage=usage,
        )
        collector.record_response(
            stage="primary_verification",
            requested_model="gpt-5.4-mini",
            response=response,
            latency_ms=900,
        )
        collector.record_response(
            stage="confirmation",
            requested_model="gpt-5.4-mini",
            response=response,
            latency_ms=1_100,
        )

        summary = collector.summarize()

        self.assertEqual(summary["call_count"], 2)
        self.assertEqual(
            summary["stages"]["primary_verification"]["call_count"],
            1,
        )
        self.assertEqual(
            summary["stages"]["confirmation"]["average_latency_ms"],
            1_100,
        )


if __name__ == "__main__":
    unittest.main()
