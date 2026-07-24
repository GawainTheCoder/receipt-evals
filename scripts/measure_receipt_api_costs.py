from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from receipt_review.config import load_settings
from receipt_review.llm.openai_client import get_client
from receipt_review.llm.telemetry import TelemetryCollector
from receipt_review.steps.audit import evaluate_receipt_for_audit
from receipt_review.steps.extraction import extract_receipt_details
from receipt_review.steps.x_verification import verify_handwritten_x


DEFAULT_CASES = Path("data/cost_measurement_cases.json")
DEFAULT_SNAPSHOT = Path("data/api_cost_measurement.json")
DEFAULT_OUTPUT_ROOT = Path("outputs/api_cost_measurements")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure live Responses API tokens, latency, and calculated cost "
            "for extraction, audit, primary X verification, and confirmation."
        )
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_manifest = read_json(args.cases)
    cases = case_manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"No measurement cases found in {args.cases}")

    settings = load_settings()
    client = get_client(settings).with_options(
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    telemetry = TelemetryCollector()
    run_stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_root / f"api-cost-{run_stamp}"
    results: list[dict[str, Any]] = []

    for case in cases:
        case_id = str(case["id"])
        image_path = Path(case["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Measurement image not found: {image_path}")

        print(f"[{case_id}] extraction", flush=True)
        receipt = extract_receipt_details(
            image_path,
            client=client,
            telemetry=telemetry,
            telemetry_stage="extraction",
        )

        print(f"[{case_id}] audit", flush=True)
        audit = evaluate_receipt_for_audit(
            receipt,
            client=client,
            telemetry=telemetry,
            telemetry_stage="audit",
        )

        print(f"[{case_id}] primary verification", flush=True)
        primary = verify_handwritten_x(
            image_path,
            client=client,
            telemetry=telemetry,
            telemetry_stage="primary_verification",
        )

        confirmation = None
        if bool(case.get("measure_confirmation")):
            print(f"[{case_id}] confirmation", flush=True)
            confirmation = verify_handwritten_x(
                image_path,
                client=client,
                telemetry=telemetry,
                telemetry_stage="confirmation",
            )

        results.append(
            {
                "id": case_id,
                "image": image_path.as_posix(),
                "reason": case.get("reason"),
                "receipt": receipt.model_dump(mode="json"),
                "audit": audit.model_dump(mode="json"),
                "primary_verification": primary.model_dump(mode="json"),
                "confirmation": (
                    confirmation.model_dump(mode="json")
                    if confirmation is not None
                    else None
                ),
            }
        )

    summary = telemetry.summarize()
    summary["measurement"] = {
        "name": "focused receipt-review API cost sample",
        "case_manifest": args.cases.as_posix(),
        "case_count": len(cases),
        "case_ids": [str(case["id"]) for case in cases],
        "models": {
            "extraction": settings.extraction_model,
            "audit": settings.audit_model,
            "primary_verification": settings.extraction_model,
            "confirmation": settings.extraction_model,
        },
        "verifier_input_layout": (
            "full receipt overview plus overlapping top, middle, and bottom crops"
        ),
        "confirmation_method": (
            "One known X-positive case is called a second time explicitly to "
            "measure the conditional confirmation stage, regardless of the "
            "primary sample's stochastic verdict."
        ),
        "limitation": (
            "This three-receipt focused sample measures real API usage and wall "
            "latency, but it is not a representative production traffic study."
        ),
    }
    summary["artifacts"] = {
        "run_directory": output_dir.as_posix(),
        "calls": (output_dir / "calls.jsonl").as_posix(),
        "results": (output_dir / "results.json").as_posix(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "calls.jsonl").write_text(
        "".join(
            json.dumps(record.as_dict(), sort_keys=True) + "\n"
            for record in telemetry.records
        ),
        encoding="utf-8",
    )
    write_json(output_dir / "results.json", results)
    write_json(output_dir / "summary.json", summary)
    write_json(args.snapshot, summary)

    print(f"Measured {summary['call_count']} API calls.")
    print(f"Total calculated cost: ${summary['total_cost']:.6f}")
    print(f"Run summary: {output_dir / 'summary.json'}")
    print(f"Frozen snapshot: {args.snapshot}")


if __name__ == "__main__":
    main()
