from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from receipt_review.cost_model import (
    ConfusionMatrix,
    CostAssumptions,
    ErrorRates,
    calculate_expected_cost,
)


DEFAULT_EVIDENCE = Path("data/business_cost_evidence.json")
DEFAULT_API_MEASUREMENT = Path("data/api_cost_measurement.json")
DEFAULT_OUTPUT = Path("outputs/business_cost_report/index.html")
DEFAULT_REFERENCE_DIRS = (
    Path("outputs/train_reference"),
    Path("outputs/batch-25-reference"),
)
DEFAULT_SYSTEM_RUNS = tuple(
    Path(f"outputs/runs/combined-46-repeat-{repeat}") for repeat in range(1, 6)
)
DEFAULT_VERIFIER_RECORDS = Path(
    "outputs/x_verifier_reference/"
    "x-verifier-policy-20260716-021145/records.jsonl"
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def matrix_from_dict(values: dict[str, Any]) -> ConfusionMatrix:
    return ConfusionMatrix(
        true_positive=int(values["true_positive"]),
        false_positive=int(values["false_positive"]),
        true_negative=int(values["true_negative"]),
        false_negative=int(values["false_negative"]),
    )


def add_outcome(
    counts: dict[str, int],
    *,
    expected: bool,
    predicted: bool,
) -> None:
    if expected and predicted:
        counts["true_positive"] += 1
    elif expected:
        counts["false_negative"] += 1
    elif predicted:
        counts["false_positive"] += 1
    else:
        counts["true_negative"] += 1


def fused_needs_audit(
    system_audit: dict[str, Any],
    verifier_decision: str,
) -> bool:
    """Apply the conservative, review-on-disagreement X fusion policy."""

    if verifier_decision not in {"present", "absent", "uncertain"}:
        raise ValueError(f"Unknown verifier decision: {verifier_decision!r}")
    non_x_audit = any(
        bool(system_audit.get(field))
        for field in ("not_travel_related", "amount_over_limit", "math_error")
    )
    x_requires_review = any(
        (
            bool(system_audit.get("handwritten_x")),
            bool(system_audit.get("handwritten_x_uncertain")),
            verifier_decision in {"present", "uncertain"},
        )
    )
    return non_x_audit or x_requires_review


def load_reference_truth(
    reference_dirs: tuple[Path, ...],
) -> dict[str, bool]:
    truth: dict[str, bool] = {}
    for reference_dir in reference_dirs:
        audit_dir = reference_dir / "audit_results"
        if not audit_dir.is_dir():
            raise FileNotFoundError(f"Reference audit directory not found: {audit_dir}")
        for audit_path in sorted(audit_dir.glob("*.json")):
            if audit_path.stem in truth:
                raise ValueError(f"Duplicate reference receipt: {audit_path.stem}")
            audit = read_json(audit_path)
            if not isinstance(audit.get("needs_audit"), bool):
                raise ValueError(
                    f"Reference needs_audit is not Boolean: {audit_path}"
                )
            truth[audit_path.stem] = audit["needs_audit"]
    if not truth:
        raise ValueError("No reference audit decisions found.")
    return truth


def load_verifier_records(
    records_path: Path,
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    if not records_path.is_file():
        raise FileNotFoundError(f"Verifier records not found: {records_path}")
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        stem = Path(record["file"]).stem
        # Verifier repeats are zero-indexed; system run directories are one-indexed.
        repeat = int(record["repeat_index"]) + 1
        key = (stem, repeat)
        if key in indexed:
            raise ValueError(f"Duplicate verifier record: {key}")
        indexed[key] = record
    return indexed, records


def derive_evidence(
    *,
    reference_dirs: tuple[Path, ...] = DEFAULT_REFERENCE_DIRS,
    system_runs: tuple[Path, ...] = DEFAULT_SYSTEM_RUNS,
    verifier_records_path: Path = DEFAULT_VERIFIER_RECORDS,
) -> dict[str, Any]:
    """Rebuild the frozen cost evidence from saved system and verifier runs."""

    reference_truth = load_reference_truth(reference_dirs)
    verifier_by_case, verifier_records = load_verifier_records(
        verifier_records_path
    )
    current_counts = {
        "true_positive": 0,
        "false_positive": 0,
        "true_negative": 0,
        "false_negative": 0,
    }
    fused_counts = dict(current_counts)
    disagreements = 0
    routing_changes = 0

    for repeat, run_dir in enumerate(system_runs, start=1):
        audit_dir = run_dir / "audit_results"
        if not audit_dir.is_dir():
            raise FileNotFoundError(f"System audit directory not found: {audit_dir}")
        run_paths = {path.stem: path for path in audit_dir.glob("*.json")}
        if set(run_paths) != set(reference_truth):
            missing = sorted(set(reference_truth) - set(run_paths))
            extra = sorted(set(run_paths) - set(reference_truth))
            raise ValueError(
                f"System run {run_dir} does not match references; "
                f"missing={missing}, extra={extra}"
            )

        for stem, expected in reference_truth.items():
            system_audit = read_json(run_paths[stem])
            current = bool(system_audit["needs_audit"])
            verifier = verifier_by_case.get((stem, repeat))
            if verifier is None:
                raise ValueError(
                    f"Missing verifier record for {stem}, repeat {repeat}"
                )
            decision = str(verifier["decision"])
            fused = fused_needs_audit(system_audit, decision)
            add_outcome(current_counts, expected=expected, predicted=current)
            add_outcome(fused_counts, expected=expected, predicted=fused)
            if current != fused:
                routing_changes += 1

            extracted_x = bool(system_audit.get("handwritten_x"))
            verifier_x = decision == "present"
            if (
                extracted_x != verifier_x
                or bool(system_audit.get("handwritten_x_uncertain"))
                or decision == "uncertain"
            ):
                disagreements += 1

    expected_record_count = len(reference_truth) * len(system_runs)
    if len(verifier_records) != expected_record_count:
        raise ValueError(
            "Verifier record count does not match the reference-by-repeat grid: "
            f"{len(verifier_records)} != {expected_record_count}"
        )

    confirmation_calls = sum(
        record.get("confirmation") is not None for record in verifier_records
    )
    positive_receipts = sum(reference_truth.values())
    negative_receipts = len(reference_truth) - positive_receipts
    decision_count = expected_record_count
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "name": "combined-46 repeat stability set",
            "receipt_count": len(reference_truth),
            "repeat_count": len(system_runs),
            "decision_count": decision_count,
            "positive_decisions": positive_receipts * len(system_runs),
            "negative_decisions": negative_receipts * len(system_runs),
            "positive_receipts_per_repeat": positive_receipts,
            "negative_receipts_per_repeat": negative_receipts,
            "warning": (
                "This is a deliberately difficult evaluation set with 76.1% "
                "audit prevalence. Its repeated decisions are not independent "
                "production samples."
            ),
        },
        "sources": {
            "references": [path.as_posix() for path in reference_dirs],
            "system_runs": [path.as_posix() for path in system_runs],
            "verifier_records": verifier_records_path.as_posix(),
        },
        "current_system": current_counts,
        "fused_system": fused_counts,
        "verifier": {
            "primary_calls": decision_count,
            "confirmation_calls": confirmation_calls,
            "total_calls": decision_count + confirmation_calls,
            "calls_per_receipt": (
                (decision_count + confirmation_calls) / decision_count
                if decision_count
                else 0.0
            ),
            "uncertain_decisions": sum(
                record["decision"] == "uncertain" for record in verifier_records
            ),
            "x_disagreements": disagreements,
            "final_routing_changes": routing_changes,
        },
        "fusion_policy": {
            "name": "conservative review-on-disagreement",
            "description": (
                "Keep every non-X audit flag. Route to review when extraction "
                "says X, when extraction is uncertain, or when the verifier says "
                "present or uncertain. Auto-clear the X boundary only when "
                "extraction and verifier both say absent."
            ),
            "status": (
                "counterfactual evaluation only; the production workflow remains "
                "unchanged"
            ),
        },
    }


def cost_projection(
    *,
    rates: ErrorRates,
    receipt_count: float,
    audit_prevalence: float,
    processing_cost_per_receipt: float,
    review_cost: float,
    missed_audit_cost: float,
) -> dict[str, float]:
    return calculate_expected_cost(
        rates,
        CostAssumptions(
            receipt_count=receipt_count,
            audit_prevalence=audit_prevalence,
            processing_cost_per_receipt=processing_cost_per_receipt,
            review_cost=review_cost,
            missed_audit_cost=missed_audit_cost,
        ),
    ).as_dict()


def build_manifest(
    evidence: dict[str, Any],
    args: argparse.Namespace,
    api_measurement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current_matrix = matrix_from_dict(evidence["current_system"])
    fused_matrix = matrix_from_dict(evidence["fused_system"])
    current_rates = ErrorRates.from_confusion_matrix(current_matrix)
    fused_rates = ErrorRates.from_confusion_matrix(fused_matrix)
    manual_rates = ErrorRates(
        false_positive_rate=args.manual_false_positive_rate,
        false_negative_rate=args.manual_false_negative_rate,
    )
    base_system_cost = args.extraction_cost + args.audit_model_cost
    confirmation_rate = (
        evidence["verifier"]["confirmation_calls"]
        / evidence["verifier"]["primary_calls"]
        if evidence["verifier"]["primary_calls"]
        else 0.0
    )
    incremental_verifier_cost = (
        args.primary_verifier_cost
        + args.confirmation_cost * confirmation_rate
    )
    fused_system_cost = base_system_cost + incremental_verifier_cost
    shared = {
        "receipt_count": args.receipt_count,
        "audit_prevalence": args.audit_prevalence,
        "review_cost": args.review_cost,
        "missed_audit_cost": args.missed_audit_cost,
    }
    projections = {
        "manual": cost_projection(
            rates=manual_rates,
            processing_cost_per_receipt=args.manual_processing_cost,
            **shared,
        ),
        "current": cost_projection(
            rates=current_rates,
            processing_cost_per_receipt=base_system_cost,
            **shared,
        ),
        "fused": cost_projection(
            rates=fused_rates,
            processing_cost_per_receipt=fused_system_cost,
            **shared,
        ),
    }
    manual_total = projections["manual"]["total_cost"]
    for name in ("current", "fused"):
        projections[name]["net_savings_vs_manual"] = (
            manual_total - projections[name]["total_cost"]
        )
        projections[name]["savings_rate_vs_manual"] = (
            projections[name]["net_savings_vs_manual"] / manual_total
            if manual_total
            else 0.0
        )

    current_error_only = cost_projection(
        rates=current_rates,
        processing_cost_per_receipt=0.0,
        **shared,
    )
    fused_error_only = cost_projection(
        rates=fused_rates,
        processing_cost_per_receipt=0.0,
        **shared,
    )
    break_even_verifier_per_receipt = max(
        0.0,
        (
            current_error_only["total_cost"] - fused_error_only["total_cost"]
        )
        / args.receipt_count
        if args.receipt_count
        else 0.0,
    )
    break_even_primary_call = max(
        0.0,
        break_even_verifier_per_receipt
        - args.confirmation_cost * confirmation_rate,
    )
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "evidence": {
            **evidence,
            "current_system": current_matrix.as_dict(),
            "fused_system": fused_matrix.as_dict(),
        },
        "defaults": {
            "receipt_count": args.receipt_count,
            "audit_prevalence": args.audit_prevalence,
            "review_cost": args.review_cost,
            "missed_audit_cost": args.missed_audit_cost,
            "manual_processing_cost": args.manual_processing_cost,
            "manual_false_positive_rate": args.manual_false_positive_rate,
            "manual_false_negative_rate": args.manual_false_negative_rate,
            "extraction_cost": args.extraction_cost,
            "audit_model_cost": args.audit_model_cost,
            "primary_verifier_cost": args.primary_verifier_cost,
            "confirmation_cost": args.confirmation_cost,
            "confirmation_rate": confirmation_rate,
        },
        "rates": {
            "manual": asdict(manual_rates),
            "current": asdict(current_rates),
            "fused": asdict(fused_rates),
        },
        "processing_cost_per_receipt": {
            "manual": args.manual_processing_cost,
            "current": base_system_cost,
            "fused": fused_system_cost,
        },
        "projections": projections,
        "break_even": {
            "maximum_incremental_verifier_cost_per_receipt": (
                break_even_verifier_per_receipt
            ),
            "maximum_primary_verifier_cost_with_confirmation_fixed": (
                break_even_primary_call
            ),
            "measured_incremental_verifier_cost_per_receipt": (
                incremental_verifier_cost
            ),
        },
        "api_measurement": api_measurement,
        "assumption_notes": [
            (
                "The manual baseline uses the cookbook's hypothetical 3% false-"
                "negative rate, 2% false-positive rate, and $0.20 processing cost."
            ),
            (
                "Extraction, audit, primary-verifier, and confirmation defaults "
                "come from the focused live API measurement saved with the report. "
                "Each remains editable because three receipts do not represent a "
                "production traffic distribution."
            ),
            (
                "Current and fused error rates come from 46 receipts repeated five "
                "times. The report applies those conditional rates to the selected "
                "business prevalence; this is a scenario, not a production forecast."
            ),
        ],
    }


def render_html(manifest: dict[str, Any]) -> str:
    report_json = json.dumps(
        manifest, separators=(",", ":"), ensure_ascii=False
    ).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Receipt review business cost</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #f4f1ea;
      --panel: #fffdf8;
      --panel-2: #eee8dc;
      --text: #22211e;
      --muted: #6a665e;
      --border: #d8d0c2;
      --manual: #a39a8a;
      --current: #346e8c;
      --fused: #2e8069;
      --processing: #87a9b9;
      --review: #d5a24e;
      --missed: #c85f58;
      --good: #2e8069;
      --shadow: 0 12px 32px rgba(49, 43, 31, .08);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #111310;
        --panel: #191c18;
        --panel-2: #22261f;
        --text: #f2efe6;
        --muted: #aaa69c;
        --border: #343830;
        --manual: #8b867c;
        --current: #65a6c7;
        --fused: #61b79b;
        --processing: #6f9caf;
        --review: #c99542;
        --missed: #d16f67;
        --good: #61b79b;
        --shadow: none;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--text); }}
    button, input {{ font: inherit; }}
    .shell {{ width: min(1220px, 100%); margin: 0 auto; padding: 34px 24px 56px; }}
    header {{ display: flex; align-items: end; justify-content: space-between; gap: 24px; margin-bottom: 24px; }}
    h1 {{ margin: 0 0 6px; font-size: clamp(25px, 4vw, 42px); font-weight: 650; letter-spacing: -.035em; }}
    h2 {{ margin: 0; font-size: 17px; }}
    p {{ margin: 0; }}
    .subtitle, .source-note, .fine-print {{ color: var(--muted); }}
    .subtitle {{ max-width: 720px; line-height: 1.55; }}
    .badge {{ flex: 0 0 auto; padding: 7px 10px; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); font-size: 12px; }}
    .layout {{ display: grid; grid-template-columns: minmax(250px, 320px) minmax(0, 1fr); gap: 18px; align-items: start; }}
    .layout > *, .content, .controls {{ min-width: 0; }}
    .panel {{ border: 1px solid var(--border); border-radius: 14px; background: var(--panel); box-shadow: var(--shadow); }}
    .controls {{ padding: 18px; position: sticky; top: 16px; }}
    .controls h2 {{ margin-bottom: 16px; }}
    .control-group {{ display: grid; gap: 12px; padding: 15px 0; border-top: 1px solid var(--border); }}
    .control-group:first-of-type {{ border-top: 0; padding-top: 0; }}
    .control-group strong {{ font-size: 12px; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); }}
    label {{ display: grid; grid-template-columns: 1fr 112px; gap: 10px; align-items: center; font-size: 13px; line-height: 1.3; }}
    input {{ width: 100%; min-width: 0; padding: 8px 9px; border: 1px solid var(--border); border-radius: 7px; background: var(--panel-2); color: var(--text); text-align: right; font-variant-numeric: tabular-nums; }}
    input:focus {{ outline: 2px solid var(--current); outline-offset: 1px; }}
    .content {{ display: grid; gap: 18px; }}
    .headline-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
    .headline {{ min-height: 155px; padding: 18px; display: flex; flex-direction: column; justify-content: space-between; }}
    .headline .name {{ color: var(--muted); font-size: 13px; }}
    .headline .value {{ margin: 10px 0 5px; font-size: clamp(27px, 4vw, 40px); font-weight: 650; letter-spacing: -.035em; font-variant-numeric: tabular-nums; }}
    .headline .delta {{ font-size: 13px; line-height: 1.4; }}
    .positive {{ color: var(--good); }}
    .chart-panel, .table-panel, .evidence-panel, .measurement-panel {{ padding: 20px; }}
    .chart-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 20px; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: 12px; }}
    .legend span::before {{ content: ""; display: inline-block; width: 9px; height: 9px; margin-right: 5px; border-radius: 2px; background: var(--swatch); }}
    .bar-row {{ display: grid; grid-template-columns: 92px minmax(0, 1fr) 100px; gap: 12px; align-items: center; margin: 15px 0; }}
    .bar-label {{ font-size: 13px; }}
    .bar-track {{ height: 36px; display: flex; overflow: hidden; border-radius: 7px; background: var(--panel-2); }}
    .segment {{ height: 100%; min-width: 0; transition: width .18s ease; }}
    .segment.processing {{ background: var(--processing); }}
    .segment.review {{ background: var(--review); }}
    .segment.missed {{ background: var(--missed); }}
    .bar-total {{ text-align: right; font-weight: 650; font-variant-numeric: tabular-nums; }}
    .scale {{ margin-left: 104px; color: var(--muted); font-size: 11px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 650px; margin-top: 13px; }}
    th, td {{ padding: 11px 8px; border-bottom: 1px solid var(--border); text-align: right; font-size: 12px; font-variant-numeric: tabular-nums; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 550; }}
    tbody tr:last-child td {{ border-bottom: 0; }}
    .evidence-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 15px; }}
    .evidence-item {{ padding: 13px; background: var(--panel-2); border-radius: 9px; }}
    .evidence-item span {{ display: block; color: var(--muted); font-size: 11px; margin-bottom: 5px; }}
    .evidence-item strong {{ font-size: 18px; font-variant-numeric: tabular-nums; }}
    .fine-print {{ margin-top: 16px; font-size: 12px; line-height: 1.55; }}
    .break-even {{ margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--border); font-size: 13px; line-height: 1.55; }}
    @media (max-width: 850px) {{
      .layout {{ grid-template-columns: 1fr; }}
      .controls {{ position: static; }}
      .headline-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 560px) {{
      .shell {{ padding: 24px 14px 40px; }}
      header {{ align-items: start; flex-direction: column; }}
      .evidence-grid {{ grid-template-columns: 1fr; }}
      .bar-row {{ grid-template-columns: 72px minmax(0, 1fr); }}
      .bar-total {{ grid-column: 2; }}
      .scale {{ margin-left: 84px; }}
      label {{ grid-template-columns: 1fr 100px; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      .segment {{ transition: none; }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div>
        <h1>Receipt review business cost</h1>
        <p class="subtitle">Annual cost projection using the saved 46-receipt repeat evaluation and a focused live API measurement. Change any assumption to inspect when the current or fused system pays off.</p>
      </div>
      <div class="badge">Scenario model · not a production forecast</div>
    </header>

    <div class="layout">
      <aside class="panel controls" aria-label="Cost assumptions">
        <h2>Assumptions</h2>
        <div class="control-group">
          <strong>Business</strong>
          <label>Receipts / year <input id="receipt-count" type="number" min="0" step="1000"></label>
          <label>Need audit <input id="prevalence" type="number" min="0" max="100" step="0.1" aria-label="Audit prevalence percent"></label>
          <label>Review cost <input id="review-cost" type="number" min="0" step="0.1"></label>
          <label>Missed audit loss <input id="miss-cost" type="number" min="0" step="1"></label>
        </div>
        <div class="control-group">
          <strong>Manual baseline</strong>
          <label>Processing / receipt <input id="manual-processing" type="number" min="0" step="0.01"></label>
          <label>False positives <input id="manual-fpr" type="number" min="0" max="100" step="0.1" aria-label="Manual false positive rate percent"></label>
          <label>False negatives <input id="manual-fnr" type="number" min="0" max="100" step="0.1" aria-label="Manual false negative rate percent"></label>
        </div>
        <div class="control-group">
          <strong>Measured AI processing</strong>
          <label>Extraction / receipt <input id="extraction-cost" type="number" min="0" step="0.0001"></label>
          <label>Audit model / receipt <input id="audit-cost" type="number" min="0" step="0.0001"></label>
          <label>Primary verifier / receipt <input id="primary-verifier-cost" type="number" min="0" step="0.0001"></label>
          <label>Confirmation / triggered call <input id="confirmation-cost" type="number" min="0" step="0.0001"></label>
        </div>
        <p class="source-note">Business values use the cookbook defaults. AI inputs start from the focused live measurement and remain editable.</p>
      </aside>

      <section class="content">
        <div class="headline-grid" id="headline-grid"></div>

        <section class="panel chart-panel">
          <div class="chart-head">
            <h2>Annual cost composition</h2>
            <div class="legend" aria-label="Cost categories">
              <span style="--swatch: var(--processing)">Processing</span>
              <span style="--swatch: var(--review)">Human review</span>
              <span style="--swatch: var(--missed)">Missed audits</span>
            </div>
          </div>
          <div id="bars" role="img" aria-label="Stacked annual cost comparison"></div>
          <div class="scale" id="scale-label"></div>
        </section>

        <section class="panel table-panel">
          <h2>Projected operating result</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>System</th>
                  <th>Total</th>
                  <th>vs manual</th>
                  <th>Reviews</th>
                  <th>Missed</th>
                  <th>Cost / receipt</th>
                </tr>
              </thead>
              <tbody id="projection-table"></tbody>
            </table>
          </div>
          <p class="break-even" id="break-even"></p>
        </section>

        <section class="panel measurement-panel">
          <h2>Live API measurement by stage</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Calls</th>
                  <th>Avg input</th>
                  <th>Avg cached</th>
                  <th>Avg output</th>
                  <th>Avg latency</th>
                  <th>Avg cost</th>
                </tr>
              </thead>
              <tbody id="measurement-table"></tbody>
            </table>
          </div>
          <p class="fine-print" id="measurement-note"></p>
        </section>

        <section class="panel evidence-panel">
          <h2>Evidence behind the rates</h2>
          <div class="evidence-grid" id="evidence-grid"></div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>System</th>
                  <th>TP</th>
                  <th>FP</th>
                  <th>TN</th>
                  <th>FN</th>
                  <th>FPR</th>
                  <th>FNR</th>
                </tr>
              </thead>
              <tbody id="evidence-table"></tbody>
            </table>
          </div>
          <p class="fine-print">The five runs repeat the same 46 receipts, so 230 decisions measure variability rather than 230 independent receipts. The set is intentionally stress-heavy: 35 of 46 receipts require review. Conditional FPR and FNR are applied to the editable business prevalence above.</p>
        </section>
      </section>
    </div>
  </main>
  <script>
    const REPORT = {report_json};
    const defaults = REPORT.defaults;
    const evidence = REPORT.evidence;
    const rates = REPORT.rates;
    const measurement = REPORT.api_measurement;
    const callsPerReceipt = evidence.verifier.calls_per_receipt;
    const confirmationRate = defaults.confirmation_rate;
    const fields = {{
      receiptCount: document.getElementById("receipt-count"),
      prevalence: document.getElementById("prevalence"),
      reviewCost: document.getElementById("review-cost"),
      missCost: document.getElementById("miss-cost"),
      manualProcessing: document.getElementById("manual-processing"),
      manualFpr: document.getElementById("manual-fpr"),
      manualFnr: document.getElementById("manual-fnr"),
      extractionCost: document.getElementById("extraction-cost"),
      auditCost: document.getElementById("audit-cost"),
      primaryVerifierCost: document.getElementById("primary-verifier-cost"),
      confirmationCost: document.getElementById("confirmation-cost")
    }};

    fields.receiptCount.value = defaults.receipt_count;
    fields.prevalence.value = defaults.audit_prevalence * 100;
    fields.reviewCost.value = defaults.review_cost;
    fields.missCost.value = defaults.missed_audit_cost;
    fields.manualProcessing.value = defaults.manual_processing_cost;
    fields.manualFpr.value = defaults.manual_false_positive_rate * 100;
    fields.manualFnr.value = defaults.manual_false_negative_rate * 100;
    const compactCost = cost => Number(cost.toFixed(8)).toString();
    fields.extractionCost.value = compactCost(defaults.extraction_cost);
    fields.auditCost.value = compactCost(defaults.audit_model_cost);
    fields.primaryVerifierCost.value = compactCost(defaults.primary_verifier_cost);
    fields.confirmationCost.value = compactCost(defaults.confirmation_cost);

    const money = new Intl.NumberFormat("en-US", {{ style: "currency", currency: "USD", maximumFractionDigits: 0 }});
    const moneyPrecise = new Intl.NumberFormat("en-US", {{ style: "currency", currency: "USD", minimumFractionDigits: 4, maximumFractionDigits: 4 }});
    const moneyMicro = new Intl.NumberFormat("en-US", {{ style: "currency", currency: "USD", minimumFractionDigits: 6, maximumFractionDigits: 6 }});
    const number = new Intl.NumberFormat("en-US", {{ maximumFractionDigits: 0 }});
    const percent = value => `${{(value * 100).toFixed(value < 0.01 ? 2 : 1)}}%`;
    const value = input => Math.max(0, Number(input.value) || 0);

    function calculate(errorRates, processingCost, scenario) {{
      const positives = scenario.receiptCount * scenario.prevalence;
      const negatives = scenario.receiptCount - positives;
      const missed = positives * errorRates.false_negative_rate;
      const reviews = positives * (1 - errorRates.false_negative_rate) + negatives * errorRates.false_positive_rate;
      const processing = scenario.receiptCount * processingCost;
      const review = reviews * scenario.reviewCost;
      const missedCost = missed * scenario.missCost;
      return {{ processing, review, missedCost, total: processing + review + missedCost, reviews, missed, processingCost }};
    }}

    function render() {{
      const scenario = {{
        receiptCount: value(fields.receiptCount),
        prevalence: Math.min(100, value(fields.prevalence)) / 100,
        reviewCost: value(fields.reviewCost),
        missCost: value(fields.missCost)
      }};
      const activeRates = {{
        manual: {{
          false_positive_rate: Math.min(100, value(fields.manualFpr)) / 100,
          false_negative_rate: Math.min(100, value(fields.manualFnr)) / 100
        }},
        current: rates.current,
        fused: rates.fused
      }};
      const processing = {{
        manual: value(fields.manualProcessing),
        current: value(fields.extractionCost) + value(fields.auditCost)
      }};
      processing.fused = processing.current
        + value(fields.primaryVerifierCost)
        + value(fields.confirmationCost) * confirmationRate;
      const costs = {{
        manual: calculate(activeRates.manual, processing.manual, scenario),
        current: calculate(activeRates.current, processing.current, scenario),
        fused: calculate(activeRates.fused, processing.fused, scenario)
      }};
      const names = {{ manual: "Manual baseline", current: "Current AI", fused: "AI + fused verifier" }};
      const manualTotal = costs.manual.total;

      document.getElementById("headline-grid").innerHTML = ["manual", "current", "fused"].map(key => {{
        const savings = manualTotal - costs[key].total;
        const delta = key === "manual"
          ? `${{number.format(costs[key].reviews)}} reviews · ${{number.format(costs[key].missed)}} missed`
          : `<span class="${{savings >= 0 ? "positive" : ""}}">${{savings >= 0 ? money.format(savings) + " saved" : money.format(-savings) + " more"}} vs manual</span>`;
        return `<article class="panel headline"><span class="name">${{names[key]}}</span><div class="value">${{money.format(costs[key].total)}}</div><div class="delta">${{delta}}</div></article>`;
      }}).join("");

      const maxCost = Math.max(1, ...Object.values(costs).map(row => row.total));
      document.getElementById("bars").innerHTML = ["manual", "current", "fused"].map(key => {{
        const row = costs[key];
        const processingWidth = row.processing / maxCost * 100;
        const reviewWidth = row.review / maxCost * 100;
        const missedWidth = row.missedCost / maxCost * 100;
        return `<div class="bar-row">
          <div class="bar-label">${{names[key]}}</div>
          <div class="bar-track" aria-label="${{names[key]}} total ${{money.format(row.total)}}">
            <div class="segment processing" style="width:${{processingWidth}}%" aria-label="Processing ${{money.format(row.processing)}}"></div>
            <div class="segment review" style="width:${{reviewWidth}}%" aria-label="Review ${{money.format(row.review)}}"></div>
            <div class="segment missed" style="width:${{missedWidth}}%" aria-label="Missed audits ${{money.format(row.missedCost)}}"></div>
          </div>
          <div class="bar-total">${{money.format(row.total)}}</div>
        </div>`;
      }}).join("");
      document.getElementById("scale-label").textContent = `Shared scale: ${{money.format(maxCost)}}`;

      document.getElementById("projection-table").innerHTML = ["manual", "current", "fused"].map(key => {{
        const row = costs[key];
        const savings = manualTotal - row.total;
        return `<tr>
          <td>${{names[key]}}</td>
          <td>${{money.format(row.total)}}</td>
          <td>${{key === "manual" ? "—" : (savings >= 0 ? "+" : "−") + money.format(Math.abs(savings))}}</td>
          <td>${{number.format(row.reviews)}}</td>
          <td>${{number.format(row.missed)}}</td>
          <td>${{moneyPrecise.format(scenario.receiptCount ? row.total / scenario.receiptCount : 0)}}</td>
        </tr>`;
      }}).join("");

      const currentNoProcessing = calculate(activeRates.current, 0, scenario).total;
      const fusedNoProcessing = calculate(activeRates.fused, 0, scenario).total;
      const breakEvenPerReceipt = scenario.receiptCount
        ? Math.max(0, currentNoProcessing - fusedNoProcessing) / scenario.receiptCount
        : 0;
      const confirmationPerReceipt = value(fields.confirmationCost) * confirmationRate;
      const maxPrimaryCost = Math.max(0, breakEvenPerReceipt - confirmationPerReceipt);
      const fusedDelta = costs.current.total - costs.fused.total;
      document.getElementById("break-even").innerHTML =
        `<strong>Verifier decision:</strong> fused is ${{fusedDelta >= 0 ? money.format(fusedDelta) + " cheaper" : money.format(-fusedDelta) + " more expensive"}} than current AI. ` +
        `With confirmation fixed at its entered cost and a ${{(confirmationRate * 100).toFixed(1)}}% trigger rate, the primary verifier breaks even up to ` +
        `<strong>${{moneyPrecise.format(maxPrimaryCost)}} per receipt</strong> ` +
        `(${{moneyPrecise.format(breakEvenPerReceipt)}} total verifier-stack cost per receipt).`;
    }}

    const matrixRows = [
      ["Current AI", evidence.current_system],
      ["AI + fused verifier", evidence.fused_system]
    ];
    document.getElementById("evidence-table").innerHTML = matrixRows.map(([name, row]) => `<tr>
      <td>${{name}}</td>
      <td>${{row.true_positive}}</td>
      <td>${{row.false_positive}}</td>
      <td>${{row.true_negative}}</td>
      <td>${{row.false_negative}}</td>
      <td>${{percent(row.false_positive_rate)}}</td>
      <td>${{percent(row.false_negative_rate)}}</td>
    </tr>`).join("");
    document.getElementById("evidence-grid").innerHTML = [
      ["Repeated decisions", evidence.dataset.decision_count],
      ["Verifier calls / receipt", callsPerReceipt.toFixed(3)],
      ["Final routing changes", evidence.verifier.final_routing_changes]
    ].map(([label, metric]) => `<div class="evidence-item"><span>${{label}}</span><strong>${{metric}}</strong></div>`).join("");

    if (measurement) {{
      const stageNames = {{
        extraction: "Extraction",
        audit: "Audit",
        primary_verification: "Primary verification",
        confirmation: "Confirmation"
      }};
      const stageOrder = ["extraction", "audit", "primary_verification", "confirmation"];
      document.getElementById("measurement-table").innerHTML = stageOrder.map(key => {{
        const row = measurement.stages[key];
        return `<tr>
          <td>${{stageNames[key]}}</td>
          <td>${{row.call_count}}</td>
          <td>${{number.format(row.average_input_tokens)}}</td>
          <td>${{number.format(row.average_cached_input_tokens)}}</td>
          <td>${{number.format(row.average_output_tokens)}}</td>
          <td>${{(row.average_latency_ms / 1000).toFixed(2)}}s</td>
          <td>${{moneyMicro.format(row.average_cost)}}</td>
        </tr>`;
      }}).join("");
      document.getElementById("measurement-note").textContent =
        `${{measurement.measurement.limitation}} Pricing: ${{Object.entries(measurement.pricing).map(([model, price]) => `${{model}} at $${{price.input_per_million}}/M input, $${{price.cached_input_per_million}}/M cached input, and $${{price.output_per_million}}/M output`).join("; ")}}.`;
    }}

    Object.values(fields).forEach(input => input.addEventListener("input", render));
    render();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an interactive manual-vs-current-vs-fused receipt cost report."
        )
    )
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument(
        "--api-measurement",
        type=Path,
        default=DEFAULT_API_MEASUREMENT,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--refresh-evidence",
        action="store_true",
        help=(
            "Recompute the evidence snapshot from ignored saved output directories "
            "before building the report."
        ),
    )
    parser.add_argument("--receipt-count", type=float, default=1_000_000)
    parser.add_argument("--audit-prevalence", type=float, default=0.05)
    parser.add_argument("--review-cost", type=float, default=2.00)
    parser.add_argument("--missed-audit-cost", type=float, default=30.00)
    parser.add_argument("--manual-processing-cost", type=float, default=0.20)
    parser.add_argument("--manual-false-positive-rate", type=float, default=0.02)
    parser.add_argument("--manual-false-negative-rate", type=float, default=0.03)
    parser.add_argument(
        "--extraction-cost",
        type=float,
        help="Override the measured average extraction cost.",
    )
    parser.add_argument(
        "--audit-model-cost",
        type=float,
        help="Override the measured average audit cost.",
    )
    parser.add_argument(
        "--primary-verifier-cost",
        type=float,
        help="Override the measured average primary-verifier cost.",
    )
    parser.add_argument(
        "--confirmation-cost",
        type=float,
        help="Override the measured average conditional confirmation cost.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_measurement = read_json(args.api_measurement)
    measured_stages = api_measurement["stages"]
    if args.extraction_cost is None:
        args.extraction_cost = measured_stages["extraction"]["average_cost"]
    if args.audit_model_cost is None:
        args.audit_model_cost = measured_stages["audit"]["average_cost"]
    if args.primary_verifier_cost is None:
        args.primary_verifier_cost = measured_stages["primary_verification"][
            "average_cost"
        ]
    if args.confirmation_cost is None:
        args.confirmation_cost = measured_stages["confirmation"]["average_cost"]
    if args.refresh_evidence:
        evidence = derive_evidence()
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Refreshed {args.evidence}")
    else:
        evidence = read_json(args.evidence)

    manifest = build_manifest(evidence, args, api_measurement)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(manifest), encoding="utf-8")
    summary_path = args.output.with_name("summary.json")
    summary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    for name, projection in manifest["projections"].items():
        print(f"{name}: ${projection['total_cost']:,.0f}")
    current = manifest["projections"]["current"]
    fused = manifest["projections"]["fused"]
    print(
        "fused vs current: "
        f"${current['total_cost'] - fused['total_cost']:,.0f} annual savings"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
