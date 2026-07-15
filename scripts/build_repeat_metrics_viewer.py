from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from scripts.evaluate_x_recall import compute_metrics, flag_label
except ModuleNotFoundError:  # Direct execution places scripts/ itself on sys.path.
    from evaluate_x_recall import compute_metrics, flag_label


DEFAULT_REFERENCES = (
    "train=outputs/train_reference",
    "batch-25=outputs/batch-25-reference",
)
DEFAULT_OUTPUT = Path("outputs/repeat_metrics_viewer/index.html")
REPEAT_PATTERN = "combined-46-repeat-*"


@dataclass(frozen=True)
class Source:
    label: str
    path: Path


@dataclass(frozen=True)
class ReferenceCase:
    stem: str
    source: Source
    extraction_path: Path
    audit_path: Path
    image_path: Path
    ground_truth: bool


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_source(value: str) -> Source:
    if "=" in value:
        label, raw_path = value.split("=", 1)
        if not label or not raw_path:
            raise ValueError(f"Invalid source {value!r}; expected label=path.")
        return Source(label=label, path=Path(raw_path))
    path = Path(value)
    return Source(label=path.name, path=path)


def natural_repeat_key(source: Source) -> tuple[int, str]:
    match = re.search(r"(\d+)$", source.label)
    return (int(match.group(1)) if match else 10_000, source.label)


def reference_truth(extraction: dict[str, Any], audit: dict[str, Any]) -> bool:
    if isinstance(audit.get("handwritten_x"), bool):
        return bool(audit["handwritten_x"])
    if isinstance(extraction.get("handwritten_x_present"), bool):
        return bool(extraction["handwritten_x_present"])
    raise ValueError("Reference has no authoritative boolean handwritten-X value.")


def find_image(stem: str, image_dirs: list[Path]) -> Path:
    for image_dir in image_dirs:
        for suffix in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = image_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"No source image found for reference stem {stem!r}.")


def load_references(sources: list[Source], image_dirs: list[Path]) -> dict[str, ReferenceCase]:
    cases: dict[str, ReferenceCase] = {}
    for source in sources:
        extraction_dir = source.path / "extraction"
        audit_dir = source.path / "audit_results"
        if not extraction_dir.is_dir() or not audit_dir.is_dir():
            raise FileNotFoundError(f"Reference source is missing extraction/audit directories: {source.path}")
        for extraction_path in sorted(extraction_dir.glob("*.json")):
            stem = extraction_path.stem
            if stem in cases:
                raise ValueError(f"Duplicate reference stem across sources: {stem}")
            audit_path = audit_dir / extraction_path.name
            if not audit_path.is_file():
                raise FileNotFoundError(f"Missing reference audit: {audit_path}")
            extraction = read_json(extraction_path)
            audit = read_json(audit_path)
            cases[stem] = ReferenceCase(
                stem=stem,
                source=source,
                extraction_path=extraction_path,
                audit_path=audit_path,
                image_path=find_image(stem, image_dirs),
                ground_truth=reference_truth(extraction, audit),
            )
    if not cases:
        raise ValueError("No reference cases found.")
    return cases


def record_for(case: ReferenceCase, run: Source, repeat_index: int) -> dict[str, Any]:
    extraction_path = run.path / "extraction" / f"{case.stem}.json"
    audit_path = run.path / "audit_results" / f"{case.stem}.json"
    if not extraction_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError(f"Incomplete repeat {run.label!r} for {case.stem}")
    extraction = read_json(extraction_path)
    flag_value = extraction.get("handwritten_x_present")
    return {
        "file": case.image_path.name,
        "split": case.source.label,
        "ground_truth": case.ground_truth,
        "flag_value": flag_value,
        "predicted": flag_value is True,
        "repeat_index": repeat_index,
        "run_label": run.label,
        "extraction_path": extraction_path.as_posix(),
        "audit_path": audit_path.as_posix(),
    }


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def status_for(row: dict[str, Any]) -> str:
    if row["flaky"]:
        return "flaky"
    if row["ground_truth"] and row["detected"] == 0:
        return "missed-positive"
    if not row["ground_truth"] and row["detected"] > 0:
        return "false-positive"
    if row["ground_truth"]:
        return "stable-positive"
    return "stable-negative"


def build_manifest(
    reference_sources: list[Source],
    run_sources: list[Source],
    image_dirs: list[Path],
    output_path: Path,
) -> dict[str, Any]:
    cases = load_references(reference_sources, image_dirs)
    if not run_sources:
        raise ValueError("At least one repeat run source is required.")
    run_sources = sorted(run_sources, key=natural_repeat_key)

    records: list[dict[str, Any]] = []
    for repeat_index, run in enumerate(run_sources, start=1):
        for case in cases.values():
            records.append(record_for(case, run, repeat_index))

    metrics = compute_metrics(records)
    records_by_file: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        records_by_file.setdefault((record["split"], record["file"]), []).append(record)

    images = []
    for row in metrics["per_image"]:
        case = next(
            case
            for case in cases.values()
            if case.source.label == row["split"] and case.image_path.name == row["file"]
        )
        image_records = sorted(
            records_by_file[(row["split"], row["file"])],
            key=lambda record: record["repeat_index"],
        )
        null_count = sum(record["flag_value"] is None for record in image_records)
        images.append(
            {
                **row,
                "stem": case.stem,
                "label": re.sub(r"_jpeg\.rf\..*$", "", case.stem).replace("_", " "),
                "image": os.path.relpath(case.image_path, output_path.parent),
                "reference_source": case.source.label,
                "reference_extraction_path": case.extraction_path.as_posix(),
                "reference_audit_path": case.audit_path.as_posix(),
                "null_count": null_count,
                "status": status_for(row),
                "runs": [
                    {
                        "repeat": record["repeat_index"],
                        "source": record["run_label"],
                        "flag": flag_label(record["flag_value"]),
                        "extraction_path": record["extraction_path"],
                        "audit_path": record["audit_path"],
                    }
                    for record in image_records
                ],
            }
        )

    repeat_rows = []
    for repeat_index, run in enumerate(run_sources, start=1):
        repeat_records = [record for record in records if record["repeat_index"] == repeat_index]
        positive = [record for record in repeat_records if record["ground_truth"]]
        negative = [record for record in repeat_records if not record["ground_truth"]]
        true_positive = sum(record["predicted"] for record in positive)
        false_positive = sum(record["predicted"] for record in negative)
        null_count = sum(record["flag_value"] is None for record in repeat_records)
        repeat_rows.append(
            {
                "repeat": repeat_index,
                "source": run.label,
                "recall": ratio(true_positive, len(positive)),
                "precision": ratio(true_positive, true_positive + false_positive),
                "true_positive": true_positive,
                "positive_total": len(positive),
                "false_positive": false_positive,
                "null_flags": null_count,
            }
        )

    repeat = metrics["repeat_level"]
    positive_nulls = metrics["null_distribution"]["positive"]["null"]
    negative_nulls = metrics["null_distribution"]["negative"]["null"]
    false_positive_images = sum(
        not row["ground_truth"] and row["detected"] > 0 for row in metrics["per_image"]
    )
    headline = {
        "repeat_recall": repeat["recall"],
        "image_any_recall": metrics["image_level"]["any_repeat_recall"],
        "image_majority_recall": metrics["image_level"]["majority_repeat_recall"],
        "precision": repeat["precision"],
        "false_positive_repeats": repeat["false_positive"],
        "false_positive_images": false_positive_images,
        "null_flags": positive_nulls + negative_nulls,
        "positive_null_flags": positive_nulls,
        "negative_null_flags": negative_nulls,
        "positives_detected": repeat["true_positive"],
        "positive_opportunities": repeat["positive_extractions"],
        "flaky_images": len(metrics["flaky_images"]),
    }

    images.sort(
        key=lambda row: (
            row["status"] not in {"flaky", "missed-positive", "false-positive"},
            not row["ground_truth"],
            row["label"],
        )
    )
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "reference_sources": [
            {"label": source.label, "path": source.path.as_posix()} for source in reference_sources
        ],
        "run_sources": [{"label": source.label, "path": source.path.as_posix()} for source in run_sources],
        "receipt_count": len(cases),
        "repeat_count": len(run_sources),
        "headline": headline,
        "repeat_rows": repeat_rows,
        "metrics": metrics,
        "images": images,
    }


def render_html(manifest: dict[str, Any]) -> str:
    data = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Handwritten X repeat stability</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #080b0f;
      --panel: #111720;
      --panel-2: #151d29;
      --panel-3: #0d1219;
      --text: #edf3f8;
      --muted: #91a0ae;
      --faint: #5c6a78;
      --border: #26313d;
      --accent: #53c6b8;
      --warning: #f4c95d;
      --danger: #ff6b78;
      --success: #68d391;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      --sans: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; min-height: 100vh; background: var(--bg); color: var(--text); font-family: var(--sans); }}
    button, input, select {{ font: inherit; }}
    header {{ position: sticky; top: 0; z-index: 10; border-bottom: 1px solid var(--border); background: rgba(8,11,15,.95); backdrop-filter: blur(14px); }}
    .topbar, main {{ width: min(1560px, 100%); margin: 0 auto; padding: 20px 24px; }}
    .topbar {{ display: flex; align-items: end; justify-content: space-between; gap: 24px; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; line-height: 1.15; }}
    .meta {{ color: var(--muted); font-size: 12px; line-height: 1.5; }}
    .controls {{ display: grid; grid-template-columns: minmax(220px, 1fr) 190px; gap: 10px; width: min(520px, 100%); }}
    label {{ display: grid; gap: 6px; color: var(--muted); font-size: 12px; font-weight: 650; }}
    input, select {{ min-height: 42px; width: 100%; border: 1px solid var(--border); border-radius: 7px; background: #0c1118; color: var(--text); padding: 0 12px; outline: none; }}
    input:focus, select:focus {{ border-color: rgba(83,198,184,.75); box-shadow: 0 0 0 3px rgba(83,198,184,.16); }}
    main {{ display: grid; gap: 18px; }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(8, minmax(130px, 1fr)); gap: 10px; }}
    .metric {{ min-width: 0; min-height: 126px; padding: 16px; border: 1px solid var(--border); border-radius: 8px; background: var(--panel); display: flex; flex-direction: column; justify-content: space-between; }}
    .metric strong {{ font-size: 28px; line-height: 1; letter-spacing: -.03em; }}
    .metric span {{ color: var(--muted); font-size: 12px; line-height: 1.35; }}
    .metric small {{ color: var(--faint); font-size: 11px; line-height: 1.35; }}
    .panel {{ border: 1px solid var(--border); border-radius: 8px; background: var(--panel); overflow: hidden; }}
    .panel-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 16px; padding: 16px 18px; border-bottom: 1px solid var(--border); background: var(--panel-3); }}
    .panel-head h2 {{ margin: 0; font-size: 15px; }}
    .panel-head span {{ color: var(--muted); font-size: 12px; }}
    .table-wrap {{ overflow: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 900px; }}
    th, td {{ padding: 11px 13px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; font-size: 12px; line-height: 1.4; }}
    th {{ color: var(--muted); background: #101721; text-transform: uppercase; font-size: 10px; letter-spacing: .05em; }}
    tbody tr:last-child td {{ border-bottom: 0; }}
    .receipt {{ display: grid; grid-template-columns: 48px minmax(240px, 1fr); gap: 12px; align-items: center; min-width: 320px; }}
    .receipt img {{ width: 48px; height: 62px; object-fit: cover; border: 1px solid var(--border); border-radius: 5px; background: #05070a; }}
    .receipt strong {{ display: block; margin-bottom: 4px; font-size: 12px; overflow-wrap: anywhere; }}
    .receipt small {{ color: var(--muted); font-family: var(--mono); font-size: 10px; }}
    .truth {{ font-weight: 800; color: var(--muted); }}
    .truth.positive {{ color: var(--warning); }}
    .flags {{ display: flex; gap: 6px; min-width: 270px; }}
    .flag {{ width: 42px; height: 30px; display: grid; place-items: center; border: 1px solid var(--border); border-radius: 6px; background: var(--panel-2); font-family: var(--mono); font-size: 10px; font-weight: 800; text-transform: uppercase; }}
    .flag.true {{ color: #07110c; background: var(--success); border-color: var(--success); }}
    .flag.null {{ color: #171105; background: var(--warning); border-color: var(--warning); }}
    .flag.false {{ color: var(--muted); }}
    .status {{ display: inline-flex; align-items: center; min-height: 28px; padding: 0 9px; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); font-size: 10px; font-weight: 800; text-transform: uppercase; white-space: nowrap; }}
    .status.flaky, .status.missed-positive {{ color: var(--warning); border-color: rgba(244,201,93,.45); }}
    .status.false-positive {{ color: var(--danger); border-color: rgba(255,107,120,.45); }}
    .status.stable-positive {{ color: var(--success); border-color: rgba(104,211,145,.4); }}
    .empty {{ padding: 34px; text-align: center; color: var(--muted); }}
    code {{ font-family: var(--mono); }}
    @media (max-width: 1220px) {{ .metric-grid {{ grid-template-columns: repeat(4, 1fr); }} }}
    @media (max-width: 760px) {{
      .topbar {{ align-items: stretch; flex-direction: column; }}
      .controls {{ grid-template-columns: 1fr; width: 100%; }}
      .metric-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .topbar, main {{ padding-left: 14px; padding-right: 14px; }}
      .metric {{ min-height: 112px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="topbar">
      <div>
        <h1>Handwritten X repeat stability</h1>
        <div class="meta" id="meta"></div>
      </div>
      <div class="controls">
        <label>Search receipts<input id="search" type="search" placeholder="Merchant, vehicle, filename…"></label>
        <label>Show<select id="filter">
          <option value="all">All receipts</option>
          <option value="positive">X-positive references</option>
          <option value="negative">X-negative references</option>
          <option value="flaky">Flaky images</option>
          <option value="false-positive">False positives</option>
          <option value="missed-positive">Missed positives</option>
          <option value="null">Has null flags</option>
        </select></label>
      </div>
    </div>
  </header>
  <main>
    <section class="metric-grid" id="metrics"></section>
    <section class="panel">
      <div class="panel-head"><h2>Repeat comparison</h2><span>Each column is one full 46-receipt system run.</span></div>
      <div class="table-wrap"><table><thead><tr><th>Repeat</th><th>Recall</th><th>Precision</th><th>Positive detections</th><th>False positives</th><th>Null flags</th></tr></thead><tbody id="repeats"></tbody></table></div>
    </section>
    <section class="panel">
      <div class="panel-head"><h2>Per-image stability</h2><span id="visible-count"></span></div>
      <div class="table-wrap"><table><thead><tr><th>Receipt</th><th>Truth</th><th>Repeat flags</th><th>Detected</th><th>Nulls</th><th>Status</th></tr></thead><tbody id="images"></tbody></table></div>
      <div class="empty" id="empty" hidden>No receipts match this filter.</div>
    </section>
  </main>
  <script>
    const DATA = {data};
    const pct = value => value == null ? "n/a" : `${{(value * 100).toFixed(1)}}%`;
    const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}}[c]));
    const h = DATA.headline;
    document.getElementById("meta").textContent = `${{DATA.receipt_count}} references · ${{DATA.repeat_count}} repeats · ${{DATA.receipt_count * DATA.repeat_count}} full-system runs · generated ${{new Date(DATA.generated_at).toLocaleString()}}`;
    const cards = [
      [pct(h.repeat_recall), "Repeat-level recall", `${{h.positives_detected}} of ${{h.positive_opportunities}} positive repeat opportunities`],
      [pct(h.image_any_recall), "Image recall (any repeat)", "Positive image detected at least once"],
      [pct(h.image_majority_recall), "Image recall (majority)", "Positive image detected in 3+ repeats"],
      [pct(h.precision), "Precision", "True positives among all X predictions"],
      [String(h.false_positive_repeats), "False positives", `${{h.false_positive_images}} unique negative image(s)`],
      [String(h.null_flags), "Null flags", `${{h.positive_null_flags}} positive · ${{h.negative_null_flags}} negative`],
      [`${{h.positives_detected}}/${{h.positive_opportunities}}`, "Positives detected", "True-positive repeat predictions"],
      [String(h.flaky_images), "Flaky images", "Flag value changed across repeats"],
    ];
    document.getElementById("metrics").innerHTML = cards.map(([value,label,note]) => `<article class="metric"><strong>${{esc(value)}}</strong><span>${{esc(label)}}</span><small>${{esc(note)}}</small></article>`).join("");
    document.getElementById("repeats").innerHTML = DATA.repeat_rows.map(row => `<tr><td><strong>Repeat ${{row.repeat}}</strong><br><code>${{esc(row.source)}}</code></td><td>${{pct(row.recall)}}</td><td>${{pct(row.precision)}}</td><td>${{row.true_positive}}/${{row.positive_total}}</td><td>${{row.false_positive}}</td><td>${{row.null_flags}}</td></tr>`).join("");

    const search = document.getElementById("search");
    const filter = document.getElementById("filter");
    const tbody = document.getElementById("images");
    const empty = document.getElementById("empty");
    function matches(row) {{
      const q = search.value.trim().toLowerCase();
      if (q && !`${{row.label}} ${{row.stem}} ${{row.reference_source}}`.toLowerCase().includes(q)) return false;
      if (filter.value === "positive" && !row.ground_truth) return false;
      if (filter.value === "negative" && row.ground_truth) return false;
      if (filter.value === "flaky" && !row.flaky) return false;
      if (filter.value === "false-positive" && !(row.status === "false-positive" || (!row.ground_truth && row.detected > 0))) return false;
      if (filter.value === "missed-positive" && !(row.ground_truth && row.detected === 0)) return false;
      if (filter.value === "null" && row.null_count === 0) return false;
      return true;
    }}
    function renderImages() {{
      const rows = DATA.images.filter(matches);
      document.getElementById("visible-count").textContent = `${{rows.length}} of ${{DATA.images.length}} receipts`;
      empty.hidden = rows.length > 0;
      tbody.innerHTML = rows.map(row => `<tr>
        <td><div class="receipt"><a href="${{esc(row.image)}}"><img src="${{esc(row.image)}}" alt="Receipt scan"></a><div><strong>${{esc(row.label)}}</strong><small>${{esc(row.reference_source)}} · ${{esc(row.stem)}}</small></div></div></td>
        <td><span class="truth ${{row.ground_truth ? "positive" : ""}}">${{row.ground_truth ? "X" : "No X"}}</span></td>
        <td><div class="flags">${{row.runs.map(run => `<span class="flag ${{run.flag}}" title="${{esc(run.source)}}">${{run.flag === "true" ? "T" : run.flag === "false" ? "F" : "∅"}}</span>`).join("")}}</div></td>
        <td>${{row.detected}}/${{row.repeats}}</td><td>${{row.null_count}}</td><td><span class="status ${{row.status}}">${{esc(row.status.replaceAll("-", " "))}}</span></td>
      </tr>`).join("");
    }}
    search.addEventListener("input", renderImages);
    filter.addEventListener("change", renderImages);
    renderImages();
  </script>
</body>
</html>
"""


def default_run_sources() -> list[Source]:
    return [Source(path.name, path) for path in sorted(Path("outputs/runs").glob(REPEAT_PATTERN)) if path.is_dir()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a static handwritten-X repeat metrics viewer.")
    parser.add_argument(
        "--reference-dir",
        action="append",
        help="Reference source as label=path. Repeat for multiple sets; defaults to train and batch-25.",
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        help=f"Repeat run as label=path. Repeat for multiple runs; defaults to outputs/runs/{REPEAT_PATTERN}.",
    )
    parser.add_argument("--image-dir", action="append", type=Path, help="Image search directory.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_sources = [parse_source(value) for value in (args.reference_dir or DEFAULT_REFERENCES)]
    run_sources = [parse_source(value) for value in args.run_dir] if args.run_dir else default_run_sources()
    image_dirs = args.image_dir or [Path("data/train"), Path("data/test")]
    manifest = build_manifest(reference_sources, run_sources, image_dirs, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_html(manifest), encoding="utf-8")
    summary_path = args.output.parent / "summary.json"
    summary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    print(f"Receipts: {manifest['receipt_count']}")
    print(f"Repeats: {manifest['repeat_count']}")
    print(f"Full-system runs: {manifest['receipt_count'] * manifest['repeat_count']}")


if __name__ == "__main__":
    main()
