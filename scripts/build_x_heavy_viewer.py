from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_BATCH_DIR = Path("outputs/x-heavy-batch")
DEFAULT_MANIFEST = Path("data/x_heavy_batch.json")
DEFAULT_OUTPUT = DEFAULT_BATCH_DIR / "viewer.html"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def display_name(stem: str) -> str:
    without_hash = re.sub(r"_jpeg\.rf\.[0-9a-f]+$", "", stem)
    return without_hash.replace("_", " ")


def relative_path(path: Path, output_file: Path) -> str:
    return Path(os.path.relpath(path.resolve(), output_file.parent.resolve())).as_posix()


def load_receipts(
    *,
    batch_dir: Path,
    manifest_path: Path,
    output_file: Path,
    project_root: Path,
) -> list[dict[str, Any]]:
    manifest = read_json(manifest_path)
    selections = manifest.get("selection")
    if not isinstance(selections, list) or not selections:
        raise ValueError(f"No receipt selection found in {manifest_path}")

    receipts: list[dict[str, Any]] = []
    for position, selection in enumerate(selections, start=1):
        raw_image_path = selection.get("image_path")
        if not isinstance(raw_image_path, str):
            raise ValueError(f"Selection {position} has no image_path")

        image_path = Path(raw_image_path)
        if not image_path.is_absolute():
            image_path = project_root / image_path
        stem = image_path.stem
        extraction_path = batch_dir / "extraction" / f"{stem}.json"
        audit_path = batch_dir / "audit_results" / f"{stem}.json"

        missing = [
            path.as_posix()
            for path in (image_path, extraction_path, audit_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing files for {stem}: {', '.join(missing)}")

        extraction = read_json(extraction_path)
        audit = read_json(audit_path)
        expected_x = selection.get("coco_x_positive")
        predicted_x = extraction.get("handwritten_x_present")
        receipts.append(
            {
                "position": position,
                "stem": stem,
                "name": display_name(stem),
                "imagePath": relative_path(image_path, output_file),
                "expectedX": expected_x,
                "predictedX": predicted_x,
                "xMatches": isinstance(expected_x, bool) and predicted_x is expected_x,
                "selectionReason": selection.get("selection_reason"),
                "extraction": extraction,
                "audit": audit,
            }
        )

    return receipts


def build_html(receipts: list[dict[str, Any]], *, generated_at: str) -> str:
    data_json = json.dumps(receipts, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    positive_count = sum(receipt["expectedX"] is True for receipt in receipts)
    negative_count = sum(receipt["expectedX"] is False for receipt in receipts)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="icon" href="data:,">
  <title>X-heavy batch viewer</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #090d12;
      --panel: #111821;
      --panel-2: #17212d;
      --border: #293748;
      --text: #f1f5f9;
      --muted: #9aa9ba;
      --accent: #86b9ff;
      --positive: #5ee0a0;
      --negative: #aab8c7;
      --warning: #ffc66d;
      --danger: #ff8585;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    button, input, select {{ font: inherit; }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 24px;
      padding: 18px 24px;
      border-bottom: 1px solid var(--border);
      background: rgba(9, 13, 18, 0.96);
      backdrop-filter: blur(14px);
    }}
    h1 {{ margin: 0 0 5px; font-size: 23px; letter-spacing: -0.02em; }}
    .subtitle {{ color: var(--muted); font-size: 13px; }}
    .notice {{
      max-width: 560px;
      padding: 10px 13px;
      border: 1px solid #745b27;
      border-radius: 9px;
      background: #211b10;
      color: #ffe0a3;
      font-size: 13px;
      line-height: 1.4;
    }}
    .layout {{ display: grid; grid-template-columns: 300px minmax(0, 1fr); min-height: calc(100vh - 89px); }}
    .sidebar {{
      position: sticky;
      top: 89px;
      align-self: start;
      height: calc(100vh - 89px);
      overflow: hidden;
      border-right: 1px solid var(--border);
      background: #0c1219;
    }}
    .controls {{ padding: 15px; border-bottom: 1px solid var(--border); }}
    .controls input, .controls select {{
      width: 100%;
      padding: 9px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--panel);
      color: var(--text);
      outline: none;
    }}
    .controls input:focus, .controls select:focus {{ border-color: var(--accent); }}
    .controls select {{ margin-top: 8px; }}
    .receipt-list {{ height: calc(100% - 113px); overflow-y: auto; padding: 8px; }}
    .receipt-button {{
      width: 100%;
      margin: 0 0 6px;
      padding: 11px;
      border: 1px solid transparent;
      border-radius: 9px;
      background: transparent;
      color: var(--text);
      text-align: left;
      cursor: pointer;
    }}
    .receipt-button:hover {{ background: var(--panel); }}
    .receipt-button.active {{ border-color: #41658f; background: #14253a; }}
    .receipt-name {{ display: block; margin-bottom: 7px; font-size: 13px; font-weight: 650; line-height: 1.3; }}
    .mini-row {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 3px 7px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--panel-2);
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .badge.positive {{ border-color: #256a4c; background: #102b21; color: var(--positive); }}
    .badge.negative {{ color: var(--negative); }}
    .badge.mismatch {{ border-color: #8b3d3d; background: #321818; color: var(--danger); }}
    main {{ min-width: 0; padding: 22px; }}
    .receipt-header {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 18px;
    }}
    .receipt-header h2 {{ margin: 0 0 9px; font-size: 21px; line-height: 1.25; }}
    .reason {{ max-width: 900px; margin: 8px 0 0; color: var(--muted); font-size: 13px; line-height: 1.45; }}
    .nav {{ display: flex; gap: 8px; }}
    .nav button {{
      padding: 8px 11px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--panel);
      color: var(--text);
      cursor: pointer;
    }}
    .nav button:hover:not(:disabled) {{ border-color: var(--accent); }}
    .nav button:disabled {{ opacity: 0.35; cursor: default; }}
    .content-grid {{ display: grid; grid-template-columns: minmax(320px, 0.8fr) minmax(440px, 1.2fr); gap: 20px; align-items: start; }}
    .image-panel, .output-panel {{ border: 1px solid var(--border); border-radius: 12px; background: var(--panel); overflow: hidden; }}
    .image-panel {{ position: sticky; top: 111px; }}
    .panel-title {{ padding: 12px 15px; border-bottom: 1px solid var(--border); color: var(--muted); font-size: 12px; font-weight: 750; text-transform: uppercase; letter-spacing: 0.07em; }}
    .image-wrap {{ display: flex; justify-content: center; max-height: calc(100vh - 184px); overflow: auto; padding: 12px; background: #070a0e; }}
    .image-wrap img {{ display: block; width: 100%; height: auto; object-fit: contain; }}
    .section {{ padding: 16px; border-bottom: 1px solid var(--border); }}
    .section:last-child {{ border-bottom: 0; }}
    .section h3 {{ margin: 0 0 13px; font-size: 15px; }}
    .facts {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }}
    .fact {{ padding: 10px; border: 1px solid var(--border); border-radius: 8px; background: #0c1219; }}
    .fact-label {{ display: block; margin-bottom: 4px; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }}
    .fact-value {{ font-size: 13px; overflow-wrap: anywhere; }}
    .flags {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }}
    .flag {{ padding: 10px; border: 1px solid var(--border); border-radius: 8px; background: #0c1219; }}
    .flag strong {{ display: block; margin-top: 5px; font-size: 13px; }}
    .flag.true {{ border-color: #745b27; }}
    .flag.false strong {{ color: var(--muted); }}
    .items-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th {{ color: var(--muted); font-weight: 650; text-align: left; }}
    th, td {{ padding: 8px 7px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    td:first-child {{ min-width: 190px; }}
    .reasoning {{ margin: 0; color: #c8d2dd; font-size: 13px; line-height: 1.55; white-space: pre-wrap; }}
    details {{ border: 1px solid var(--border); border-radius: 8px; background: #0a0f15; overflow: hidden; }}
    details + details {{ margin-top: 9px; }}
    summary {{ padding: 10px 12px; cursor: pointer; color: var(--muted); font-size: 13px; font-weight: 650; }}
    pre {{ margin: 0; padding: 14px; border-top: 1px solid var(--border); overflow: auto; color: #d5dfeb; font: 12px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; }}
    .empty {{ padding: 50px 20px; color: var(--muted); text-align: center; }}
    @media (max-width: 900px) {{
      .topbar {{ position: static; display: block; }}
      .notice {{ margin-top: 12px; }}
      .layout {{ display: block; }}
      .sidebar {{ position: static; width: auto; height: auto; border-right: 0; border-bottom: 1px solid var(--border); }}
      .receipt-list {{ display: flex; height: auto; overflow-x: auto; }}
      .receipt-button {{ min-width: 220px; }}
      .content-grid {{ grid-template-columns: 1fr; }}
      .image-panel {{ position: static; }}
      .image-wrap {{ max-height: none; }}
    }}
    @media (max-width: 580px) {{
      main {{ padding: 14px; }}
      .receipt-header {{ display: block; }}
      .nav {{ margin-top: 14px; }}
      .facts, .flags {{ grid-template-columns: 1fr 1fr; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1>X-heavy batch viewer</h1>
      <div class="subtitle">{len(receipts)} receipts · {positive_count} COCO X-positive · {negative_count} COCO X-negative · generated {generated_at}</div>
    </div>
    <div class="notice"><strong>Unreviewed model outputs.</strong> COCO supplies only the X-positive/X-negative label; no manually curated extraction or audit reference, comparison scores, or grades are loaded.</div>
  </header>
  <div class="layout">
    <aside class="sidebar">
      <div class="controls">
        <input id="search" type="search" placeholder="Search receipts" aria-label="Search receipts">
        <select id="filter" aria-label="Filter receipts">
          <option value="all">All 15 receipts</option>
          <option value="positive">COCO X-positive</option>
          <option value="negative">COCO X-negative</option>
          <option value="mismatch">COCO/model mismatch</option>
        </select>
      </div>
      <div id="receipt-list" class="receipt-list"></div>
    </aside>
    <main id="main"></main>
  </div>
  <script>
    const receipts = {data_json};
    const state = {{ query: "", filter: "all", selectedStem: null }};
    const listElement = document.getElementById("receipt-list");
    const mainElement = document.getElementById("main");

    function escapeHtml(value) {{
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }}

    function xLabel(value) {{
      if (value === true) return "X-positive";
      if (value === false) return "X-negative";
      return "X-uncertain";
    }}

    function boolLabel(value) {{
      if (value === true) return "True";
      if (value === false) return "False";
      return "Not set";
    }}

    function filteredReceipts() {{
      const query = state.query.trim().toLowerCase();
      return receipts.filter((receipt) => {{
        const filterMatches =
          state.filter === "all" ||
          (state.filter === "positive" && receipt.expectedX === true) ||
          (state.filter === "negative" && receipt.expectedX === false) ||
          (state.filter === "mismatch" && !receipt.xMatches);
        const haystack = [receipt.name, receipt.stem, receipt.extraction.merchant, receipt.selectionReason]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return filterMatches && (!query || haystack.includes(query));
      }});
    }}

    function badge(label, className = "") {{
      return `<span class="badge ${{className}}">${{escapeHtml(label)}}</span>`;
    }}

    function receiptBadges(receipt) {{
      const expectedClass = receipt.expectedX ? "positive" : "negative";
      const matchBadge = receipt.xMatches
        ? badge("Model matches")
        : badge("Model mismatch", "mismatch");
      return `${{badge(`COCO ${{xLabel(receipt.expectedX)}}`, expectedClass)}}${{matchBadge}}`;
    }}

    function renderList() {{
      const filtered = filteredReceipts();
      if (!filtered.length) {{
        listElement.innerHTML = '<div class="empty">No matching receipts</div>';
        mainElement.innerHTML = '<div class="empty">Change the search or filter to view a receipt.</div>';
        return;
      }}
      if (!filtered.some((receipt) => receipt.stem === state.selectedStem)) {{
        state.selectedStem = filtered[0].stem;
      }}
      listElement.innerHTML = filtered.map((receipt) => `
        <button class="receipt-button ${{receipt.stem === state.selectedStem ? "active" : ""}}" data-stem="${{escapeHtml(receipt.stem)}}">
          <span class="receipt-name">${{receipt.position}}. ${{escapeHtml(receipt.name)}}</span>
          <span class="mini-row">${{receiptBadges(receipt)}}</span>
        </button>
      `).join("");
      listElement.querySelectorAll("[data-stem]").forEach((button) => {{
        button.addEventListener("click", () => selectReceipt(button.dataset.stem));
      }});
      renderReceipt();
    }}

    function fact(label, value) {{
      return `<div class="fact"><span class="fact-label">${{escapeHtml(label)}}</span><span class="fact-value">${{escapeHtml(value ?? "—")}}</span></div>`;
    }}

    function flag(label, value) {{
      const className = value === true ? "true" : "false";
      return `<div class="flag ${{className}}"><span class="fact-label">${{escapeHtml(label)}}</span><strong>${{boolLabel(value)}}</strong></div>`;
    }}

    function renderItems(items) {{
      if (!Array.isArray(items) || !items.length) return '<p class="reasoning">No line items extracted.</p>';
      return `<div class="items-wrap"><table>
        <thead><tr><th>Description</th><th>Code</th><th>Qty</th><th>Price</th><th>Sale</th><th>Total</th></tr></thead>
        <tbody>${{items.map((item) => `<tr>
          <td>${{escapeHtml(item.description ?? "—")}}</td>
          <td>${{escapeHtml(item.product_code ?? "—")}}</td>
          <td>${{escapeHtml(item.quantity ?? "—")}}</td>
          <td>${{escapeHtml(item.item_price ?? "—")}}</td>
          <td>${{escapeHtml(item.sale_price ?? "—")}}</td>
          <td>${{escapeHtml(item.total ?? "—")}}</td>
        </tr>`).join("")}}</tbody>
      </table></div>`;
    }}

    function renderReceipt() {{
      const filtered = filteredReceipts();
      const receipt = filtered.find((candidate) => candidate.stem === state.selectedStem);
      if (!receipt) return;
      const filteredIndex = filtered.findIndex((candidate) => candidate.stem === receipt.stem);
      const extraction = receipt.extraction;
      const audit = receipt.audit;
      const location = [extraction.location?.city, extraction.location?.state, extraction.location?.zipcode].filter(Boolean).join(", ") || "—";
      const notes = Array.isArray(extraction.handwritten_notes) && extraction.handwritten_notes.length
        ? extraction.handwritten_notes.join(" · ")
        : "None";
      mainElement.innerHTML = `
        <div class="receipt-header">
          <div>
            <h2>${{receipt.position}}. ${{escapeHtml(receipt.name)}}</h2>
            <div class="mini-row">${{receiptBadges(receipt)}}${{badge(`Model ${{xLabel(receipt.predictedX)}}`, receipt.predictedX ? "positive" : "negative")}}</div>
            <p class="reason">${{escapeHtml(receipt.selectionReason)}}</p>
          </div>
          <div class="nav">
            <button id="previous" ${{filteredIndex === 0 ? "disabled" : ""}}>← Previous</button>
            <button id="next" ${{filteredIndex === filtered.length - 1 ? "disabled" : ""}}>Next →</button>
          </div>
        </div>
        <div class="content-grid">
          <section class="image-panel">
            <div class="panel-title">Receipt image · open full size</div>
            <div class="image-wrap"><a href="${{escapeHtml(receipt.imagePath)}}" target="_blank" rel="noreferrer"><img src="${{escapeHtml(receipt.imagePath)}}" alt="${{escapeHtml(receipt.name)}} receipt"></a></div>
          </section>
          <section class="output-panel">
            <div class="section">
              <h3>Extraction summary</h3>
              <div class="facts">
                ${{fact("Merchant", extraction.merchant)}}
                ${{fact("Location", location)}}
                ${{fact("Time", extraction.time)}}
                ${{fact("Total", extraction.total)}}
                ${{fact("Handwritten X present", boolLabel(extraction.handwritten_x_present))}}
                ${{fact("Handwritten notes", notes)}}
              </div>
            </div>
            <div class="section">
              <h3>Audit flags</h3>
              <div class="flags">
                ${{flag("Needs audit", audit.needs_audit)}}
                ${{flag("Handwritten X", audit.handwritten_x)}}
                ${{flag("X uncertain", audit.handwritten_x_uncertain)}}
                ${{flag("Not travel related", audit.not_travel_related)}}
                ${{flag("Amount over limit", audit.amount_over_limit)}}
                ${{flag("Math error", audit.math_error)}}
                ${{flag("Line-item warning", audit.line_item_extraction_warning)}}
              </div>
            </div>
            <div class="section">
              <h3>Line items</h3>
              ${{renderItems(extraction.items)}}
            </div>
            <div class="section">
              <h3>Audit reasoning</h3>
              <p class="reasoning">${{escapeHtml(audit.reasoning ?? "No reasoning provided.")}}</p>
            </div>
            <div class="section">
              <h3>Raw outputs</h3>
              <details><summary>Extraction JSON</summary><pre>${{escapeHtml(JSON.stringify(extraction, null, 2))}}</pre></details>
              <details><summary>Audit JSON</summary><pre>${{escapeHtml(JSON.stringify(audit, null, 2))}}</pre></details>
            </div>
          </section>
        </div>
      `;
      document.getElementById("previous").addEventListener("click", () => selectReceipt(filtered[filteredIndex - 1]?.stem));
      document.getElementById("next").addEventListener("click", () => selectReceipt(filtered[filteredIndex + 1]?.stem));
      listElement.querySelectorAll(".receipt-button").forEach((button) => button.classList.toggle("active", button.dataset.stem === receipt.stem));
      history.replaceState(null, "", `#${{encodeURIComponent(receipt.stem)}}`);
    }}

    function selectReceipt(stem) {{
      if (!stem) return;
      state.selectedStem = stem;
      renderReceipt();
    }}

    document.getElementById("search").addEventListener("input", (event) => {{
      state.query = event.target.value;
      renderList();
    }});
    document.getElementById("filter").addEventListener("change", (event) => {{
      state.filter = event.target.value;
      renderList();
    }});
    document.addEventListener("keydown", (event) => {{
      if (event.target.matches("input, select, textarea")) return;
      const filtered = filteredReceipts();
      const index = filtered.findIndex((receipt) => receipt.stem === state.selectedStem);
      if (event.key === "ArrowLeft" && index > 0) selectReceipt(filtered[index - 1].stem);
      if (event.key === "ArrowRight" && index >= 0 && index < filtered.length - 1) selectReceipt(filtered[index + 1].stem);
    }});

    const hashStem = decodeURIComponent(location.hash.slice(1));
    state.selectedStem = receipts.some((receipt) => receipt.stem === hashStem) ? hashStem : receipts[0]?.stem;
    renderList();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the dedicated, COCO-labeled X-heavy batch viewer.")
    parser.add_argument("--batch-dir", type=Path, default=DEFAULT_BATCH_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    batch_dir = args.batch_dir
    manifest_path = args.manifest
    output_file = args.output
    receipts = load_receipts(
        batch_dir=batch_dir,
        manifest_path=manifest_path,
        output_file=output_file,
        project_root=Path.cwd(),
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        build_html(receipts, generated_at=datetime.now().astimezone().isoformat(timespec="seconds")),
        encoding="utf-8",
    )
    print(f"Wrote {output_file} with {len(receipts)} receipts")


if __name__ == "__main__":
    main()
