# Receipt Evals

Small v1 eval-driven workflow for reviewing receipt photos.

The system is intentionally two-step:

1. `extract_receipt_details(image_path)` reads one receipt image and returns structured receipt data.
2. `evaluate_receipt_for_audit(receipt_details)` decides whether the receipt should be audited.

The audit step is split between the model and plain code. The LLM judges
`not_travel_related`; `handwritten_x` is driven by the extraction-level
`handwritten_x_present` visual flag when present, with a legacy fallback to the
audit judgment for older extractions. `amount_over_limit` and `math_error` are
computed deterministically from the extracted amounts, and `needs_audit` is the
OR of the four policy flags (see `src/receipt_review/steps/audit.py`).

`math_error` covers only summary-level arithmetic (subtotal + tax vs total).
Item-line inconsistencies - duplicated lines, tax/tender lines read as items,
misread unit prices - set a separate `line_item_extraction_warning` field
instead, because on printed receipts they almost always indicate extraction
noise rather than a receipt whose math is actually wrong. The warning is a
data-quality signal and does not feed `needs_audit`.

`handwritten_x_uncertain` is a data-quality signal for cases where extraction
could not visually confirm or deny a handwritten X. Like
`line_item_extraction_warning`, it does not feed `needs_audit`.

## V1 Milestone

The current v1 milestone is captured in the tracked comparison viewer:

```text
outputs/review_viewer/index.html
```

The viewer source `audit-rerun-full-train-20260625-191148-authoritative-x`
reruns audits from the saved `full-train-extraction-20260625-191148`
extractions using the current audit contract. On the 21 train receipts it
scores:

```text
total: 186/189
needs_audit_match: 21/21
math_error_match: 21/21
handwritten_x_extraction_match: 21/21
handwritten_x_match: 21/21
audit_policy_consistency: 21/21
deterministic_flags_consistency: 21/21
line_item_extraction_warning_extraction_match: 18/21
```

The remaining misses are isolated to `line_item_extraction_warning`, which is a
data-quality signal for item extraction noise and is intentionally excluded
from `needs_audit`.

## V1.1 Milestone: gpt-5.4-mini Extraction

Extraction moved from `gpt-5.4-nano` to `gpt-5.4-mini` (config default) after
the X-recall eval showed nano missing most handwritten X marks. Scored with
mini extraction (run `outputs/runs/mini-extraction-20260708`):

```text
train (21 receipts vs outputs/train_reference):        186/189
test-batch-10 (10 receipts vs its reference):           90/90
X-recall eval (13 positives, 13 negatives, 3 repeats):  37/39 detected,
                                                        0/39 false positives,
                                                        0/78 null flags
```

The only train misses remain `line_item_extraction_warning` (3/21, data-quality
signal). Cost of the bump, measured on real extractions (~2,270 input + ~130
output tokens per receipt) at 2026-07 OpenAI list prices (nano $0.20/$1.25,
mini $0.75/$4.50 per 1M tokens): about $0.0006 -> $0.0023 per receipt, or
$0.62 -> $2.28 per 1,000 receipts.

## Setup

```bash
uv sync
```

The app reads `OPENAI_API_KEY` from `.env`, `.env.local`, or `/env`.

## Project Layout

```text
src/receipt_review/
  llm/         # OpenAI client and structured-output helpers
  steps/       # The two workflow steps: extraction and audit
  image_preflight.py  # Orientation correction before extraction
  schemas.py   # Pydantic schemas and business data contracts
  workflow.py  # Composes the two steps and saves outputs
```

The optional image preflight module can use `tesseract` to detect upside-down receipts and write corrected copies to `outputs/preprocessed/`. It is currently paused so the v1 eval milestone measures extraction without preprocessing.

> **Note:** Most generated files under `outputs/` remain untracked, including
> raw saved runs, caches, and ad hoc reports. The exception is
> `outputs/review_viewer/index.html`, which is the tracked, shareable comparison
> artifact for inspecting the current eval state.

## Data Attribution

The receipt images come from the CC BY 4.0 licensed Receipt Handwriting Detection Computer Vision Project dataset published by Roboflow:
https://universe.roboflow.com/newreceipts/receipt-handwriting-detection

## Run One Receipt

```bash
uv run python scripts/run_receipt.py data/test/Gas_20240605_164059_Raven_Scan_3_jpeg.rf.e3408aa2b936afd1f1aed84fa40d454e.jpg
```

The command writes separate extraction and audit JSON files. Repeated runs are preserved with numbered filenames so model variability can be assessed:

```text
outputs/reviews/extraction/<receipt-stem>.json
outputs/reviews/extraction/<receipt-stem> (1).json
outputs/reviews/audit_results/<receipt-stem>.json
outputs/reviews/audit_results/<receipt-stem> (1).json
```

## Assess One Output

If the image has ground truth in `data/ground_truth`, compare the saved result with:

```bash
uv run python scripts/assess_receipt.py outputs/reviews/extraction/Gas_20240605_164059_Raven_Scan_3_jpeg.rf.e3408aa2b936afd1f1aed84fa40d454e.json
```

This is not the full eval framework yet. It is a lightweight inspection helper so we can understand what should be measured before formalizing metrics.

## Regenerate Audits Without Re-Extracting

After changing the audit step, refresh saved audit outputs from the existing
extraction JSONs (no extraction LLM calls; audit judgments are cached by
extraction content in `outputs/cache/audit_judgments.json`):

```bash
uv run python scripts/rerun_audits.py
```

## Compare Runs in the Viewer

Snapshot a run with `cp -R outputs/reviews outputs/runs/<label>`. By default
`scripts/build_receipt_review_viewer.py` includes `outputs/reviews` (labeled
`current`), every snapshot under `outputs/runs/`, and direct batch outputs like
`outputs/test-batch-10`. It also includes reference sets from
`outputs/train_reference` and `outputs/*-reference`, so a pair like
`outputs/test-batch-10-reference` plus `outputs/test-batch-10` appears in the
same viewer:

```bash
uv run python scripts/build_receipt_review_viewer.py
```

To pick sources explicitly, pass repeated `--reference-dir` and `--reviews-dir`
arguments in `label=path` form.

## Evaluate Handwritten X Recall

The X-recall eval measures whether the production extraction path sets
`handwritten_x_present` on COCO-labeled X-positive images, with repeated
extractions to expose model variability:

```bash
uv run python scripts/evaluate_x_recall.py
```

Defaults select all COCO X-positive train/test images plus the same number of
sampled negatives, then run three extraction repeats per image. Use
`--score-only outputs/<run-dir>` to re-score saved extraction JSONs without new
LLM calls, and `--fail-under 0.8` to make repeat-level recall a gate. The COCO
annotations are used only to select and label eval images; the system under
test never sees them.

## Run the Variance-Aware X Boundary Gate

The strict diagnostic X regression gate uses all 13 COCO X-positive receipts
and five fixed hard negatives. Run it when changing the extraction model,
prompt, or image handling—not as the project's general release gate. It runs
each image five times so a single lucky result cannot hide an unstable decision
boundary:

```bash
uv run python scripts/evaluate_x_boundary.py
```

The gate requires at least 90% repeat-level recall, at most 5% repeat-level
false positives, and 100% majority-vote image recall. Ordinary positives must
be detected at least 4/5 times. The two X-only audit cases must be detected 5/5,
the two printed-X boundary cases must remain 0/5, and each mixed negative may
fire at most 1/5. Cases and thresholds are versioned in
`data/x_boundary_gate.json`. Re-score a saved run without API calls with:

```bash
uv run python scripts/evaluate_x_boundary.py --score-only outputs/x_boundary/<run>
```

The first gate run (`x-boundary-20260714-200347`) failed narrowly: all 65
positive repeats passed and 24/25 negative repeats passed, but the critical
Sequoia printed-X case fired once in five repeats. The strict per-case boundary
therefore failed even though aggregate recall (100%), false-positive rate (4%),
and majority image recall (100%) all passed.

## Run the Shadow Handwritten-X Verifier

The shadow verifier is a separate, image-only decision. It is blind to the
receipt extraction and audit answers, and it does not currently change
`handwritten_x_present`, `handwritten_x`, `needs_audit`, or the production
workflow. It receives the original receipt plus overlapping top, middle, and
bottom crops at automatic image detail and returns a narrow structured result:
`decision`, `mark_type`, and `region`.

Run the six-case development probe with adaptive positive confirmation:

```bash
uv run python scripts/evaluate_x_verifier.py --confirm-positives
```

Run the full 13-positive/five-hard-negative boundary set with:

```bash
uv run python scripts/evaluate_x_verifier.py \
  --confirm-positives \
  --manifest data/x_boundary_gate.json
```

Run all 46 reference receipts five times with:

```bash
uv run python scripts/evaluate_reference_x_verifier.py --repeats 5
```

Reference runs are resumable without repeating completed calls. Pass the same
repeat target and run directory, or a higher repeat target to extend a completed
run:

```bash
uv run python scripts/evaluate_reference_x_verifier.py \
  --repeats 5 \
  --resume outputs/x_verifier_reference/<run>
```

The verifier prompt and deterministic decision policy are versioned separately.
Policy v2 routes ambiguous model outputs and uncircled, non-header standalone-X
judgments to `uncertain`; it does not reclassify them as absent. Circled-X
judgments remain eligible in every region. This boundary reflects the current
dataset: all 13 labeled X images contain header marks, while observed signature
and punctuation false positives are uncircled candidates outside the header.

### Shadow verifier results (2026-07-16, `gpt-5.4-mini`)

| Run | Positive repeats | False-positive repeats | Uncertain | Result |
|---|---:|---:|---:|---|
| Focus, whole image only | 15/15 | 2/15 | 0 | fail |
| Focus, contextual crops | 15/15 | 0/15 | 0 | pass |
| Full boundary, contextual run 1 | 65/65 | 0/25 | 0 | pass |
| Full boundary, contextual run 2 | 65/65 | 2/25 | 0 | fail |
| Focus, same-model positive confirmation | 15/15 | 1/15 | 2 | fail |
| 46-reference raw verifier decisions | 30/30 | 2/200 | 8 | diagnostic |
| 46-reference policy v2 | 30/30 | 0/200 | 13 | shadow pass |

The failed confirmation run demonstrates that repeating the same model is not
an independent enough adjudicator by itself. Policy v2 achieves 100% recall and
precision on the reference repeats by surfacing the disputed cases for review,
not by proving them negative. Keep the verifier in shadow mode until the same
policy passes a fresh boundary run and a genuinely held-out receipt set.

## Inspect the Business Cost Model

Build the interactive annual-cost comparison:

```bash
uv run python scripts/build_business_cost_report.py
```

Open `outputs/business_cost_report/index.html` to compare:

1. The cookbook's hypothetical manual baseline.
2. The current extraction-and-audit system.
3. A counterfactual system with the shadow X verifier fused conservatively.

The fused policy preserves every non-X audit flag and routes X disagreements or
uncertainty to human review. It is evaluated from the five saved
`combined-46-repeat-*` runs and the policy-v2 verifier records; it does not
change the production workflow.

The report starts with the cookbook's 1 million receipts/year, 5% audit
prevalence, $2 review cost, $30 missed-audit cost, and $0.20 manual processing
cost. Current and fused error rates come from the saved repeat evaluation. AI
processing defaults come from a focused live three-receipt measurement:

| Stage | Calls | Avg input | Avg cached input | Avg output | Avg latency | Avg cost |
|---|---:|---:|---:|---:|---:|---:|
| Extraction | 3 | 2,331.7 | 0 | 130.3 | 2.74s | $0.002335 |
| Audit | 3 | 447.0 | 0 | 69.0 | 1.81s | $0.000646 |
| Primary X verification | 3 | 3,667.0 | 0 | 25.7 | 2.02s | $0.002866 |
| Confirmation | 1 | 3,693.0 | 2,816 | 27.0 | 1.26s | $0.000990 |

The confirmation immediately repeated the same four-view verifier request, so
prompt caching reduced its charged input cost. Costs use the 2026-07-23 standard
`gpt-5.4-mini` prices saved in `data/api_cost_measurement.json`: $0.75/M input,
$0.075/M cached input, and $4.50/M output. The visual report keeps all four stage
costs editable because this focused sample is not a production traffic study.

To repeat the live measurement before rebuilding:

```bash
uv run python scripts/measure_receipt_api_costs.py
```

To verify and refresh the tracked evidence snapshot from the saved ignored
outputs before rebuilding:

```bash
uv run python scripts/build_business_cost_report.py --refresh-evidence
```

Do not read the resulting annual savings as a production forecast. The 46
receipts are a deliberately difficult eval set, and its five repeats measure
variance on the same images rather than independent population samples. The
report exposes prevalence and costs as controls so the business assumptions can
be replaced as real data becomes available.

### Results history (2026-07-08, seed 0, 3 repeats, 13 positives + 13 negatives)

| Metric | nano baseline | nano + prompt tweak | mini (adopted) |
|---|---|---|---|
| Repeat-level recall | 12/39 | 7/39 | 37/39 |
| Image recall (any repeat) | 7/13 | 6/13 | 13/13 |
| Image recall (majority) | 4/13 | 1/13 | 12/13 |
| Precision | 12/14 | 7/9 | 37/37 |
| False positives | 2/39 | 2/39 | 0/39 |
| Null flags | 21/78 | 15/78 | 0/78 |
| Positives detected 3/3 | 1/13 | 0/13 | 12/13 |
| Flaky images | 15/26 | 14/26 | 1/26 |

Runs: `x-recall-20260708-175926` (nano), `x-recall-20260708-182330` (prompt
tweak, reverted - margin/corner and null-tightening hints moved nothing
outside noise), `x-recall-20260708-183339` (mini, now the config default).

Nano's dominant failure mode was variance, not blindness: identical repeats
gave different answers on 15/26 images, and it answered `null` ("too unclear
to tell") on 21/78 legible scans. Mini removed the nulls entirely and its one
remaining weak spot is the faintest X in the set
(`Tundra-gas_20241213_204335_Raven_Scan_7`, detected 1/3).

Next step: once recall stays stable across runs, adopt `--fail-under` as a
standing regression gate in the standard workflow.
