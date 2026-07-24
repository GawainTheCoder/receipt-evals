from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Literal

from openai import OpenAI
from PIL import Image, ImageOps

from receipt_review.config import load_settings
from receipt_review.llm.openai_client import (
    create_structured_response,
    get_client,
    image_to_data_url,
)
from receipt_review.llm.telemetry import TelemetryCollector
from receipt_review.schemas import (
    XMarkRegion,
    XMarkType,
    XVerificationDecision,
    XVerificationResult,
)


X_VERIFIER_PROMPT_VERSION = 1
X_VERIFIER_POLICY_VERSION = 2
X_VERIFIER_INSTRUCTIONS = """
You make one narrow visual decision about a receipt image. Do not extract receipt
fields, totals, items, or handwritten notes. All supplied images are different
views of the same receipt.

A positive is a clear, intentional, standalone handwritten X mark. A circle or
box around that handwritten X is still positive.

These are negative, even if they contain crossing strokes or the character X:
- a printed X in a field such as "Name: X"
- printed tax, item, form, or product-code characters
- a signature, cursive flourish, scribble, arrow, or accidental crossing stroke
- a letter inside a handwritten word
- scan noise or an unclear mark that is not a standalone X

Use decision "present" only with mark_type "circled_handwritten_x" or
"standalone_handwritten_x". Use "absent" when a printed field, signature,
scribble, or no candidate explains the image. Use "uncertain" only when an
actual visible candidate remains genuinely ambiguous after inspecting every
view. Report where the candidate appears; use region "none" when there is no
candidate.
""".strip()

InputLayout = Literal["whole", "contextual"]

# The positive annotations in the current corpus are concentrated near the top,
# while the known printed-Name/signature boundary is near the bottom. The middle
# view overlaps both neighboring views so future receipts are still covered.
CONTEXTUAL_CROP_RANGES: tuple[tuple[str, float, float], ...] = (
    ("top", 0.0, 0.20),
    ("middle", 0.15, 0.70),
    ("bottom", 0.60, 1.0),
)


def image_to_jpeg_data_url(image: Image.Image) -> str:
    normalized = image.convert("RGB") if image.mode != "RGB" else image
    buffer = BytesIO()
    normalized.save(buffer, format="JPEG", quality=92, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def contextual_crop_data_urls(image_path: str | Path) -> list[tuple[str, str]]:
    """Return labeled, overlapping vertical crops without writing temp files."""

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source)
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError(f"Receipt image has invalid dimensions: {image_path}")

        crops: list[tuple[str, str]] = []
        for label, start_fraction, end_fraction in CONTEXTUAL_CROP_RANGES:
            top = max(0, min(height - 1, round(height * start_fraction)))
            bottom = max(top + 1, min(height, round(height * end_fraction)))
            crop = image.crop((0, top, width, bottom))
            crops.append((label, image_to_jpeg_data_url(crop)))
        return crops


def verifier_user_content(
    image_path: str | Path,
    *,
    layout: InputLayout = "contextual",
) -> list[dict[str, str]]:
    if layout not in {"whole", "contextual"}:
        raise ValueError(f"Unknown X-verifier input layout: {layout}")

    content: list[dict[str, str]] = [
        {
            "type": "input_text",
            "text": "Inspect this full-receipt overview for a standalone handwritten X.",
        },
        {
            "type": "input_image",
            "image_url": image_to_data_url(image_path),
        },
    ]
    if layout == "whole":
        return content

    for label, data_url in contextual_crop_data_urls(image_path):
        content.extend(
            [
                {
                    "type": "input_text",
                    "text": f"Contextual {label} view of the same receipt:",
                },
                {
                    "type": "input_image",
                    "image_url": data_url,
                },
            ]
        )
    return content


def verify_handwritten_x(
    image_path: str | Path,
    *,
    client: OpenAI | None = None,
    model: str | None = None,
    layout: InputLayout = "contextual",
    telemetry: TelemetryCollector | None = None,
    telemetry_stage: str = "primary_verification",
) -> XVerificationResult:
    """Judge handwritten-X presence independently of extraction and audit output."""

    settings = load_settings()
    active_client = client or get_client(settings)
    active_model = model or settings.extraction_model
    return create_structured_response(
        client=active_client,
        model=active_model,
        schema_name="x_verification",
        schema_model=XVerificationResult,
        instructions=X_VERIFIER_INSTRUCTIONS,
        user_content=verifier_user_content(image_path, layout=layout),
        telemetry=telemetry,
        telemetry_stage=telemetry_stage,
    )


def reconcile_x_verifications(
    primary: XVerificationResult,
    confirmation: XVerificationResult | None,
) -> XVerificationResult:
    """Require independent confirmation before accepting a positive verdict.

    Negative and uncertain primary results stay unchanged. A positive primary
    result becomes uncertain when the independent confirmation does not also
    see a handwritten X. This is deliberately conservative and does not turn a
    disagreement into a negative ground-truth claim.
    """

    screened_primary = apply_x_verification_risk_policy(primary)
    if screened_primary.decision != XVerificationDecision.PRESENT:
        return screened_primary
    if confirmation is None:
        raise ValueError("A positive primary X verification requires confirmation.")
    screened_confirmation = apply_x_verification_risk_policy(confirmation)
    if screened_confirmation.decision != XVerificationDecision.PRESENT:
        return XVerificationResult.model_validate(
            {
                "decision": "uncertain",
                "mark_type": "ambiguous_mark",
                "region": screened_primary.region.value,
            }
        )

    mark_type = (
        "circled_handwritten_x"
        if "circled_handwritten_x"
        in {screened_primary.mark_type.value, screened_confirmation.mark_type.value}
        else "standalone_handwritten_x"
    )
    region = (
        screened_primary.region.value
        if screened_primary.region == screened_confirmation.region
        else "multiple"
    )
    return XVerificationResult.model_validate(
        {
            "decision": "present",
            "mark_type": mark_type,
            "region": region,
        }
    )


def apply_x_verification_risk_policy(
    result: XVerificationResult,
) -> XVerificationResult:
    """Route the known signature boundary to review instead of policy-positive.

    The annotated positives in this dataset are header marks, while every
    observed false positive is an uncircled standalone-X judgment outside the
    header (signatures in the footer or a punctuation-like mark in the body).
    A real non-header X is therefore preserved as uncertain, not reclassified
    as absent. Circled X judgments remain eligible in every region.
    """

    if (
        result.mark_type == XMarkType.AMBIGUOUS_MARK
        and result.decision != XVerificationDecision.UNCERTAIN
    ):
        return XVerificationResult(
            decision=XVerificationDecision.UNCERTAIN,
            mark_type=XMarkType.AMBIGUOUS_MARK,
            region=result.region,
        )
    if (
        result.decision == XVerificationDecision.PRESENT
        and result.mark_type == XMarkType.STANDALONE_HANDWRITTEN_X
        and result.region != XMarkRegion.TOP
    ):
        return XVerificationResult(
            decision=XVerificationDecision.UNCERTAIN,
            mark_type=XMarkType.AMBIGUOUS_MARK,
            region=result.region,
        )
    return result
