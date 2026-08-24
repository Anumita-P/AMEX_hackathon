"""Text extraction from document evidence, by file type.

Why this exists
---------------
Eighteen of the twenty-three configured dispute types require **no photograph
at all** - they turn on invoices, delivery receipts, refund confirmations,
cancellation emails and booking records. Until now the system read none of them:
`demo_assets/evidence_documents/` are SVGs that nothing parsed, and uploaded
receipts were encrypted, stored, and never opened again.

Three extraction paths, cheapest first, because OCR is the slowest and least
accurate option and most real evidence does not need it:

    .pdf  with a text layer   ->  pypdf            exact, free, instant
    .svg                      ->  XML text nodes   exact (the demo documents)
    .png/.jpg  or scanned pdf ->  RapidOCR         approximate, last resort

RapidOCR is ONNX-based and Apache-2.0: no system binaries (Tesseract needs one),
and no licence encumbrance. It is lazily imported and optional - if it is not
installed, image extraction reports that honestly rather than returning "".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SVG_TEXT_RE = re.compile(r"<text[^>]*>(.*?)</text>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")

_ocr = None


@dataclass
class Extraction:
    text: str
    method: str                       # pdf_text_layer | svg_text | ocr | none
    confidence: float                 # 1.0 for exact methods; mean OCR score otherwise
    char_count: int = 0
    note: str = ""
    blocks: list = field(default_factory=list)


def _get_ocr():
    """Lazily construct the OCR engine; None when unavailable."""
    global _ocr
    if _ocr is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR()
        except Exception:
            _ocr = False
    return _ocr or None


def from_pdf(path: Path) -> Extraction:
    try:
        from pypdf import PdfReader
        pages = [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    except Exception as exc:
        return Extraction("", "none", 0.0, note=f"pdf read failed: {exc}")
    text = "\n".join(pages).strip()
    if len(text) >= 40:
        return Extraction(text, "pdf_text_layer", 1.0, len(text))
    # A PDF with no text layer is a scan; fall through to OCR rather than
    # silently returning an empty string that looks like "no evidence found".
    return Extraction(text, "none", 0.0, len(text),
                      note="pdf has no usable text layer - likely a scan, needs OCR")


def from_svg(path: Path) -> Extraction:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        return Extraction("", "none", 0.0, note=f"svg read failed: {exc}")
    parts = [TAG_RE.sub("", m).strip() for m in SVG_TEXT_RE.findall(raw)]
    text = "\n".join(p for p in parts if p)
    return Extraction(text, "svg_text", 1.0, len(text))


def from_image(path: Path) -> Extraction:
    engine = _get_ocr()
    if engine is None:
        return Extraction("", "none", 0.0,
                          note="no OCR engine installed (pip install rapidocr-onnxruntime)")
    try:
        result, _ = engine(str(path))
    except Exception as exc:
        return Extraction("", "none", 0.0, note=f"ocr failed: {exc}")
    if not result:
        return Extraction("", "ocr", 0.0, note="OCR ran but found no text")
    lines = [r[1] for r in result]
    scores = [float(r[2]) for r in result if len(r) > 2]
    text = "\n".join(lines)
    return Extraction(text, "ocr", round(sum(scores) / len(scores), 3) if scores else 0.0,
                      len(text), blocks=lines)


def extract(path: str | Path) -> Extraction:
    """Dispatch on file type. Falls back to OCR for scanned PDFs."""
    p = Path(path)
    if not p.is_file():
        return Extraction("", "none", 0.0, note=f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        out = from_pdf(p)
        return out if out.method != "none" else from_image(p)
    if suffix == ".svg":
        return from_svg(p)
    if suffix in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"):
        return from_image(p)
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
        return Extraction(text, "plain_text", 1.0, len(text))
    except Exception as exc:
        return Extraction("", "none", 0.0, note=f"unsupported type {suffix}: {exc}")
