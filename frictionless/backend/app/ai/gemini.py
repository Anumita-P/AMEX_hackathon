"""Gemini client - transcription and structured reading of evidence.

Why this exists
---------------
The document reader could already extract text; what it could not do was say
what a document IS. Typing was a table of literal phrases ("quality control",
"tax invoice") matched against OCR output, and OCR returns fragments in reading
order, not sentences. A genuine merchant QC record photographed at an angle came
back as three blocks - 'CONTROL', 'QUALITY C', 'MERCHANT' - so the phrase
"quality control" never appeared in the joined text, the type came back None,
and the document was refused as "not a recognised document type" at OCR
confidence 0.977. The reading was fine. The lookup table was the failure.

A model that reads the page decides what the page is. No phrase list, no
per-item keyword rules, and the same call transcribes, types and extracts, so
the type is derived from the whole document rather than from whether one
hand-picked phrase survived line segmentation.

Honesty rules, unchanged from the rest of the system
----------------------------------------------------
* Availability is a property of the key and the network, checked at call time.
  ``available()`` never guesses.
* Every failure returns a result carrying ``ok=False`` and the reason. Callers
  fall back to the local path and label the stage DEMO. A dispute is never
  failed because an API was down.
* Nothing here decides anything. It reads, and returns what it read; the
  scoring and decision engines are unchanged and remain local and auditable.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

# Importing config for its side effect: it loads .env, which is where the key
# lives. Without this the module is import-order dependent - it would find the
# key when the app imported config first and report "not set" when a script
# imported this module on its own.
from .. import config as _config           # noqa: F401  (side effect: .env)

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.6-flash"

# A document read is a long-ish multimodal call; a dispute pipeline stage is
# allowed to wait, but not forever, and never long enough to stall a demo.
TIMEOUT_SECONDS = float(os.environ.get("GEMINI_TIMEOUT", "90"))
MAX_ATTEMPTS = int(os.environ.get("GEMINI_MAX_ATTEMPTS", "3"))
THINKING_LEVEL = os.environ.get("GEMINI_THINKING", "low")

# Inline upload ceiling for the REST API. Larger files are downscaled by the
# caller before they arrive here.
MAX_INLINE_BYTES = 18 * 1024 * 1024

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)

# Call accounting. The free tier is metered per model per day, so "how many
# requests has this demo actually spent?" is an operational question with a real
# answer, not a guess. Counted in-process: it resets on restart, which is the
# right granularity for "what did this run cost".
_USAGE: dict[str, dict[str, int]] = {}
_USAGE_LOCK = __import__("threading").Lock()


def _record(model: str, outcome: str) -> None:
    with _USAGE_LOCK:
        entry = _USAGE.setdefault(model, {"calls": 0, "ok": 0, "quota_exhausted": 0,
                                          "failed": 0})
        entry["calls"] += 1
        entry[outcome] = entry.get(outcome, 0) + 1


def usage() -> dict:
    """Requests actually sent this process, by model. Cache hits never appear."""
    with _USAGE_LOCK:
        return {m: dict(v) for m, v in _USAGE.items()}


@dataclass
class Result:
    """One model call. ``ok`` is the only thing a caller may trust."""
    ok: bool
    data: dict = field(default_factory=dict)
    text: str = ""
    error: str = ""
    model: str = ""
    latency_ms: int = 0

    @property
    def mode(self) -> str:
        return "real" if self.ok else "unavailable"


def api_key() -> str:
    return (os.environ.get("GEMINI_API_KEY") or "").strip()


# The free-tier quota is counted PER MODEL PER DAY (20/day on the supplied key),
# so giving each stage its own model gives each its own budget instead of three
# stages racing for one. Any of them may be pointed at the same model.
STAGE_ENV = {
    "documents": "GEMINI_MODEL_DOCS",
    "vision": "GEMINI_MODEL_VISION",
    "classification": "GEMINI_MODEL_CLASSIFY",
}


def model_name(stage: str | None = None) -> str:
    if stage:
        specific = (os.environ.get(STAGE_ENV.get(stage, "")) or "").strip()
        if specific:
            return specific
    return (os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL).strip()


def available() -> bool:
    """Is a key configured? Says nothing about whether the network works."""
    return bool(api_key())


def _part_for_file(path: Path) -> dict | None:
    """Inline a file as a base64 part, or None when it cannot be sent."""
    try:
        raw = path.read_bytes()
    except Exception:
        return None
    if not raw or len(raw) > MAX_INLINE_BYTES:
        return None
    mime = mimetypes.guess_type(str(path))[0]
    if not mime:
        # Sniff the few signatures that matter for evidence files rather than
        # trusting an extension the uploader chose.
        mime = ("application/pdf" if raw[:4] == b"%PDF"
                else "image/png" if raw[:8] == b"\x89PNG\r\n\x1a\n"
                else "image/jpeg" if raw[:3] == b"\xff\xd8\xff"
                else "application/octet-stream")
    return {"inline_data": {"mime_type": mime,
                            "data": base64.b64encode(raw).decode("ascii")}}


def _parse_json(text: str) -> dict | None:
    """Recover the JSON object from a model reply.

    ``response_mime_type=application/json`` makes this the common path, but a
    model may still wrap output in a fence or prepend a sentence, and a demo
    must not fall over because of punctuation.
    """
    if not text:
        return None
    for candidate in (text, *(m for m in _JSON_FENCE.findall(text))):
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            out = json.loads(candidate)
            if isinstance(out, dict):
                return out
        except Exception:
            pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            out = json.loads(text[start:end + 1])
            if isinstance(out, dict):
                return out
        except Exception:
            return None
    return None


def generate(prompt: str, files: list[Path] | None = None, *,
             schema: dict | None = None, temperature: float = 0.0,
             system: str | None = None, stage: str | None = None) -> Result:
    """One structured call. Returns a Result; never raises.

    ``temperature=0`` by default: two reads of the same evidence must not
    produce two different answers, or the audit trail means nothing.
    """
    key = api_key()
    if not key:
        return Result(False, error="GEMINI_API_KEY is not set")
    try:
        import httpx
    except Exception as exc:                                  # pragma: no cover
        return Result(False, error=f"httpx unavailable: {exc}")

    parts: list[dict] = [{"text": prompt}]
    for path in (files or []):
        part = _part_for_file(Path(path))
        if part is None:
            return Result(False, error=f"could not attach {Path(path).name}")
        parts.append(part)

    # Reading a document is perception, not deliberation, and the demo runs on a
    # two-minute clock. Measured on this key: the default thinking level costs
    # ~12.8s for a trivial call, "low" ~3.8s, with no observed difference in
    # transcription or typing quality. Raise GEMINI_THINKING for a harder task.
    gen: dict = {"temperature": temperature,
                 "thinkingConfig": {"thinkingLevel": THINKING_LEVEL}}
    body: dict = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen,
    }
    if schema is not None:
        gen["response_mime_type"] = "application/json"
        gen["response_schema"] = schema
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}

    model = model_name(stage)
    url = f"{API_ROOT}/models/{model}:generateContent"
    started = time.time()
    last = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
                resp = client.post(url, json=body, headers={"x-goog-api-key": key})
            if resp.status_code == 200:
                payload = resp.json()
                cands = payload.get("candidates") or []
                if not cands:
                    # A safety block returns 200 with no candidate. Say so
                    # rather than reporting an empty document.
                    last = "model returned no candidates: " + json.dumps(
                        payload.get("promptFeedback", {}))[:200]
                    break
                text = "".join(p.get("text", "")
                               for p in cands[0].get("content", {}).get("parts", []))
                elapsed = int((time.time() - started) * 1000)
                data = _parse_json(text) if schema is not None else None
                if schema is not None and data is None:
                    last = "model reply was not valid JSON"
                    break
                _record(model, "ok")
                return Result(True, data=data or {}, text=text,
                              model=model, latency_ms=elapsed)
            # 429/5xx are worth another go; 4xx is a mistake retrying cannot fix.
            last = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                break
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(1.5 * (attempt + 1))

    _record(model, "quota_exhausted" if "429" in (last or "") else "failed")
    return Result(False, error=last or "unknown error", model=model,
                  latency_ms=int((time.time() - started) * 1000))


def health() -> dict:
    """A single cheap live call, for the preflight and /api/system."""
    if not available():
        return {"available": False, "reason": "GEMINI_API_KEY is not set",
                "model": model_name()}
    out = generate('Reply with {"ok":true}',
                   schema={"type": "object",
                           "properties": {"ok": {"type": "boolean"}},
                           "required": ["ok"]})
    return {"available": bool(out.ok), "model": out.model or model_name(),
            "latency_ms": out.latency_ms,
            "reason": "" if out.ok else out.error}
