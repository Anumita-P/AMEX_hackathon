"""System introspection: GPU detection + AI-mode resolution.

Never hardcodes hardware. Uses torch only if it is installed; otherwise
reports CPU-only. This is what the UI badge "AI MODE: REAL / DEMO" reflects.
"""
from __future__ import annotations

import shutil
import subprocess

from . import config

_gpu_cache: dict | None = None


def gpu_info() -> dict:
    global _gpu_cache
    if _gpu_cache is not None:
        return _gpu_cache
    info = {"cuda_available": False, "gpu_name": None, "vram_gb": None, "source": "none"}
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info = {
                "cuda_available": True,
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / (1024 ** 3), 1),
                "source": "torch",
            }
    except Exception:
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()
                if out:
                    name, mem = [p.strip() for p in out[0].split(",")]
                    info = {
                        "cuda_available": True, "gpu_name": name,
                        "vram_gb": round(float(mem.split()[0]) / 1024, 1) if mem else None,
                        "source": "nvidia-smi",
                    }
            except Exception:
                pass
    _gpu_cache = info
    return info


def _module_available(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def resolve_ai_mode() -> dict:
    """Resolve the *effective* AI mode per model family."""
    torch_ok = _module_available("torch")
    transformers_ok = _module_available("transformers")
    real_possible = torch_ok and transformers_ok
    requested = config.AI_MODE
    if requested == "demo":
        effective = "demo"
    elif requested == "strict":
        # STRICT: every model must be genuinely loaded or the application must
        # not serve at all. `real` still degrades to DEMO when a dependency is
        # missing, which is the right behaviour for a laptop but the wrong
        # behaviour for a demonstration or a production deployment: the system
        # keeps working while quietly answering with something weaker, and the
        # only sign is a small badge nobody reads. Strict removes that failure
        # mode by refusing to start instead.
        if not real_possible:
            raise RuntimeError(
                "AI_MODE=strict but the real models cannot run: "
                f"torch={'ok' if torch_ok else 'MISSING'}, "
                f"transformers={'ok' if transformers_ok else 'MISSING'}. "
                "Install them, or run with AI_MODE=demo to use the offline "
                "deterministic path deliberately.")
        effective = "real"
    elif requested == "real":
        effective = "real" if real_possible else "demo"
    else:  # auto
        effective = "real" if real_possible else "demo"
    return {
        "requested_mode": requested,
        "effective_mode": effective,
        "strict": requested == "strict",
        # Ask the classifier what it is rather than asserting it here. This line
        # read "BART-large-MNLI (zero-shot)" as a literal long after the backend
        # had moved to deberta-v3-large-zeroshot - the preflight reported the
        # truth and the API contradicted it, in a system whose whole claim is
        # that the badge shows what actually ran.
        "classification_backend": _classification_backend(effective),
        "vision_backend": "CLIP ViT-L/14 + BLIP-2" if effective == "real" else "MockVisionModel (DEMO inference)",
        "torch_installed": torch_ok,
        "transformers_installed": transformers_ok,
        "gpu": gpu_info(),
        # Offline-first remains true of the decision path: every engine has a
        # local fallback and no stage REQUIRES the network. It is no longer true
        # that nothing external is ever called, so the document reader reports
        # its own state instead of this claiming on its behalf.
        "offline_first": True,
        "external_api_dependency": False,
        "document_reader": document_reader_info(),
    }


def _classification_backend(effective: str) -> str:
    """Name the classifier, WITHOUT causing one to be loaded.

    This must never call ``get_classifier()``. The factory asks
    ``resolve_ai_mode()`` which backend to build, and this function is part of
    that answer - calling back into the factory makes the two mutually
    recursive. It did, and the resulting RecursionError surfaced disguised as
    "torch/transformers not installed", because the limit was hit inside the
    lazy-import machinery of an unrelated package.

    So: report the adapter already built if there is one, and otherwise the
    checkpoint that WOULD be loaded. Both are true statements that cost nothing.
    """
    if effective != "real":
        return "DeterministicClassifier (DEMO)"
    try:
        from .models.classification import factory
        clf = factory._classifier
        if clf is not None:
            name = getattr(clf, "name", None)
            checkpoint = getattr(clf, "checkpoint", None)
            if name and checkpoint and checkpoint not in name:
                return f"{name} ({checkpoint})"
            return name or checkpoint or "unknown classifier"
        from .models.classification.grounded import DEFAULT_CHECKPOINT
        import os
        return os.environ.get("CLASSIFIER_CHECKPOINT", DEFAULT_CHECKPOINT)
    except Exception as exc:                                   # pragma: no cover
        return f"unavailable: {type(exc).__name__}"


def _cache_stats() -> dict:
    try:
        from .ai import cache
        return cache.stats()
    except Exception:
        return {}


def document_reader_info() -> dict:
    """Which reader opens evidence documents, and whether it can be reached.

    Reports the key's presence only - a live probe on every /api/system call
    would put a network round trip in a health check. The pipeline records the
    reader that actually ran on each document.
    """
    from .ai import gemini
    configured = gemini.available()
    return {
        "primary": f"{gemini.model_name('documents')} (vision)" if configured else None,
        "models_by_stage": ({name: gemini.model_name(name)
                             for name in ("documents", "vision", "classification")}
                            if configured else {}),
        # What this process has actually spent. Cache hits are absent by
        # construction, so the gap between this and the number of documents
        # read is the cache doing its job.
        "requests_sent": gemini.usage(),
        "cache": _cache_stats(),
        "fallback": "RapidOCR + local field parsing",
        "mode": "real" if configured else "fallback",
        "external": configured,
        "note": ("Documents and photographs are read by a hosted vision model; "
                 "if the key is absent or the call fails, the local OCR path "
                 "runs instead and the stage is labelled accordingly."
                 if configured else
                 "No GEMINI_API_KEY configured; documents are read locally by "
                 "RapidOCR and typed by phrase matching."),
    }
