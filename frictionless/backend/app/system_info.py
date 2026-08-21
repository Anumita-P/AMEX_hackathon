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


def _retrieval_info() -> dict:
    """RAG availability. Reported, never assumed: an explanation without
    retrieval is still correct, just less richly cited."""
    try:
        from .rag.retriever import get_retriever

        return get_retriever().info()
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def resolve_ai_mode() -> dict:
    """Resolve the *effective* AI mode per model family."""
    torch_ok = _module_available("torch")
    transformers_ok = _module_available("transformers")
    real_possible = torch_ok and transformers_ok
    requested = config.AI_MODE
    if requested == "demo":
        effective = "demo"
    elif requested == "real":
        effective = "real" if real_possible else "demo"
    else:  # auto
        effective = "real" if real_possible else "demo"
    return {
        "requested_mode": requested,
        "effective_mode": effective,
        "classification_backend": "BART-large-MNLI (zero-shot)" if effective == "real" else "DeterministicClassifier (DEMO)",
        "vision_backend": "CLIP ViT-L/14 + BLIP VQA Base" if effective == "real" else "MockVisionModel (DEMO inference)",
        "vision_vram_estimate_gb": {"clip_vit_l14": 1.7, "blip_vqa_base": 1.5} if effective == "real" else {},
        "retrieval_backend": _retrieval_info(),
        "torch_installed": torch_ok,
        "transformers_installed": transformers_ok,
        "gpu": gpu_info(),
        "offline_first": True,
        "external_api_dependency": False,
    }
