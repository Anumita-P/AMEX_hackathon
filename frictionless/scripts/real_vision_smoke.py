"""Real-model smoke test for the vision adapters (BLIP VQA Base + CLIP).

Downloads Salesforce/blip-vqa-base (and CLIP) once, then performs ONE real
inference each to prove the adapters instantiate and answer on this machine.
Reports the actual per-stage model/name/checkpoint/mode/device.

This is a manual smoke script, NOT a pytest test (it downloads ~1-2 GB of
weights), so it is excluded from the unit suite.

Usage:  python scripts/real_vision_smoke.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import torch

IMG = Path(__file__).resolve().parents[1] / "demo_assets" / "evidence_images"


def main() -> None:
    print("torch", torch.__version__, "| cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0),
              round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")

    results = {}

    # ---- Stage B: BLIP VQA Base (the replaced model) ----
    from app.models.vision.blip_vqa_model import BLIPVQADamageAssessmentModel
    vqa = BLIPVQADamageAssessmentModel()
    dmg = vqa.assess(str(IMG / "ev_laptop_damage.jpg"), "laptop")
    results["B"] = {"name": vqa.name, "checkpoint": vqa.checkpoint, "mode": vqa.mode,
                    "device": vqa.device}
    print("\n[Stage B] BLIP VQA Base loaded on", vqa.device)
    print("  damaged:", dmg.damaged, "| severity:", dmg.severity, "| consistent:", dmg.product_consistent)
    print("  answers:", {k: v for k, v in dmg.answers.items()})

    # ---- Stage A: CLIP ----
    from app.models.vision.clip_model import CLIPVisionModel
    clip = CLIPVisionModel()
    ver = clip.verify_product(str(IMG / "ev_laptop_damage.jpg"),
                              str(IMG / "ev_laptop_listing.jpg"),
                              "Laptop Pro X 14-inch ultrabook, space grey")
    results["A"] = {"name": clip.name, "checkpoint": clip.checkpoint, "mode": clip.mode,
                    "device": clip.device}
    print("\n[Stage A] CLIP loaded on", clip.device)
    print("  match:", ver.match, "| similarity:", ver.similarity)

    print("\n=== per-stage REAL/DEMO (actual) ===")
    for stg in ("A", "B"):
        r = results[stg]
        print(f"Stage {stg}: model={r['name']} checkpoint={r['checkpoint']} "
              f"mode={r['mode']} device={r['device']}")
    print("\nREAL INFERENCE OK")


if __name__ == "__main__":
    main()
