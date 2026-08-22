#!/usr/bin/env python3
"""One command that makes a fresh machine ready to run for real.

The problem
-----------
Source code lives in Git. Model weights, trained heads, the rule corpus and the
database do not - they are large, they change often, and Git handles binary
blobs badly, so they are git-ignored build outputs.

Clone the repository and you get every recipe and no cake. Worse, the
application is written to degrade gracefully, so it starts anyway and quietly
answers with stand-ins. Someone can demonstrate the product believing it is
running four real models when it is running one.

This script produces every missing artefact, then verifies them. Run it once
per machine. `--check` verifies without downloading, which is what a deployment
health probe should call.

    python scripts/prepare_models.py            # build everything missing
    python scripts/prepare_models.py --check    # verify only, exit 1 if not ready
"""
from __future__ import annotations

import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

HF_MODELS = [
    ("MoritzLaurer/deberta-v3-large-zeroshot-v2.0", "text classification"),
    ("openai/clip-vit-large-patch14", "image understanding, both vision stages"),
    ("Salesforce/blip-vqa-base", "fallback damage describer"),
]

ARTEFACTS = [
    ("data/amex_disputes.db", "demo database",
     [sys.executable, "scripts/build_db.py"]),
    ("corpus/rules", "rule corpus (Amex + RBI)",
     [sys.executable, "scripts/fetch_rules.py"]),
    ("data/rule_index/chunks.json", "rule retrieval index",
     [sys.executable, "scripts/build_rule_index.py", "--promote",
      "amex-merchant-regs-intl-2026-04", "amex-merchant-operating-guide",
      "rbi-md-cards-2022"]),
    ("backend/app/models/vision/artifacts/damage_head_unified.joblib",
     "trained damage head",
     [sys.executable, "scripts/build_unified_damage_model.py"]),
    ("backend/static/index.html", "frontend build",
     ["npm", "--prefix", "frontend", "run", "build"]),
]


def have(rel: str) -> bool:
    p = ROOT / rel
    return p.is_dir() and any(p.iterdir()) if p.suffix == "" else p.exists()


def check() -> int:
    print("Artefacts required to run for real:\n")
    missing = []
    for rel, what, cmd in ARTEFACTS:
        ok = have(rel)
        print(f"  [{'ok  ' if ok else 'MISS'}] {what:28} {rel}")
        if not ok:
            missing.append((rel, what, cmd))
    print("\nModel weights (cached in ~/.cache/huggingface):")
    try:
        from huggingface_hub import try_to_load_from_cache
        for repo, what in HF_MODELS:
            hit = try_to_load_from_cache(repo, "config.json")
            print(f"  [{'ok  ' if hit else 'MISS'}] {what:28} {repo}")
            if not hit:
                missing.append((repo, what, None))
    except Exception as exc:
        print(f"  could not inspect the cache: {exc}")
    if missing:
        print(f"\n{len(missing)} artefact(s) missing. Run without --check to build them.")
        return 1
    print("\nReady. AI_MODE=strict will start.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--skip-frontend", action="store_true",
                    help="skip the npm build (no Node on this machine)")
    args = ap.parse_args()
    if args.check:
        return check()

    print("Downloading model weights (first run only, ~5 GB)...")
    try:
        from huggingface_hub import snapshot_download
        for repo, what in HF_MODELS:
            print(f"  {repo} — {what}")
            snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.model",
                                                    "*.safetensors", "*.bin", "spm.model"])
    except Exception as exc:
        print(f"  weight download failed: {exc}")
        return 1

    for rel, what, cmd in ARTEFACTS:
        if have(rel):
            print(f"  [have] {what}")
            continue
        if cmd and cmd[0] == "npm" and args.skip_frontend:
            print(f"  [skip] {what} (--skip-frontend)")
            continue
        print(f"  [build] {what} ...", flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            print(f"     FAILED: {' '.join(str(c) for c in cmd)}")
            return 1

    print()
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
