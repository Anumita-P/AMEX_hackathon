#!/usr/bin/env python3
"""Fetch the rule corpus declared in configuration/rule_sources.yaml.

What this does and deliberately does not do
-------------------------------------------
* Fetches each published document, records the SHA-256 of the exact bytes
  retrieved and the time of retrieval, and extracts the text.
* Stores extracted text + provenance under ``corpus/rules/``. The original PDFs
  are NOT kept: they are publicly published but not ours to redistribute, and a
  hash plus a URL is enough for anyone to reproduce and verify the corpus.
* Never overwrites a previous version in place. A changed hash creates a new
  version, so a decision made last month can still be shown the text that was
  in force when it was made.
* Marks everything ``status: staging``. Nothing reaches the decision path until
  a human promotes it. Scraped text must not flow straight into a money
  decision.

Usage
-----
    python scripts/fetch_rules.py --list         # show the registry, fetch nothing
    python scripts/fetch_rules.py --check        # HEAD only: are the URLs alive?
    python scripts/fetch_rules.py                # fetch everything fetchable
    python scripts/fetch_rules.py --only amex-merchant-regs-intl-2026-04
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "corpus" / "rules"

UA = "Frictionless-Hackathon-Prototype/1.0 (rule corpus fetcher; contact: team)"


def _registry() -> dict:
    import yaml
    return yaml.safe_load((ROOT / "configuration" / "rule_sources.yaml").read_text())


def _fetchable(s: dict) -> bool:
    return bool(s.get("url"))


def cmd_list(reg: dict) -> int:
    print(f"{'id':34}{'kind':16}{'juris':7}{'authority':13}{'fetchable'}")
    print("-" * 82)
    for s in reg["sources"]:
        print(f"{s['id']:34}{s['kind']:16}{s['jurisdiction']:7}"
              f"{s['authority']:13}{'yes' if _fetchable(s) else 'no (local)'}")
    return 0


def cmd_check(reg: dict) -> int:
    import httpx
    ok = 0
    with httpx.Client(follow_redirects=True, timeout=30,
                      headers={"User-Agent": UA}) as c:
        for s in reg["sources"]:
            if not _fetchable(s):
                print(f"  skip  {s['id']}  (no URL - read from the database)")
                continue
            try:
                r = c.head(s["url"])
                if r.status_code >= 400:          # some CDNs refuse HEAD
                    r = c.get(s["url"], headers={"Range": "bytes=0-1023"})
                size = r.headers.get("content-length", "?")
                ctype = r.headers.get("content-type", "?").split(";")[0]
                good = r.status_code < 400
                ok += good
                print(f"  {'OK  ' if good else 'FAIL'}  {s['id']:34} "
                      f"{r.status_code}  {ctype:18} {size:>12} bytes")
            except Exception as exc:
                print(f"  FAIL  {s['id']:34} {type(exc).__name__}: {exc}")
    print(f"\n{ok} reachable")
    return 0


def _extract_pdf(raw: bytes) -> tuple[str, int]:
    import io
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n\f\n".join(pages), len(pages)     # \f marks a page boundary


def cmd_fetch(reg: dict, only: str | None) -> int:
    import httpx
    OUT.mkdir(parents=True, exist_ok=True)
    n_new = n_same = 0

    with httpx.Client(follow_redirects=True, timeout=120,
                      headers={"User-Agent": UA}) as c:
        for s in reg["sources"]:
            if only and s["id"] != only:
                continue
            if not _fetchable(s):
                print(f"  skip  {s['id']} (local source)")
                continue

            print(f"  GET   {s['id']} ...", end="", flush=True)
            try:
                r = c.get(s["url"])
                r.raise_for_status()
            except Exception as exc:
                print(f" FAILED  {type(exc).__name__}: {exc}")
                continue

            raw = r.content
            digest = hashlib.sha256(raw).hexdigest()
            dest = OUT / f"{s['id']}.json"

            if dest.exists():
                prev = json.loads(dest.read_text())
                if prev.get("sha256") == digest:
                    print(f" unchanged ({len(raw) // 1024} KB, {digest[:12]})")
                    n_same += 1
                    continue
                print(" CHANGED since last fetch -> new version")

            try:
                text, pages = _extract_pdf(raw)
            except Exception as exc:
                print(f" extract failed: {type(exc).__name__}: {exc}")
                continue

            doc = {
                "source_id": s["id"],
                "title": s["title"],
                "publisher": s["publisher"],
                "reference": s.get("reference"),
                "url": s["url"],
                "canonical_url": s.get("canonical_url") or s["url"],
                "kind": s["kind"],
                "network": s.get("network"),
                "jurisdiction": s["jurisdiction"],
                "authority": s["authority"],
                "effective_from": s.get("effective_from"),
                "effective_to": s.get("effective_to"),
                # provenance: everything needed to verify or reproduce
                "sha256": digest,
                "bytes": len(raw),
                "pages": pages,
                "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "status": "staging",     # never active without human promotion
                "text": text,
            }
            dest.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            chars = len(text)
            print(f" {len(raw) // 1024} KB, {pages} pages, {chars:,} chars, {digest[:12]}")
            if chars < 500 * pages / 10:
                print(f"        WARNING: only {chars:,} chars from {pages} pages - "
                      f"likely a scanned PDF needing OCR, not a text layer")
            n_new += 1

    print(f"\n{n_new} fetched/updated, {n_same} unchanged -> {OUT}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    reg = _registry()
    if args.list:
        return cmd_list(reg)
    if args.check:
        return cmd_check(reg)
    return cmd_fetch(reg, args.only)


if __name__ == "__main__":
    raise SystemExit(main())
