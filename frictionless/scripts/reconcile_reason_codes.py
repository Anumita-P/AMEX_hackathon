#!/usr/bin/env python3
"""Check the hand-written rule KB against the primary Amex source.

`configuration/rules_kb.yaml` was written by hand, eight sentences, with no
source. The fetched Merchant Regulations contain the authoritative reason-code
table. This compares one against the other and prints what disagrees, with the
citation and version hash for each finding.

    python scripts/reconcile_reason_codes.py

Exit code 1 if any discrepancy is found, so it can gate a build.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

# "Table 5-14: Goods/Services damaged or defective (ISO 4553 / C32)"
# "Table 5-7: Credit not processed (ISO 4513) / Goods/Services returned ... (C04)"
TABLE_RE = re.compile(
    r"Table\s+\d+-\d+:\s*(?P<title>[^\n(]+?)\s*\((?:ISO\s*(?P<iso>\d{4}))?\s*/?\s*"
    r"(?P<code>[A-Z]\d{2})?\)|"
    r"Table\s+\d+-\d+:\s*(?P<title2>[^\n]+?)\s*\(ISO\s*(?P<iso2>\d{4})\)\s*/\s*"
    r"(?P<title3>[^\n(]+?)\s*\((?P<code2>[A-Z]\d{2})\)")


def official_codes() -> dict:
    """Extract {code: {title, iso, citation}} from the fetched Amex regs."""
    src = ROOT / "corpus" / "rules" / "amex-merchant-regs-intl-2026-04.json"
    if not src.exists():
        print("corpus missing - run scripts/fetch_rules.py first")
        raise SystemExit(2)
    doc = json.loads(src.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for m in TABLE_RE.finditer(doc["text"]):
        code = m.group("code") or m.group("code2")
        if not code:
            continue
        title = (m.group("title3") or m.group("title") or m.group("title2") or "").strip()
        iso = m.group("iso") or m.group("iso2")
        if code not in out and title:
            out[code] = {"title": title, "iso": iso,
                         "citation": f"{doc['title']} (Table, ISO {iso or '-'} / {code})",
                         "sha256": doc["sha256"], "url": doc.get("canonical_url")}
    return out


def main() -> int:
    import yaml
    official = official_codes()
    kb = yaml.safe_load((ROOT / "configuration" / "rules_kb.yaml").read_text())["rules"]

    print(f"Primary source: American Express Merchant Regulations - International, "
          f"April 2026\nExtracted {len(official)} reason codes.\n")
    print("CAVEAT ON EXTRACTION: the parser recognises the two table-title formats\n"
          "used in this edition and finds ~14 codes; published summaries of the Amex\n"
          "scheme list around 34. So a 'NOT FOUND' below means 'not extracted by this\n"
          "parser', which is weaker evidence than a 'MISMATCH', where both the claimed\n"
          "and the official meaning were read from the document. Treat NOT FOUND as\n"
          "'needs manual verification against the PDF', not as proof of absence.\n")
    print(f"{'code':7}{'official meaning':58}{'ISO'}")
    print("-" * 72)
    for c in sorted(official):
        print(f"{c:7}{official[c]['title'][:56]:58}{official[c]['iso'] or '-'}")

    print("\n\nHand-written KB vs primary source")
    print("=" * 72)
    findings = []
    for r in kb:
        rid = r["id"]
        if not rid.startswith("AMEX-"):
            continue
        code = rid.split("-", 1)[1]
        claimed = r["title"]
        if code not in official:
            findings.append((rid, claimed, None,
                             "code does not appear in the official reason-code table"))
            print(f"\n  {rid:12} claimed: {claimed}")
            print(f"  {'':12} NOT FOUND in the official table")
            continue
        actual = official[code]["title"]
        # loose match: do the two titles share meaningful words?
        cw = {w for w in re.findall(r"[a-z]{4,}", claimed.lower())}
        aw = {w for w in re.findall(r"[a-z]{4,}", actual.lower())}
        agrees = bool(cw & aw)
        # Synonym bridges: the KB uses retail/legal phrasing where the rulebook
        # uses its own ("merchandise" ~ "goods", "condition on arrival" ~
        # "damaged or defective"). Without these the checker flags wording
        # differences as substantive errors.
        SYN = [({"merchandise", "goods"}, {"goods", "merchandise"}),
               ({"condition", "arrival", "damaged"}, {"damaged", "defective"}),
               ({"described", "description"}, {"described", "description"})]
        if not agrees:
            agrees = any((a & cw) and (b & aw) for a, b in SYN)
        print(f"\n  {rid:12} claimed: {claimed}")
        print(f"  {'':12} actual : {actual}  (ISO {official[code]['iso'] or '-'})")
        print(f"  {'':12} {'consistent' if agrees else 'MISMATCH'}")
        if not agrees:
            findings.append((rid, claimed, actual, "meaning does not match the official code"))

    # which official code SHOULD each claimed meaning map to?
    print("\n\nSuggested corrections")
    print("=" * 72)
    for rid, claimed, actual, why in findings:
        cw = {w for w in re.findall(r"[a-z]{4,}", claimed.lower())}
        best, score = None, 0
        for c, meta in official.items():
            aw = {w for w in re.findall(r"[a-z]{4,}", meta["title"].lower())}
            overlap = len(cw & aw)
            if overlap > score:
                best, score = c, overlap
        if best:
            print(f"  {rid:12} '{claimed}'")
            print(f"  {'':12} -> looks like {best}: {official[best]['title']} "
                  f"(ISO {official[best]['iso'] or '-'})")
        else:
            print(f"  {rid:12} '{claimed}' -> no close match; verify manually")

    src = next(iter(official.values()), None)
    if src:
        print(f"\nSource: {src['url']}\nVersion sha256: {src['sha256']}")
    print(f"\n{len(findings)} discrepancies found.")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
