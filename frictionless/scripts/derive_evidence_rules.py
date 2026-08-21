#!/usr/bin/env python3
"""Derive the evidence matrix FROM the rulebook instead of hand-writing it.

`configuration/evidence_rules.yaml` was typed by a person. It covers 23 of the
36 taxonomy types, nothing states where any requirement came from, and where it
disagrees with the network's actual rules there is no way to tell.

The Merchant Regulations already specify this, per reason code, and separate the
two burdens explicitly:

    "Information provided with the Chargeback"           the card member's burden
    "Support required to request a Chargeback Reversal"  the merchant's burden

This extracts both, attaches the citation, and emits a PROPOSED matrix.

Why "proposed" and not "applied"
--------------------------------
Requirements decide whether a case can auto-resolve, so they must not change
because a regex behaved differently on a re-parse. Retrieval derives; a human
approves; the runtime reads static config. Same staging-then-promotion
discipline as the rule corpus itself. What changes is that every requirement
gains a citation - "we require this because [Table 5-14, p.49]" rather than
"because someone typed it".

    python scripts/derive_evidence_rules.py
"""
from __future__ import annotations

import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
SOURCE = ROOT / "corpus" / "rules" / "amex-merchant-regs-intl-2026-04.json"
OUT = ROOT / "configuration" / "evidence_rules_derived.yaml"

TABLE_RE = re.compile(
    r"Table\s+(\d+-\d+):\s*(?P<title>[^\n(]+?)\s*\(ISO\s*(?P<iso>\d{4})\s*/?\s*(?P<code>[A-Z]\d{2})?\)")
CM_HEADER = re.compile(r"Information\s+provided\s+with\s+the\s*\n?\s*Chargeback", re.I)
MR_HEADER = re.compile(r"Support\s+required\s+to\s+request\s+a\s*\n?\s*Chargeback\s+Reversal", re.I)
BULLET = re.compile(r"^\s*[••]\s*(.+?)(?=\n\s*[••]|\Z)", re.M | re.S)
NOISE = re.compile(r"(April 2026|Merchant Regulations|Chargebacks and Inquiries|^\d+$)", re.M)


def clean(s: str) -> str:
    s = NOISE.sub(" ", s)
    s = re.sub(r"\s*\n\s*", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;")
    return re.sub(r"\s*,?\s*(and|or)$", "", s, flags=re.I).strip()


def bullets(block: str, limit: int = 8) -> list[str]:
    out = []
    for m in BULLET.findall(block):
        c = clean(m)
        if 12 <= len(c) <= 320:
            out.append(c)
        if len(out) >= limit:
            break
    return out


def main() -> int:
    import yaml
    if not SOURCE.exists():
        print(f"corpus missing: {SOURCE}\nrun scripts/fetch_rules.py first")
        return 1
    doc = json.loads(SOURCE.read_text(encoding="utf-8"))
    text = doc["text"]

    tables = list(TABLE_RE.finditer(text))
    print(f"{len(tables)} reason-code tables found in {doc['title']}\n")

    derived: dict[str, dict] = {}
    for i, m in enumerate(tables):
        code = m.group("code")
        if not code:
            continue
        end = tables[i + 1].start() if i + 1 < len(tables) else min(len(text), m.end() + 4000)
        body = text[m.start():end]

        cm_m, mr_m = CM_HEADER.search(body), MR_HEADER.search(body)
        cm = bullets(body[cm_m.end():(mr_m.start() if mr_m else len(body))]) if cm_m else []
        mr = bullets(body[mr_m.end():]) if mr_m else []
        if not (cm or mr):
            continue
        page = doc["text"][:m.start()].count("\n\f\n") + 1
        prev = derived.get(code)
        if prev and len(prev["card_member_must_provide"]) + len(prev["merchant_must_provide"]) >= len(cm) + len(mr):
            continue
        derived[code] = {
            "reason_code": code,
            "iso": m.group("iso"),
            "title": clean(m.group("title")),
            "card_member_must_provide": cm,
            "merchant_must_provide": mr,
            "citation": f"{doc['title']}, Table {m.group(1)} (p. {page})",
            "source_url": doc.get("canonical_url"),
            "version_sha256": doc["sha256"],
            "effective_from": doc.get("effective_from"),
        }

    # ---- propose internal type -> Amex LETTER code -------------------------
    # The existing network_mapping.yaml maps internal types to ISO numeric
    # codes, and 17 of the 37 rows all map to 4553. That is too coarse to carry
    # an evidence standard: C31 (not as described) and C32 (damaged or
    # defective) are BOTH ISO 4553 but demand different evidence. The letter
    # codes in the rulebook are the finer-grained key, so this proposes a
    # mapping onto them by matching each taxonomy label and its curated keywords
    # against the reason-code titles.
    #
    # Word overlap, not embeddings: the result has to be reviewable line by line
    # by someone who does not trust the tool, and a shared-word count is
    # something they can check by eye.
    tax = yaml.safe_load((ROOT / "configuration" / "taxonomy.yaml").read_text())
    STOP = {"the", "and", "for", "not", "with", "from", "card", "member", "cardmember",
            "goods", "services", "transaction", "amount", "used", "received"}

    def words(s: str) -> set:
        return {w for w in re.findall(r"[a-z]{4,}", s.lower())} - STOP

    proposals = []
    for t in tax["types"]:
        label_w = words(t["label"]) | words(" ".join(t.get("keywords", [])[:6]))
        best, score = None, 0
        for code, d in derived.items():
            overlap = len(label_w & words(d["title"]))
            if overlap > score:
                best, score = code, overlap
        if best and score >= 1:
            derived[best].setdefault("internal_types", []).append(t["code"])
            proposals.append({"internal": t["code"], "label": t["label"],
                              "proposed_code": best, "matched_words": score,
                              "code_title": derived[best]["title"],
                              "confidence": "review" if score < 2 else "likely"})

    print(f"{'code':6}{'title':44}{'CM':>4}{'MR':>4}  proposed internal types")
    print("-" * 92)
    for code in sorted(derived):
        d = derived[code]
        d.setdefault("internal_types", [])
        print(f"{code:6}{d['title'][:42]:44}{len(d['card_member_must_provide']):>4}"
              f"{len(d['merchant_must_provide']):>4}  {', '.join(d['internal_types']) or '(none matched)'}")

    payload = {
        "_notice": (
            "DERIVED, NOT APPLIED. Extracted from the published Merchant Regulations by "
            "scripts/derive_evidence_rules.py. Requirements decide whether a case can "
            "auto-resolve, so this is a proposal for human review, not runtime config. "
            "Promote reviewed entries into evidence_rules.yaml, keeping the citation."),
        "source": doc["title"],
        "source_url": doc.get("canonical_url"),
        "version_sha256": doc["sha256"],
        "status": "staging",
        "reason_codes": [derived[c] for c in sorted(derived)],
        "_mapping_notice": (
            "network_mapping.yaml maps internal types to ISO numeric codes, where 17 types "
            "share 4553. Amex letter codes are finer-grained (C31 not-as-described and C32 "
            "damaged are both ISO 4553) and are the correct key for an evidence standard. "
            "These proposals are word-overlap matches for human review, not a replacement."),
        "proposed_internal_mapping": proposals,
    }
    OUT.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100),
                   encoding="utf-8")
    mapped = sum(1 for c in derived if derived[c].get("internal_types"))
    print(f"\n{len(derived)} reason codes with an itemised evidence standard "
          f"({mapped} mapped to internal types)")
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
