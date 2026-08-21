"""Structure-aware chunking for legal and network-rule documents.

Why not fixed-size chunks
-------------------------
Splitting legal text every N characters severs obligations from their
conditions ("...must credit the amount / unless the Merchant provides..."), and
destroys the citation path, which is the only thing that makes a quote
verifiable. Rule documents already carry their own hierarchy - numbered
sections, reason-code tables - so the chunker follows that instead.

Each chunk keeps:
  * ``citation``   human-readable and checkable ("Amex Merchant Regulations
                   International (April 2026) s 5.4"), never invented
  * ``section``    the numbering as printed
  * ``page``       page number, from form-feed markers the fetcher inserts
  * provenance     source id, canonical URL, sha256 of the fetched bytes
  * validity       effective_from / effective_to for point-in-time retrieval

Table-of-contents pages are dropped: they are dense with the same keywords as
the real sections and would otherwise dominate retrieval with page-number noise.
"""
from __future__ import annotations

import re

# "5.4  Disputed Charges" / "1.1 About the Merchant Regulations"
SECTION_RE = re.compile(r"^[ \t]*(\d+(?:\.\d+){0,3})[ \t]+([A-Z][^\n]{4,90})[ \t]*$", re.M)
# "Table 5-6: Credit not processed (ISO 4513 / C02)"
TABLE_RE = re.compile(r"^[ \t]*(Table\s+\d+-\d+):\s*([^\n]{4,120})$", re.M)
# dot leaders ". . . . .  45" are the signature of a contents page
TOC_LINE_RE = re.compile(r"(-\s*){6,}|(\.\s*){6,}")

MIN_CHARS = 200          # below this a chunk is a heading fragment, not content
MAX_CHARS = 2400         # above this, split on blank lines


def _pages(text: str) -> list[str]:
    return text.split("\n\f\n")


def _is_toc(page: str) -> bool:
    lines = [l for l in page.splitlines() if l.strip()]
    if not lines:
        return True
    leaders = sum(1 for l in lines if TOC_LINE_RE.search(l))
    return leaders >= max(3, len(lines) * 0.25)


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    out, buf = [], ""
    for para in re.split(r"\n\s*\n", text):
        if len(buf) + len(para) > MAX_CHARS and buf:
            out.append(buf.strip())
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf.strip():
        out.append(buf.strip())
    return out


def chunk_document(doc: dict) -> list[dict]:
    """Split one fetched document into cited chunks."""
    label = doc["title"]
    chunks: list[dict] = []

    for page_no, page in enumerate(_pages(doc["text"]), start=1):
        if _is_toc(page):
            continue

        # Anchor positions: numbered sections and named tables both start units.
        anchors = sorted(
            [(m.start(), m.group(1), m.group(2).strip()) for m in SECTION_RE.finditer(page)]
            + [(m.start(), m.group(1), m.group(2).strip()) for m in TABLE_RE.finditer(page)],
            key=lambda a: a[0])

        if not anchors:
            # No heading on this page: keep it as page-level context so nothing
            # is silently dropped, cited by page rather than by section.
            body = page.strip()
            if len(body) >= MIN_CHARS:
                anchors = [(0, None, None)]
            else:
                continue

        for i, (pos, number, heading) in enumerate(anchors):
            end = anchors[i + 1][0] if i + 1 < len(anchors) else len(page)
            body = page[pos:end].strip()
            if len(body) < MIN_CHARS:
                continue
            for part_no, part in enumerate(_split_long(body), start=1):
                citation = f"{label}"
                if number:
                    citation += f", {number}"
                    if heading:
                        citation += f" {heading}"
                citation += f" (p. {page_no})"
                chunks.append({
                    "chunk_id": f"{doc['source_id']}::p{page_no}::{number or 'body'}::{part_no}",
                    "source_id": doc["source_id"],
                    "publisher": doc["publisher"],
                    "citation": citation,
                    "section": number,
                    "heading": heading,
                    "page": page_no,
                    "text": part,
                    # provenance, carried on every chunk so a cited quote can
                    # always be traced back to exact bytes
                    "canonical_url": doc.get("canonical_url") or doc.get("url"),
                    "sha256": doc["sha256"],
                    "fetched_at": doc["fetched_at"],
                    "authority": doc["authority"],
                    "kind": doc["kind"],
                    "network": doc.get("network"),
                    "jurisdiction": doc["jurisdiction"],
                    "effective_from": doc.get("effective_from"),
                    "effective_to": doc.get("effective_to"),
                    "status": doc.get("status", "staging"),
                })
    return chunks
