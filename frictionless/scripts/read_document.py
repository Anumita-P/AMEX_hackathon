#!/usr/bin/env python3
"""Show exactly what the pipeline reads out of a document, before you upload it.

Generating a realistic-looking invoice is easy; generating one whose fields the
parser can actually anchor on is the part that goes wrong. This prints the
extraction method, the confidence, every field found, which of them came from a
printed label (only those may ever assert a contradiction), and how they compare
against a real transaction in the database.

    python scripts/read_document.py ~/Downloads/qc_record.png
    python scripts/read_document.py ~/Downloads/invoice.pdf --txn T-BUY-1001-0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--txn", default=None,
                    help="transaction id to check the document against")
    args = ap.parse_args()

    from app import config, db
    from app.ocr import extract as ocr_extract
    from app.ocr import fields as ocr_fields
    from app.ocr import verify as ocr_verify

    p = Path(args.path).expanduser()
    if not p.exists():
        print(f"no such file: {p}")
        return 1

    ex = ocr_extract.extract(p)
    print(f"\nfile        {p.name}")
    print(f"method      {ex.method}     confidence {ex.confidence:.2f}     "
          f"{len(ex.text)} characters")
    if ex.method == "none":
        print("\nNothing could be read from this file. If it is a PDF it has no text "
              "layer and no page rendered; if it is an image it may be too small.")
        return 1
    if ex.confidence < ocr_verify.MIN_OCR_CONFIDENCE:
        print(f"            BELOW the {ocr_verify.MIN_OCR_CONFIDENCE} confidence gate — "
              f"the engine will refuse to assert match or mismatch from this")

    f = ocr_fields.parse(ex.text)
    print("\nfields found")
    for k, v in vars(f).items():
        if k == "anchored" or v in (None, "", [], {}, False):
            continue
        print(f"  {k:26} {v}")
    print(f"  {'label-anchored':26} {sorted(f.anchored) or 'NONE'}"
          f"{'' if f.anchored else '   <- nothing can assert a MISMATCH'}")
    if not f.is_synthetic_watermarked:
        print(f"  {'synthetic watermark':26} MISSING — add "
              f"'SYNTHETIC DEMO DOCUMENT' so this is never mistaken for a real record")

    if args.txn:
        conn = db.connect(str(config.DB_PATH))
        txn = db.q1(conn, "SELECT * FROM transactions WHERE id=?", (args.txn,))
        if not txn:
            print(f"\nunknown transaction {args.txn}")
            return 1
        prod = db.q1(conn, "SELECT * FROM products WHERE id=?", (txn["product_id"],))
        ship = db.q1(conn, "SELECT * FROM shipments WHERE transaction_id=?", (args.txn,))
        v = ocr_verify.verify(f, txn, prod, ship, ex.confidence)
        print(f"\nagainst {args.txn}  ({txn['amount_inr']:,.0f} INR, {txn['auth_code']})")
        for c in v.checks:
            print(f"  {c.name:14} {c.result.upper():10} {c.detail[:58]}")
        print(f"  corroboration  {v.corroboration:+.2f}")
        conn.close()

    print("\nfirst 400 characters as the parser sees them:")
    print("  " + " ".join(ex.text.split())[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
