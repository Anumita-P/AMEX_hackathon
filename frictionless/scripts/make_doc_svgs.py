#!/usr/bin/env python3
"""Generate realistic-but-clearly-synthetic document evidence previews (SVG).

Every document carries a "SYNTHETIC DOCUMENT - DEMO ONLY" watermark and uses
obviously synthetic IDs. No real PII, card numbers or financial data.
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "demo_assets" / "evidence_documents"
OUT.mkdir(parents=True, exist_ok=True)

NAVY, BLUE, GRAY, LIGHT = "#0e1a2f", "#2563eb", "#5b6472", "#f4f6fa"
CYAN = "#0e7490"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def document(title: str, merchant: str, doc_id: str, date: str,
             rows: list[tuple[str, str]], body: str | None = None,
             stamp: str | None = None, accent: str = BLUE) -> str:
    rows_svg = ""
    y = 330
    for label, value in rows:
        rows_svg += f"""
    <text x="70" y="{y}" font-size="16" fill="{GRAY}">{esc(label)}</text>
    <text x="330" y="{y}" font-size="16" font-weight="600" fill="{NAVY}">{esc(value)}</text>
    <line x1="70" y1="{y + 14}" x2="730" y2="{y + 14}" stroke="#e3e8f0" stroke-width="1"/>"
"""
        y += 46
    body_svg = ""
    if body:
        lines = [body[i:i + 82] for i in range(0, len(body), 82)]
        by = y + 20
        for ln in lines[:8]:
            body_svg += f'<text x="70" y="{by}" font-size="15" fill="#334155">{esc(ln)}</text>\n'
            by += 26
        y = by
    stamp_svg = ""
    if stamp:
        stamp_svg = f"""
    <g transform="rotate(-8 400 {y + 60})">
      <rect x="230" y="{y + 30}" width="340" height="58" rx="8" fill="none" stroke="{CYAN}" stroke-width="2.5" opacity="0.85"/>
      <text x="400" y="{y + 66}" font-size="20" font-weight="700" fill="{CYAN}" text-anchor="middle" letter-spacing="2">{esc(stamp)}</text>
    </g>"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="1040" viewBox="0 0 800 1040" font-family="Segoe UI, Arial, sans-serif">
  <rect width="800" height="1040" fill="#ffffff"/>
  <rect width="800" height="120" fill="{NAVY}"/>
  <circle cx="86" cy="60" r="26" fill="{accent}"/>
  <text x="86" y="67" font-size="20" font-weight="700" fill="#ffffff" text-anchor="middle">{esc(merchant[:2])}</text>
  <text x="130" y="52" font-size="22" font-weight="700" fill="#ffffff">{esc(merchant)}</text>
  <text x="130" y="78" font-size="13" fill="#9fb0c8">SYNTHETIC DEMO DOCUMENT - NOT A REAL RECORD</text>
  <text x="730" y="52" font-size="14" fill="#9fb0c8" text-anchor="end">{esc(doc_id)}</text>
  <text x="730" y="74" font-size="14" fill="#9fb0c8" text-anchor="end">{esc(date)}</text>
  <text x="70" y="175" font-size="30" font-weight="700" fill="{NAVY}">{esc(title)}</text>
  <rect x="70" y="192" width="72" height="5" rx="2" fill="{accent}"/>
  <rect x="50" y="230" width="700" height="{max(len(rows) * 46 + 60, 120)}" rx="10" fill="{LIGHT}" stroke="#e3e8f0"/>
  {rows_svg}
  {body_svg}
  {stamp_svg}
  <text x="400" y="985" font-size="13" fill="#94a3b8" text-anchor="middle">Generated for the Frictionless hackathon prototype. All data synthetic. No real PII or card data.</text>
  <text x="400" y="1008" font-size="12" fill="#cbd5e1" text-anchor="middle">Frictionless - evidence-first dispute resolution</text>
</svg>"""


DOCS = {
    "doc_return_policy.svg": document(
        "Return Policy Excerpt", "ElectroMart", "POL-EM-2026-014", "Effective 01 Apr 2026",
        [("Policy", "Damaged-on-arrival returns"), ("Window", "7 days from delivery"),
         ("Remedy", "Full refund to original payment method"), ("Condition", "Item & accessories returned as received"),
         ("Claim basis", "Photographic evidence of damage accepted")],
        body="Where a customer reports damage on arrival, ElectroMart honours a full refund when photographic evidence is provided within the return window, unless pre-shipment inspection evidence demonstrates the item left the warehouse damaged-free.",
        stamp="SUPPORTS CLAIM"),
    "doc_return_policy_soundmax.svg": document(
        "Return Policy Excerpt", "SoundMax Audio", "POL-SM-2026-007", "Effective 12 Feb 2026",
        [("Policy", "Wrong-item deliveries"), ("Window", "10 days from delivery"),
         ("Remedy", "Exchange or full refund"), ("Proof", "SKU label photograph sufficient"),
         ("Costs", "Return shipping borne by SoundMax")],
        body="If the delivered model differs from the ordered SKU, SoundMax issues an exchange or full refund on production of the packaging label. Fulfilment errors are corrected at no cost to the customer.",
        stamp="SUPPORTS CLAIM", accent=CYAN),
    "doc_shipping_record.svg": document(
        "Shipping Record", "UrbanKart", "SHIP-SS-441020-SYN", "02 Aug 2026",
        [("Order", "UK-88213 (Aurora Bluetooth Speaker)"), ("Carrier", "SwiftShip"),
         ("Tracking No.", "SS-441020-SYN"), ("Dispatched", "31 Jul 2026, 09:12 IST"),
         ("Delivered", "02 Aug 2026, 11:37 IST"), ("Delivery point", "Registered address - Mumbai 400001"),
         ("Proof attached", "Delivery scan + GPS + signature")],
        body="Carrier confirmation: parcel delivered to the address registered on the order. Geo-tag within 12 metres of the registered address; delivery photograph and signature captured at handover.",
        stamp="DELIVERY CONFIRMED"),
    "doc_refund_confirmation.svg": document(
        "Refund Confirmation", "Aurora Home Decor", "RF-77120", "18 Jul 2026",
        [("Original order", "AH-30981 (Ceramic Table Lamp - Teal)"), ("Refund amount", "INR 12,750.00"),
         ("Refund reference", "RF-77120"), ("Method", "Original card (credit)"),
         ("Status at issue", "Initiated - settlement pending"), ("Expected window", "7-10 business days")],
        body="Aurora Home Decor confirms the refund for the returned item was initiated to the original payment method on 18 Jul 2026. Settlement confirmation / ARN to follow from the acquirer.",
        stamp="REFUND INITIATED", accent=CYAN),
    "doc_catalogue.svg": document(
        "Catalogue Excerpt", "SoundMax Audio", "CAT-SM-Q3-2026", "Q3 2026",
        [("SKU SMS-PRO-ANC", "SoundMax Pro ANC - premium noise-cancelling, INR 21,999"),
         ("SKU SMS-LT-BLK", "SoundMax Lite - basic on-ear, INR 3,499"),
         ("SKU SMS-SP-2", "SoundMax Sport 2 - sports earbuds, INR 5,999")],
        body="Catalogue confirms SMS-PRO-ANC and SMS-LT-BLK are distinct products with different price points and feature sets.",
        stamp="VERIFIED"),
    "doc_booking_confirmation.svg": document(
        "Booking Confirmation", "Grand Orchid Hotel", "BK-GO-55214", "25 Jul 2026",
        [("Guest (synthetic)", "A. RAO"), ("Package", "Weekend Stay Package (2N)"),
         ("Check-in", "08 Aug 2026, 14:00"), ("Check-out", "10 Aug 2026, 11:00"),
         ("Amount paid", "INR 34,000.00"), ("Cancellation terms", "Free up to 48h before check-in")],
        body="Booking confirmed and prepaid. Per hotel records no check-in was recorded for this reservation; the guest account of a prior phone reschedule request is not reflected in the property management system.",
        stamp="RECORDS CONFLICT"),
    "doc_merchant_response_hotel.svg": document(
        "Merchant Response", "Grand Orchid Hotel", "MR-GO-1120", "11 Aug 2026",
        [("Reservation", "BK-GO-55214"), ("Stance", "No-show recorded"),
         ("Check-in log", "No entry for 08 Aug 2026"), ("Requested outcome", "Dispute declined")],
        body="The hotel states the guest did not arrive and no cancellation was logged. The guest asserts a phone call was made two days before arrival. No call recording or system log has been produced by either party.",
        stamp="RESPONSE RECEIVED", accent=CYAN),
    "doc_email_thread.svg": document(
        "Communication History", "Both parties", "COMM-ADT-001", "05-11 Aug 2026",
        [("05 Aug, guest", "Requesting to move my weekend stay to next month."),
         ("05 Aug, hotel", "Please call the front desk to confirm availability."),
         ("09 Aug, hotel", "You were marked no-show; cancellation terms apply."),
         ("10 Aug, guest", "I called on 06 Aug as asked - this is not fair.")],
        body="The written accounts conflict: the guest references a phone call that is not logged; the hotel references policy without producing a call record.",
        stamp="ACCOUNTS CONFLICT"),
    "doc_qc_checklist.svg": document(
        "Packaging & QC Checklist", "OakCraft Studio", "QC-OC-2207", "26 Jul 2026",
        [("Item", "Handcrafted Oak Writing Desk (OC-WD-OAK)"),
         ("Surface inspection", "Passed - no visible defects noted"),
         ("Finish check", "Natural variation recorded, within tolerance"),
         ("Packaging", "Corner protectors + double-wall carton"),
         ("Inspector", "QC-2 (synthetic ID)")],
        body="Pre-shipment checklist records the desk passing inspection. Checklist notes natural wood variation is expected and excluded from the damage warranty.",
        stamp="QC PASSED (PRE-SHIPMENT)"),
    "doc_invoice.svg": document(
        "Tax Invoice", "ElectroMart", "INV-EM-99281-SYN", "28 Jul 2026",
        [("Bill to (synthetic)", "R. SHARMA"), ("Item", "Laptop Pro X (14-inch) - ELM-LPX-14-GRY"),
         ("Qty", "1"), ("Amount", "INR 75,000.00"), ("Payment", "Card ending 0000 (synthetic)"),
         ("Auth code", "AUTH-771201")],
        body="Synthetic tax invoice generated for the prototype demo. Card numbers are masked by design.",
        stamp="PAID"),
    "doc_settlement_report.svg": document(
        "Settlement Status Report", "Network (synthetic)", "STL-77120", "07 Aug 2026",
        [("Refund reference", "RF-77120"), ("Status", "INITIATED - NOT SETTLED"),
         ("ARN", "Not yet issued"), ("Last update", "07 Aug 2026, 04:00 UTC")],
        body="The credit was initiated by the merchant's acquirer but no settlement record has posted. An acquisition reference number (ARN) has not been issued.",
        stamp="PENDING SETTLEMENT", accent=CYAN),
}


def main() -> None:
    for name, svg in DOCS.items():
        (OUT / name).write_text(svg, encoding="utf-8")
    print(f"wrote {len(DOCS)} synthetic documents to {OUT}")


if __name__ == "__main__":
    main()
