#!/usr/bin/env python3
"""How far does document extraction hold up as the photograph gets worse?

The document pipeline has only ever been tested on the demo SVGs, which carry a
perfect text layer: extraction confidence 1.0, every character exact. Real
evidence is a phone photograph of a creased receipt, at an angle, in kitchen
light. Reporting "document understanding works" on the basis of clean SVG text
would be the same mistake as reporting vision accuracy on AI-generated images.

So: synthesise receipts whose field values we KNOW, degrade them the way a phone
photograph is degraded, and measure which fields survive. Generating rather than
collecting is deliberate - the ground truth has to be exact for the measurement
to mean anything.

Degradation ladder, roughly matching how people actually photograph receipts:
  clean     a flat scan
  light     slight tilt, mild blur, high-quality JPEG
  moderate  visible tilt, softer focus, dimmer, compression artefacts
  heavy     strong tilt, poor focus, low light, sensor noise, hard compression

    python scripts/ocr_pressure_test.py
"""
from __future__ import annotations

import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "evaluation" / "ocr_pressure"

FONTS = ["/System/Library/Fonts/Supplemental/Courier New.ttf",
         "/System/Library/Fonts/Menlo.ttc",
         "/System/Library/Fonts/Supplemental/Arial.ttf"]

LEVELS = {
    "clean":    dict(rotate=0.0, blur=0.0, quality=95, brightness=1.0, noise=0),
    "light":    dict(rotate=1.5, blur=0.6, quality=85, brightness=0.95, noise=3),
    "moderate": dict(rotate=4.0, blur=1.2, quality=60, brightness=0.80, noise=8),
    "heavy":    dict(rotate=9.0, blur=2.2, quality=35, brightness=0.62, noise=16),
}


def make_receipt(truth: dict, font_path: str):
    from PIL import Image, ImageDraw, ImageFont
    W, H = 900, 1180
    img = Image.new("RGB", (W, H), (252, 251, 248))
    d = ImageDraw.Draw(img)
    try:
        big = ImageFont.truetype(font_path, 34)
        mid = ImageFont.truetype(font_path, 26)
    except Exception:
        big = mid = ImageFont.load_default()
    y = 60
    d.text((60, y), truth["merchant"], font=big, fill=(20, 20, 20)); y += 60
    d.line([(60, y), (W - 60, y)], fill=(120, 120, 120), width=2); y += 30
    for label, key in (("Tax Invoice", None), ("Invoice No", "invoice_no"),
                       ("Date", "date"), ("Item", "item"), ("SKU", "sku"),
                       ("Qty", "qty"), ("Amount", "amount_str"),
                       ("Auth code", "auth_code"), ("Payment", "payment")):
        if key is None:
            d.text((60, y), label, font=big, fill=(20, 20, 20)); y += 56
            continue
        d.text((60, y), f"{label}", font=mid, fill=(90, 90, 90))
        d.text((360, y), str(truth[key]), font=mid, fill=(15, 15, 15)); y += 46
    y += 20
    d.line([(60, y), (W - 60, y)], fill=(120, 120, 120), width=2); y += 30
    d.text((60, y), "PAID", font=big, fill=(20, 110, 60))
    return img


def degrade(img, cfg, rng):
    from PIL import Image, ImageEnhance, ImageFilter
    import io
    if cfg["rotate"]:
        img = img.rotate(rng.uniform(-cfg["rotate"], cfg["rotate"]),
                         resample=Image.BICUBIC, expand=True, fillcolor=(240, 238, 234))
    if cfg["blur"]:
        img = img.filter(ImageFilter.GaussianBlur(cfg["blur"]))
    if cfg["brightness"] != 1.0:
        img = ImageEnhance.Brightness(img).enhance(cfg["brightness"])
    if cfg["noise"]:
        px = img.load()
        w, h = img.size
        for _ in range((w * h) // 40):
            x, y = rng.randrange(w), rng.randrange(h)
            n = rng.randint(-cfg["noise"] * 4, cfg["noise"] * 4)
            r, g, b = px[x, y]
            px[x, y] = (max(0, min(255, r + n)), max(0, min(255, g + n)), max(0, min(255, b + n)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=cfg["quality"])
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> int:
    from app.ocr.extract import extract
    from app.ocr.fields import parse

    font = next((f for f in FONTS if Path(f).exists()), None)
    if font is None:
        print("no usable system font found"); return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    cases = []
    for i in range(12):
        amt = rng.choice([75000, 12750, 4200, 189900, 32499])
        cases.append({
            "merchant": rng.choice(["ElectroMart", "UrbanKart", "SoundMax Audio", "OakCraft Studio"]),
            "invoice_no": f"INV-{rng.randint(10000,99999)}",
            "date": "28 Jul 2026", "item": "Laptop Pro X 14-inch",
            "sku": f"ELM-{rng.choice(['LPX','SMS','OAK'])}-{rng.randint(10,99)}-GRY",
            "qty": 1, "amount": float(amt), "amount_str": f"INR {amt:,.2f}",
            "auth_code": f"AUTH-{rng.randint(100000,999999)}",
            "payment": "Card ending 0000",
        })

    results = {lvl: {"amount": [0, 0], "auth_code": [0, 0], "sku": [0, 0],
                     "any_text": [0, 0]} for lvl in LEVELS}

    for level, cfg in LEVELS.items():
        print(f"  {level:9} ...", end="", flush=True)
        for i, truth in enumerate(cases):
            img = degrade(make_receipt(truth, font), cfg, rng)
            path = OUT / f"{level}_{i:02d}.jpg"
            img.save(path, quality=cfg["quality"])
            f = parse(extract(path).text)
            for field, ok in (
                ("amount", any(abs(a - truth["amount"]) < 0.01 for a in f.amounts)),
                ("auth_code", truth["auth_code"].upper() in [a.upper() for a in f.auth_codes]),
                ("sku", truth["sku"].upper() in [s.upper() for s in f.skus]),
                ("any_text", bool(f.amounts or f.auth_codes or f.skus)),
            ):
                results[level][field][1] += 1
                results[level][field][0] += int(ok)
        r = results[level]
        print(f" amount {r['amount'][0]}/{r['amount'][1]}  auth {r['auth_code'][0]}/{r['auth_code'][1]}"
              f"  sku {r['sku'][0]}/{r['sku'][1]}")

    print(f"\n{'degradation':12}{'amount':>10}{'auth code':>12}{'SKU':>10}{'any field':>12}")
    print("-" * 58)
    for level in LEVELS:
        r = results[level]
        pct = lambda k: f"{100*r[k][0]/max(1,r[k][1]):.0f}%"
        print(f"{level:12}{pct('amount'):>10}{pct('auth_code'):>12}{pct('sku'):>10}{pct('any_text'):>12}")

    (ROOT / "evaluation" / "ocr_pressure_report.json").write_text(json.dumps({
        "n_receipts": len(cases), "levels": LEVELS,
        "results": {l: {k: {"correct": v[0], "n": v[1]} for k, v in r.items()}
                    for l, r in results.items()},
        "note": ("Synthesised receipts with known field values, degraded to mimic phone "
                 "photographs. Measures the OCR path, which the demo SVGs never exercised "
                 "because they carry a perfect text layer."),
    }, indent=2))
    print(f"\nimages: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
