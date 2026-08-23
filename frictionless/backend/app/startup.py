"""Startup preflight: prove the deployment is what it claims to be.

The problem this solves
-----------------------
Every layer of this system degrades gracefully. A missing model falls back to a
deterministic stand-in, a missing rule index falls back to the hand-written KB,
a missing damage head falls back to zero-shot prompting. On a developer laptop
that is exactly right - the application always runs.

For a demonstration or a production deployment it is exactly wrong. The system
keeps serving while quietly answering with something weaker, and the only
evidence is a small badge nobody reads. Someone can present a fully working
product and never know that three of its four models are stand-ins.

So: run every check up front, print what actually loaded, and under
AI_MODE=strict refuse to serve rather than serve something misrepresented.

Checks are ordered cheapest first, so a missing database is reported before
two gigabytes of model weights are loaded to discover the same thing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    critical: bool = True          # would a failure misrepresent the system?


@dataclass
class Preflight:
    checks: list = field(default_factory=list)
    mode: str = "unknown"

    @property
    def failures(self) -> list:
        return [c for c in self.checks if not c.ok and c.critical]

    @property
    def warnings(self) -> list:
        return [c for c in self.checks if not c.ok and not c.critical]

    def report(self) -> str:
        lines = [f"  AI_MODE = {self.mode}"]
        for c in self.checks:
            mark = "ok  " if c.ok else ("FAIL" if c.critical else "warn")
            lines.append(f"  [{mark}] {c.name:34} {c.detail}")
        return "\n".join(lines)


def run(strict: bool | None = None) -> Preflight:
    strict = config.AI_MODE == "strict" if strict is None else strict
    pf = Preflight(mode=config.AI_MODE)
    add = pf.checks.append

    # --- database -----------------------------------------------------------
    db_ok = config.DB_PATH.exists()
    add(Check("database", db_ok,
              str(config.DB_PATH) if db_ok else
              f"MISSING - run: python scripts/build_db.py"))

    # --- encryption ---------------------------------------------------------
    from .services import crypto
    enc = crypto.is_configured()
    add(Check("evidence encryption", enc,
              crypto.ALGORITHM_LABEL if enc else
              f"{crypto.KEY_ENV_VAR} not set - uploads will be refused",
              critical=False))

    # --- frontend -----------------------------------------------------------
    static = config.ROOT / "backend" / "static" / "index.html"
    add(Check("frontend build", static.exists(),
              "built" if static.exists() else
              "MISSING - run: cd frontend && npm run build", critical=False))

    # --- rule corpus --------------------------------------------------------
    try:
        from .rag.factory import rag_info
        r = rag_info()
        add(Check("rule retrieval", bool(r.get("available")),
                  f"{r.get('chunks_active', 0)} active passages from "
                  f"{', '.join(r.get('sources_active') or []) or 'no source'}"
                  if r.get("available") else
                  "NOT AVAILABLE - falling back to the hand-written rule KB. "
                  "Run scripts/fetch_rules.py then scripts/build_rule_index.py",
                  critical=strict))
    except Exception as exc:
        add(Check("rule retrieval", False, f"error: {exc}", critical=strict))

    if not (config.AI_MODE in ("demo",)):
        # --- classification ------------------------------------------------
        try:
            from .models.classification.factory import get_classifier
            clf = get_classifier()
            real = clf.mode == "real"
            add(Check("classification model", real,
                      f"{clf.name}" if real else
                      f"{clf.name} - DEMO STAND-IN, not the real model"))
        except Exception as exc:
            add(Check("classification model", False, f"failed to load: {exc}"))

        # --- vision ---------------------------------------------------------
        try:
            from .models.vision.factory import vision_info
            v = vision_info()
            for stage in ("A", "B"):
                st = v["stages"][stage]
                real = st["mode"] == "real"
                add(Check(f"vision stage {stage}", real,
                          f"{st['model']}" if real else
                          f"{st['model']} - DEMO STAND-IN, not the real model"))
        except Exception as exc:
            add(Check("vision models", False, f"failed to load: {exc}"))

        # --- trained damage head -------------------------------------------
        try:
            from .models.vision.calibrated_damage_model import CLEAN_HEAD, UNIFIED_HEAD
            have = UNIFIED_HEAD.exists() or CLEAN_HEAD.exists()
            add(Check("trained damage head", have,
                      (UNIFIED_HEAD.name if UNIFIED_HEAD.exists() else CLEAN_HEAD.name)
                      if have else
                      "MISSING - Stage B will use zero-shot prompting instead. "
                      "Run: python scripts/build_unified_damage_model.py",
                      critical=strict))
        except Exception as exc:
            add(Check("trained damage head", False, f"error: {exc}", critical=strict))

    # --- document reader ---------------------------------------------------
    # Not critical even under strict: the local OCR path still reads documents,
    # so a missing key degrades this stage rather than misrepresenting it. It is
    # reported either way, because "the model read it" and "a phrase table
    # guessed at it" are very different claims to be making about evidence.
    try:
        from .ai import gemini
        configured = gemini.available()
        stages = ", ".join(
            f"{name} {gemini.model_name(name)}" for name in ("documents", "vision",
                                                             "classification"))
        add(Check("document reader", configured,
                  stages if configured else
                  "GEMINI_API_KEY not set - falling back to RapidOCR + phrase "
                  "matching, which cannot type a photographed document reliably",
                  critical=False))
    except Exception as exc:
        add(Check("document reader", False, f"error: {exc}", critical=False))

    # --- deadline regime ---------------------------------------------------
    # A two-minute window is a demo setting that changes what the product does.
    # It is stated at startup so it can never be mistaken for the policy.
    try:
        from .engines import deadlines
        if deadlines.demo_windows():
            add(Check("deadline windows", True,
                      f"DEMO — card member {deadlines.card_member_seconds()}s, "
                      f"merchant {deadlines.merchant_seconds()}s "
                      f"(set DEMO_DEADLINES=0 for the 24h / retrieved windows)",
                      critical=False))
        else:
            add(Check("deadline windows", True,
                      f"card member {deadlines.CARD_MEMBER_HOURS}h (service policy), "
                      f"merchant retrieved per dispute", critical=False))
    except Exception as exc:
        add(Check("deadline windows", False, f"error: {exc}", critical=False))

    _publish(pf)
    return pf


def _publish(pf: Preflight) -> None:
    """Mirror preflight into Prometheus, so a silent downgrade is a line on a
    graph rather than something only visible in a startup log nobody reads."""
    try:
        from .observability import metrics
        for c in pf.checks:
            metrics.set_backend_state(c.name.replace(" ", "_"), c.ok)
    except Exception:
        pass


def enforce() -> Preflight:
    """Run preflight, print it, and stop the process if strict mode is violated."""
    pf = run()
    print("\nFrictionless preflight")
    print(pf.report())
    if pf.warnings:
        print(f"  {len(pf.warnings)} warning(s) - the app will run.")
    if config.AI_MODE == "strict" and pf.failures:
        names = ", ".join(c.name for c in pf.failures)
        raise RuntimeError(
            f"\n\nAI_MODE=strict and {len(pf.failures)} check(s) failed: {names}.\n"
            f"Refusing to start rather than serve a system that misrepresents "
            f"which models are running.\nFix the above, or use AI_MODE=real to "
            f"allow documented fallbacks.\n")
    print()
    return pf
