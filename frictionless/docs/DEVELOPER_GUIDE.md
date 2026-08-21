# Frictionless — Developer Guide (Part 6)

Setup, configuration, running, testing, troubleshooting. Windows-first (ASUS TUF / NVIDIA),
but identical flow on Linux/macOS.

---

## Section 27 — Configuration

| Variable | Purpose | Default | Required | Example |
|---|---|---|---|---|
| `AI_MODE` | `auto` / `real` / `demo` model selection | `auto` | no | `demo` |
| `DISPUTE_DB` | SQLite path | `data/amex_disputes.db` | no | `data/demo.db` |
| `STAGE_DELAY` | SSE pacing seconds/stage | `0.85` | no | `0.5` |
| `PIPELINE_FAST` | `1` = zero pacing (tests) | `0` | no | `1` |
| `EVIDENCE_ENCRYPTION_KEY` | Fernet key for encrypted uploads | unset | for uploads only | (generate, keep secret) |

`config.py` also caches the YAML configs (`configuration/*.yaml`): taxonomy, network mapping,
evidence rules, decision thresholds/weights, rules KB. `.env` is loaded with
`setdefault` semantics (real env vars win). **Never commit `.env`** — see `.env.example`.

Decision thresholds (`configuration/decision.yaml`): AUTO_APPROVE ≥ 0.40; RME 0.20–0.40;
ESCALATE −0.25–0.20; REPRESENT −0.70–−0.25; AUTO_DENY ≤ −0.70. Classification gate 0.65.

---

## Section 28 — Installation & Setup (Windows PowerShell)

```powershell
winget install Python.Python.3.12
winget install OpenJS.NodeJS.LTS
# new terminal
cd C:\path\to\frictionless
py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm        # optional; regex fallback otherwise

# encryption key (local only)
copy .env.example .env
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
# paste the key into .env as EVIDENCE_ENCRYPTION_KEY=...

# database + validation
python scripts\build_db.py --synthetic 10000
python scripts\validate_data.py
python scripts\run_evaluation.py

# frontend
cd frontend ; npm install ; npm run build ; cd ..

# backend
cd backend ; uvicorn app.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

Optional GPU/real models: `pip install torch --index-url https://download.pytorch.org/whl/cu121`,
`pip install transformers`, then `$env:AI_MODE="real"`.

**Common errors:** `uvicorn: command not found` → activate venv; `Database not found` →
run build_db; blank page → rebuild frontend + hard refresh; encryption 503 → key not set.

---

## Section 29 — Running the System

* **Quick start:** `pip install -r requirements.txt` → `python scripts\build_db.py --synthetic 10000`
  → `cd frontend; npm i; npm run build` → `cd backend; uvicorn app.main:app --port 8000`.
* **Demo setup:** open `/demo`, pick a scenario, click RUN AI RESOLUTION.
  Helper: `scripts\start.ps1`, one-shot `scripts\setup.ps1`, verifier `scripts\verify.ps1`.
* **AI Real Mode:** install torch+transformers; first run downloads BART-MNLI / CLIP / BLIP VQA Base
  (cached in `%USERPROFILE%\.cache\huggingface`); UI badge flips to REAL MODE.
* **AI Demo Mode:** default; deterministic inference, fully offline, labelled in the UI.
* **GPU Mode:** `system_info.gpu_info()` probes `torch.cuda` then `nvidia-smi`; results appear
  only in the system drawer and `/api/system` — never in primary UI.

---

## Testing (see also Part 1 §24)

```powershell
pytest tests -q                                   # 64 unit/integration/security tests
python scripts\run_e2e.py http://127.0.0.1:8000   # live E2E (intake→…→override→audit)
$env:PIPELINE_FAST="1"; python scripts\tune_cases.py   # prints all curated outcomes
```

Security tests to know: role isolation, cross-merchant/card-member IDOR (uniform 404),
merchant/cardmember report scoping, PII masking, Fernet key from env, upload refusal without
key, encrypted round-trip + cross-merchant download 404, pipeline regression.
