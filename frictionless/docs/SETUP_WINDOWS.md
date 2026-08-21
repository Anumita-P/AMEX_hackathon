# Windows Setup (ASUS TUF Gaming laptop, NVIDIA GPU)

Exact PowerShell commands, tested flow. Everything works **without** the GPU
parts — CUDA is an optional accelerator for real models.

## 1. Prerequisites

```powershell
# Python 3.11+ (winget)
winget install Python.Python.3.12
# Node.js LTS
winget install OpenJS.NodeJS.LTS

# verify (open a NEW terminal)
python --version        # 3.12.x
node --version          # v20+
npm --version
```

## 2. Get the project & Python environment

```powershell
cd C:\path\to\frictionless
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# if script execution is blocked:
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m pip install --upgrade pip
pip install -r requirements.txt

# optional but recommended: real spaCy preprocessing (sentence segmentation +
# entity extraction). Without it the app uses a built-in regex fallback.
python -m spacy download en_core_web_sm
```

### 2b. Receipt encryption key (MVP encryption-at-rest)

Encrypted receipt uploads require a Fernet key from the environment. Create a
local `.env` (git-ignored) from the template and paste a freshly generated key:

```powershell
copy .env.example .env
# generate a key and copy it into .env as EVIDENCE_ENCRYPTION_KEY=...
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

If the key is not set, the app still runs, but encrypted uploads are refused
with `503` (it never stores plaintext pretending to be encrypted). See
`docs/SECURITY.md`.

## 3. (Optional) GPU / CUDA for REAL models

```powershell
# check the GPU first
nvidia-smi

# CUDA build of PyTorch (CUDA 12.1 wheels; adjust to your driver)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expected: True NVIDIA GeForce RTX ...
```

Set real-model mode (optional; default `auto` detects and falls back safely):

```powershell
$env:AI_MODE = "real"      # or "demo" to force deterministic mode
```

## 4. Build the database (curated + 10,000 synthetic)

```powershell
python scripts\build_db.py --synthetic 10000
python scripts\validate_data.py        # -> validation\*.json|md (9/9 checks)
python scripts\run_evaluation.py       # -> evaluation\results.json
```

## 5. Frontend build

```powershell
cd frontend
npm install
npm run build        # emits to ..\backend\static (served by FastAPI)
cd ..
```

## 6. Start the product (one port, offline)

```powershell
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

Live demo entry point: **http://127.0.0.1:8000/demo** → pick a scenario →
**RUN AI RESOLUTION**.

## 7. Tests

```powershell
# backend suite (64 tests, incl. 12 security tests) — uses a temp DB, does not touch the demo DB
pytest tests -q

# full end-to-end against the running server
python scripts\run_e2e.py http://127.0.0.1:8000

# curated-case verification (prints all 8 outcomes)
$env:PIPELINE_FAST = "1"
python scripts\tune_cases.py
```

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `uvicorn: command not found` | activate the venv: `.\.venv\Scripts\Activate.ps1` |
| `Database not found` | run `python scripts\build_db.py --synthetic 10000` |
| Port 8000 busy | `--port 8010` and update the E2E URL arg |
| Blank page | rebuild frontend (`npm run build`); hard-refresh browser |
| `pip install torch` huge/slow | normal (~2.5 GB); use the cu121 index above |
| CUDA says False | update NVIDIA driver; match torch wheel to driver CUDA |
| Models downloading slowly in real mode | one-time HF download; afterwards cached in `%USERPROFILE%\.cache\huggingface` |
| Execution policy error | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

## Demo-day quick start (everything already built)

```powershell
cd C:\path\to\frictionless
.\scripts\start.ps1          # venv + backend + open http://127.0.0.1:8000/demo
```

One-shot helpers: `.\scripts\setup.ps1` (environment + DB + build) and
`.\scripts\verify.ps1` (tests + E2E + curated outcomes).
