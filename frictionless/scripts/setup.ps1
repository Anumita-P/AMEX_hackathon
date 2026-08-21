# One-shot environment setup for the Frictionless prototype (Windows PowerShell).
# Run from the repository root:  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"

Write-Host "== Python virtual environment ==" -ForegroundColor Cyan
py -3.12 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "== Optional: spaCy model (real NLP preprocessing) ==" -ForegroundColor Cyan
python -m spacy download en_core_web_sm

Write-Host "== Frontend dependencies + production build ==" -ForegroundColor Cyan
Push-Location frontend
npm install
npm run build
Pop-Location

Write-Host "== Database (8 curated + 10,000 synthetic disputes) ==" -ForegroundColor Cyan
python scripts\build_db.py --synthetic 10000
python scripts\validate_data.py

Write-Host ""
Write-Host "Setup complete. Start the product with: .\scripts\start.ps1" -ForegroundColor Green
