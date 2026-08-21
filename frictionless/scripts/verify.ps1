# Run the full verification suite (Windows PowerShell), from the repository root.
$ErrorActionPreference = "Stop"

& .\.venv\Scripts\Activate.ps1

Write-Host "== Backend unit + API tests ==" -ForegroundColor Cyan
pytest tests -q

Write-Host "== End-to-end workflow (requires the server running on :8000) ==" -ForegroundColor Cyan
python scripts\run_e2e.py http://127.0.0.1:8000

Write-Host "== Curated case outcomes ==" -ForegroundColor Cyan
$env:PIPELINE_FAST = "1"
python scripts\tune_cases.py

Write-Host "All verification steps finished." -ForegroundColor Green
