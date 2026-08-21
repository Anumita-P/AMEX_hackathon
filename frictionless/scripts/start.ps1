# Start the Frictionless product on http://127.0.0.1:8000 (Windows PowerShell).
# Run from the repository root after .\scripts\setup.ps1
$ErrorActionPreference = "Stop"

& .\.venv\Scripts\Activate.ps1
Set-Location backend
Write-Host "Frictionless -> http://127.0.0.1:8000  (demo: /demo)" -ForegroundColor Cyan
uvicorn app.main:app --host 127.0.0.1 --port 8000
