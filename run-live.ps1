Set-Location $PSScriptRoot
$env:ACTIVITY_DB_PATH = "data/live.db"
Write-Host "Starting backend with live database ($env:ACTIVITY_DB_PATH)..."
uv run uvicorn backend.api:app --host 127.0.0.1 --port 8000 @args
