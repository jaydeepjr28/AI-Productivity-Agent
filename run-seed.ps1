Set-Location $PSScriptRoot
$env:ACTIVITY_DB_PATH = "data/activity.db"
Write-Host "Starting backend with seed database ($env:ACTIVITY_DB_PATH)..."
uv run uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000 @args
