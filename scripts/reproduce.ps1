$ErrorActionPreference = "Stop"

Write-Host "==> [1/4] Verify dataset gate (Topic A)"
if (Test-Path "download_verified_datasets.py") {
    .\.venv\Scripts\python.exe download_verified_datasets.py verify --topik A
} else {
    Write-Host "Skip: download_verified_datasets.py not found in repo root."
}

Write-Host "==> [2/4] Generate seeded IQ frames"
.\.venv\Scripts\python.exe data\generate_seeded_iq.py

Write-Host "==> [3/4] Run baseline & relative-error tests"
.\.venv\Scripts\python.exe -m pytest -v -W ignore::pytest.PytestRemovedIn10Warning

Write-Host "==> [4/4] Git status check"
git status -s
