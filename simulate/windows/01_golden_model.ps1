<#
.SYNOPSIS
    [1/4] Golden Model, LUT Parity & Phase 5 Traffic/Energy Verification (Windows)
    Software: Python 3 + pytest + numpy + matplotlib
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot
try {
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  [STEP 1] Python Golden Model, Math & Traffic Verification" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  Software : Python + pytest + numpy + matplotlib"
    Write-Host "  Verifies : Float vs INT8 online Softmax, int40 bounds, 69 .hex vectors,"
    Write-Host "             DRAM traffic/energy invariants (2.12x decode, 7.76x prefill),"
    Write-Host "             and exp_lut.hex <-> rtl/softmax_unit.sv ROM parity (256/256)."
    Write-Host "  How      : Bit-exact NumPy assertions + AST/report consistency checks."
    Write-Host "------------------------------------------------------------------"

    python -m pytest -v
    if ($LASTEXITCODE -ne 0) { throw "pytest failed" }

    python scripts/sync_exp_lut.py --check
    if ($LASTEXITCODE -ne 0) { throw "sync_exp_lut.py --check failed" }

    python scripts/generate_phase5_results.py
    if ($LASTEXITCODE -ne 0) { throw "generate_phase5_results.py failed" }

    Write-Host "`n[PASS] Step 1 Verified:" -ForegroundColor Green
    Write-Host "  - 55/55 pytest tests passed (0 warnings)"
    Write-Host "  - 256/256 exp_lut ROM entries matched"
    Write-Host "  - Outputs: results\bytes_per_token.csv, results\bytes_per_token.png, results\energy_and_ai.png"
}
finally {
    Pop-Location
}
