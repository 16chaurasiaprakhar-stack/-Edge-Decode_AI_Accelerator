<#
.SYNOPSIS
    [3/4] Full Phase 4 RTL Regression & AXI-Stream Wrapper Simulation (Windows)
    Software: Icarus Verilog (iverilog/vvp) + Python (compare.py, run_phase4.py)
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot
try {
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  [STEP 3] Full Phase 4 RTL Regression & AXI-Stream Wrapper" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  Software : iverilog 12.0 + vvp + Python scripts/run_phase4.py"
    Write-Host "  Verifies : Unit TBs (mac, pe, systolic, requant, softmax), attention_top,"
    Write-Host "             28/28 hex checks, 20/20 random seeds (incl. int40 2^31 stress),"
    Write-Host "             cocotb port parity, and attention_axis_wrapper.sv (sim-only)."
    Write-Host "  How      : Bit-exact compare.py checks (0 mismatches, 0 X/Z states)."
    Write-Host "------------------------------------------------------------------"

    python scripts/run_phase4.py
    if ($LASTEXITCODE -ne 0) { throw "run_phase4.py failed" }

    New-Item -ItemType Directory -Force -Path "demo\out" | Out-Null
    & iverilog -g2012 -Wall -s tb_axis_wrapper_sv -o "demo/out/tb_axis_wrapper_sv.vvp" `
        rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv `
        rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv `
        rtl/tile_controller.sv rtl/attention_top.sv rtl/attention_axis_wrapper.sv `
        tb/sv/tb_axis_wrapper_sv.sv
    if ($LASTEXITCODE -ne 0) { throw "iverilog compile failed (tb_axis_wrapper_sv)" }
    & vvp "demo/out/tb_axis_wrapper_sv.vvp"
    if ($LASTEXITCODE -ne 0) { throw "vvp failed (tb_axis_wrapper_sv)" }

    Write-Host "`n[PASS] Step 3 Verified:" -ForegroundColor Green
    Write-Host "  - 6/6 SV TBs + 28/28 hex checks + 20/20 random seeds passed"
    Write-Host "  - AXI-Stream wrapper (tb_axis_wrapper_sv) passed (simulation-verified only)"
    Write-Host "  - Coverage saved: results\phase4_coverage.json"
}
finally {
    Pop-Location
}
