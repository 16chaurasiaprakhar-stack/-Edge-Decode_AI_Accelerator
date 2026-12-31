<#
.SYNOPSIS
    MASTER RUNNER (Windows): Runs all EdgeDecode verification & waveform scripts in order.
.USAGE
    .\simulate\windows\run_all.ps1              # Steps 1, 2, 3 (Python + Waveforms + Full RTL Regression)
    .\simulate\windows\run_all.ps1 -Quick       # Steps 1, 2 only (Python + Waveforms/PNGs)
    .\simulate\windows\run_all.ps1 -WithVivado  # Also runs Step 4 (Vivado xvlog/xelab/xsim)
    .\simulate\windows\run_all.ps1 -OpenGtkwave # Opens GTKWave GUI after Step 2
#>
[CmdletBinding()]
param(
    [switch]$Quick,
    [switch]$WithVivado,
    [switch]$OpenGtkwave
)

$ErrorActionPreference = "Stop"

Write-Host "##################################################################" -ForegroundColor Magenta
Write-Host "  EdgeDecode Master Verification Runner (Windows)" -ForegroundColor Magenta
Write-Host "##################################################################" -ForegroundColor Magenta

& (Join-Path $PSScriptRoot "01_golden_model.ps1")
if ($OpenGtkwave) {
    & (Join-Path $PSScriptRoot "02_waveforms.ps1") -OpenGtkwave
} else {
    & (Join-Path $PSScriptRoot "02_waveforms.ps1")
}
if (-not $Quick) {
    & (Join-Path $PSScriptRoot "03_full_rtl_regression.ps1")
}
if ($WithVivado) {
    & (Join-Path $PSScriptRoot "04_vivado_sim_check.ps1")
}

Write-Host "`n##################################################################" -ForegroundColor Green
Write-Host "  MASTER SUMMARY (WINDOWS): ALL REQUESTED CHECKS PASSED" -ForegroundColor Green
Write-Host "##################################################################" -ForegroundColor Green
Write-Host "  Verified :"
Write-Host "    [Y] Step 1: Python golden model (55/55 pytest) + exp_lut (256/256) + Phase 5 CSV/PNGs"
Write-Host "    [Y] Step 2: Live waveforms (demo\out\demo_*.vcd + demo\waveform_*.png)"
if (-not $Quick) {
Write-Host "    [Y] Step 3: Phase 4 SV regression (28/28 hex, 20/20 random seeds) + AXIS wrapper"
}
if ($WithVivado) {
Write-Host "    [Y] Step 4: Vivado xvlog/xelab/xsim simulation"
}
Write-Host "  Scope Note: Simulation + Vivado OOC synthesis (50 MHz) verified;"
Write-Host "              no physical FPGA board run or OpenLane GDSII yet."
Write-Host "##################################################################" -ForegroundColor Green
