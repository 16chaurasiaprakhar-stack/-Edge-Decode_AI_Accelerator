<#
.SYNOPSIS
    [4/4 Optional] Xilinx Vivado RTL Lint & xsim Simulation Check (Windows)
    Software: Xilinx Vivado 2025.2 (xvlog.bat, xelab.bat, xsim.bat)
#>
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$VivadoBin = "C:\vivado\2025.2\Vivado\bin"
Push-Location $RepoRoot
try {
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  [STEP 4] Xilinx Vivado xvlog Lint & xsim Simulation" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  Software : Vivado 2025.2 (xvlog -sv, xelab, xsim)"
    Write-Host "  Verifies : Independent commercial SV elaboration & simulation parity."
    Write-Host "  How      : Compiles all 9 RTL + tb_attention_top_sv and runs xsim."
    Write-Host "------------------------------------------------------------------"

    if (-not (Test-Path "$VivadoBin\xsim.bat")) {
        throw "Vivado not found at $VivadoBin. Skip Step 4 if Vivado is not installed."
    }

    $Rtl = @(
        "rtl/pkg_params.sv","rtl/mac_unit.sv","rtl/pe.sv","rtl/systolic_array.sv",
        "rtl/sram_buffer.sv","rtl/requant.sv","rtl/softmax_unit.sv",
        "rtl/tile_controller.sv","rtl/attention_top.sv"
    )
    & "$VivadoBin\xvlog.bat" -sv @Rtl "tb/sv/tb_attention_top_sv.sv"
    if ($LASTEXITCODE -ne 0) { throw "xvlog failed" }
    & "$VivadoBin\xelab.bat" tb_attention_top_sv -s tb_top_vivado_sim -debug typical
    if ($LASTEXITCODE -ne 0) { throw "xelab failed" }
    & "$VivadoBin\xsim.bat" tb_top_vivado_sim -R
    if ($LASTEXITCODE -ne 0) { throw "xsim failed" }

    Write-Host "`n[PASS] Step 4 Verified (Vivado xvlog/xelab/xsim passed, 0 errors)." -ForegroundColor Green
}
finally {
    Pop-Location
}
