<#
.SYNOPSIS
    [2/4] Live RTL Waveform Simulation & Snapshot Rendering (Windows)
    Software: Icarus Verilog (iverilog/vvp) + Python matplotlib (+ optional GTKWave)
#>
[CmdletBinding()]
param([switch]$OpenGtkwave)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot
try {
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  [STEP 2] Live RTL Waveforms (decode_step & prefill_causal)" -ForegroundColor Cyan
    Write-Host "==================================================================" -ForegroundColor Cyan
    Write-Host "  Software : iverilog 12.0 + vvp + Python matplotlib + GTKWave (optional)"
    Write-Host "  Verifies : Full 9-module attention_top RTL under DMA backpressure,"
    Write-Host "             ping-pong SRAM overlap (LOAD_KV 81 -> 1 cycle), and golden match."
    Write-Host "  How      : Self-checking SV testbenches compare RTL O_int8/m/l/O_fp vs .hex."
    Write-Host "------------------------------------------------------------------"

    New-Item -ItemType Directory -Force -Path "demo\out" | Out-Null
    $RtlSrcs = @(
        "rtl/pkg_params.sv", "rtl/mac_unit.sv", "rtl/pe.sv", "rtl/systolic_array.sv",
        "rtl/sram_buffer.sv", "rtl/requant.sv", "rtl/softmax_unit.sv",
        "rtl/tile_controller.sv", "rtl/attention_top.sv"
    )

    & iverilog -g2012 -Wall -s tb_demo_decode -o "demo/out/tb_demo_decode.vvp" @RtlSrcs "demo/tb_demo_decode.sv"
    if ($LASTEXITCODE -ne 0) { throw "iverilog compile failed (tb_demo_decode)" }
    & vvp "demo/out/tb_demo_decode.vvp"
    if ($LASTEXITCODE -ne 0) { throw "vvp failed (tb_demo_decode)" }

    & iverilog -g2012 -Wall -s tb_demo_prefill -o "demo/out/tb_demo_prefill.vvp" @RtlSrcs "demo/tb_demo_prefill.sv"
    if ($LASTEXITCODE -ne 0) { throw "iverilog compile failed (tb_demo_prefill)" }
    & vvp "demo/out/tb_demo_prefill.vvp"
    if ($LASTEXITCODE -ne 0) { throw "vvp failed (tb_demo_prefill)" }

    python demo/make_waveform_png.py
    if ($LASTEXITCODE -ne 0) { throw "make_waveform_png.py failed" }

    if ($OpenGtkwave) {
        $Gtkw = "C:\iverilog\gtkwave\bin\gtkwave.exe"
        if (Test-Path $Gtkw) {
            Start-Process $Gtkw -ArgumentList "demo\out\demo_decode.vcd", "demo\edge_decode.gtkw"
        } else {
            Write-Warning "gtkwave.exe not found at $Gtkw; view demo\waveform_decode.png instead."
        }
    }

    Write-Host "`n[PASS] Step 2 Verified:" -ForegroundColor Green
    Write-Host "  - decode_step & prefill_causal passed with 0 errors"
    Write-Host "  - VCDs: demo\out\demo_decode.vcd, demo\out\demo_prefill.vcd"
    Write-Host "  - PNGs: demo\waveform_decode.png, demo\waveform_prefill.png"
}
finally {
    Pop-Location
}
