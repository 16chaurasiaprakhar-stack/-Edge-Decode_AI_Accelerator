<#
.SYNOPSIS
    Compiles and runs the EdgeDecode live RTL demo testbenches (decode_step & prefill_causal),
    verifies bit-exact PASS + cycle counts, and renders annotated waveform PNG summaries.

.PARAMETER OpenGtkwave
    If set, launches GTKWave on demo/out/demo_decode.vcd with demo/edge_decode.gtkw after simulation.

.PARAMETER UseXsim
    If set, runs simulation via Vivado xsim fallback instead of Icarus Verilog (iverilog/vvp).
#>
[CmdletBinding()]
param(
    [switch]$OpenGtkwave,
    [switch]$UseXsim
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutDir   = Join-Path $PSScriptRoot "out"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$RtlSources = @(
    "rtl/pkg_params.sv",
    "rtl/mac_unit.sv",
    "rtl/pe.sv",
    "rtl/systolic_array.sv",
    "rtl/sram_buffer.sv",
    "rtl/requant.sv",
    "rtl/softmax_unit.sv",
    "rtl/tile_controller.sv",
    "rtl/attention_top.sv"
)

$DemoTargets = @(
    @{
        Name    = "decode_step"
        Top     = "tb_demo_decode"
        TbFile  = "demo/tb_demo_decode.sv"
        VcdPath = "demo/out/demo_decode.vcd"
        Gtkw    = "demo/edge_decode.gtkw"
        PngPath = "demo/waveform_decode.png"
    },
    @{
        Name    = "prefill_causal"
        Top     = "tb_demo_prefill"
        TbFile  = "demo/tb_demo_prefill.sv"
        VcdPath = "demo/out/demo_prefill.vcd"
        Gtkw    = "demo/edge_prefill.gtkw"
        PngPath = "demo/waveform_prefill.png"
    }
)

Push-Location $RepoRoot
try {
    Write-Host "=== EdgeDecode RTL Demo Runner ===" -ForegroundColor Cyan
    Write-Host "Repo root: $RepoRoot"

    $SummaryRows = @()

    if ($UseXsim) {
        $VivadoBin = "C:\vivado\2025.2\Vivado\bin"
        $Xvlog = Join-Path $VivadoBin "xvlog.bat"
        $Xelab = Join-Path $VivadoBin "xelab.bat"
        $Xsim  = Join-Path $VivadoBin "xsim.bat"
        if (-not (Test-Path $Xsim)) {
            throw "Vivado xsim.bat not found at $Xsim"
        }

        foreach ($t in $DemoTargets) {
            Write-Host "`n[xsim] Compiling & simulating $($t.Name) ($($t.Top))..." -ForegroundColor Yellow
            $AllSrc = $RtlSources + @($t.TbFile)
            & $Xvlog -sv @AllSrc
            if ($LASTEXITCODE -ne 0) { throw "xvlog failed for $($t.Top)" }

            & $Xelab $t.Top -s "$($t.Top)_sim" -debug typical
            if ($LASTEXITCODE -ne 0) { throw "xelab failed for $($t.Top)" }

            $SimOut = & $Xsim "$($t.Top)_sim" -R 2>&1 | Out-String
            Write-Host $SimOut.Trim()
            if ($SimOut -notmatch "PASS_DEMO\s+$($t.Name)\s+cycles=(\d+)\s+errs=0") {
                throw "Verification failed for $($t.Name)"
            }
            $SummaryRows += [PSCustomObject]@{
                Case   = $t.Name
                Cycles = [int]$Matches[1]
                Status = "PASS (0 errs)"
                VCD    = $t.VcdPath
                PNG    = $t.PngPath
            }
        }
    } else {
        $Iverilog = Get-Command iverilog -ErrorAction SilentlyContinue
        $Vvp      = Get-Command vvp -ErrorAction SilentlyContinue
        if (-not $Iverilog -or -not $Vvp) {
            throw "iverilog/vvp not found on PATH. Re-run with -UseXsim to use Vivado xsim fallback."
        }

        foreach ($t in $DemoTargets) {
            $VvpPath = Join-Path $OutDir "$($t.Top).vvp"
            $AllSrc  = $RtlSources + @($t.TbFile)

            Write-Host "`n[iverilog] Compiling $($t.Top)..." -ForegroundColor Yellow
            $CompileOut = & iverilog -g2012 -Wall -s $t.Top -o $VvpPath @AllSrc 2>&1 | Out-String
            if ($LASTEXITCODE -ne 0) {
                throw "iverilog failed for $($t.Top):`n$CompileOut"
            }
            if ($CompileOut -match "(?i)\b(warning|sorry|error)\b") {
                throw "iverilog emitted warnings/errors for $($t.Top):`n$CompileOut"
            }

            Write-Host "[vvp] Running $($t.Top) -> $($t.VcdPath)..." -ForegroundColor Yellow
            $RunOut = & vvp $VvpPath "+VCD_PATH=$($t.VcdPath)" 2>&1 | Out-String
            if ($LASTEXITCODE -ne 0) {
                throw "vvp failed for $($t.Top):`n$RunOut"
            }
            Write-Host $RunOut.Trim()

            if ($RunOut -match "\b(FAIL|ERROR|FATAL|MISMATCH)\b") {
                throw "Simulation reported error in $($t.Top):`n$RunOut"
            }
            if ($RunOut -notmatch "PASS_DEMO\s+$($t.Name)\s+cycles=(\d+)\s+errs=0") {
                throw "Expected PASS_DEMO banner with errs=0 not found for $($t.Name)"
            }
            $Cyc = [int]$Matches[1]
            if (-not (Test-Path $t.VcdPath)) {
                throw "Expected VCD file missing: $($t.VcdPath)"
            }
            $SummaryRows += [PSCustomObject]@{
                Case   = $t.Name
                Cycles = $Cyc
                Status = "PASS (0 errs)"
                VCD    = $t.VcdPath
                PNG    = $t.PngPath
            }
        }
    }

    Write-Host "`n[python] Generating annotated waveform PNGs via demo/make_waveform_png.py..." -ForegroundColor Yellow
    $PngOut = & python "demo/make_waveform_png.py" 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        throw "make_waveform_png.py failed:`n$PngOut"
    }
    Write-Host $PngOut.Trim()

    foreach ($t in $DemoTargets) {
        if (-not (Test-Path $t.PngPath)) {
            throw "Expected PNG file missing: $($t.PngPath)"
        }
    }

    Write-Host "`n=== Demo Verification Summary ===" -ForegroundColor Green
    $SummaryRows | Format-Table -AutoSize

    $GtkwExe = "C:\iverilog\gtkwave\bin\gtkwave.exe"
    $GtkwAvailable = Test-Path $GtkwExe
    Write-Host "Waveform Artifacts:" -ForegroundColor Cyan
    Write-Host "  VCD (decode)  : $(Join-Path $RepoRoot 'demo\out\demo_decode.vcd')"
    Write-Host "  VCD (prefill) : $(Join-Path $RepoRoot 'demo\out\demo_prefill.vcd')"
    Write-Host "  PNG (decode)  : $(Join-Path $RepoRoot 'demo\waveform_decode.png')"
    Write-Host "  PNG (prefill) : $(Join-Path $RepoRoot 'demo\waveform_prefill.png')"
    Write-Host "  GTKWave saves : demo\edge_decode.gtkw , demo\edge_prefill.gtkw"

    Write-Host "`nHow to inspect interactively:" -ForegroundColor Cyan
    if ($GtkwAvailable) {
        Write-Host "  GTKWave (decode)  : & `"$GtkwExe`" demo\out\demo_decode.vcd demo\edge_decode.gtkw"
        Write-Host "  GTKWave (prefill) : & `"$GtkwExe`" demo\out\demo_prefill.vcd demo\edge_prefill.gtkw"
    } else {
        Write-Host "  GTKWave not found at $GtkwExe; inspect demo\waveform_decode.png and demo\waveform_prefill.png directly."
    }
    Write-Host "  Vivado xsim fallback: .\demo\run_demo.ps1 -UseXsim  (or open xsim GUI: C:\vivado\2025.2\Vivado\bin\xsim.bat -gui tb_demo_decode_sim)"

    if ($OpenGtkwave) {
        if (-not $GtkwAvailable) {
            throw "Cannot launch GTKWave: $GtkwExe not found."
        }
        Start-Process -FilePath $GtkwExe -ArgumentList @("demo\out\demo_decode.vcd", "demo\edge_decode.gtkw")
    }
} finally {
    Pop-Location
}
