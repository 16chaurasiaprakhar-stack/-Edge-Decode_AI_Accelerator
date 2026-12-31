# EdgeDecode — Windows Simulation Folder (`simulate/windows/`)

Run these scripts from the **repository root** (`EdgeDecode/`) in PowerShell.

## One-Command Master Runner
```powershell
# Run Steps 1 + 2 + 3 (Python golden model + Waveforms + Full RTL Regression)
.\simulate\windows\run_all.ps1

# Fast run: Steps 1 + 2 only (Python + Waveforms/PNGs)
.\simulate\windows\run_all.ps1 -Quick

# Also launch GTKWave GUI after Step 2
.\simulate\windows\run_all.ps1 -OpenGtkwave

# Also run Step 4 (requires Vivado 2025.2 installed)
.\simulate\windows\run_all.ps1 -WithVivado
```

## Individual Scripts (Which File Runs What & Which Software)

| Script | Software Used | What It Verifies & Outputs | Command |
| :--- | :--- | :--- | :--- |
| `01_golden_model.ps1` | Python 3, `pytest`, `numpy`, `matplotlib` | Runs `55` golden tests, `256/256` `exp_lut` ROM parity, regenerates `results\bytes_per_token.csv` & PNGs | `.\simulate\windows\01_golden_model.ps1` |
| `02_waveforms.ps1` | `iverilog 12.0`, `vvp`, `matplotlib`, GTKWave (opt.) | Simulates `decode_step` & `prefill_causal`, checks `0` errors, writes `demo\out\demo_*.vcd` & `demo\waveform_*.png` | `.\simulate\windows\02_waveforms.ps1` |
| `03_full_rtl_regression.ps1` | `iverilog 12.0`, `vvp`, Python | Runs `run_phase4.py` (`28/28` hex, `20/20` random seeds) + `tb_axis_wrapper_sv` | `.\simulate\windows\03_full_rtl_regression.ps1` |
| `04_vivado_sim_check.ps1` | Vivado `2025.2` (`xvlog`, `xelab`, `xsim`) | Independent commercial SV lint, elaboration & top-level sim | `.\simulate\windows\04_vivado_sim_check.ps1` |
| `run_all.ps1` | All of the above | Master script calling `01` → `02` → `03` (and optional `04`) with final summary | `.\simulate\windows\run_all.ps1` |
