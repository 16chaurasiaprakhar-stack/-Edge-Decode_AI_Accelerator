# EdgeDecode Simulation & Proof Runners (`simulate/`)

This folder separates automated one-command verification scripts by OS:

- **[`simulate/windows/`](windows/README.md)** — PowerShell scripts (`.ps1`) for Windows PCs (Python, `iverilog`/`vvp`, GTKWave, optional Vivado `xsim`).
- **[`simulate/linux/`](linux/README.md)** — Bash scripts (`.sh`) for Linux / WSL / macOS (Python, `iverilog`/`vvp`, GTKWave, optional `sv2v` + Yosys Sky130 + OpenSTA).

## Quickest Single Commands (From Repo Root `EdgeDecode/`)

- **Windows:** `.\simulate\windows\run_all.ps1` *(or `-Quick` for Python + Waveforms only)*
- **Linux:** `bash simulate/linux/run_all.sh` *(or `--quick`, or `--with-eda` for Yosys + OpenSTA)*
