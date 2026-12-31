# EdgeDecode — Linux Simulation & EDA Folder (`simulate/linux/`)

Run these scripts from the **repository root** (`EdgeDecode/`). Make them executable once after copying from Windows:
```bash
chmod +x simulate/linux/*.sh
```

## One-Command Master Runner
```bash
# Run Steps 1 + 2 + 3 (Python golden model + Waveforms + Full RTL Regression)
bash simulate/linux/run_all.sh

# Fast run: Steps 1 + 2 only (Python + Waveforms/PNGs)
bash simulate/linux/run_all.sh --quick

# Also open GTKWave GUI after Step 2
bash simulate/linux/run_all.sh --gtkwave

# Also run Step 4 (check_env + Yosys Sky130 + pre-layout OpenSTA)
bash simulate/linux/run_all.sh --with-eda
```

## Individual Scripts (Which File Runs What & Which Software)

| Script | Software Used | What It Verifies & Outputs | Command |
| :--- | :--- | :--- | :--- |
| `01_golden_model.sh` | Python 3, `pytest`, `numpy`, `matplotlib` | Runs `55` golden tests, `256/256` `exp_lut` ROM parity, regenerates `results/bytes_per_token.csv` & PNGs | `bash simulate/linux/01_golden_model.sh` |
| `02_waveforms.sh` | `iverilog`, `vvp`, `matplotlib`, GTKWave (opt.) | Simulates `decode_step` & `prefill_causal`, checks `0` errors, writes `demo/out/demo_*.vcd` & `demo/waveform_*.png` | `bash simulate/linux/02_waveforms.sh` |
| `03_full_rtl_regression.sh` | `iverilog`, `vvp`, Python 3 | Runs `run_phase4.py` (`28/28` hex, `20/20` random seeds) + `tb_axis_wrapper_sv` | `bash simulate/linux/03_full_rtl_regression.sh` |
| `04_eda_yosys_sta.sh` | `sv2v`, `yosys`, `sta` (OpenSTA), Sky130 PDK | Runs `check_env.sh`, Yosys Sky130 synthesis, and pre-layout OpenSTA (`N`: unbuffered fanout) | `bash simulate/linux/04_eda_yosys_sta.sh` |
| `run_all.sh` | All of the above | Master script calling `01` → `02` → `03` (and optional `04`) with terminal verification summary | `bash simulate/linux/run_all.sh` |
