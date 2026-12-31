# EdgeDecode — Command Sheet (`RUN_COMMAND.md`)

> **Quick Status Banner (read before running):**
> - **Verified live on Windows:** `pytest` (`55/55`), `sync_exp_lut.py --check` (`256/256`), `run_phase4.py` (SV + `20/20` random seeds + `28/28` hex checks), `demo/run_demo.ps1` (VCD + PNG waveforms), `cocotb 2.1.0` (`6/6` on Icarus), `Vivado 2025.2` `xvlog/xelab` & **out-of-context (OOC) synthesis only** (`50 MHz` closes `WNS +3.697 ns`; `100 MHz` open `WNS -6.303 ns`; **no full place-and-route, no bitstream, no board run**).
> - **Verified live on Linux:** `Yosys 0.64+26` Sky130 synthesis (`764,489` cells, `8,397,044.68 um2`, `167,936` `edfxtp_1` FFs, `0` latches from `proc` pass; caveats apply), `sv2v` Verilog equivalence (`0` mismatches).
> - **NOT green yet (`N`):** `OpenSTA` (ran, **no valid timing**—unbuffered pre-layout fanout), `Verilator` (`30` lint warnings; `6/6` cocotb C++ builds fail on `INT8_MIN`/`INT8_MAX`), and `OpenLane` RTL-to-GDSII (not executed).
> - **Constraint file note:** There is **no `.xdc` file in the repo yet** (only `.sdc` files for Sky130 OpenSTA/OpenLane). A ready-to-use `.xdc` template is provided in Section 4.

---

## 1. Windows vs. Linux — What Runs Where

Run all commands from the **repository root** (`EdgeDecode/`).

| Task / Tool | Windows PC | Linux (Lab / WSL2) | Current Repo Status |
| :--- | :---: | :---: | :--- |
| Python golden model & tests (`pytest`) | Yes | Yes | **`Y`** (`55/55` passed) |
| `exp_lut` ROM parity (`sync_exp_lut.py`) | Yes | Yes | **`Y`** (`256/256` match) |
| Native SV sim (`iverilog 12.0` + `vvp`) | Yes | Yes | **`Y`** (`0` errors, `0` warnings, `20/20` random seeds) |
| Visual waveforms (`demo/run_demo.ps1` / PNG) | Yes (`.ps1`) | Yes (manual `iverilog` + `.py`) | **`Y`** (`demo/waveform_*.png`) |
| GTKWave GUI (`.vcd` + `.gtkw`) | Yes | Yes | **`Y`** (installed at `C:\iverilog\gtkwave\bin\gtkwave.exe`) |
| `cocotb` on Icarus (`SIM=icarus`) | Yes | Yes (`sed` `clean::` fix) | **`Y`** (`6/6` passed) |
| Traffic/energy CSV & plots (`matplotlib`) | Yes | Yes | **`Y`** (`42` rows, `2` PNGs) |
| Vivado `xvlog` / `xelab` / `xsim` | Yes (`2025.2`) | Yes (if installed) | **`Y`** (`0` errors, `0` warnings) |
| Vivado OOC synthesis (`50 MHz` / `100 MHz`) | Yes (`2025.2`) | Yes (if installed) | **`Y`** (`OOC only`, `50 MHz` closes) |
| Vivado full P&R + `.xdc` + bitstream | Yes (needs `.xdc` + board) | Yes (if installed) | **`N`** (no `.xdc` / no board yet) |
| `sv2v` (SV → Verilog-2005 converter) | Rarely installed | **Yes** | **`Y`** (`0` mismatches vs. golden) |
| `Yosys` Sky130 synthesis (`synth_sky130.ys`) | Not installed | **Yes** | **`Y` (w/ caveats)** (`764,489` cells, FFs for SRAM) |
| `OpenSTA` timing (`run_opensta.tcl`) | Not installed | **Yes** | **`N`** (ran, invalid unbuffered timing) |
| `OpenROAD` buffered timing | Not installed | **Yes** (saved plan Option B) | **`N`** (not run yet) |
| `OpenLane 1` Sky130 RTL-to-GDSII | Not installed | **Yes** (saved plan Option D) | **`N`** (not run yet) |
| `Verilator` lint & `cocotb SIM=verilator` | Not installed | **Yes** | **`N`** (`INT8_MIN`/`INT8_MAX` collision) |

---

## 2. Windows Commands (PowerShell — Core Verification)

```powershell
# Go to the repository root
Set-Location path\to\EdgeDecode

# 1. Python golden model, quantization, traffic, Phase 4 & Phase 5 tests (expect: 55 passed)
python -m pytest -v

# 2. Check exp_lut.hex <-> rtl/softmax_unit.sv ROM parity (expect: 256/256 OK)
python scripts/sync_exp_lut.py --check

# 3. Full Phase 4 RTL verification (SV unit + top + 28 hex checks + 20 random seeds + cocotb AST audit)
python scripts/run_phase4.py

# 4. Run only the 20 randomized seeds
python scripts/run_phase4.py --only-random

# 5. Regenerate Phase 5 traffic/energy CSV and PNG plots
python scripts/generate_phase5_results.py

# 6. Compare any two golden/RTL hex files manually (example: 8-bit signed)
python scripts/compare.py model/vectors/decode_step/golden_out.hex path/to/rtl_out.hex --bits 8 --signed

# 7. Simulate the AXI-Stream + CSR wrapper standalone (simulation-verified only)
iverilog -g2012 -Wall -s tb_axis_wrapper_sv -o tb/sim_build/tb_axis_wrapper_sv.vvp `
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv `
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv `
  rtl/tile_controller.sv rtl/attention_top.sv rtl/attention_axis_wrapper.sv `
  tb/sv/tb_axis_wrapper_sv.sv
vvp tb/sim_build/tb_axis_wrapper_sv.vvp
```

---

## 3. Waveforms & GTKWave Commands (`.vcd`, `.gtkw`, PNGs)

### Windows (One-Command Demo + GTKWave)
```powershell
# Run decode_step & prefill_causal, verify golden hex, dump VCDs, render PNGs
.\demo\run_demo.ps1

# Same, AND automatically open GTKWave GUI on decode_step
.\demo\run_demo.ps1 -OpenGtkwave

# Same, using Vivado xsim instead of Icarus Verilog
.\demo\run_demo.ps1 -UseXsim

# Open saved GTKWave views directly (without re-simulating)
& "C:\iverilog\gtkwave\bin\gtkwave.exe" demo\out\demo_decode.vcd demo\edge_decode.gtkw
& "C:\iverilog\gtkwave\bin\gtkwave.exe" demo\out\demo_prefill.vcd demo\edge_prefill.gtkw

# Re-render annotated waveform PNGs only from existing VCDs
python demo/make_waveform_png.py
```

### Linux (Manual VCD Dump + GTKWave)
```bash
mkdir -p demo/out
iverilog -g2012 -Wall -s tb_demo_decode -o demo/out/tb_demo_decode.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_decode.sv
vvp demo/out/tb_demo_decode.vvp

iverilog -g2012 -Wall -s tb_demo_prefill -o demo/out/tb_demo_prefill.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_prefill.sv
vvp demo/out/tb_demo_prefill.vvp

# Open GTKWave (needs X11 / GUI) or render headless PNGs
gtkwave demo/out/demo_decode.vcd demo/edge_decode.gtkw &
gtkwave demo/out/demo_prefill.vcd demo/edge_prefill.gtkw &
python3 demo/make_waveform_png.py
```

**What to point out in GTKWave / PNGs:**
- `demo/waveform_decode.png` (`~3,285` cyc): `LOAD_KV` takes `81` cycles on tile `0`, then drops to **`1` cycle** on tiles `1–3` (ping-pong DMA overlap!).
- `demo/waveform_prefill.png` (`~32,947` cyc): `16` `sm_start`/`sm_done` updates per tile + `ST_RESCALE_O` on tile `1`.

---

## 4. Vivado Commands & `.XDC` Timing Files (FPGA Flow)

### 4.1 Lint & Simulation (Already Verified — `0` errors, `0` warnings)
```powershell
$VivadoBin = "C:\vivado\2025.2\Vivado\bin"
$Rtl = @(
  "rtl/pkg_params.sv","rtl/mac_unit.sv","rtl/pe.sv","rtl/systolic_array.sv",
  "rtl/sram_buffer.sv","rtl/requant.sv","rtl/softmax_unit.sv",
  "rtl/tile_controller.sv","rtl/attention_top.sv"
)
& "$VivadoBin\xvlog.bat" -sv @Rtl tb/sv/tb_attention_top_sv.sv
& "$VivadoBin\xelab.bat" tb_attention_top_sv -s tb_top_sim -debug typical
& "$VivadoBin\xsim.bat" tb_top_sim -R
```

### 4.2 `.XDC` Timing Constraint Templates (NOT in Repo Yet — Save When Needed)

> **Honest note:** No `.xdc` file exists in the repository today. Only **out-of-context (OOC) synthesis** has been run using inline `create_clock`. Use the templates below when running OOC synthesis with a file or full board implementation.

**Template A — `attention_top_ooc_50mhz.xdc` (OOC Synthesis Only, 50 MHz / 20.0 ns):**
```tcl
# Out-of-context timing constraint for EdgeDecode attention_top (50 MHz)
create_clock -name clk -period 20.000 [get_ports clk]
set_clock_uncertainty 0.250 [get_clocks clk]

# Asynchronous active-low reset feeds 2-FF synchronizer (rst_sync_ff1/ff2)
set_false_path -from [get_ports rst_n]
set_property ASYNC_REG TRUE [get_cells -hier -filter {NAME =~ *rst_sync_ff*}]
```

**Template B — `board_nexys_a7_100t.xdc` (Full Board Skeleton — verify pins from Digilent master XDC!):**
```tcl
# Board oscillator: 100 MHz (Clocking Wizard divides down to 50 MHz aclk)
set_property -dict { PACKAGE_PIN E3 IOSTANDARD LVCMOS33 } [get_ports sys_clk_100m]
create_clock -add -name sys_clk_pin -period 10.000 -waveform {0 5} [get_ports sys_clk_100m]

# Active-low reset button (adjust pin to your board master XDC)
set_property -dict { PACKAGE_PIN C12 IOSTANDARD LVCMOS33 } [get_ports rst_n]
set_false_path -from [get_ports rst_n]
set_property ASYNC_REG TRUE [get_cells -hier -filter {NAME =~ *rst_sync_ff*}]

# Optional status LEDs (busy / done / pass) — replace with actual board pins
# set_property -dict { PACKAGE_PIN H17 IOSTANDARD LVCMOS33 } [get_ports led_busy]
# set_property -dict { PACKAGE_PIN K15 IOSTANDARD LVCMOS33 } [get_ports led_done]
```

### 4.3 Vivado Batch Tcl Commands (OOC Synthesis & Full P&R)
Save as `vivado_ooc.tcl` and run with `& "C:\vivado\2025.2\Vivado\bin\vivado.bat" -mode batch -source vivado_ooc.tcl`:
```tcl
read_verilog -sv [list \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv \
]
read_xdc attention_top_ooc_50mhz.xdc
synth_design -top attention_top -part xc7a100tcsg324-1 -mode out_of_context
report_utilization -file results/ooc_util.rpt
report_timing_summary -delay_type max_min -max_paths 5 -file results/ooc_timing.rpt
report_power -file results/ooc_power.rpt
```

For **full place-and-route + bitstream** (once a board wrapper + Clock Wizard + real `.xdc` exist):
```tcl
# Replace read_xdc / synth_design top with your board_top wrapper (not -mode out_of_context)
read_xdc board_nexys_a7_100t.xdc
synth_design -top board_top -part xc7a100tcsg324-1
opt_design
place_design
route_design
report_timing_summary -file board_timing_postroute.rpt
report_drc -file board_drc.rpt
report_utilization -file board_util.rpt
write_bitstream -force board_top.bit
```

---

## 5. Linux Commands (EDA, Yosys, `sv2v`, OpenSTA, Verilator)

```bash
# 0. One-time prep after copying from Windows (executable bits + strip CRLF if needed)
chmod +x linux/check_env.sh linux/yosys/run_yosys.sh
# sed -i 's/\r$//' linux/check_env.sh linux/yosys/run_yosys.sh

# 1. Check all installed tools, Python packages, and Sky130 PDK paths
bash linux/check_env.sh

# 2. Yosys Sky130 synthesis (auto-uses sv2v if Yosys hits TOK_IMPORT; checks latch count)
export SKY130_LIB=/path/to/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
bash linux/yosys/run_yosys.sh
# Control sv2v explicitly: USE_SV2V=1 (force) | USE_SV2V=0 (disable) | USE_SV2V=auto (default)

# 3. Convert SystemVerilog -> plain Verilog-2005 with sv2v (standalone)
sv2v rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv \
  --top=attention_top > linux/yosys/attention_top_sv2v.v

# 4. Run OpenSTA against Sky130 netlist (NOTE: pre-layout, unbuffered -> NO valid timing result!)
sta -no_init -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log

# 5. View SDC constraint file used by OpenSTA (50 MHz / 20.0 ns, foreach loop)
cat linux/sta/attention_top.sdc

# 6. cocotb on Icarus (Linux) — note tb/Makefile clean: vs clean:: fix
sed -i 's/^clean:/clean::/' tb/Makefile
make -C tb SIM=icarus all

# 7. Verilator lint (currently 30 warnings) & cocotb (currently FAILS on INT8_MIN/INT8_MAX vs <stdint.h>)
verilator --lint-only --Wall -Wno-DECLFILENAME --top-module attention_top \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv
# make -C tb SIM=verilator all   # Fails C++ compile until INT8_MIN/INT8_MAX are renamed

# 8. Inspect saved Linux evidence files (no re-run needed)
cat linux/results/final_stat.txt
cat linux/results/sv2v_compare.log
head -n 45 linux/results/sta.rpt
head -n 40 linux/results/fanout_diag.rpt
```

> **OpenLane / OpenROAD note:** Do **not** run OpenLane or OpenROAD until you pick an option in the saved plan (`Option B`, `C`, or `D`) and fix `openlane/attention_top/constraints.sdc` line 8 (replace `remove_from_collection` with the `foreach port [all_inputs]` loop from `linux/sta/attention_top.sdc`).

---

## 6. All-in-One "Prove My Project" Shell Scripts

Save either script in the repo root and run it to prove functional correctness in one shot.

### 6.1 Linux — `verify_edgedecode.sh`
```bash
#!/usr/bin/env bash
set -euo pipefail
echo "=== EdgeDecode Full Proof Run (Linux) ==="
bash linux/check_env.sh
python3 -m pytest -v
python3 scripts/sync_exp_lut.py --check
python3 scripts/run_phase4.py
python3 scripts/generate_phase5_results.py

echo "=== Optional: Demo VCD compile + run ==="
mkdir -p demo/out
iverilog -g2012 -Wall -s tb_demo_decode -o demo/out/tb_demo_decode.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_decode.sv
vvp demo/out/tb_demo_decode.vvp

echo "=== AXI-Stream Wrapper (sim-only) ==="
iverilog -g2012 -Wall -s tb_axis_wrapper_sv -o demo/out/tb_axis_wrapper_sv.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv rtl/attention_axis_wrapper.sv \
  tb/sv/tb_axis_wrapper_sv.sv
vvp demo/out/tb_axis_wrapper_sv.vvp

echo "=== ALL LINUX FUNCTIONAL CHECKS PASSED ==="
```
Run with: `chmod +x verify_edgedecode.sh && ./verify_edgedecode.sh`

### 6.2 Windows — `verify_edgedecode.ps1`
```powershell
$ErrorActionPreference = "Stop"
Write-Host "=== EdgeDecode Full Proof Run (Windows) ===" -ForegroundColor Cyan

python -m pytest -v
if ($LASTEXITCODE -ne 0) { throw "pytest failed" }

python scripts/sync_exp_lut.py --check
if ($LASTEXITCODE -ne 0) { throw "exp_lut parity failed" }

python scripts/run_phase4.py
if ($LASTEXITCODE -ne 0) { throw "run_phase4.py failed" }

.\demo\run_demo.ps1
if ($LASTEXITCODE -ne 0) { throw "run_demo.ps1 failed" }

python scripts/generate_phase5_results.py
if ($LASTEXITCODE -ne 0) { throw "generate_phase5_results.py failed" }

Write-Host "=== ALL WINDOWS FUNCTIONAL CHECKS PASSED ===" -ForegroundColor Green
```
Run with: `.\verify_edgedecode.ps1`

*(Note: `pytest tb/` collects `0` items—always use `make -C tb SIM=icarus` or `cocotb_tools.runner` for `cocotb` tests.)*

---

## 7. What Else You Can Do With This Project, Where to Place It & Future Uses

### A. Next Technical Upgrades You Can Build on Top of EdgeDecode
1. **Unblock Verilator (smallest fix):** Rename `INT8_MIN`/`INT8_MAX` in `rtl/pkg_params.sv`, fix `constraints.sdc` line 8, and re-run the entire suite to turn Verilator green.
2. **Speed up `FINAL_DIV` (biggest latency win):** Replace the compact 56-step bit-serial restoring divider (`~1,920` cycles in `decode_step`) with a pipelined or multi-lane divider—cuts decode latency by more than half.
3. **Hit `100 MHz` on FPGA:** Pipeline the `RAMB36E1 (u_bank_s) -> u_softmax/m_new_neginf_r_reg` path (`24` levels, `16.263 ns`) and optionally swap the 2-pass `9x9` MAC for a single-pass `16x8` multiplier mapped directly into `DSP48E1` slices.
4. **Put it live on an Artix-7 / Zynq FPGA board:** Connect `attention_axis_wrapper.sv` to a `50 MHz` Clock Wizard + BRAM/UART loader (fastest) or MicroBlaze/Zynq ARM + AXI-DMA to DDR (full system), and verify `golden_out.hex` coming off real hardware.
5. **Real ASIC tapeout path (Sky130 / OpenLane):** Replace behavioral `sram_buffer.sv` with generated **OpenRAM `sky130_sram_*` `1R1W` hard macros** (eliminates the `167,936` FF explosion), then run OpenROAD buffering + CTS + routing + DRC/LVS.
6. **Broader AI support:** Add multi-head parallel execution (with larger SRAM), Grouped-Query Attention (GQA), KV-cache compression (`INT4`), Rotary Position Embeddings (RoPE), or RMSNorm/SwiGLU blocks to turn it into a full Transformer decoder block.
7. **Software integration:** Add a PyTorch / ONNX quantization export script that dumps weights & activations straight into EdgeDecode's `.hex` format.

### B. Where to Place & Showcase This Project
- **GitHub Portfolio Repo:** Pin it with `docs/diagram.png`, `demo/waveform_decode.png`, `results/bytes_per_token.png`, and the honest verification ledger (`README.md` + `docs/verification_status.md`).
- **Resume & LinkedIn:** Ideal headline project for **RTL Design, Design Verification (DV), FPGA Engineering, Computer Architecture, or Edge AI Hardware** internships and full-time roles.
- **Technical Interviews:** Ready-made talking points on memory-wall roofline math, `int40` overflow proof, `cocotb` vs. SV Active/NBA race debugging, Vivado vs. Icarus multi-tool catches, timing closure (`44.15 → 61.34 MHz` est.), and honest unbuffered OpenSTA diagnosis.
- **University / Lab / Conferences:** Strong foundation for a final-year capstone, B.Tech/M.Tech thesis, IEEE/VLSI workshop poster, or live FPGA lab demonstration.

### C. Real-World Future Applications
Once wrapped into a larger SoC or scaled up in array/SRAM size, tiled integer online-Softmax attention accelerators like EdgeDecode power:
- **Smart glasses, earbuds & wearables:** Always-on voice assistants, live translation, and context summarization on milliwatt battery budgets.
- **Tiny robotics & drones:** On-board vision-language planning without cloud latency or wireless links.
- **Edge IoT & industrial sensors:** Local anomaly detection and time-series Transformer inference at the edge.
- **Automotive in-cabin & medical devices:** Low-latency, privacy-preserving, offline AI processing where sending raw data to the cloud is unacceptable.
