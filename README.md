<div align="center">

# EdgeDecode 

**An integer-only, tiled online-Softmax attention accelerator in SystemVerilog — cutting LLM off-chip DRAM traffic by up to 7.764x.**

![INT8 Integer-Only](https://img.shields.io/badge/Datapath-INT8%20Integer--Only-1f6feb)
![Systolic Array](https://img.shields.io/badge/Compute-8%C3%978%20Output--Stationary%20Systolic-238636)
![SRAM Budget](https://img.shields.io/badge/On--Chip%20SRAM-64%20KB%20Budget-8957e5)
![Vivado OOC](https://img.shields.io/badge/Vivado%202025.2-50%20MHz%20OOC%20Closed-2ea043)
![pytest](https://img.shields.io/badge/pytest-55%2F55%20Passing-2ea043)
![cocotb](https://img.shields.io/badge/cocotb-6%2F6%20Icarus%20%26%20Verilator-2ea043)
![Yosys Sky130](https://img.shields.io/badge/Sky130%20Yosys-764.6k%20Cells%20(0%20Latches)-d29922)
![OpenLane](https://img.shields.io/badge/OpenLane%20RTL--to--GDSII-Pending-6e7681)

`INT8 Integer-Only` · `8×8 Systolic` · `64 KB SRAM` · `Vivado 50 MHz OOC` · `55/55 pytest` · `6/6 cocotb (Icarus & Verilator)` · `Sky130 Yosys` · `OpenLane Pending`

</div>

---

## Table of Contents

1. [In 30 Seconds (Plain-English Overview)](#1-in-30-seconds-plain-english-overview)
2. [Architecture & Dataflow Visuals](#2-architecture--dataflow-visuals)
3. [Measured Traffic, Energy & Plots](#3-measured-traffic-energy--plots)
4. [Complete Repository Map](#4-complete-repository-map)
5. [Quick Start (Run on Your Own Machine)](#5-quick-start-run-on-your-own-machine)
6. [Hardware Synthesis & Timing Results](#6-hardware-synthesis--timing-results)
7. [Verification Output Gallery (Windows, Waveforms & Linux)](#7-verification-output-gallery-windows-waveforms--linux)
8. [Full End-to-End Verification Ledger](#8-full-end-to-end-verification-ledger)
9. [Prototype Limits & Future Work Roadmap](#9-prototype-limits--future-work-roadmap)

---

## 1. In 30 Seconds (Plain-English Overview)

When a Transformer or LLM runs on an edge chip, **moving numbers in and out of external DRAM costs orders of magnitude more energy and time than doing the math**. Standard attention computes an entire score matrix ($S = QK^T$) and probability matrix ($P = \text{Softmax}(S)$), writes them out to DRAM, and reads them right back. At context length $T = 1024$, a naive FP16 decode step spends **98.9% of its attention energy just talking to DRAM** (`278,784 B/token`, arithmetic intensity `0.9403 OP/B`).

**EdgeDecode eliminates that round-trip** with three hardware-software co-design techniques:

- **Fused Tiled Online Softmax:** Streams small `K, V` tiles (`B_c = 8`) from DRAM against on-chip `Q` blocks (`B_r = 1` decode, `B_r = 64` prefill) using the Milakov–Gimelshein / FlashAttention recurrence (running max `m`, rescale factor `alpha`, running sum `l_acc`, unnormalized `O_acc`, and one final division). Intermediate `S` and `P` matrices **never leave on-chip SRAM**.
- **Strictly Integer-Only Datapath (`0` floats):** Stores `Q, K, V, O` in signed `INT8`, accumulates `QK^T` in `INT32`, folds $1/\sqrt{d_k}$ into a 31-bit dyadic multiplier (`M = M0 * 2^-n`, 6-bit shift), represents logits in `Q26.5` (`NEG_INF_INT32 = 0xC0000000`), uses a self-contained `256 × 16-bit` `UQ1.15` `exp_lut` ROM (`delta ∈ [-7.96875, 0]`), accumulates unnormalized outputs in signed **`INT40`**, and finishes with a 56-step restoring integer divider (`round_div_int64`).
- **Shared `8×8` Output-Stationary Systolic Core & Ping-Pong SRAM:** Runs both attention heads sequentially (`H = 2`, `d_model = 64`, `d_k = 32`) on 64 unified `9×9` signed/unsigned MAC PEs (`MODE_QKT`, plus 2-pass byte-sliced `MODE_PV_LO` / `MODE_PV_HI`). Double-buffered `1R1W` SRAM banks (`20,992 B` packed `INT40`, `512 B` LUT — well inside a `64 KB` budget) overlap compute with 64-bit DMA refills.
 
### Headline Results at `T = 1024` (vs. Naive FP16)

| Workload (`D=64, H=2, d_k=32`) | Off-Chip DRAM Reduction | Energy Reduction (45 nm Ref.) | Arithmetic Intensity |
| :--- | :---: | :---: | :---: |
| **Decode (`Br = 1`)** | **2.12x less DRAM** (`278,784` → `131,200 B/tok`) | **2.13x lower energy** (`45.13` → `21.22 µJ/tok`) | `0.94` → **`2.00 OP/B`** |
| **Prefill (`Br = 64`)** | **7.76x less DRAM** (`16,896` → `2,176 B/tok`) | **7.04x lower energy** (`2.90` → `0.41 µJ/tok`) | `15.52` → **`120.47 OP/B`** |

> **Status at a glance:** Bit-exact Python golden model (`55/55` pytest), RTL verification (`28/28` hex compares, `20/20` random seeds, `6/6` cocotb on both **Icarus** and **Verilator**), `sv2v` Verilog-2005 equivalence (`0` mismatches), **Vivado 2025.2 out-of-context synthesis** (`50 MHz` closed OOC), and **Yosys Sky130 standard-cell synthesis** (`0` latches, w/ caveats) are complete. Physical FPGA board P&R, buffered Sky130 OpenSTA timing closure, and **OpenLane RTL-to-GDSII** are open roadmap items.

---

## 2. Architecture & Dataflow Visuals

### Top-Level Accelerator Architecture

![EdgeDecode Accelerator Architecture](docs/diagram.png)

### Visual Walkthrough Gallery (`docs/IMAGE_/`)

| Concept Comparison | Block-by-Block Walkthrough |
| :---: | :---: |
| ![Off-chip DRAM Traffic Reduction Comparison](docs/IMAGE_/edgedecode_dram_traffic_comparison.png) | ![EdgeDecode Block-by-Block Walkthrough](docs/IMAGE_/edgedecode_block_walkthrough.png) |
| *Why tiled on-chip SRAM replaces repeated DRAM writes/reads of `S` and `P`.* | *Plain-English summary of every block from host quantization through `STORE_O`.* |

| Detailed Hardware Block Diagram | End-to-End Hardware Dataflow |
| :---: | :---: |
| ![EdgeDecode Detailed Block Diagram](docs/IMAGE_/edgedecode_detailed_block_diagram.png) | ![EdgeDecode Full Hardware Dataflow](docs/IMAGE_/edgedecode_full_dataflow.png) |
| *Module boundaries, SRAM bank geometries, skew buffers, and 15-state FSM control.* | *Full 14-step dataflow across decode and prefill, including 2-pass `PV` slicing.* |

**Overview Video:** [`docs/IMAGE_/edgedecode_dram_traffic_overview.mp4`](docs/IMAGE_/edgedecode_dram_traffic_overview.mp4) — short visual walkthrough explaining how EdgeDecode reduces off-chip DRAM traffic.

---

## 3. Measured Traffic, Energy & Plots

### Exact Attention Traffic & Energy Table (`T = 1024`, `D = 64, H = 2, d_k = 32, Br = 64, Bc = 8`)

Source: [`results/bytes_per_token.csv`](results/bytes_per_token.csv) (generated deterministically by `model/baseline_traffic.py` via `scripts/generate_phase5_results.py`).

| Mode (`T = 1024`) | Scheme | DRAM B/tok | SRAM B/tok | AI (OP/B) | DRAM Red. vs FP16 | E_tot / tok (nJ) | Energy Red. vs FP16 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decode (`Br = 1`)** | `naive_fp16` | 278,784.0 | 262,400.0 | 0.9403 | 1.00x | 45,130.05 | 1.00x |
| **Decode (`Br = 1`)** | `naive_int8` (`b_S=1, b_P=1`) | 139,392.0 | 131,200.0 | 1.8806 | 2.00x | 22,496.87 | 2.01x |
| **Decode (`Br = 1`)** | **`edgedecode_tiled_int8`** | **131,200.0** | 155,648.0 | **1.9980** | **2.12x** | **21,216.71** | **2.13x** |
| **Prefill (`Br = 64`)** | `naive_fp16` | 16,896.0 | 512.0 | 15.5152 | 1.00x | 2,900.61 | 1.00x |
| **Prefill (`Br = 64`)** | `naive_int8` (`b_S=1, b_P=1`) | 8,448.0 | 256.0 | 31.0303 | 2.00x | 1,382.15 | 2.10x |
| **Prefill (`Br = 64`)** | **`edgedecode_tiled_int8`** | **2,176.0** | 26,752.0 | **120.4706** | **7.76x** | **411.75** | **7.04x** |

> **Energy Model Caveat:** Energy numbers use **Horowitz ISSCC 2014 45 nm CMOS @ 0.9 V** constants (`INT8 MAC = 0.23 pJ`, `FP16 MAC = 1.50 pJ`, `SRAM = 1.25 pJ/B`, `DRAM = 160.0 pJ/B`) as an old generic academic reference for relative DRAM/SRAM/MAC comparisons only — **not** calibrated to a target silicon node or board power rail.

### Context-Length Sweep Plots (`T = 16 .. 1024`)

| Off-Chip DRAM Bytes per Token | Energy Breakdown & Arithmetic Intensity |
| :---: | :---: |
| ![DRAM Bytes per Token across Context Lengths](results/bytes_per_token.png) | ![Energy per Token and Arithmetic Intensity](results/energy_and_ai.png) |

---

## 4. Complete Repository Map

```text
EdgeDecode/
├── rtl/                        # Synthesizable SystemVerilog RTL (0 errors/warnings in iverilog & Vivado)
│   ├── pkg_params.sv           # Shared widths, tile dimensions, systolic_mode_e, ctrl_state_e
│   ├── mac_unit.sv             # Unified 9×9 signed/unsigned MAC with INT32 accumulate
│   ├── pe.sv                   # Output-stationary PE with registered pass-through
│   ├── systolic_array.sv       # 8×8 output-stationary array with skew pipelines & K-slice accumulate
│   ├── sram_buffer.sv          # Parameterized 1-cycle synchronous 1R1W SRAM macro model
│   ├── requant.sv              # 2-stage 8-lane dyadic requantizer (31-bit M0, 6-bit shift) + INT8 clip
│   ├── softmax_unit.sv         # Self-contained 256×16b exp_lut ROM, m/l update, INT40 rescale, 56-step div
│   ├── tile_controller.sv      # 15-state master FSM (causal skip, bounds clamp, ping-pong control)
│   ├── attention_top.sv        # Top-level accelerator (2-FF rst_n_sync, ping-pong SRAMs, 64-bit DMA)
│   └── attention_axis_wrapper.sv # Optional AXI-Stream + CSR wrapper (simulation-verified only)
├── tb/                         # Dual verification suite: cocotb (Python) + native SystemVerilog
│   ├── tb_*.py                 # 6 cocotb TBs: mac_unit, pe, systolic_array, softmax_unit, top, random
│   ├── sv/tb_*_sv.sv           # 8 self-checking native SV TBs (incl. tb_requant_sv, tb_axis_wrapper_sv)
│   └── Makefile                # cocotb (SIM=verilator|icarus), native SV & Vivado lint targets
├── model/                      # Pure-NumPy float & bit-exact integer-only golden reference suite
│   ├── config.py               # Single-source-of-truth dimensions, fixed-point & energy constants
│   ├── tiny_transformer.py     # Float32/64 causal Transformer, KV-cached decode & online_softmax_float
│   ├── quantize.py             # Symmetric/affine INT8, dyadic M0*2^-n, round_shift_int64, UQ1.15 exp_lut
│   ├── attention_int8.py       # Integer-only reference & tiled online Softmax (INT40 O_acc, 0 floats)
│   ├── baseline_traffic.py     # Off-chip DRAM, on-chip SRAM, AI & Horowitz 45 nm energy model
│   ├── export_vectors.py       # Deterministic .hex stimulus/golden vector exporter
│   └── vectors/                # 10 exported test cases (69 .hex files) + exp_lut.hex + manifest.json
├── scripts/                    # Verification, parity & results automation
│   ├── compare.py              # Two's-complement aware .hex comparator (8/16/32/40/64-bit)
│   ├── sync_exp_lut.py         # --check / --update parity between exp_lut.hex and rtl/softmax_unit.sv
│   ├── run_phase4.py           # One-command SV + 20-seed random + compare + cocotb AST audit
│   └── generate_phase5_results.py # Generates results/bytes_per_token.csv and summary plots
├── tests/                      # 55 pytest tests across Phases 1, 4 & 5
├── simulate/                   # OS-specific one-command verification runners
│   ├── windows/                # PowerShell scripts (01..04 + run_all.ps1)
│   └── linux/                  # Bash scripts (01..04 + run_all.sh)
├── demo/                       # Standalone decode/prefill VCD waveform demo & GTKWave configs
├── docs/                       # Specs, architecture, CDC/FDA audit, synthesis & verification ledger
│   └── IMAGE_/                 # 4 visual architecture diagrams + overview MP4 video
├── results/                    # Phase 4 coverage JSON, Phase 5 CSV/plots, Vivado OOC synthesis report
├── outputs/                    # Captured terminal screenshots & waveform PNGs (Windows)
│   └── outputs_l/              # Captured terminal screenshots & GTKWave PNGs (Linux)
├── linux/                      # Linux EDA scripts (check_env.sh, Yosys Sky130, OpenSTA, logs & reports)
├── openlane/                   # OpenLane Sky130 prep config, SDC & 9/9 SHA256-matched RTL (NOT run yet)
│   └── attention_top/          # config.tcl, constraints.sdc, src/*.sv — ready for RTL-to-GDSII
└── COMPLETE_STUDY.md           # Standalone from-scratch study guide (math, RTL, bugs, ASIC roadmap)
```

---

## 5. Quick Start (Run on Your Own Machine)

Run all commands from the **repository root** (`EdgeDecode/`).

### Windows (PowerShell)

```powershell
# 1. One-command full suite (Python golden model + waveforms + RTL regression + AXI wrapper)
.\simulate\windows\run_all.ps1

# Optional flags: -Quick (Steps 1-2 only), -OpenGtkwave, -WithVivado

# Or run individual checks directly:
python -m pytest -v                        # 55/55 golden, traffic, parity & deliverable tests
python scripts/sync_exp_lut.py --check     # 256/256 exp_lut ROM parity check
python scripts/run_phase4.py               # Native SV TBs + 28/28 hex + 20/20 random seeds
powershell -ExecutionPolicy Bypass -File demo/run_demo.ps1   # Decode/prefill VCD + waveform PNGs
python scripts/generate_phase5_results.py  # Regenerate results/bytes_per_token.csv & plots
```

### Linux / WSL (Bash)

```bash
# 0. Make shell runners executable once
chmod +x simulate/linux/*.sh linux/check_env.sh linux/yosys/run_yosys.sh

# 1. Check installed EDA tools & Python packages (yosys, sta, openlane, verilator, sv2v, iverilog, cocotb)
bash linux/check_env.sh

# 2. One-command full suite (add --quick for Steps 1-2, --gtkwave, or --with-eda for Yosys + OpenSTA)
bash simulate/linux/run_all.sh

# 3. Core Python & cocotb verification (Icarus or Verilator)
python3 -m pytest -v                                   # 55/55 tests
make -C tb PYTHON=python3 SIM=icarus all               # 6/6 cocotb TBs on Icarus
make -C tb PYTHON=python3 SIM=verilator all            # 6/6 cocotb TBs on Verilator

# 4. Native SV & Vivado lint Makefile targets
make -C tb sv_all
make -C tb vivado_lint

# 5. Sky130 Yosys Synthesis & Pre-Layout OpenSTA (requires Sky130 PDK)
export SKY130_LIB=/path/to/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
bash linux/yosys/run_yosys.sh
sta -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log
```

> **OpenLane RTL-to-GDSII Roadmap (Pending / Coming Soon):** Full Sky130 **OpenLane RTL-to-GDSII** (floorplanning, macro SRAM replacement, CTS, routing, post-route STA, DRC, and LVS) is **not yet completed and coming soon**. Ready-to-continue starter files (`config.tcl`, `constraints.sdc`, and `9/9` SHA256-matched RTL copies) live in [`openlane/attention_top/`](openlane/attention_top/) — see [`openlane/README.md`](openlane/README.md) for SRAM-to-FF and `sv2v` notes before running.

---

## 6. Hardware Synthesis & Timing Results

### 6.1 Vivado 2025.2 Out-of-Context Synthesis (`xc7a100tcsg324-1`, Artix-7)

Source: [`results/synthesis_report.txt`](results/synthesis_report.txt) (post-bugfix netlist, `2026-12-31`).
**out-of-context synthesis only, no place and route, no board run** (`synth_design -top attention_top -part xc7a100tcsg324-1 -mode out_of_context`).

| Metric | Value | Details |
| :--- | :--- | :--- |
| **Slice LUTs** | `21,203` (`33.44%`) | `0` LUT as Memory |
| **Slice Flip-Flops** | `17,034` (`13.43%`) | `16,988` FDCE + `46` FDPE; **`0` Latches** (`0.00%`); `150` unique control sets |
| **Block RAM / DSP48E1** | `21.5` (`15.93%`) / `50` (`20.83%`) | `21` `RAMB36E1` + `1` `RAMB18E1`; `sram_buffer.sv` infers true BRAMs |
| **Timing (`20.0 ns` / `50 MHz`)** | **MET** | `timing closes at 50 MHz (20 ns, WNS +3.356 ns, TNS 0.000 ns, out-of-context synthesis only)` (`WHS +0.006 ns`, `0` failing / `53,937` endpoints) |
| **Timing (`10.0 ns` / `100 MHz`)** | **NOT MET** | `10 ns target not met, WNS -6.644 ns, 1,204 failing endpoints` (`TNS -1358.625 ns`, `WHS +0.006 ns`, `WPWS +4.500 ns`) |
| **Estimated Fmax** | **`60.08 MHz`** | `estimated Fmax 60.08 MHz` (`1000 / 16.644 ns`, OOC synthesis only — **not** a closed timing result) |
| **Worst Setup Critical Path** | `16.354 ns`, `25` levels | `RAMB36E1 (gen_pp_sram[0].u_bank_s) -> softmax_unit m_new_neginf_r_reg, 25 levels, 16.354 ns` (`6.923 ns` logic / `9.431 ns` route) |
| **Vectorless Power (25 °C)** | `0.255 W` @ `50 MHz` / `0.425 W` @ `100 MHz` | `0.170 W` dyn + `0.085 W` stat @ `50 MHz`; `0.339 W` dyn + `0.086 W` stat @ `100 MHz` |
| **Synthesis Hygiene** | `0` errors / `0` critical warnings | `0` combinational loops, `0` latch loops, `0` unconstrained internal endpoints |

**OOC Timing Optimization Progression:**

- **Baseline (pre-pipeline):** `44.15 MHz` est. Fmax (`10 ns` `WNS -12.649 ns`, `25 ns` `WNS +2.351 ns`, `40` levels, `21,561` LUTs / `16,514` FFs)
- **After 2-stage `requant.sv` pipeline:** `49.14 MHz` est. Fmax (`10 ns` `WNS -10.350 ns`, `38` levels, `21,333` LUTs / `16,820` FFs)
- **After `softmax_unit` / `tile_controller` pipeline:** `61.34 MHz` est. Fmax (`10 ns` `WNS -6.303 ns`, `20 ns` `WNS +3.697 ns`, `24` levels, `21,078` LUTs / `17,087` FFs)
- **Post-bugfix hardening (`2026-12-31`):** `60.08 MHz` est. Fmax (`10 ns` `WNS -6.644 ns`, `20 ns` `WNS +3.356 ns`, `25` levels, `21,203` LUTs / `17,034` FFs; added `lat_seq_len_kv`/`lat_causal` latching, `dma_rd_ready` tail guard, and sequence-length clamping)

### 6.2 Sky130 Synthesis — Yosys `0.64+26` (Post-Bugfix Linux Run, `2026-12-31`)

Source: `linux/results/yosys.log`, `linux/results/final_stat.txt` (`sv2v`-converted netlist, `synth -top attention_top -flatten -noabc`, `abc -fast`, `sky130_fd_sc_hd__tt_025C_1v80.lib`).

| Metric | Value |
| :--- | :--- |
| **Total Standard Cells** | `764,597` (all `sky130_fd_sc_hd__*`; **`0` `$mem` cells**) |
| **Total Cell Area** | `8,397,343.72 um2` (`8,397,343.718411`) |
| **`sky130_fd_sc_hd__edfxtp_1` Flip-Flops** | `167,936` |
| **Sequential Area Share** | **`65.59%`** (`5,507,998.86 um2`) |
| **Inferred Latches** | **`0`** (checked from `proc` pass & post-synth grep) |
| **Yosys `check` Warnings** | `99` warnings (after `-flatten` / `abc -fast`) |
| **Runtime / Memory** | `308.92s` wall (`302.60s` Yosys internal); `2150.03 MB` peak internal / `3908.18 MB` OS RSS |

> **Yosys Sky130 Caveats:** Run used an **`sv2v`**-converted Verilog-2005 netlist, **`-flatten -noabc`**, **`abc -fast`**, and the typical **`tt`** corner (`25 °C`, `1.80 V`). All `20,992 B` (`167,936 bits`) of behavioral memory (`sram_buffer.sv`) are **mapped to flip-flops (no OpenRAM macro)**. There is **no Sky130 timing claim**.

### 6.3 OpenSTA `3.1.0` Sky130 Pre-Layout Check — Status: **`N` (No Valid Timing Result)**

OpenSTA `3.1.0` ran to completion against the unbuffered, pre-layout `764,597`-cell Yosys netlist (`sky130_fd_sc_hd__tt_025C_1v80.lib`, `20.0 ns` SDC), but **the timing numbers are NOT valid for sign-off** because massive unbuffered high-fanout nets dominate delay:

- Setup `WNS`: **`-70,080.45 ns`** | Setup `TNS`: **`-48,903,344.00 ns`**
- Single unbuffered inverter `_0608326_/Y`: **`69,223.969 ns`** (`98.7%` of the reported path delay)
- Worst hold path: **`+0.081 ns` (MET)**
- Valid Sky130 timing closure requires OpenRAM macro replacement plus CTS/high-fanout buffering (future work).

### 6.4 Cycle-Count Reconciliation (`decode_step`, `T = 32`)

The idealized analytical model in [`docs/architecture.md`](docs/architecture.md) predicts `540` cycles assuming a 1-element/cycle pipelined divider and zero-stall `PV` passes. Real RTL executes **`3,285–3,299` cycles** depending on DMA backpressure cadence (`%5/%4` stalls in `tb_attention_top` / `cocotb`, `~1` cycle start-edge alignment): the compact 56-step bit-serial divider accounts for `~1,903` cycles (`~58%`), plus 8 discrete `PV` systolic passes (`896` cycles), `BANK_ML`/`BANK_OACC` initialization, and DMA latency.

---

## 7. Verification Output Gallery (Windows, Waveforms & Linux)

All 12 captured verification screenshots and waveform plots live in [`outputs/`](outputs/) (Windows) and [`outputs/outputs_l/`](outputs/outputs_l/) (Linux).

### 7.1 Windows Verification Outputs

| `pytest` Golden Model & Deliverables (`55/55`) | Phase 4 RTL Regression (`28/28` Hex, `20/20` Random) |
| :---: | :---: |
| ![Windows pytest 55/55 passing](outputs/win_pytest.png) | ![Windows Phase 4 RTL regression and 20 random seeds](outputs/win_phase4_sim.png) |
| *`python -m pytest -v`: 55 passed, 0 warnings.* | *Icarus Verilog 12.0: 6 SV TBs, `28/28` hex compares, `20/20` seeds, `0` mismatches.* |

| `exp_lut` Parity & AXI-Stream Wrapper Sim | Vivado 2025.2 Out-of-Context Synthesis Summary |
| :---: | :---: |
| ![Windows exp_lut parity and AXI-Stream wrapper sim](outputs/win_axis_wrapper.png) | ![Windows Vivado 2025.2 OOC synthesis summary](outputs/win_vivado_ooc_summary.png) |
| *`256/256` ROM parity + `tb_axis_wrapper_sv` (`2/2`, mid-run CSR lock verified; sim-only).* | *`xc7a100tcsg324-1` OOC only: `50 MHz` met (`+3.356 ns`), `100 MHz` not met (`-6.644 ns`).* |

### 7.2 Simulation Waveforms

| Decode Waveform (`T_q = 1, T_k = 32`, Causal) | Prefill Waveform (`T_q = 16, T_k = 16`, Causal) |
| :---: | :---: |
| ![Decode Step Waveform Plot](outputs/waveform_decode.png) | ![Prefill Causal Waveform Plot](outputs/waveform_prefill.png) |
| *Phase breakdown (`FINAL_DIV` 57.8%, `PV` 27.2%, `QKT` 7.5%) + DMA read/write stalls.* | *Full prefill tile sweep with DMA read stalls (red) and write stalls (orange).* |

<details>
<summary><b>Interactive GTKWave Screenshot (<code>outputs/outputs_l/gtkwave_decode.png</code>)</b></summary>
<br>

![GTKWave decode_step screenshot on Linux](outputs/outputs_l/gtkwave_decode.png)
*GTKWave view of `decode_step` showing `tile_controller` FSM states, 64-bit DMA handshakes, systolic array strobes, and online Softmax triggers.*

</details>

### 7.3 Linux Verification & EDA Outputs

| Linux `pytest` Suite (`55/55`) | `sv2v` Verilog-2005 Equivalence (`10/10` TB, `28/28` Hex) |
| :---: | :---: |
| ![Linux pytest 55/55 passing](outputs/outputs_l/linux_pytest.png) | ![Linux sv2v Verilog-2005 equivalence check](outputs/outputs_l/linux_sv2v_equiv.png) |
| *`python3 -m pytest -v` on Linux: 55 passed, 0 warnings.* | *`sv2v v0.0.12` + `iverilog 14.0` + `compare.py`: `0` mismatches, `0` X/Z.* |

| Verilator `5.052` + `cocotb 2.1.0` (`6/6` PASS) | Yosys `0.64+26` Sky130 Synthesis (`0` Latches) |
| :---: | :---: |
| ![Linux Verilator 5.052 cocotb 6/6 passing](outputs/outputs_l/linux_verilator_cocotb.png) | ![Linux Yosys 0.64+26 Sky130 synthesis](outputs/outputs_l/linux_yosys_sky130.png) |
| *`6/6` PASS (`0` `WIDTHTRUNC`, `0` `UNOPTFLAT`; `27` unused warnings suppressed in `Makefile`).* | *`764,597` cells, `8,397,343.72 um2`, `0` latches, `0` `$mem`. Memory mapped to FFs.* |

<details>
<summary><b>Pre-Layout OpenSTA <code>3.1.0</code> Screenshot — Status: <code>N</code> (Invalid Timing, Unbuffered)</b></summary>
<br>

![Linux OpenSTA 3.1.0 pre-layout unbuffered timing](outputs/outputs_l/linux_opensta_prelayout.png)
*Executed to completion on the unbuffered `764,597`-cell pre-layout netlist. Reported `-70,080.45 ns` WNS is dominated by a single unbuffered inverter (`_0608326_/Y = 69,223.969 ns`); valid Sky130 timing requires OpenRAM + CTS/buffering.*

</details>

---

## 8. Full End-to-End Verification Ledger

Cross-checked against [`docs/verification_status.md`](docs/verification_status.md).

| Claim | Tool That Verified It | Verified Live Y/N |
| :--- | :--- | :---: |
| Phase 1: Float Transformer KV-cache decode vs. prefill (`< 1e-5`), causal invariance (`0.0`), `online_softmax_float` vs. float64 (`< 1e-6`) | `pytest` (`tests/test_float_transformer.py`, 39 tests) | **Y** |
| Phase 1: Integer online Softmax & dyadic requantization bit-exact vs. independent Python across 55+ seeds, `T=1024` `int40` stress, `cos >= 0.99` (`min=0.999655`) | `pytest` (`tests/test_int8_quant_and_softmax.py`, 4 tests) | **Y** |
| Phase 1: 69 `.hex` vectors + `manifest.json` round-trip (`0` mismatches) & `baseline_traffic.py` traffic/energy algebra (`Br=64`, `T in [16..1024]`) | `pytest` (`tests/test_hex_vectors_and_traffic.py`, 3 tests) | **Y** |
| Phase 2: `arithmetic_intensity.md`, `numeric_formats.md`, `architecture.md`, `diagram.png` consistency vs. Phase 1 code | Python verification checks & `pytest` (`46/46`, `0` warnings) | **Y** |
| Phase 3: All 9 core `rtl/*.sv` modules compile with `0` errors and `0` warnings under Icarus | `iverilog 12.0` (`-g2012 -Wall -s attention_top`) | **Y** |
| Phase 3: All 9 core `rtl/*.sv` modules analyze & elaborate with `0` errors and `0` warnings under Vivado | Vivado 2025.2 (`xvlog.bat -sv`, `xelab.bat`) | **Y** |
| Phase 3: `attention_top` baseline OOC synthesis (`0` errors, `0` critical warnings, `0` latches, `21,561` LUTs / `16,514` FFs, `44.15 MHz` est. Fmax) | Vivado 2025.2 (`synth_design -mode out_of_context`) | **Y** |
| Phase 3: Yosys Sky130 synthesis (post-bugfix `2026-12-31`, `sv2v`, `-flatten -noabc`, `abc -fast`, `tt` corner) — `764,597` cells, `8,397,343.72 um2`, `167,936` `edfxtp_1` FFs (`65.59%`), `0` latches (`proc` pass), `0` `$mem`, `308.92s` wall, `99` check warnings (FF-mapped SRAM, no macro, no timing claim) | `Yosys 0.64+26` + `sv2v` (Linux) | **Y** (w/ caveats) |
| Linux `sv2v` Verilog-2005 equivalence (`10/10` `tb_attention_top_sv` cases, `28/28` hex files, `0` mismatches, `0` X/Z) | `iverilog 14.0` + `scripts/compare.py` (Linux) | **Y** |
| Linux OpenSTA (`sky130_fd_sc_hd__tt_025C_1v80.lib`, `764,597` cells) — pre-layout, unbuffered fanout, **no valid timing result** (`WNS -70,080.45 ns`, `TNS -48,903,344.00 ns`, `_0608326_/Y = 69,223.969 ns`, hold `+0.081 ns` MET) | `OpenSTA 3.1.0` (Linux) | **N** |
| Phase 4: `exp_lut_lookup` `256/256` entry parity with `model/vectors/exp_lut.hex` | `scripts/sync_exp_lut.py --check` & `pytest` (`tests/test_phase4_suite.py`) | **Y** |
| Phase 4: Native SV unit & `attention_top` TBs (`0` errors, `0` warnings, `0` mismatches, `0` X/Z) + `28/28` hex comparisons | `iverilog 12.0 -g2012 -Wall` + `vvp` + `scripts/compare.py` | **Y** |
| Phase 4: 20-seed randomized SV regression (`rand_00..rand_19`, incl. `int40` `\|O_acc\|=2^31 > INT32_MAX`, all-masked rows, `0` mismatches) & `results/phase4_coverage.json` | `iverilog 12.0` + `vvp` (`tb/sv/tb_random_sv.sv`) | **Y** |
| Phase 4: All 9 `rtl/*.sv` + all 7 `tb/sv/*.sv` compile with `0` errors and `0` warnings under Vivado | Vivado 2025.2 (`xvlog.bat -sv`) | **Y** |
| Phase 4: All 6 `cocotb` TBs (`tb_mac_unit`, `tb_pe`, `tb_systolic_array`, `tb_softmax_unit`, `tb_attention_top`, `tb_random`) pass live (`0` mismatches) | `cocotb 2.1.0` + `iverilog 12.0` | **Y** |
| Phase 4: Full `pytest` suite (`55/55` tests across Phases 1, 4 & 5, `0` warnings) on Windows & Linux | `pytest` (`python -m pytest -v`) | **Y** |
| Phase 5: Traffic/energy CSV & plots (`results/bytes_per_token.csv` 42 rows, `bytes_per_token.png`, `energy_and_ai.png`) vs. `model/baseline_traffic.py` | `scripts/generate_phase5_results.py` | **Y** |
| Phase 5: `results/synthesis_report.txt` post-bugfix (`2026-12-31`: `21,203` LUTs, `17,034` FFs, `0` latches; timing closes at `50 MHz` [`20 ns`, `WNS +3.356 ns`, `TNS 0.000 ns`, OOC only]; `10 ns` target not met [`WNS -6.644 ns`, `1,204` failing endpoints]; est. Fmax `60.08 MHz`, out-of-context synthesis only, no place and route, no board run) | Vivado 2025.2 (`synth_design -mode out_of_context`) | **Y** |
| AXI-Stream wrapper `rtl/attention_axis_wrapper.sv` + `tb/sv/tb_axis_wrapper_sv.sv` (`decode_step` & `prefill_causal`, CSR readback/W1C, mid-run CSR write-protection, `tlast`, `0` errors, `0` X/Z) — **simulation-verified only** | `iverilog 12.0 -g2012 -Wall` + `vvp` + Vivado 2025.2 `xvlog.bat -sv` | **Y** |
| Phase 4/5: `cocotb` `SIM=verilator` (`6/6` PASS live post-bugfix: `0` `WIDTHTRUNC`, `0` `UNOPTFLAT`, `test_top` `8.43s`, `test_random` `24.90s`; caveat: `--Wall` emits `27` `UNUSEDSIGNAL`/`UNUSEDPARAM` notices suppressed in `tb/Makefile`) | `Verilator 5.052` + `cocotb 2.1.0` (Linux) | **Y** (w/ caveats) |
| Phase 5: OpenLane / Sky130 ASIC RTL-to-GDSII flow (floorplan, P&R, CTS, post-route STA, DRC, LVS) | OpenLane / Sky130 PDK (coming soon; starter files in `openlane/attention_top/`) | **N** |

---

## 9. Prototype Limits & Future Work Roadmap

### Current Prototype Limits

1. **Sequential multi-head execution:** `n_heads = 2` shares one `8×8` systolic core sequentially; `max_seq_len` is clamped to `T_q ≤ 1984` (`5b` block index) and `T_kv ≤ 2040` (`8b` tile index).
2. **Out-of-context synthesis only, no place and route, no board run:** `timing closes at 50 MHz (20 ns, WNS +3.356 ns, TNS 0.000 ns, out-of-context synthesis only)`. At `100 MHz`, `10 ns target not met, WNS -6.644 ns, 1,204 failing endpoints` (`estimated Fmax 60.08 MHz`, worst path `RAMB36E1 (gen_pp_sram[0].u_bank_s) -> softmax_unit m_new_neginf_r_reg, 25 levels, 16.354 ns`).
3. **Host-side pre-quantization:** Symmetric activation scales (`S_Q, S_K, S_V`) and dyadic `(M0, shift)` CSR parameters are computed offline or by the host processor.
4. **Behavioral SRAM in ASIC synthesis:** `sram_buffer.sv` maps cleanly to Artix-7 BRAMs in Vivado, but expands to `167,936` flip-flops in Sky130 Yosys without OpenRAM hard macros.

### Future Work Roadmap
 
- [ ] **FPGA Board Integration (`.xdc` + P&R + Bitstream):** Add a board-specific `.xdc` constraints file, integrate `rtl/attention_axis_wrapper.sv` into an AXI-Lite/DMA SoC block design, run full Vivado place-and-route, and verify on physical hardware. Pipeline the `RAMB36E1 -> m_new_neginf_r_reg` path if targeting `100 MHz`.
- [ ] **OpenRAM Sky130 SRAM Macros:** Replace behavioral `sram_buffer.sv` arrays with generated `1R1W` hard macros (banking wide `BANK_S` and `BANK_OACC` memories) to dramatically cut Sky130 area, power, and routing congestion.
- [ ] **Buffered Sky130 Timing Closure:** Run OpenSTA with CTS/high-fanout buffering and parasitic extraction after macro placement to obtain a valid post-route ASIC timing sign-off.
- [ ] **OpenLane RTL-to-GDSII Tapeout Flow (Coming Soon):** Complete end-to-end OpenLane execution (floorplan, macro placement, CTS, routing, DRC, and LVS) starting from [`openlane/attention_top/`](openlane/attention_top/).
- [ ] **Optional Lint Polish & Throughput Upgrade:** Trim the remaining `27` Verilator `--Wall` `UNUSEDSIGNAL`/`UNUSEDPARAM` notices and explore a multi-cycle pipelined divider to cut `FINAL_DIV` latency (~58% of decode cycles).

---

## Documentation Index

- [`COMPLETE_STUDY.md`](COMPLETE_STUDY.md) — Complete from-scratch study guide covering math, RTL, bug log, FPGA guide, and ASIC roadmap
- [`docs/architecture.md`](docs/architecture.md) · [`docs/numeric_formats.md`](docs/numeric_formats.md) · [`docs/arithmetic_intensity.md`](docs/arithmetic_intensity.md)
- [`docs/verification_status.md`](docs/verification_status.md) · [`docs/cdc_fda_analysis.md`](docs/cdc_fda_analysis.md) · [`results/synthesis_report.txt`](results/synthesis_report.txt)
- [`simulate/README.md`](simulate/README.md) · [`demo/DEMO_GUIDE.md`](demo/DEMO_GUIDE.md) · [`linux/README_LINUX.md`](linux/README_LINUX.md) · [`openlane/README.md`](openlane/README.md)
