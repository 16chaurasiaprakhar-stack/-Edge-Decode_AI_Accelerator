# EdgeDecode: Complete Project Manual (Archived Early Summary)

> **Historical note:** This document preserves an early post-Phase-5 summary (prior to the `requant`/`softmax` pipeline iterations and the `2026-12-31` RTL bug-fix pass). For the authoritative, current project metrics, architecture, and verification ledger, see [`../README.md`](../README.md), [`../COMPLETE_STUDY.md`](../COMPLETE_STUDY.md), [`verification_status.md`](verification_status.md), and [`../results/synthesis_report.txt`](../results/synthesis_report.txt).

## 1. What EdgeDecode Is 

**EdgeDecode** is an **INT8 tiled online-Softmax self-attention hardware accelerator** designed for **on-device LLM decoding** on resource-constrained edge devices (wearables, smart glasses, earbuds, and small robotics).

### The Problem It Solves
Modern edge AI inference is **memory-bandwidth-bound**, not compute-bound. During autoregressive LLM decoding, generating each new token requires fetching model weights and the growing Key-Value (KV) cache from off-chip DRAM. Moving data from DRAM costs orders of magnitude more energy and latency than performing integer arithmetic on-chip.

### How EdgeDecode Works
EdgeDecode attacks the **memory wall** by keeping intermediate attention scores on-chip in a **64 KB ping-pong SRAM** and computing attention in tiles:
1. **INT8 Quantized Arithmetic:** Weights and activations ($Q, K, V$) are quantized to signed `INT8`, cutting memory footprint and bandwidth in half compared to `FP16`.
2. **8x8 Systolic Array:** A weight-stationary/output-stationary `8x8` Processing Element (PE) array computes $QK^T$ and $PV$ matrix multiplications with high data reuse.
3. **Byte-Sliced 9x9 MAC for $PV$:** Because Softmax probabilities $P$ are unsigned 16-bit (`UQ1.15`) and $V$ is signed `INT8`, the PE uses a `9x9` signed/unsigned MAC in two passes (`P_hi` and `P_lo`) to multiply `UQ1.15 x INT8` without needing a separate `16x8` multiplier.
4. **Tiled Online Softmax (`exp_lut`):** Instead of materializing the full $T \times T$ score matrix in DRAM, EdgeDecode computes Softmax tile-by-tile on-chip using a 256-entry `UQ1.15` exponential lookup table (`exp_lut`) and a serial divider, keeping intermediate scores inside SRAM.
5. **INT40 Accumulation & Dyadic Requantization:** The $PV$ accumulator uses `INT40` (`int40`) to prevent overflow on long sequences, followed by a dyadic `M0 * 2^-n` requantizer (`requant.sv`) to return `INT8` output.
6. **15-State FSM (`tile_controller.sv`):** Orchestrates DMA loads, systolic array passes, ping-pong SRAM bank swaps, Softmax updates, and output writebacks.
7. **Sequential Head-by-Head Execution:** Heads are processed sequentially because fitting two heads simultaneously with double-buffering exceeds the 64 KB SRAM budget.

---

## 2. Phase-by-Phase Breakdown (Phases 1–5)

### Phase 1: Golden Model, Quantization & Traffic Baseline
- **What it is:** A bit-exact Python/NumPy golden reference model and DRAM traffic/energy estimator.
- **What was built:**
  - `model/config.py`, `model/tiny_transformer.py`, `model/quantize.py`, `model/attention_int8.py`, `model/baseline_traffic.py`, `model/export_vectors.py`
  - `model/vectors/`: 69 `.hex` test vectors + `exp_lut.hex` + `manifest.json`
  - `docs/phase1_math_research.md`
- **Errors Encountered & How They Were Tackled:**
  1. **Prefill `naive_int8` anomaly:** At $T=1024$, `naive_int8` initially reported *more* DRAM bytes than `naive_fp16` (`24,832 B/tok` vs `16,896 B/tok`). **Fix:** Audited `baseline_traffic.py` and fixed the inconsistent byte-width/tiling assumptions (`b_S=4, b_P=2` vs `INT8`), enforcing an invariant test so `naive_int8` never exceeds `naive_fp16`.
  2. **`RuntimeWarning: overflow in exp`:** All-masked rows in causal attention triggered NumPy `exp` warnings before `np.where` masking. **Fix:** Added an explicit early check for all-masked rows, resulting in 0 warnings.
- **Verification:** `python -m pytest -v` -> `46 passed`.

### Phase 2: Architecture Specification on Paper
- **What it is:** Locking down the hardware math, arithmetic intensity, memory banking, and bit-width contracts before writing RTL.
- **What was built:**
  - `docs/arithmetic_intensity.md`: Roofline analysis for prefill and decode.
  - `docs/numeric_formats.md`: Exact bit-width contract (`INT8`, `UQ1.15`, `INT40`, dyadic `M0 * 2^-n`).
  - `docs/architecture.md`: 8x8 systolic array dataflow, 64 KB ping-pong SRAM banking, 15-state FSM, and explicit lock on sequential head-by-head execution.
  - `docs/diagram.png`: Architectural block diagram.
- **Errors Encountered & How They Were Tackled:**
  1. **1-ULP rounding mismatch:** Fixed `0.9395 -> 0.9394` rounding inconsistency between docs and Python model.
  2. **`exp_lut` grid vs. continuous error:** Documented explicitly in `numeric_formats.md` that nearest-index lookup (no interpolation) causes ~5% max relative error on individual `exp` values, which is acceptable because Softmax renormalizes.

### Phase 3: SystemVerilog RTL & CDC/FDA Analysis
- **What it is:** Full synthesizable SystemVerilog implementation and static/CDC/FDA audit.
- **What was built:**
  - `rtl/pkg_params.sv`, `rtl/mac_unit.sv`, `rtl/pe.sv`, `rtl/systolic_array.sv`, `rtl/sram_buffer.sv`, `rtl/requant.sv`, `rtl/softmax_unit.sv`, `rtl/tile_controller.sv`, `rtl/attention_top.sv`
  - `docs/cdc_fda_analysis.md`
- **Errors Encountered & How They Were Tackled:**
  1. **Unreset register (`qkt_wr_slot_q`):** Caught during self-audit; added proper synchronous reset.
  2. **Vivado `xvlog -sv` catches (missed by Icarus):** Vivado flagged a forward declaration (`v_rd_data_active`) and a relative-path `$readmemh` failure for `exp_lut.hex`. **Fix:** Reordered declarations and replaced `$readmemh` with a synthesizable `case`-statement ROM in `softmax_unit.sv` (later backed by `scripts/sync_exp_lut.py` as a single source of truth).
  3. **Cycle count reconciliation:** `decode_step` took ~3,273–3,287 cycles vs. the idealized Phase 2 formula; reconciled into serial divider cost, two-pass `PV` execution, and DMA backpressure.
- **Verification:** `iverilog -g2012 -Wall` (`0` errors/`0` warnings) and `Vivado 2025.2 xvlog -sv` (`0` errors/`0` warnings).
 
### Phase 4: Verification Suite (Native SV + Cocotb)
- **What it is:** Automated bit-exact verification against the Python golden model across corner cases and randomized seeds.
- **What was built:**
  - `scripts/sync_exp_lut.py`, `scripts/compare.py`, `scripts/run_phase4.py`
  - `tb/Makefile` and 6 `cocotb` testbenches (`tb_mac_unit.py`, `tb_pe.py`, `tb_systolic_array.py`, `tb_softmax_unit.py`, `tb_attention_top.py`, `tb_random.py`)
  - 7 native SystemVerilog testbenches (`tb/sv/tb_*_sv.sv`)
  - `results/phase4_coverage.json` and `docs/verification_status.md`
- **Errors Encountered & How They Were Tackled:**
  1. **`cocotb` `DmaResponder.run()` pre-edge race:** Sampling `dma_rd_req_ready` / `dma_wr_ready` *after* `RisingEdge(clk)` caused a 1-cycle handshake mismatch. **Fix:** Captured `prev_req_ready` / `prev_wr_ready` *before* `RisingEdge(clk)`. Verified by reverting the fix (confirmed `40,000`-cycle timeout) and reapplying (`PASS` in `19.74 s`).
  2. **SV backpressure timing audit:** Verified `tb/sv/tb_attention_top_sv.sv` uses continuous `assign` off a registered counter settling before the clock edge, avoiding the race.
  3. **`int40` overflow rediscovery:** Randomized seed `rand_12_int40_stress_512` hit `|O_acc| = 2,147,483,648 > INT32_MAX`, proving the `int40` accumulator is required.
- **Verification:** All `6/6` `cocotb` testbenches pass live on `iverilog 12.0`.

### Phase 5: Results, Vivado Synthesis & Packaging
- **What it is:** Generating final traffic/energy plots, running Vivado OOC synthesis, and packaging documentation.
- **What was built:**
  - `scripts/generate_phase5_results.py`, `results/bytes_per_token.csv` (42 rows), `results/bytes_per_token.png`, `results/energy_and_ai.png`
  - `results/synthesis_report.txt` (Vivado 2025.2 OOC on `xc7a100tcsg324-1`)
  - `README.md`, `docs/pitch.md`, `tests/test_phase5_deliverables.py`
- **Errors Encountered & How They Were Tackled:**
  1. **Timing closure at `10 ns` (100 MHz):** Initial synthesis missed `10 ns` timing. **Fix:** Retargeted constraint to `25.0 ns` (`40 MHz`), achieving positive timing closure (`WNS = +2.351 ns`, `TNS = 0.000 ns`, `44.15 MHz` estimated Fmax).
  2. **Stale test count in `docs/pitch.md`:** Updated `51/51` to `55/55` to match the final `pytest` suite.
- **Verification:** `python -m pytest -v` -> `55 passed in 1.87s` (`0` warnings).

---

## 3. Methodology: How to Run, Simulate, and Observe

Run all commands from the repository root (`EdgeDecode/`).

### Step 1: Run Python Golden Model & Deliverable Tests
```powershell
python -m pytest -v
```
- **What to observe:** `55 passed` with `0` warnings. This verifies the golden model, quantization math, traffic/energy invariants, and Phase 5 deliverables.

### Step 2: Check `exp_lut` Single Source of Truth
```powershell
python scripts/sync_exp_lut.py --check
```
- **What to observe:** Confirms `model/vectors/exp_lut.hex` and the `case`-statement ROM in `rtl/softmax_unit.sv` match 256/256 entries.

### Step 3: Run Native SystemVerilog Verification Suite
```powershell
python scripts/run_phase4.py
```
- **What to observe:** Compiles with `iverilog -g2012 -Wall` (`0` errors/`0` warnings), runs all 7 SV testbenches, checks bit-exactness against `model/vectors/*.hex` with `0` X/Z states, and updates `results/phase4_coverage.json`.

### Step 4: Run Live Cocotb Testbenches
```bash
# Using tb/Makefile with cocotb 2.1.0 + iverilog 12.0 (note: pytest tb/ collects 0 items)
make -C tb SIM=icarus all
```
- **What to observe:** All `6/6` `cocotb` testbenches (`tb_mac_unit`, `tb_pe`, `tb_systolic_array`, `tb_softmax_unit`, `tb_attention_top`, `tb_random`) report `PASS`.

### Step 5: Regenerate Phase 5 Traffic & Energy Results
```powershell
python scripts/generate_phase5_results.py
```
- **What to observe:**
  - `results/bytes_per_token.csv` (42 rows)
  - `results/bytes_per_token.png` & `results/energy_and_ai.png`
  - **Key `T=1024` numbers:**
    - **Decode:** `131,200 B/tok` vs `278,784 B/tok` (`2.12x` DRAM reduction, `AI = 1.9980 OP/B`, `21,216.71 nJ/tok`)
    - **Prefill (`Br=64`):** `2,176 B/tok` vs `16,896 B/tok` (`7.76x` DRAM reduction, `AI = 120.4706 OP/B`, `411.75 nJ/tok`)
    - *(Energy numbers use Horowitz ISSCC 2014 45 nm constants as a generic academic reference.)*

### Step 6: Inspect Vivado Synthesis Report
Open `results/synthesis_report.txt`:
- **Target:** Artix-7 `xc7a100tcsg324-1` (`25.0 ns` / `40 MHz` OOC)
- **Utilization:** `21,561` LUTs (`34.01%`), `16,514` FFs (`13.02%`), `0` Latches, `21.5` BRAMs, `50` DSP48E1
- **Timing & Power:** `WNS = +2.351 ns`, `WHS = +0.256 ns`, `44.15 MHz` est. Fmax, `0.223 W` total power.

---

## 4. Required Devices, Tools & Hardware Execution

### Software & PC Requirements (Simulation & Synthesis) 
- **OS:** Windows 10/11 or Linux
- **Python:** Python 3.13+ with `numpy`, `pytest`, `matplotlib`, `cocotb 2.1.0`
- **Simulators:** Icarus Verilog 12.0 (`iverilog`/`vvp`)
- **FPGA Synthesis:** Xilinx Vivado 2025.2 (for Artix-7 OOC synthesis)

### Can This Run on Real Hardware?
- **FPGA (Yes):** `attention_top.sv` is fully synthesizable SystemVerilog and already closes timing at `40 MHz` on an **Artix-7 `xc7a100tcsg324-1`** (e.g., Digilent Nexys A7-100T or Arty A7-100T). To run live on an FPGA board, you wrap `attention_top` with an AXI/DMA bridge to a host CPU (like MicroBlaze or Zynq ARM) that feeds `Q, K, V` tiles and reads back `O`.
- **ASIC / Sky130 (Linux Flow Status):** For an ASIC tape-out flow (OpenLane Sky130), the RTL targets a Linux environment with Yosys, Verilator, OpenSTA, and OpenLane. Subsequent `2026-12-31` Linux runs verified Yosys Sky130 synthesis (with caveats), `sv2v` equivalence, and `cocotb` `SIM=verilator` (`6/6`), while valid buffered OpenSTA timing and OpenLane RTL-to-GDSII remain unexecuted (`N`). See [`verification_status.md`](verification_status.md) for the authoritative ledger.

---

## 5. Honest Verification Ledger

Every claim in this project is backed by a specific tool in `docs/verification_status.md` and `README.md`:
- **Verified Live (`Y`):** `pytest` (`55/55`), `iverilog 12.0` (`0` errors/`0` warnings, `6/6` `cocotb`, `7/7` native SV), `Vivado 2025.2 xvlog -sv` (`0` errors/`0` warnings), `Vivado 2025.2` OOC synthesis (`WNS = +2.351 ns`, `0` latches).
- **Not Run on Windows (Historical Early Snapshot — see `docs/verification_status.md` for `2026-12-31` Linux updates):** In this early Windows snapshot, Yosys `proc_dff`, Verilator (`SIM=verilator`), and OpenLane Sky130 (`130 nm`) PnR were marked `N`. Post-bugfix Linux runs later verified Yosys (w/ caveats) and Verilator (`6/6`), while valid OpenSTA timing and OpenLane PnR remain **`N`**. 
