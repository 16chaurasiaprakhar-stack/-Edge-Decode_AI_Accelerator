# EdgeDecode Pre-Phase-5 Verification Status & Audit Ledger

This document records the SystemVerilog DMA backpressure timing audit, live `cocotb` execution results across all six testbenches, and the end-to-end Phases 1–4 verification ledger prior to Phase 5 Linux/ASIC handoff.

---

## 1. SystemVerilog DMA Backpressure Timing Audit

Audited `tb/sv/tb_attention_top_sv.sv` (`103-143`), `tb/sv/tb_random_sv.sv` (`108-148`), and `rtl/attention_top.sv` (`522, 605, 635, 1376, 1403`).

### 1.1 Signal Generation & Stratified Event Queue Trace
- **Testbench Ready Generation**: 
  - `tb/sv/tb_attention_top_sv.sv:103-104`: `dma_rd_req_ready` and `dma_wr_ready` are driven by continuous `assign` statements from the registered cycle counter `bp_cyc` (`(!bp_enable) || ((bp_cyc % 5) != 0)` and `((bp_cyc % 4) != 0)`).
  - `tb/sv/tb_random_sv.sv:108-109`: `dma_rd_req_ready` and `dma_wr_ready` are driven by continuous `assign` statements from the registered LFSR `lfsr_r` (`(p_bp == 0) || (lfsr_r[2:0] != 3'd0)` and `(lfsr_r[4:3] != 2'd0)`).
- **Clock-Edge Execution Order (IEEE 1800 Active vs. NBA Regions)**:
  1. **Pre-edge steady state**: Prior to `posedge clk`, `bp_cyc` / `lfsr_r` and all `attention_top` FSM/counter flip-flops hold their previous-cycle NBA values; continuous `assign` nets (`dma_rd_req_ready`, `dma_wr_ready`, `dma_rd_req_valid`, `dma_wr_valid`) have settled to stable pre-edge logic levels.
  2. **Active region at `posedge clk`**: Both DUT `always_ff @(posedge clk ...)` blocks (`attention_top.sv:522, 605` evaluating `dma_rd_req_valid && dma_rd_req_ready`; `attention_top.sv:1403` evaluating `dma_wr_ready` inside `STO_SEND`) and testbench `always_ff @(posedge clk ...)` blocks (`tb_attention_top_sv.sv:115, 119, 138`; `tb_random_sv.sv:120, 124, 143`) evaluate their RHS handshake expressions simultaneously against the **pre-edge** values of `bp_cyc` / `lfsr_r`. Simultaneously, `bp_cyc <= bp_cyc + 1` (`tb_attention_top_sv.sv:114`) and `lfsr_r <= ...` (`tb_random_sv.sv:119`) only *schedule* non-blocking assignments—they do not alter `dma_rd_req_ready` or `dma_wr_ready` during Active-region RHS sampling.
  3. **NBA region & post-edge settling**: Scheduled NBAs commit (`lq_req_cnt`, `lkv_req_cnt`, `sto_idx`, `rd_p1_valid`, `dma_rd_valid`, `o_mem`, and `bp_cyc` / `lfsr_r`), after which the continuous `assign` statements re-evaluate in zero time so the next cycle's `ready` and `valid` signals stabilize well ahead of the following `posedge clk`.

### 1.2 Beat-Count Parity & `cocotb` Pre-Edge Revert-and-Confirm Proof
- Because `attention_top` and the SV testbenches evaluate the exact same boolean predicates (`dma_rd_req_valid && dma_rd_req_ready` and `dma_wr_valid && dma_wr_ready`) in the same Active region before `bp_cyc`/`lfsr_r` commits in NBA, there is **zero race condition** and exact `1:1` beat-count parity on both read requests and write beats.
- In Python `cocotb` (`tb/tb_attention_top.py`), updating `dma_rd_req_ready` / `dma_wr_ready` inside `DmaResponder.run()` before checking `req_v & ready` after `RisingEdge(dut.clk)` compares the *pre-edge* `valid` against the *post-edge* `ready`. Capturing `prev_req_ready` and `prev_wr_ready` prior to updating `ready` restores exact SV Active-vs-NBA pre-edge sampling semantics.
- **Revert-and-confirm sanity check**: Reverting `DmaResponder.run()` to post-update sampling causes `tb_attention_top` (`decode_step`) to hit the `40,000`-cycle timeout (`AssertionError: Timeout after 40000 cycles`), whereas restoring `prev_req_ready` / `prev_wr_ready` passes the full `tb_attention_top` suite in `19.74 s`, confirming the pre-edge fix is load-bearing.
- **Cycle-count alignment across backpressure setups (`decode_step`, `T=32`)**: Measured cycle counts differ only by backpressure cadence and `1`-cycle start accounting: `3,273` cycles in Phase 3 scratch (`%11/%13` sparse stalls), `3,286` cycles in `tb/sv/tb_attention_top_sv.sv` (`%5/%4` stalls, counting `while (!done)` after `@(negedge clk)` start deassertion), and `3,287` cycles in `tb/tb_attention_top.py` (`%5/%4` stalls, `1`-cycle start-edge loop alignment).

---

## 2. Live `cocotb` Testbench Status (`cocotb 2.1.0` + `iverilog 12.0`) 

Executed individually via `cocotb_tools.runner.get_runner("icarus")` (`timescale=("1ns", "1ps")`):

| Testbench Module | RTL Top | Status | Cases | Sim Time | Real / Wall Time | Notes |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- |
| `tb/tb_mac_unit.py` | `mac_unit` | **PASS** | 1/1 | `209.00 ns` | `0.09 s` / `1.06 s` | Signed `int8*int8` & unsigned `uint8*int8` + 200 random |
| `tb/tb_pe.py` | `pe` | **PASS** | 1/1 | `122.00 ns` | `0.09 s` / `1.13 s` | Reset, `clear_acc`, `en=0` hold, 1-cycle pass-through |
| `tb/tb_systolic_array.py` | `systolic_array` | **PASS** | 1/1 | `2,441.00 ns` | `0.45 s` / `1.59 s` | `unit_mac`, 4x `K`-slice, bubbles, `PV_LO`/`PV_HI` |
| `tb/tb_softmax_unit.py` | `softmax_unit` | **PASS** | 2/2 | `87,250.00 ns` | `0.72 s` / `2.08 s` | `exp_lut` 256/256, `unit_softmax`, `int40` div, ties |
| `tb/tb_attention_top.py` | `attention_top` | **PASS** | 1/1 | `1,203,720.00 ns` | `25.73 s` / `27.30 s` | 7 Phase 1 cases + `H=2` multi-head w/ backpressure |
| `tb/tb_random.py` | `attention_top` | **PASS** | 1/1 | `3,642,270.00 ns` | `61.73 s` / `75.86 s` | `20/20` randomized seeds (`100..119`), 0 mismatches |

All `6/6` `cocotb` testbenches pass live with `0` failures and `0` mismatches alongside the native SystemVerilog `iverilog`/`vvp` suite (`scripts/run_phase4.py`).

---

## 3. End-to-End Verification Ledger (Phases 1–4) 

| Claim | Tool That Verified It | Verified Live Y/N |
| :--- | :--- | :---: |
| Phase 1: Float Transformer KV-cache decode vs. prefill (`< 1e-5`), causal invariance (`0.0`), `online_softmax_float` vs. float64 (`< 1e-6`) | `pytest` (`tests/test_float_transformer.py`, 39 tests) | **Y** |
| Phase 1: Integer online Softmax & dyadic requantization bit-exact vs. independent Python across 55+ seeds, `T=1024` `int40` stress, `cos >= 0.99` (`min=0.999655`) | `pytest` (`tests/test_int8_quant_and_softmax.py`, 4 tests) | **Y** |
| Phase 1: 69 `.hex` vectors + `manifest.json` round-trip (`0` mismatches) & `baseline_traffic.py` traffic/energy algebra (`Br=64`, `T in [16..1024]`) | `pytest` (`tests/test_hex_vectors_and_traffic.py`, 3 tests) | **Y** |
| Phase 2: `arithmetic_intensity.md`, `numeric_formats.md`, `architecture.md`, `diagram.png` consistency vs. Phase 1 code | Python verification checks, `read_file` visual inspection, `pytest` (`46/46`, `0` warnings) | **Y** |
| Phase 3: All 9 `rtl/*.sv` modules compile with `0` errors and `0` warnings under Icarus | `iverilog 12.0` (`iverilog -g2012 -Wall -s attention_top`) | **Y** |
| Phase 3: All 9 `rtl/*.sv` modules analyze & elaborate with `0` errors and `0` warnings under Vivado | Vivado 2025.2 (`xvlog.bat -sv`, `xelab.bat`) | **Y** |
| Phase 3: `attention_top` OOC synthesis (`0` errors, `0` critical warnings, `0` inferred latches, self-contained `exp_lut_lookup`, `21,561` LUTs / `16,514` FFs / `21.5` BRAMs / `50` DSP48E1 on `xc7a100tcsg324-1`) | Vivado 2025.2 (`vivado.bat -mode batch`, `synth_design -rtl` + `synth_design -mode out_of_context`) | **Y** |
| Phase 3: Yosys Sky130 synthesis (post-bugfix `2026-12-31`, `attention_top`, `sv2v`-converted netlist, `-flatten -noabc`, `abc -fast`, `sky130_fd_sc_hd__tt_025C_1v80.lib`) — `764,597` cells (`sky130_fd_sc_hd__*`), `8,397,343.72 um2`, `167,936` `edfxtp_1` FFs (`65.59%` sequential), `0` inferred latches, `0` `$mem`, `308.92s` wall (`302.60s` Yosys, peak `2150.03 MB` internal / `3908.18 MB` OS RSS). Caveats: latch check from `proc` pass; run used `-flatten`, `abc -fast`, and an `sv2v`-converted netlist; memory mapped to flip-flops (no SRAM macro), `check` reported `99` warnings, no Sky130 timing claim. | `Yosys 0.64+26` + `sv2v` (Linux) | **Y** (w/ caveats) |
| Linux `sv2v` equivalence check (post-bugfix `2026-12-31`: `10/10` `tb_attention_top_sv` cases, `28/28` hex files, `0` mismatches, `0` X/Z) | `iverilog 14.0` + `scripts/compare.py` (Linux) | **Y** |
| Linux OpenSTA (post-bugfix `2026-12-31`, `sky130_fd_sc_hd__tt_025C_1v80.lib`, `764,597` leaf cells) — ran to completion, no valid timing result (pre-layout, unbuffered fanout; `tns max -48,903,344.00 ns`, `wns max -70,080.45 ns`, single inverter `_0608326_/Y` = `69,223.969 ns`, hold `+0.081 ns` MET) | `OpenSTA 3.1.0` (Linux) | **N** |
| Phase 4: `exp_lut_lookup` `256/256` entry parity with `model/vectors/exp_lut.hex` | `python scripts/sync_exp_lut.py --check` & `pytest` (`tests/test_phase4_suite.py`) | **Y** |
| Phase 4: Native SV unit & `attention_top` TBs (`0` errors, `0` warnings, `0` mismatches, `0` X/Z) + `28/28` dumped hex comparisons | `iverilog 12.0 -g2012 -Wall` + `vvp` + `scripts/compare.py` via `scripts/run_phase4.py` | **Y** |
| Phase 4: 20-seed randomized SV regression (`rand_00..rand_19`, incl. `int40` `|O_acc|=2^31 > INT32_MAX`, all-masked rows, `0` mismatches, `0` X/Z) & 15-bucket `results/phase4_coverage.json` | `iverilog 12.0` + `vvp` (`tb/sv/tb_random_sv.sv`) + `scripts/compare.py` via `scripts/run_phase4.py` | **Y** |
| Phase 4: All 9 `rtl/*.sv` + all 7 `tb/sv/*.sv` compile with `0` errors and `0` warnings under Vivado | Vivado 2025.2 (`xvlog.bat -sv`) | **Y** |
| Phase 4: All 6 `cocotb` TBs (`tb_mac_unit`, `tb_pe`, `tb_systolic_array`, `tb_softmax_unit`, `tb_attention_top`, `tb_random`) pass live (`0` mismatches) | `cocotb 2.1.0` + `iverilog 12.0` (`cocotb_tools.runner.get_runner("icarus")`) | **Y** |
| Phase 4: Full `pytest` suite (`55/55` tests across Phases 1, 4 & 5, `0` warnings) | `pytest` (`python -m pytest -v`) | **Y** |
| Phase 5: Traffic/energy CSV & plots (`results/bytes_per_token.csv` 42 rows, `bytes_per_token.png`, `energy_and_ai.png`) vs. `model/baseline_traffic.py` | `python scripts/generate_phase5_results.py` & `read_file` visual inspection | **Y** |
| Phase 5: `results/synthesis_report.txt` post-bugfix (`2026-12-31`: `21,203` LUTs, `17,034` FFs, `0` Latches; timing closes at `50 MHz` [`20 ns`, `WNS +3.356 ns`, `TNS 0.000 ns`, OOC only]; `10 ns` target not met [`WNS -6.644 ns`, `1,204` failing endpoints]; est. Fmax `60.08 MHz`, out-of-context synthesis only, no P&R, no board run) | Vivado 2025.2 (`synth_design -mode out_of_context`) | **Y** |
| AXI-Stream wrapper `rtl/attention_axis_wrapper.sv` + `tb/sv/tb_axis_wrapper_sv.sv` (`decode_step` & `prefill_causal`, CSR readback/W1C, **mid-run CSR write-protection test**, `tlast`, `0` errors, `0` X/Z) — **simulation-verified only** | `iverilog 12.0 -g2012 -Wall` + `vvp` + Vivado 2025.2 `xvlog.bat -sv` | **Y** |
| Phase 4/5: `cocotb` `SIM=verilator` (`6/6` PASS live on post-bugfix `2026-12-31`: `INT8_MIN`/`INT8_MAX` C++ bug GONE, `0` `WIDTHTRUNC`, `0` `UNOPTFLAT`; `test_mac` `0.01s`, `test_pe` `0.00s`, `test_systolic` `0.02s`, `test_softmax` `0.36s`, `test_top` `8.43s`, `test_random` `24.90s`). Caveat: strict `--Wall` reports `27` `UNUSEDSIGNAL`/`UNUSEDPARAM` warnings (suppressed via `EXTRA_ARGS` in `tb/Makefile`; per-target `SIM_BUILD` isolates builds). | `Verilator 5.052` + `cocotb 2.1.0` (Linux) | **Y** (w/ caveats) |
| Phase 5: OpenLane / Sky130 ASIC RTL-to-GDSII flow (synthesis, P&R, STA, DRC, LVS) | OpenLane / Sky130 PDK (not executed) | **N** |

---

## 4. `2026-12-31` Principal-Level Bug-Fix & Hardening Log
 
All fixes below were applied, synced 9/9 into `openlane/attention_top/src/`, and re-verified live on Windows (`pytest 55/55`, `run_phase4.py 28/28 hex + 20/20 random`, `tb_axis_wrapper_sv 2/2`, `cocotb 6/6` on Icarus, `demo/run_demo.ps1 2/2`, Vivado 2025.2 `xvlog -sv` 0 warnings & OOC synthesis `0 errors / 0 critical warnings / 0 latches`):

1. **P1 (`rtl/attention_top.sv`):** Latched `lat_seq_len_kv` (clamped `<= 2040`) and `lat_causal` on `start_eff && !busy && !done` and wired `gen_sm_mask` (`smf_mask_comb`) to them instead of live `cfg_seq_len_kv`/`cfg_causal`.
2. **P2 (`rtl/attention_axis_wrapper.sv`):** Added `!core_busy && !core_done && !start_r` write-protection on CSRs `0x1..0x7` (verified by mid-run mutation test in `tb/sv/tb_axis_wrapper_sv.sv`) and documented synchronous `aresetn` contract.
3. **P2 (`rtl/attention_top.sv`):** Guarded `dma_rd_ready` with `(lq_resp_cnt < lq_total_beats)` and `(lkv_resp_cnt < lkv_total_beats)` to prevent swallowing a beat during the 1-cycle `lq_init_active` tail under 0-latency streaming DMA. 
4. **P2 (`rtl/tile_controller.sv`):** Added safe bounds clamping (`cfg_seq_len_q <= 1984`, `cfg_seq_len_kv <= 2040`) using 12-bit intermediate sums and fixed all 3 Verilator `WIDTHTRUNC` warnings (`n_sub_comb`, `n_q_blocks`, `n_kv_tiles`).
5. **P2 (`rtl/pkg_params.sv`):** Removed unused `INT8_MIN` / `INT8_MAX` localparams that collided with `<stdint.h>` macros in Verilator 5.052 (`INT8_MIN_Q` / `INT8_MAX_Q` remain).
6. **P3 (`rtl/softmax_unit.sv`, `tb/sv/tb_softmax_unit_sv.sv`):** Removed unused `EXP_LUT_HEX` parameter left over from `$readmemh` removal.
7. **Build/Constraint fixes:** Changed `tb/Makefile` `clean:` → `clean::` (`cocotb 2.1.0` compatibility), isolated per-target `SIM_BUILD` directories (`$(BUILD_DIR)/cocotb_*`) + added `-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM` for `SIM=verilator`, and replaced `remove_from_collection` in `openlane/attention_top/constraints.sdc` with OpenSTA-compatible `foreach` loop.
8. **Cross-OS Verification (`2026-12-31` Linux run confirmed 9/9 RTL SHA256 match):** `pytest 55/55` (`2.95s`), `exp_lut 256/256`, `run_phase4.py` (`28/28` hex, `20/20` random), `tb_axis_wrapper_sv 2/2`, `demo` (`3,290` / `32,979` cyc), `cocotb 6/6` on **Icarus 14.0**, `cocotb 6/6` on **Verilator 5.052** (`INT8_MIN`/`INT8_MAX` C++ bug **gone**, `0` `WIDTHTRUNC`, `0` `UNOPTFLAT`), `sv2v` equivalence **`10/10` TB cases & `28/28` hex (`0` mismatches)**, **Yosys `0.64+26` Sky130** (`764,597` cells, `8,397,343.72 um2`, `0` latches, `0` `$mem`). OpenSTA remains **`N`** (pre-layout unbuffered timing invalid); OpenLane PnR remains **`N`**.
 
