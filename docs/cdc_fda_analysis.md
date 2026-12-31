# EdgeDecode Phase 3 CDC, RDC, and Functional Design Audit (FDA)

This document records the Clock Domain Crossing (CDC), Reset Domain Crossing (RDC), and Functional Design Audit (FDA) across all nine SystemVerilog RTL files in `rtl/` (`pkg_params.sv`, `mac_unit.sv`, `pe.sv`, `systolic_array.sv`, `sram_buffer.sv`, `requant.sv`, `softmax_unit.sv`, `tile_controller.sv`, `attention_top.sv`).

---

## 1. Clock & Reset Architecture Summary

- **Single Synchronous Clock Domain (`clk`)**: All stateful modules (`tile_controller`, `sram_buffer`, `systolic_array`, `pe`, `requant`, `softmax_unit`, and `attention_top` DMA/sub-engine FSMs) operate exclusively on `posedge clk`. No derived clocks, clock dividers, or combinational clock gates exist in RTL.
- **2-FF Reset Synchronizer (`attention_top.sv:52-65`)**: External active-low reset `rst_n` drives only two dedicated flip-flops (`rst_sync_ff1`, `rst_sync_ff2`) in an async-assert, sync-deassert topology (`always_ff @(posedge clk or negedge rst_n)`). All downstream functional registers and SRAM output registers use `negedge rst_n_sync` exclusively.
- **Optional External Start Synchronizer (`attention_top.sv:5, 67-80`)**: Parameter `SYNC_START` (`0` for synchronous host bus, `1` for asynchronous host trigger) selects a 2-FF `clk`-domain synchronizer (`start_sync_ff1/ff2`, reset by `rst_n_sync`) producing `start_eff`.

---

## 2. CDC & RDC Audit Matrix

| Module | Clock(s) | Reset Domain | External / Cross-Domain Signals | Hazard Status & Contract |
| :--- | :--- | :--- | :--- | :--- |
| `pkg_params.sv` | N/A | N/A | Package constants/enums only | **Clean** |
| `mac_unit.sv` | Comb. | None | Pure combinational datapath | **Clean** |
| `pe.sv` | `clk` | `rst_n_sync` | Synchronous `clear_acc`, `en` | **Clean** (strict `if (!rst_n) ... else if (clear_acc)`) |
| `systolic_array.sv` | `clk` | `rst_n_sync` | Sync handshake (`start`, `in_valid`, `done`) | **Clean** |
| `sram_buffer.sv` | `clk` | `rst_n_sync` (outputs) | `mem` array unreset (1R1W SRAM macro) | **Clean** (`rd_data`/`rd_valid` use `negedge rst_n_sync`; `BANK_ML`/`BANK_OACC` cleared in HW by `lq_init_active`; `BANK_K`/`BANK_V` tail zero-padded by `lkv_pad_active`) |
| `requant.sv` | `clk` | `rst_n_sync` | Sync `valid_in` / `valid_out` | **Clean** |
| `softmax_unit.sv` | `clk` | `rst_n_sync` | Self-contained `exp_lut_lookup` 256-entry `case` ROM | **Clean** (ROM lookup captured synchronously on `sm_start`) |
| `tile_controller.sv` | `clk` | `rst_n_sync` | Sync CSR & sub-engine strobes | **Clean** |
| `attention_top.sv` | `clk` | `rst_n` -> `rst_n_sync` | `rst_n`, `start`, `cfg_*`, `dma_*` | **Clean** under quasi-static CSR contract (see below) |

### 2.1 CDC / RDC Findings & Synthesis Constraints
1. **Zero Internal RDC**: Because `rst_n` terminates strictly at `rst_sync_ff1`/`rst_sync_ff2` and every functional FF is clocked by `clk` and reset by `rst_n_sync`, there is no reset-domain crossing between functional blocks.
   - *Backend SDC requirement*: Apply `ASYNC_REG`/`dont_touch` on `rst_sync_ff1`, `rst_sync_ff2` (and `start_sync_ff1`, `start_sync_ff2` when `SYNC_START=1`), `set_false_path` on external `rst_n` input, and synchronous recovery/removal verification on `rst_n_sync`.
2. **Quasi-Static CSR Contract (`SYNC_START=1`)**: `attention_top.sv:96` and `tile_controller.sv:208` capture `cfg_n_heads`, `cfg_seq_len_q/kv`, `cfg_q_offset`, `cfg_causal`, `cfg_qk_m0/shift`, and `cfg_out_m0/shift/zp` on the cycle `start_eff` asserts. When `SYNC_START=1` is enabled for an asynchronous host trigger, all `cfg_*` CSR buses must remain static at least 1 `clk` cycle prior to asserting `start` and throughout `busy=1` (standard control-qualified multi-bit bundle; no multi-bit CDC skew risk when held static).
3. **DMA Interfaces**: `dma_rd_req_*`, `dma_rd_*`, and `dma_wr_*` operate strictly synchronously to `clk` via `valid/ready` handshakes.
4. **Yosys `proc_dff` Reset Compliance (Structural Audit; Linux Run Verified w/ Caveats)**: Yosys is **not installed on this Windows host**, so live Yosys elaboration was not executed here. Structural audit across all 21 `always_ff` blocks in `rtl/*.sv` confirms zero blocks combine `if (!rst_n || clear)` in the async reset branch. Subsequent Linux execution (`Yosys 0.64+26` + `sv2v`, `2026-12-31`) verified `0` inferred latches from the `proc` pass and `0` `$mem` cells with documented caveats (`-flatten -noabc`, `abc -fast`, `sv2v`-converted netlist, SRAM mapped to FFs, `99` `check` warnings, no Sky130 timing claim; see `docs/verification_status.md`).
5. **Phase 3 Lint & Synthesis Catches Resolved**:
   - **Complete functional FF reset coverage (`attention_top.sv:767-784`)**: Added `qkt_wr_slot_q <= 3'd0;` inside `if (!rst_n_sync)` (`attention_top.sv:775`), leaving zero unreset functional flip-flops across all 9 `rtl/*.sv` files.
   - **Declaration-before-use (`attention_top.sv:1422-1448`)**: Moved `v_rd_data_active`, `rou_val_packed`, `s_rd_data_scratch`, and `*_lo` declarations above the `always_comb` block at line 1449 (resolved Vivado `xvlog` `VRFC 10-3380` / `Synth 8-6901` forward-reference error).
   - **Self-contained `exp_lut` ROM (`softmax_unit.sv:47-311, 426-429`)**: Replaced `$readmemh("model/vectors/exp_lut.hex", ...)` with a self-contained 256-entry synthesizable `case` function `exp_lut_lookup` (`8'd0: 16'h8000` .. `8'd255: 16'h000B`), resolving Vivado `Synth 8-4445` / `Synth 8-3848` when invoked outside the repo root.

---

## 3. Functional Design Audit (FDA): Width, Sign, Latches, Memory & Timing

### 3.1 Bit-Width, Sign-Extension & Overflow Verification
- **`mac_unit.sv` (`9 x 9 -> 18 -> 32`)**: `a_ext = a_unsigned ? $signed({1'b0, a_in}) : $signed({a_in[7], a_in})` and `b_ext = $signed({b_in[7], b_in})` cover `[-128, 255] x [-128, 127]`, yielding `[-32640, 32385]`, safely within 18-bit signed `prod[17:0]`. Sign-extension to `32b` handles `d_k=32` `QK^T` (`<= 524,288`) and `B_c=8` `PV_LO`/`PV_HI` (`<= 261,120`) with >11 guard bits.
- **`requant.sv` (64-bit Dyadic Arithmetic)**: `val_64 * m0_64` (`|prod| <= 2^{62}`) + `round_shift_64` (`half = 64'sd1 <<< (sh - 1)` for `sh in [1, 62]`, `sh==0` bypass) + `zp_64` + final `[-128, 127]` clip matches `model/quantize.py:round_shift_int64` with zero `int64` wrap.
- **`softmax_unit.sv` (`Q26.5` / `UQ1.15` / `int40` / Divider)**:
  - `DELTA_WIDTH = 33` (`s_ext - m_new_ext`, `m_old_ext - m_new_ext`) prevents 32-bit signed overflow near `NEG_INF_INT32 = 32'shC000_0000`, and `is_msk` / `m_old_neginf` bypasses `exp_lut_lookup` directly.
  - `p_sum_20` (`8 x 16b <= 2^18`) and `l_acc` (`<= 2^{25}` at `T=1024`) stay well within `int32`.
  - `O_acc` (`signed [39:0]`) holds `|O_acc| <= 2^{32} < 2^{39}` at `T=1024`, widened to `int64` during `round_shift_15(o_in_64 * resc_alpha_64)` (`<= 2^{47}`).
  - Restoring divider (`div_dividend_init` `56b`, `div_cnt_r = 56`, `57` cycles) implements exact round-half-away-from-zero with `div_l_nonpos || div_o_zero -> 0` guard.
- **Lossless `BANK_OACC` `O_fp` Unpack (`attention_top.sv:1289, 1487`)**: `FDV_WAIT` stores `{{8{div_o_fp[31]}}, div_o_fp}` in the `40b` lane, and `ROU` reads `oacc_rd_data[ri*40 +: 32]`, preserving the exact `32b` signed `Q16.15` quotient (`|O_fp| <= 128 * 2^{15} = 2^{22}`).
- **Sequence-Length Geometry Counters (`tile_controller.sv:76-82`)**: `cfg_seq_len_q/kv` (`11b`) and `n_kv_tiles` (`8b`) support `T <= 2040`; `n_q_blocks` (`5b`, `0..31`) supports `T <= 1984`, providing full headroom above `T = 1024` (`n_q_blocks = 16`, `n_kv_tiles = 128`).

### 3.2 Combinational Latches & SRAM Port Arbitration
- **Zero Inferred Latches**: Every `always_comb` block (`systolic_array.sv:48`, `requant.sv:61`, `attention_top.sv:704, 1449, 1491, 1520, 1577, 1589, 1657, 1713, 1722, 1749`) assigns full defaults at the top of the block and covers every `if/else` branch, confirmed by Vivado 2025.2 OOC synthesis (`Register as Latch = 0`).
- **1R1W SRAM Collision Avoidance**:
  - `BANK_Q[0:1]`, `BANK_K[0:1]`, `BANK_V[0:1]`, `BANK_S[0:1]`: Ping-pong bank selectors (`q_bank_sel`, `kv_bank_sel`, `s_bank_sel`) ensure concurrent DMA writes (`K,V` prefetch) and systolic/requant reads target opposite physical banks (`0` vs `1`).
  - `BANK_P`: Written in `ST_SOFTMAX_UPDATE`, read in `ST_SYSTOLIC_PV` (strictly disjoint FSM states).
  - `BANK_ML` & `BANK_OACC`: Read-modify-write accesses in `SMF_READ`/`SMF_WAIT`, `RSC_READ`/`RSC_WAIT`, `PV_ACC_READ`/`PV_ACC_WAIT`, and `FDV_READ`/`FDV_WRITE` are separated by `>= 2` cycles on any given address; simultaneous same-address read-during-write never occurs.

### 3.3 Critical Paths, Fanout & Glitch Analysis
- **Primary Combinational Critical Paths (ASIC Synthesis Focus)**:
  1. **`requant.sv` (`val_in -> out_int32/out_int8`)**: `32 x 31` signed multiply -> `64`-bit barrel shifter (`1 <<< (sh-1)`) -> `64`-bit add -> `64`-bit variable arithmetic right-shift (`>>> sh`) -> `zero_point` add -> `int8` compare/clip. Cleanly bracketed by SRAM/output registers (`1`-cycle path), but is the top candidate for 2-stage pipelining if targeting high clock frequencies on 130 nm Sky130.
  2. **`softmax_unit.sv` Stage 1 (`s_fp_flat -> m_new / alpha_fp / p_lane_r`)**: 3-level `8`-input `int32` max comparator tree -> `9` parallel `33`-bit subtractors -> `9` `256x16b` ROM lookups. Secondary critical-path candidate for registering `m_new_comb` before ROM read in high-frequency synthesis.
  3. **`pe.sv` (`a_in, b_in -> acc_out`)**: Short `9 x 9` multiplier + `32`-bit adder + `clear_acc/en` mux, fully registered locally at every PE boundary.
- **High-Fanout Nets**:
  - `rst_n_sync` drives all functional FFs (~`8,000+` bits including `64` PEs, `a_skew`/`b_skew`, `q_slice`/`k_slice`, `alpha_buf`, `pv_p_buf`); synthesis must insert a balanced reset buffer tree (`max_fanout` constraint).
  - `pe_clear_acc`, `pe_en`, and `a_unsigned` in `systolic_array.sv` drive `64` PEs (`fanout = 64`).
- **Glitch Immunity**: All SRAM enables (`*_wr_en`, `*_rd_en`) and PE controls (`pe_clear_acc`, `pe_en`) are combinational decodes of registered FSM states sampled strictly on `posedge clk`; zero signals feed asynchronous clock or reset pins.

---

## 4. Verification Summary

- **Vivado 2025.2 (`xvlog.bat -sv` & `vivado.bat -mode batch`, `xc7a100tcsg324-1`)**:
  - `xvlog -sv` across all 9 `rtl/*.sv` files: **0 errors, 0 warnings**.
  - `synth_design -rtl -top attention_top` + `synth_design -top attention_top -mode out_of_context`: **0 errors, 0 critical warnings, 0 inferred latches (`Register as Latch = 0`)**, `exp_lut` self-contained (`0` `Synth 8-4445` / `Synth 8-3848` / `Synth 8-6901`), and `Synthesis finished with 0 errors, 0 critical warnings and 0 warnings` (58 `Synth 8-6014` unused sequential element pruning notices during elaboration, primarily unused `d > r` stages of the triangular skew array in `systolic_array.sv`).
  - OOC resource utilization (`xc7a100tcsg324-1`): `21,561` Slice LUTs, `16,514` Flip-Flops (`16,469` FDCE + `45` FDPE, `0` Latches), `21.5` Block RAM tiles (`21 RAMB36E1 + 1 RAMB18E1`), `50` `DSP48E1`.
- **Static Compile (`iverilog -g2012 -Wall -s attention_top`)**: All 9 `rtl/*.sv` files compile individually and together with **0 errors and 0 warnings** (1D packed port vectors throughout; Yosys `proc_dff` structurally audited pending Phase 5 Linux execution).
- **End-to-End RTL Simulation (`vvp`)**: Verified bit-exact against Phase 1 golden `.hex` vectors with **0 mismatches** and **0 X/Z unknowns** across unit testbenches (`requant`, `softmax_unit`, `systolic_array`) and top-level `attention_top` simulation with 2-cycle read DMA latency and `ready/valid` backpressure across all 7 exported cases (`decode_step`, `prefill_causal`, `corner_zeros`, `corner_minmax`, `corner_extreme_scores`, `corner_masked_row`, `corner_back_to_back_tiles`) plus `H=2` sequential multi-head execution.
