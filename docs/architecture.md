# EdgeDecode Hardware Architecture Specification

This document defines the microarchitecture, systolic dataflow, cycle-count model, on-chip SRAM bank map, synchronous SRAM timing contract, and Phase 3 SystemVerilog RTL hierarchy for the EdgeDecode attention accelerator. All parameters and bit-widths are locked to `model/config.py`, `docs/numeric_formats.md`, `docs/arithmetic_intensity.md`, and `model/vectors/manifest.json`.

---

## 1. Architectural Overview & Sequential Head Execution

EdgeDecode executes scaled dot-product attention for one Transformer layer (`n_heads = 2`, `head_dim = d_k = 32`, `d_model = D = 64`) on a **single shared `8 x 8` integer systolic core** (`array_size = A = 8`, `64` PEs) paired with a unified on-chip SRAM subsystem (`sram_bytes = 65,536 B`).

### 1.1 Sequential Head-by-Head Execution (`H = 2`)
> **Locked Scope Decision**: Phase 3 RTL implements **sequential head-by-head execution (`H = 2`)** on a single `8 x 8` systolic core. **Two-head-parallel execution is explicitly out of scope** due to the `65,536 B` (`64 KB`) SRAM budget: replicating the `B_r = 64` ping-pong working set across 2 heads requires `2 x 27,136 B = 54,272 B` (leaving insufficient OpenRAM bank/routing margin once `exp_lut` and bank granularity are included), and full `2x` double-buffering across 2 heads (`2 x 45,056 B = 90,112 B`) exceeds `65,536 B`.

Rather than instantiating `H = 2` duplicate datapaths or splitting the `8 x 8` array into `4 x 4` sub-arrays, `attention_top.sv` executes heads **sequentially (`h = 0`, then `h = 1`)**:
- **Datapath & SRAM reuse**: Head `h = 0` owns the full `8 x 8` systolic array, `8`-lane online Softmax/rescaler, `requant` unit, and on-chip SRAM banks (`Q, K, V, S_fp, P_fp, m, l_acc, O_acc`). Once head `0` commits its `O_int8` slice to the host/DRAM interface, `tile_controller` clears the running Softmax state (`m <- NEG_INF_INT32`, `l_acc <- 0`, `O_acc <- 0`) and launches head `h = 1` on the exact same hardware.
- **Address stride**: External tensors are indexed per head with head-stride `d_k = 32` (`Q[h, r, :]`, `K[h, c, :]`, `V[h, c, :]`, `O[h, r, :]`), keeping per-head SRAM working sets independent of `n_heads` (`22,528 B` single-buffered or `27,136 B` ping-pong at `B_r = 64`, well inside `65,536 B`).
- **Execution modes**:
  - **Decode (`B_r = 1`, `T_q = 1`)**: Computes one new query vector `Q[h, 0, 0:32]` against `N_c = ceil(T / B_c)` K/V tiles (`B_c = 8`).
  - **Prefill (`B_r = 64`, `T_q = T`)**: Partitions `T` queries into `N_q = ceil(T / B_r)` outer query blocks of up to `B_r = 64` rows, streaming `K, V` tiles of `B_c = 8` through the `8 x 8` array (`8` row sub-tiles of `8` rows per `B_r = 64` block). Under `causal = 1`, K/V tiles with `c_start > r_end` are skipped by `tile_controller` without issuing DRAM reads or MACs.

---

## 2. `8 x 8` Systolic Array Dataflow & Cycle-Count Model

### 2.1 Output-Stationary (`OS`) Dataflow & Unified `9 x 9` PE Multiplier
The `8 x 8` `systolic_array.sv` uses an **Output-Stationary (OS)** dataflow:
- Each `pe[r][c]` (`0 <= r, c < 8`) holds an internal **signed 32-bit accumulator** (`int32`) and executes one MAC per cycle.
- **West-to-East flow (`a_in -> a_out`)**: Row `r` of the left-hand matrix (`Q` or `P_slice`) enters `pe[r][0]` delayed by **`r` cycles** (`0..7` cycle input skew).
- **North-to-South flow (`b_in -> b_out`)**: Column `c` of the right-hand matrix (`K^T` or `V`) enters `pe[0][c]` delayed by **`c` cycles** (`0..7` cycle input skew).
- **Unified `mac_unit.sv` for `QK^T` and `PV`**:
  - In **`QK^T` mode**, `a_in` (`Q_int8`) and `b_in` (`K_int8`) are both signed `int8` (`[-128, 127]`), accumulated into `S_int32` (`|S_int32| <= 32 * 128^2 = 524,288`, fits in `int32`).
  - In **`PV` mode**, `P_fp` is unsigned `UQ1.15` (`[0, 32768]`, 16-bit) while `V_int8` is signed `int8`. To reuse the exact `8 x 8` PE array with **zero approximation** and **bit-exact parity** with `model/attention_int8.py`, `P_fp` is split into two 8-bit unsigned byte-slices (`P_lo = P_fp[7:0]`, `P_hi = P_fp[15:8]`). Each PE's `mac_unit.sv` sign-extends `b_in` to 9 bits and extends `a_in` to 9 bits controlled by `a_unsigned` (`0` for `int8`, `1` for `uint8`), forming a `9 x 9` signed multiplier:
    $$\text{PV}_{\text{tile}} = \left(\text{MAC}(P_{\text{hi}}, V_{\text{int8}}) \ll 8\right) + \text{MAC}(P_{\text{lo}}, V_{\text{int8}})$$
  - For a single `B_c = 8` tile, `|PV_tile| <= 8 * 32,768 * 128 = 2^25 = 33,554,432 << 2^31 - 1`, so the PE's 32-bit accumulator never overflows; widening to signed 40-bit `O_acc` (`int40`) occurs when `softmax_unit.sv` adds `PV_tile` to `round_shift(O_acc * alpha_fp, 15)`.
  - **Area vs. Control Trade-off (`9 x 9` Two-Pass vs. `17 x 9` / `16 x 8` Single-Pass)**: A single-pass native `17 x 9` (or `16 x 8` unsigned/signed) PE multiplier would halve `PV` MAC cycles (`278` vs. `534` cycles per prefill tile) and simplify `tile_controller` by eliminating the `P_lo`/`P_hi` slice loop—an attractive trade-off on FPGA targets with built-in `18 x 18` DSP blocks. However, for the Phase 3 **ASIC (`Sky130`) target**, `64` PEs with `17 x 9` multipliers roughly double PE multiplier area while leaving the upper 8 bits idle during `QK^T`. EdgeDecode therefore **locks the two-pass `9 x 9` byte-sliced `PV` MAC** for Phase 3.

### 2.2 `K`-Slice Folding (`d_k = 32 -> 4` Passes of `8`) & Skew Timing
- **`QK^T` (`[B_sub x 32] @ [32 x 8]`)**: Because `d_k = 32 = 4 * A`, the inner reduction is folded into **`d_k / A = 4` consecutive `K`-slices of length `8`** (`k = 0..7, 8..15, 16..23, 24..31`). Under OS dataflow, the `4` slices stream **back-to-back into the array without draining partial sums** between slices (`32` consecutive MAC cycles at `PE[0,0]`), followed by a single drain of `S_int32`.
- **Skew & Drain**:
  - Corner-to-corner wavefront propagation across the `8 x 8` mesh adds **`2 * (A - 1) = 14` cycles** (`7` cycles input skew along row `r` + `7` cycles along col `c`; in decode with `B_r = 1`, only row `0` is active so skew is `A - 1 = 7` cycles).
  - Result drain takes **`A = 8` cycles** in prefill (shifting out `8` rows while the next sub-tile's input skew can overlap) or **`1` parallel cycle** for the single active row in decode (`8` column registers).
- **`PV` (`[B_sub x 8] @ [8 x 32]`)**: Inner dimension `B_c = 8` equals `A = 8` (`1` `K`-slice per output tile), tiled across `d_k / A = 4` column blocks of `8` and `2` byte-slices (`P_lo`, `P_hi`), giving `4 * 2 = 8` array passes of `8` MAC cycles per `(B_sub x 8)` input tile.

### 2.3 Per-Tile and Per-Head Cycle-Count Equations
Let `N_c = ceil(T / B_c)` (`B_c = 8`), `N_q = ceil(T / B_r)` (`B_r = 64`), `N_sub = ceil(B_r_eff / A)` (`8` for `B_r_eff = 64`), `N_col = d_k / A = 4`, and `B_r_eff = min(B_r, T - i * B_r)`. Using `8`-lane SIMD throughput for `requant.sv` and `softmax_unit.sv` (`max/sub/LUT/sum` and `O_acc` rescaling) and `1` element/cycle pipelined throughput for the shared `round_div_int64` divider:

1. **Decode (`B_r = 1`, single active row `0`)**:
   - `C_qkt_dec = d_k + (A - 1) + 1 = 32 + 7 + 1 = 40` cycles (`4` `K`-slices of `8` back-to-back).
   - `C_req_qk_dec = ceil(B_c / 8) = 1` cycle (plus `1`-cycle register stage merged into Softmax feed).
   - `C_sm_dec = B_c + 2 = 10` cycles (`8` LUT/sum cycles + `2` control/alpha cycles).
   - `C_resc_dec = d_k / 8 = 4` cycles (`O_acc` rescaling; **`0` cycles** on tile `j = 0` since `alpha_fp = 0`).
   - `C_pv_dec = N_col * 2 * B_c + (A - 1) + 1 = 4 * 2 * 8 + 7 + 1 = 72` cycles (pipelined across the `4` column blocks and `2` byte-slices).
   - **Per-tile**: `C_tile0_dec = 40 + 1 + 10 + 72 = 123` cycles; `C_tilej_dec = 123 + 4 = 127` cycles (`j >= 1`).
   - **Final division & requant**: `C_div_dec = d_k = 32` cycles, `C_req_out_dec = d_k / 8 = 4` cycles (`36` cycles total).
   - **Exact per-head and 2-head decode cycles**:
     $$C_{\text{head, dec}}(T) = 123 + 127 \cdot (N_c - 1) + 36, \qquad C_{\text{layer, dec}}(T) = 2 \cdot C_{\text{head, dec}}(T)$$

2. **Prefill (`B_r = 64`, `N_sub = 8` row sub-tiles when `T >= 64`)**:
   - `C_qkt_pref = N_sub * d_k + 2 * (A - 1) + A = 8 * 32 + 14 + 8 = 278` cycles (`150` cycles when `T = 32, N_sub = 4`).
   - `C_req_qk_pref = (B_r_eff * B_c) / 8 = 64` cycles (`32` cycles when `B_r_eff = 32`).
   - `C_sm_pref = (B_r_eff * B_c) / 8 = 64` cycles.
   - `C_resc_pref = (B_r_eff * d_k) / 8 = 256` cycles (`0` cycles on tile `j = 0`).
   - `C_pv_pref = N_sub * N_col * 2 * B_c + 2 * (A - 1) + A = 8 * 4 * 2 * 8 + 14 + 8 = 534` cycles (`278` cycles when `T = 32, N_sub = 4`).
   - **Per-tile**: `C_tile0_pref = 278 + 64 + 64 + 534 = 940` cycles; `C_tilej_pref = 940 + 256 = 1,196` cycles (`j >= 1`).
   - **Per-query-block final division & requant**: `C_div_pref = B_r_eff * d_k = 2,048` cycles; `C_req_out_pref = (B_r_eff * d_k) / 8 = 256` cycles (`2,304` cycles total).
   - **Exact per-head prefill cycles** (dense non-causal; causal skips masked tiles `j * B_c > r_end`, reducing tile count to $\sum_{i=0}^{N_q-1} \lceil \min((i+1)B_r, T)/B_c \rceil$):
     $$C_{\text{head, pref}}(T) = \sum_{i=0}^{N_q - 1} \Big[ C_{\text{tile0}} + (N_{c,i} - 1) C_{\text{tile}j} + C_{\text{div}} + C_{\text{req\_out}} \Big], \qquad C_{\text{layer, pref}}(T) = 2 \cdot C_{\text{head, pref}}(T)$$

| Context Length $T$ | Decode Tiles $N_c$ | Decode Cycles / Head | Decode Cycles (2 Heads) | Prefill Blocks $N_q$ | Prefill Dense Cycles / Head | Prefill Causal Tiles (Sum $N_{c,i}$) | Prefill Causal Cycles / Head |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32** | 4 | 540 | 1,080 | 1 (`B_r_eff=32`) | 3,504 | 4 | 3,504 |
| **128** | 16 | 2,064 | 4,128 | 2 (`B_r=64`) | 42,368 | 24 (`8 + 16`) | 32,800 |
| **1024** | 128 | 16,288 | 32,576 | 16 (`B_r=64`) | 2,482,176 | 1,088 (`8 + 16 + ... + 128`) | 1,334,016 |

*(Note: The cycle model above assumes sequential compute stages per tile; double-buffering `K, V` in SRAM hides off-chip DRAM latency behind the `127`-cycle decode / `1,196`-cycle prefill tile compute window whenever DRAM bandwidth sustains `>= 2 * B_c * d_k / C_tile` bytes/cycle.)*

> **Cycle-Count Reconciliation (Idealized Model vs. Phase 3 RTL)**: In `tb_attention_top.sv` (`vvp`), single-head `decode_step` (`T = 32`, `N_c = 4`) measures **`3,273` cycles** (vs. `540` cycles in the idealized analytical formula above; `3,264` cycles with zero-wait DMA) for three concrete architectural reasons:
> 1. **Bit-serial restoring divider**: `softmax_unit.sv` implements a compact single 56-step restoring integer divider (`57` active cycles + FSM handshakes $\approx 60$ cycles/element $\times 32 \approx 1{,}920$ cycles) rather than an unrolled 1-element/cycle pipelined divider (`32` cycles), trading decode-end latency for minimal ASIC divider area.
> 2. **Discrete per-pass `systolic_array` flushes & `BANK_OACC` RMW**: `PV` executes `N_col * 2 = 8` discrete `systolic_array` passes (`k_len = 8`, `+15`-cycle mesh flush per pass) with `BANK_OACC` read-modify-write accumulation between passes rather than back-to-back overlapping across column blocks.
> 3. **State initialization & DMA/backpressure stalls**: `ST_INIT_HEAD` clears `BANK_ML`/`BANK_OACC` entries, and `tb_attention_top.sv` injects a 2-cycle read DMA latency plus periodic `dma_rd_req_ready`/`dma_wr_ready` backpressure.

---

## 3. On-Chip SRAM Bank Map (`65,536 B` Budget) & Timing Contract

### 3.1 Buffer Sizing & `B_r` Working-Set Comparison (`B_c = 8, d_k = 32`)
On-chip SRAM holds one active head's working set (`M_SRAM = 65,536 B = 64 KB`). In addition to the data buffers below, `softmax_unit.sv` holds a dedicated **`512 B` `exp_lut` ROM/SRAM** (`256 x 16-bit` `UQ1.15`).

| Buffer | Element Width | Formula (Bytes) | Decode (`B_r=1`) | Prefill (`B_r=16`) | Prefill (`B_r=32`) | Prefill (`B_r=64`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **`Q` tile** | `int8` (`1 B`) | $B_r \cdot d_k$ | 32 B | 512 B | 1,024 B | 2,048 B |
| **`K, V` tiles** | `int8` (`1 B` ea) | $2 \cdot B_c \cdot d_k$ | 512 B | 512 B | 512 B | 512 B |
| **`S_fp` tile** | `int32` (`4 B`) | $4 \cdot B_r \cdot B_c$ | 32 B | 512 B | 1,024 B | 2,048 B |
| **`P_fp` tile** | `uint16` (`2 B`) | $2 \cdot B_r \cdot B_c$ | 16 B | 256 B | 512 B | 1,024 B |
| **`m, l_acc`** | `int32` (`4 B` ea) | $8 \cdot B_r$ | 8 B | 128 B | 256 B | 512 B |
| **`O_acc` (8B / 5B packed)** | `int64` (`8 B`) / `int40` (`5 B`) | $8 B_r d_k$ / $5 B_r d_k$ | 256 B / 160 B | 4,096 B / 2,560 B | 8,192 B / 5,120 B | 16,384 B / 10,240 B |
| **Single-buffered (8B `O_acc`)** | — | `baseline_traffic.py` | **856 B** | **6,016 B** | **11,520 B** | **22,528 B** (`34.4%`) |
| **Single-buffered (5B `int40`)** | — | Packed `O_acc` | **760 B** | **4,480 B** | **8,448 B** | **16,384 B** (`25.0%`) |
| **Ping-pong `Q, K, V, S` (8B)** | — | Single + `Q + KV + S` | **1,432 B** | **7,552 B** | **14,080 B** | **27,136 B** (`41.4%`) |
| **Ping-pong `Q, K, V, S` (5B)** | — | Packed `O_acc` + `Q,K,V,S` | **1,336 B** | **6,016 B** | **11,008 B** | **20,992 B** (`32.0%`) |
| **Full `2x` double-buffer (8B / 5B)** | — | `2 * Single` | 1,712 / 1,520 B | 12,032 / 8,960 B | 23,040 / 16,896 B | 45,056 / 32,768 B |

### 3.2 Selected `B_r = 64` Ping-Pong Bank Organization
EdgeDecode selects **`B_r = 64` with minimal ping-pong double-buffering on `Q, K, V, S_fp`** (`27,136 B` with aligned `8 B` `O_acc` words, or `20,992 B` with packed `5 B` `int40` words — `<= 42.2%` of `65,536 B` including `512 B` `exp_lut`):
- **Why ping-pong `Q, K, V, S_fp` beats full `2x` buffering**: `K` and `V` (`512 B` x 2 = `1,024 B`) overlap off-chip DRAM fetch of tile `j+1` with compute on tile `j`. Double-buffering `Q` (`2,048 B` x 2) overlaps prefill block `i+1` prefetch (`O_int8` write-back reuses the outgoing `Q` slot or DRAM write FIFO). Double-buffering `S_fp` (`2,048 B` x 2) allows `systolic_array` + `requant` to write `S_fp` for tile `j+1` while `softmax_unit` consumes `S_fp` from tile `j`. Meanwhile `O_acc`, `m`, `l_acc`, and `P_fp` remain single-buffered per active block because `O_acc` (`10,240 B`–`16,384 B`) dominates capacity and is read/updated in place per tile.
- **Physical Bank Allocation (`27,136 B` aligned `8 B` / `20,992 B` packed `int40` + `512 B` LUT)**:
  - `BANK_Q[0:1]`: `2 x (64 x 32 x 8b)` = `4,096 B` (`8`-byte wide lines, `8` elements/word for parallel systolic row feed).
  - `BANK_K[0:1]`: `2 x (8 x 32 x 8b)` = `512 B` (`8`-byte wide lines, `8` elements/word for column feed).
  - `BANK_V[0:1]`: `2 x (8 x 32 x 8b)` = `512 B` (`8`-byte wide lines).
  - `BANK_S[0:1]`: `2 x (64 x 8 x 32b)` = `4,096 B` (`int32` `Q26.5`).
  - `BANK_P`: `1 x (64 x 8 x 16b)` = `1,024 B` (`uint16` `UQ1.15`).
  - `BANK_ML`: `1 x (64 x 2 x 32b)` = `512 B` (`m` and `l_acc`, `int32` each).
  - `BANK_OACC`: `1 x (64 x 32 x 40b)` = `10,240 B` packed `5 B` (`16,384 B` if `64`-bit aligned words).
  - `ROM_EXP_LUT`: `256 x 16b` = `512 B` (`UQ1.15`, `0x8000..0x000B`).

### 3.3 1-Cycle Synchronous Dual-Port SRAM Timing Contract (`sram_buffer.sv`)
Every SRAM bank is modeled in Phase 3 RTL by parameterized `sram_buffer.sv #(DATA_WIDTH, DEPTH, ADDR_WIDTH)` representing a **1-cycle synchronous simple dual-port (1R1W) SRAM** (compatible with OpenRAM / Sky130 / standard foundry dual-port macros):
- **Port A (Write Port)**: `wr_en`, `wr_addr[ADDR_WIDTH-1:0]`, `wr_data[DATA_WIDTH-1:0]`. On `posedge clk`, if `wr_en`, `mem[wr_addr] <= wr_data`.
- **Port B (Read Port)**: `rd_en`, `rd_addr[ADDR_WIDTH-1:0]`, `rd_data[DATA_WIDTH-1:0]`, `rd_valid`. On `posedge clk`, if `rd_en`, `rd_data <= mem[rd_addr]` and `rd_valid <= 1'b1`; otherwise `rd_valid <= 1'b0` (strict **1-cycle read latency**, zero combinational read-through).
- **Hazard avoidance**: Ping-pong banks (`Q, K, V, S_fp`) guarantee that DMA writes and datapath reads target disjoint physical banks. Single-buffered read-modify-write banks (`m, l_acc, O_acc`) use non-overlapping read (`t`) and write (`t + pipe_latency`) addresses so simultaneous same-address read-during-write never occurs. `ROM_EXP_LUT` uses the identical 1-cycle registered `rd_en -> rd_data` timing contract.
- **SRAM array initialization**: The storage array `mem` in `sram_buffer.sv` is intentionally not reset. The `initial` zero-fill (`INIT_ZERO=1`) applies only to simulation and FPGA BRAM; an ASIC flow such as Sky130 must not rely on `initial` zero-initialization. In hardware, `attention_top.sv` explicitly zeroes `BANK_ML` (`lq_ml_init_wr`) and `BANK_OACC` (`lq_oacc_init_wr`) during `ST_LOAD_Q_BLOCK` and zero-pads unused tail rows of `BANK_K`/`BANK_V` via `lkv_pad_active`.

---

## 4. Phase 3 RTL Module Hierarchy, FSM & Handshakes

### 4.1 Module Hierarchy
```text
attention_top.sv                // Top-level accelerator: head loop (h=0..H-1), host/DRAM DMA & CSR interface
├── pkg_params.sv               // Locked parameters: A=8, Bc=8, Br=64, dk=32, Q26.5, UQ1.15, int40, NEG_INF_INT32
├── tile_controller.sv          // Master FSM: head/block/tile iteration, causal skip, ping-pong swap, handshakes
├── sram_buffer.sv              // Parameterized 1-cycle synchronous dual-port (1R1W) SRAM bank instances
├── systolic_array.sv           // 8x8 OS systolic array + input skew FIFOs + drain mux
│   └── pe.sv                   // Systolic PE: registered a_out/b_out pass-through + int32 accumulator
│       └── mac_unit.sv         // 9x9 signed/unsigned MAC supporting Q*K (int8*int8) and P_slice*V (uint8*int8)
├── softmax_unit.sv             // 8-lane online Softmax: exp_lut (256x16b), m/l update, O_acc int40 rescaler & round_div
└── requant.sv                  // Dyadic multiplier (31-bit M0, 6-bit shift n), round_shift_int64, optional clip [-128,127]
```

### 4.2 Module Responsibilities & Interface Contracts
1. **`pkg_params.sv`**: Defines `ARRAY_SIZE=8`, `TILE_BC=8`, `TILE_BR=64`, `HEAD_DIM=32`, `N_HEADS=2`, `EXP_LUT_ENTRIES=256`, `EXP_IN_FRAC=5`, `EXP_OUT_FRAC=15`, `NEG_INF_INT32=32'shC000_0000`, `INT8_MIN_Q=-8'sd128`, `INT8_MAX_Q=8'sd127`, and `O_ACC_WIDTH=40` (unused `INT8_MIN`/`INT8_MAX` removed to avoid Verilator `<stdint.h>` C++ macro collision).
2. **`mac_unit.sv`**: Combinational or 1-stage `9 x 9 -> 18` multiplier + `32`-bit accumulate (`a_unsigned` selects zero- vs sign-extension on `a_in`; `b_in` is always sign-extended).
3. **`pe.sv`**: Wraps `mac_unit.sv` with `clear_acc`, `en`, registered `a_out <= a_in`, `b_out <= b_in`, and `acc_out` (`int32`).
4. **`systolic_array.sv`**: Instantiates `8 x 8` `pe` grid, `r`-stage / `c`-stage triangular shift-register skew buffers (`0..7` cycles), mode control (`MODE_QKT` vs `MODE_PV_LO`/`MODE_PV_HI`), and `valid_in` / `done` handshake to `tile_controller.sv`.
5. **`sram_buffer.sv`**: Parameterized 1-cycle synchronous `1R1W` SRAM wrapper instantiated for `BANK_Q[0:1]`, `BANK_K[0:1]`, `BANK_V[0:1]`, `BANK_S[0:1]`, `BANK_P`, `BANK_ML`, `BANK_OACC` (`40`-bit data width); `softmax_unit.sv` implements the `256 x 16-bit` `UQ1.15` exponential lookup table as a self-contained combinational `case` ROM (`exp_lut_lookup`, audited against `model/vectors/exp_lut.hex` via `scripts/sync_exp_lut.py --check`), not `$readmemh`.
6. **`softmax_unit.sv`**: Executes per-tile row max (`m_tile`, `m_new`), `Q26.5` delta (`s_fp - m_new`, `m_old - m_new` in 33-bit signed arithmetic to prevent wrap near `NEG_INF_INT32`), `ROM_EXP_LUT` lookup with `delta <= -256 -> 0` and masked bypass, `alpha_fp` rescale of `l_acc` (`int32`) and `O_acc` (`int40`) via `round_shift(x, 15)`, `O_acc += PV_tile` (`int40` add), and sequential final `round_div_int64` (`(O_acc << 15)` / `l_acc`, round-half-away-from-zero, `den <= 0 -> 0`). Row Softmax update uses a **3-cycle pipeline** (Stage 0: mask + max tree -> registers `m_new`, `m_old_r`, `l_old_r`, `s_eff_r`, `lane_masked_r`; Stage 1: delta + `exp_lut_lookup` -> registers `alpha_fp`, `p_lane_r`; Stage 2: `l_acc` rescale + sum -> `l_new`, `sm_done`), adding `+1` cycle per row per non-skipped K/V tile compared to the original 2-cycle Stage-0/Stage-1 split (`+4` cycles in `decode_step` `Tq=1, Tk=32`; `+32` cycles in `prefill_causal` `Tq=16, Tk=16` before causal skips).
7. **`requant.sv`**: 2-stage pipeline executing `int64(val) * int64(M0)` -> registered `prod_64_r` (Stage 1) -> `round_shift_int64(..., n)` -> optional `+ Z_O` -> optional `clip([-128, 127])` (Stage 2). Serves both `QK^T` (`S_int32 -> S_fp` with `M0_qk, n_qk`, no clip) and final output (`O_fp -> O_int8` with `M0_out, n_out`, clip enabled), adding `+1` cycle per requant invocation relative to the original 1-cycle version (`+4` QK + `+4` OUT cycles in `decode_step`).
8. **`tile_controller.sv` & `attention_top.sv`**: Host/CSR configures `seq_len_q`, `seq_len_kv`, `causal`, `is_decode`, `qk_m0`, `qk_shift`, `out_m0`, `out_shift`, and asserts `start`. `tile_controller.sv` registers `cur_q_blk_pos_r` on head/block boundaries (zero extra latency) to eliminate the combinational adder from `u_ctrl/lat_q_offset_reg` to `u_softmax`. External memory and inter-module paths use `ready`/`valid` and `start`/`done` handshakes.
   - **Synthesis Timing Status**: **out-of-context synthesis only, no place and route, no board run**. Timing closes at 50 MHz (20 ns, WNS +3.697 ns, TNS 0.000 ns, out-of-context synthesis only); 10 ns target not met, WNS -6.303 ns, 1,193 failing endpoints; estimated Fmax 61.34 MHz (out-of-context synthesis, Vivado 2025.2, xc7a100tcsg324-1; not a closed timing result). Worst path: `RAMB36E1 (gen_pp_sram[0].u_bank_s) -> softmax_unit m_new_neginf_r_reg, 24 levels, 16.263 ns` (`6.717 ns` logic, `9.546 ns` route).

### 4.3 `tile_controller.sv` FSM States & Transitions
```text
IDLE
  |-- [start] ------------------------------------------------------------> INIT_HEAD (h=0, i=0)
INIT_HEAD
  |-- [always] -----------------------------------------------------------> LOAD_Q_BLOCK (init m=NEG_INF, l=0, O_acc=0)
LOAD_Q_BLOCK
  |-- [dma_q_done] -------------------------------------------------------> CHECK_CAUSAL_TILE (j=0)
CHECK_CAUSAL_TILE
  |-- [causal && (j*Bc > r_end)] -----------------------------------------> NEXT_KV_TILE (skip masked tile)
  |-- [else] -------------------------------------------------------------> LOAD_KV_TILE
LOAD_KV_TILE
  |-- [dma_kv_done] ------------------------------------------------------> SYSTOLIC_QKT (4 K-slices of 8)
SYSTOLIC_QKT
  |-- [array_done] -------------------------------------------------------> REQUANT_QK (S_int32 -> S_fp)
REQUANT_QK
  |-- [req_qk_done] ------------------------------------------------------> SOFTMAX_UPDATE (m, alpha, P_fp, l_acc)
SOFTMAX_UPDATE
  |-- [sm_done && j == 0] ------------------------------------------------> SYSTOLIC_PV (skip O_acc rescale)
  |-- [sm_done && j > 0] -------------------------------------------------> RESCALE_O (O_acc * alpha_fp >> 15)
RESCALE_O
  |-- [rescale_done] -----------------------------------------------------> SYSTOLIC_PV (2 byte-slices P_lo/P_hi)
SYSTOLIC_PV
  |-- [pv_done] ----------------------------------------------------------> NEXT_KV_TILE (O_acc += PV_tile)
NEXT_KV_TILE
  |-- [j + 1 < Nc] -------------------------------------------------------> CHECK_CAUSAL_TILE (j <- j + 1)
  |-- [j + 1 == Nc] ------------------------------------------------------> FINAL_DIV (round_div_int64)
FINAL_DIV
  |-- [div_done] ---------------------------------------------------------> REQUANT_OUT (O_fp -> O_int8)
REQUANT_OUT
  |-- [req_out_done] -----------------------------------------------------> STORE_O_BLOCK
STORE_O_BLOCK
  |-- [dma_o_done && (i + 1 < Nq)] ---------------------------------------> LOAD_Q_BLOCK (i <- i + 1)
  |-- [dma_o_done && (i + 1 == Nq) && (h + 1 < n_heads)] -----------------> INIT_HEAD (h <- h + 1)
  |-- [dma_o_done && (i + 1 == Nq) && (h + 1 == n_heads)] ----------------> DONE (assert done, irq)
DONE
  |-- [!start] -----------------------------------------------------------> IDLE
```
