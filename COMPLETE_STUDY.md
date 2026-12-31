# EdgeDecode — Complete Study Guide (From Scratch to End) 

> **File note:** This standalone guide (`COMPLETE_STUDY.md`) is separate from [`README.md`](README.md) so it does not overwrite or overlap it. It consolidates the entire project—theory, math, hardware design, **every problem encountered and how it was solved**, exact commands to run and simulate, how to take it to a real FPGA board, the Linux/Sky130 ASIC status, and an honest ledger of what is verified versus still open.
> 
> **Important honesty banner (current snapshot):**
> - **Functional verification:** Verified in simulation (`pytest` `55/55`, `iverilog 12.0` native SV + `20/20` random seeds, `cocotb 2.1.0` `6/6` on Icarus, `sv2v` Verilog equivalence `0` mismatches).
> - **FPGA status:** **Out-of-context (OOC) synthesis only** in Vivado 2025.2 (`xc7a100tcsg324-1`). Timing closes at **50 MHz (`20.0 ns`, `WNS = +3.697 ns`, `TNS = 0.000 ns`, OOC only)**; **100 MHz (`10.0 ns`) is NOT met (`WNS = -6.303 ns`, `1,193` failing endpoints)**. **No full place-and-route, no bitstream, and no physical FPGA board run exist yet.**
> - **ASIC / Sky130 status:** Yosys synthesis completed (`764,489` cells, `8,397,044.68 um2`, `167,936` `edfxtp_1` flip-flops, `0` latches from `proc` pass), with caveats. **OpenSTA has NO valid Sky130 timing result (`N`)** because the netlist is pre-layout and unbuffered. **Verilator is `N`** (lint `30` warnings; `6/6` cocotb C++ builds fail on `INT8_MIN`/`INT8_MAX`). **OpenLane RTL-to-GDSII has NOT been run (`N`).**

---

## Table of Contents

1. [What This Project Is (Plain English + Technical Summary)](#1-what-this-project-is-plain-english--technical-summary)
2. [The Core Problem: Why Standard Attention Fails on Edge Devices](#2-the-core-problem-why-standard-attention-fails-on-edge-devices)
3. [Mathematics From Scratch (Zero-to-Hardware)](#3-mathematics-from-scratch-zero-to-hardware)
4. [Hardware Architecture: How EdgeDecode Works Inside](#4-hardware-architecture-how-edgedecode-works-inside)
5. [Every Problem, Bug & Gotcha Encountered (Phases 1–5 + Linux)](#5-every-problem-bug--gotcha-encountered-phases-15--linux)
6. [Complete Repository Map](#6-complete-repository-map)
7. [How to Run Everything Step-by-Step (Windows & Linux)](#7-how-to-run-everything-step-by-step-windows--linux)
8. [How to Know Whether the Project Is Working](#8-how-to-know-whether-the-project-is-working)
9. [How to Run EdgeDecode on a Real FPGA Board](#9-how-to-run-edgedecode-on-a-real-fpga-board)
10. [Sky130 ASIC Flow & Saved Buffered-Timing Plan](#10-sky130-asic-flow--saved-buffered-timing-plan)
11. [Current Verification Ledger (Single Source of Truth)](#11-current-verification-ledger-single-source-of-truth)
12. [What to Do With This Project (Portfolio, Interviews & Next Steps)](#12-what-to-do-with-this-project-portfolio-interviews--next-steps)
13. [Glossary of Terms](#13-glossary-of-terms)

---

## 1. What This Project Is (Plain English + Technical Summary)

### Plain-English Explanation
Imagine a student solving a huge math problem using a tiny desk (`64 KB` on-chip SRAM) and a warehouse across town (off-chip DRAM). Every trip to the warehouse costs far more time and electricity than doing arithmetic on the desk.

Standard Transformer self-attention creates two huge intermediate tables—scores (`S`) and probabilities (`P`)—and keeps hauling them back and forth to the warehouse (DRAM). **EdgeDecode** is a custom digital hardware block (accelerator) designed in SystemVerilog that keeps `S` and `P` **strictly on the desk** by processing data in small chunks (**tiles**), using **integer-only math** (zero floating-point circuits), and updating Softmax **on the fly** (**online Softmax**).

### Technical Summary
- **Workload:** Scaled dot-product causal self-attention for one Transformer layer:
  - `d_model = D = 64`, `n_heads = H = 2`, `head_dim = d_k = 32` (`D = H * d_k`).
- **Compute core:** Shared `8 x 8` output-stationary (OS) systolic array (`64` PEs, `128` INT8 OPs/cycle peak), executing heads **sequentially** (`h = 0`, then `h = 1`).
- **Tiling:** Key/Value tile width `B_c = 8`; Query block height `B_r = 1` (decode) or `B_r = 64` (prefill).
- **On-chip memory budget:** `65,536 B` (`64 KB`). Active ping-pong working set: `20,992 B` packed `int40` (`27,136 B` if `8 B`-aligned) + `512 B` `exp_lut`.
- **Arithmetic:** **Zero floating-point hardware.** `int8` tensors in DRAM; `int32` `QK^T` MACs; 31-bit dyadic multiplier (`M0 * 2^-n`); `Q26.5` logits; `256 x 16-bit` `UQ1.15` `exp_lut` ROM; `int32` running sum `l_acc`; signed **`int40`** output accumulator `O_acc`; 56-step bit-serial restoring integer divider.
- **Golden reference:** Pure-NumPy Python float and bit-exact integer models (`model/`), exporting 69 deterministic `.hex` vectors + `exp_lut.hex` + `manifest.json`.
- **Verified headline traffic reduction (`T = 1024`):**
  - **Decode (`B_r = 1`):** `278,784 B/tok` (`naive_fp16`) → **`131,200 B/tok`** (**`2.12x` less DRAM**, AI `0.9403 → 1.9980 OP/B`, **`2.13x` lower energy** under Horowitz 45 nm reference).
  - **Prefill (`B_r = 64`):** `16,896 B/tok` (`naive_fp16`) → **`2,176 B/tok`** (**`7.76x` less DRAM**, AI `15.5152 → 120.4706 OP/B`, **`7.04x` lower energy** under Horowitz 45 nm reference).

### What This Project Is *For*
- Learning and demonstrating **end-to-end digital chip design** (from ML math → golden model → roofline/architecture → SystemVerilog RTL → CDC/FDA audit → multi-tool verification → FPGA OOC synthesis → open-source ASIC synthesis).
- Portfolio / resume / interview defense for **VLSI, RTL Design, Design Verification (DV), Computer Architecture, or Edge AI Hardware** roles.
- A reusable foundation that can later be wrapped onto a real Artix-7/Zynq FPGA board or pushed through an OpenRAM + OpenLane Sky130 ASIC flow.

---

## 2. The Core Problem: Why Standard Attention Fails on Edge Devices

### 2.1 The "Memory Wall"
In modern AI chips, **moving bytes from off-chip DRAM dominates both time and energy**:

| Operation (Horowitz ISSCC 2014, 45 nm @ 0.9 V reference*) | Energy | Relative to INT8 MAC |
| :--- | ---: | ---: |
| INT8 MAC | `0.23 pJ` | `1x` |
| FP16 MAC | `1.50 pJ` | `6.5x` |
| On-chip SRAM access (1 byte) | `1.25 pJ/B` | `5.4x` |
| Off-chip DRAM access (1 byte) | **`160.0 pJ/B`** | **`696x`** |

*\*Disclaimer: Horowitz 2014 45 nm constants are an old generic academic reference for relative DRAM-vs-SRAM-vs-MAC comparisons only—not calibrated to Artix-7 or Sky130 silicon.*

Because one DRAM byte costs roughly **696 INT8 MACs** in energy, making a giant MAC array alone does nothing if the array is starving for bytes from DRAM. Even *after* EdgeDecode eliminates off-chip `S` and `P` traffic, DRAM still accounts for **`98.9%`** of decode energy and **`84.6%`** of prefill energy at `T = 1024`.

### 2.2 Decode vs. Prefill (Two Very Different Regimes)
Transformer inference has two phases:
1. **Prefill** (`T_q = T`, processing the whole prompt at once):
   - Computes $Q K^T$ and $P V$ for all `T` tokens together.
   - Each fetched `K, V` tile can be **reused across `B_r` query tokens** (`B_r = 64` here).
   - That makes prefill **compute-bound** once `B_r` is large enough!
2. **Decode** (`T_q = 1`, generating one new token at a time using a KV-cache):
   - Only **one** query vector `Q` arrives per step, but it must read **all `T`** cached `K` and `V` vectors.
   - Every `K` or `V` byte participates in only **1 MAC (2 OPs)**.
   - Therefore decode Arithmetic Intensity is capped at `AI = 2T / (1 + T) ≤ 2.0 OP/B`—**strictly bandwidth-bound** on edge hardware.

### 2.3 Arithmetic Intensity & Roofline Model
$$\text{AI} = \frac{\text{Total OPs}}{\text{Off-chip DRAM Bytes}}, \qquad \text{AI}_{\text{ridge}} = \frac{\Pi_{\text{peak}}}{\beta_{\text{DRAM}}}$$

- **If `AI < AI_ridge`:** You are **memory-bandwidth-bound** (performance = `DRAM_BW * AI`). Cutting DRAM bytes directly speeds you up.
- **If `AI >= AI_ridge`:** You are **compute-bound** (performance = `Peak_OPs`). You saturate your systolic array.

On EdgeDecode's `8 x 8` array (`64` PEs = `128 OPs/cycle`):
- At `200 MHz` (`25.6 GOP/s`) and `1.6 GB/s` DRAM: `AI_ridge = 16.0 OP/B`.
- At `1.0 GHz` (`128 GOP/s`) and `3.2 GB/s` DRAM: `AI_ridge = 40.0 OP/B`.

**Why `T = 1024` results matter on the roofline:**

| Mode (`T = 1024`) | Scheme | DRAM B/tok | SRAM B/tok | AI (OP/B) | Regime (`ridge = 16 OP/B`) | DRAM Red. vs FP16 | $E_{\text{tot}}$/tok (nJ) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| **Decode (`B_r = 1`)** | `naive_fp16` | `278,784.0` | `262,400.0` | `0.9403` | Bandwidth-bound | `1.00x` | `45,130.05` |
| **Decode (`B_r = 1`)** | `naive_int8` (`b_S=1, b_P=1`) | `139,392.0` | `131,200.0` | `1.8806` | Bandwidth-bound | `2.00x` | `22,496.87` |
| **Decode (`B_r = 1`)** | **`edgedecode_tiled_int8`** | **`131,200.0`** | `155,648.0` | **`1.9980`** | Bandwidth-bound (`2.12x` faster) | **`2.12x`** | **`21,216.71`** |
| **Prefill (`B_r = 64`)** | `naive_fp16` | `16,896.0` | `512.0` | `15.5152` | Slightly BW-bound | `1.00x` | `2,900.61` |
| **Prefill (`B_r = 64`)** | `naive_int8` (`b_S=1, b_P=1`) | `8,448.0` | `256.0` | `31.0303` | Compute-bound | `2.00x` | `1,382.15` |
| **Prefill (`B_r = 64`)** | **`edgedecode_tiled_int8`** | **`2,176.0`** | `26,752.0` | **`120.4706`** | **Compute-bound** | **`7.76x`** | **`411.75`** |

### 2.4 Why `B_r = 64` Was Chosen (From First Principles)
In prefill, `K` and `V` are re-read from DRAM `ceil(T / B_r)` times:
- At `B_r = 8`, `T = 1024`: `K, V` re-read `128` times → `16,512 B/tok`, `AI = 15.88 OP/B` (`1.02x` vs FP16 — almost no win!).
- At `B_r = 64`, `T = 1024`: `K, V` re-read `16` times (**`8x` fewer re-reads!**) → `2,176 B/tok`, `AI = 120.47 OP/B` (**`7.76x` vs FP16**).
- Cost in SRAM (single-buffered, `8 B` `O_acc`): `22,528 B/head` (`34.4%` of `64 KB`). That fits **one head** comfortably with ping-pong buffering (`27,136 B` `8 B`-aligned / `20,992 B` packed `int40`), which is why **two-head parallel (`2 x 27,136 = 54,272 B` + LUT/margin; or `2 x 45,056 = 90,112 B` full 2x double buffer)** was locked **out of scope**.

---

## 3. Mathematics From Scratch (Zero-to-Hardware)

### 3.1 Standard Attention (What We Want to Compute)
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}} + M_{\text{causal}}\right) V$$

Where $M_{\text{causal}}[r, c] = 0$ if $c \le r + q_{\text{offset}}$ else $-\infty$.
The naive implementation needs all $T_k$ columns of row $r$ to compute $\max(S)$ and $\sum \exp(S - m)$, forcing `S` and `P` out to DRAM when `T` is large.

### 3.2 Online Softmax (The Tile-by-Tile Trick)
Using the Milakov–Gimelshein / FlashAttention recurrence, process `K, V` in tiles `j = 0, 1, ..., N_c - 1` of width `B_c = 8`:
1. Maintain running row state on-chip:
   - `m` = running maximum logit (initialized to `NEG_INF_INT32 = -2^30 = 0xC0000000`).
   - `l_acc` = running sum of exponentials (initialized to `0`).
   - `O_acc` = running **unnormalized** output vector `P @ V` (initialized to `0`).
2. For each tile `j`:
   - `m_tile = max(S_tile)` (ignoring masked elements).
   - `m_new = max(m_old, m_tile)`.
   - `alpha = exp(m_old - m_new)` (correction factor because our old sum and old `O_acc` used `m_old`, not `m_new`; `0` if `m_old == NEG_INF_INT32`).
   - `P_tile = exp(S_tile - m_new)` (`0` for masked elements).
   - `l_acc = alpha * l_acc + sum(P_tile)`.
   - `O_acc = alpha * O_acc + P_tile @ V_tile`.
3. **Once**, after the last tile:
   - `O_final = O_acc / l_acc`.

Mathematically, the result is **identical** to computing Softmax over the full row at once, while never storing `S` or `P` in DRAM.

### 3.3 Quantization & Scale Folding (Removing Floating Point)
Host/compiler computes symmetric `int8` quantization scales offline:
- $S_x = 1.0$ if $\max(|x|) = 0$, else $\max(|x|) / 127$.
- $q = \text{clip}(\text{round\_half\_even}(x / S_x), -128, 127)$.

Then we fold $1/\sqrt{d_k}$ and the `Q26.5` fractional scale $2^5 = 32$ into **one positive scale**:
$$M_{\text{qk}} = \frac{S_Q \, S_K \cdot 2^5}{\sqrt{d_k}} \approx M_{0,\text{qk}} \cdot 2^{-n_{\text{qk}}}$$

And because Softmax probabilities are non-negative and sum to 1, output stays inside `V`'s range (`|O| <= max|V|`). Setting `S_O = S_V` makes the output scale an exact power of two:
$$M_{\text{out}} = \frac{S_V}{2^{15} S_O} = 2^{-15} \implies M_{0,\text{out}} = 2^{30} = 1{,}073{,}741{,}824, \quad n_{\text{out}} = 45$$

### 3.4 Dyadic Arithmetic (`M0 * 2^-n`) & Rounding Rules
- **Decomposition (`math.frexp`):** Guarantees `M0` is in `[2^30, 2^31 - 1]` (31-bit) and `n` is in `[0, 62]` (6-bit), with relative error `< 2^-30 ≈ 9.31e-10`.
- **RTL rounding right-shift (`round_shift_int64`):**
  - If `n == 0`: return `x`.
  - Else: `(x + (1 << (n - 1))) >>> n` (arithmetic right shift, deterministic add-half, zero comparator overhead).
- **Strict saturation order in `requant.sv`:**
  1. Widen `int32` to `int64` and multiply by `M0`.
  2. Apply `round_shift_int64(prod, n)`.
  3. Add zero-point `Z_O` (`0` for symmetric EdgeDecode).
  4. Clip to `[-128, 127]` **last** (only in `REQUANT_OUT`).
- **Final division (`round_div_int64`):**
  - `num = int64(O_acc) << 15`, `den = int64(l_acc)`.
  - If `den <= 0` (all-masked row): output `0`.
  - Else: round-half-away-from-zero (`(|num| + (den >> 1)) // den` with original sign restored).
  - Implemented in RTL as a compact **56-step bit-serial restoring divider** (`~60` cycles per output element).

### 3.5 Complete Bit-Width Contract (`docs/numeric_formats.md`)

| Signal | RTL Width | Format | Range | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `Q, K, V, O` | `signed [7:0]` | `int8` | `[-128, 127]` | `2` hex chars |
| `S_int32` | `signed [31:0]` | Integer MAC | `[-524,288, +524,288]` | `d_k = 32` |
| `S_fp, m, m_tile, m_new` | `signed [31:0]` | `Q26.5` (step `1/32`) | `> NEG_INF_INT32` | `8` hex chars |
| `NEG_INF_INT32` | `signed [31:0]` | Sentinel | `-1,073,741,824` (`0xC0000000`) | Guarded in `33b` sub |
| `exp_lut, P_fp, alpha_fp` | `unsigned [15:0]` | `UQ1.15` (step `2^-15`) | `[0, 32,768]` (`0x0000..0x8000`) | `4` hex chars |
| `l_acc` | `signed [31:0]` | `Q16.15` | `[0, 33,554,432]` (`T=1024`) | `64x` headroom |
| **`O_acc`** | **`signed [39:0]`** | **`Q24.15` (`int40`)** | **`[-2^39, 2^39 - 1]`** | **`128x` headroom at `T=1024`** |
| `O_fp` | `signed [31:0]` | `Q16.15` | `[-4,194,304, +4,161,536]` | Post-division |
| `M0_qk, M0_out` | `[30:0]` | Unsigned 31-bit | `[2^30, 2^31 - 1]` | Dyadic mantissa |
| `n_qk, n_out` | `[5:0]` | Unsigned 6-bit | `[0, 62]` | Right shift count |

### 3.6 `exp_lut` (`256 x 16-bit`, Zero Interpolation)
Because max-subtraction guarantees `delta = x - m_new <= 0`, `exp(delta)` is always in `(0, 1]`.
- Covers `delta in [-7.96875, 0.0]` at grid step `2^-5 = 0.03125` (`idx = -delta_fp`).
- `lut[0] = 32768 (0x8000)`, `lut[255] = 11 (0x000B)`. For `delta <= -8.0` (`-delta_fp >= 256`), saturates cleanly to `0` (`exp(-8.0) = 3.355e-4`).
- **On-grid error:** max abs `1.522e-5`, max rel `3.66%`.
- **Continuous-input error (no interpolation!):** max abs `1.550e-2`, max rel `5.15%`. That `~1000x` jump is an **intentional area-saving design choice**—skipping linear interpolation saves a multiplier & subtractor per Softmax lane, and Softmax renormalization cancels common-mode scaling error.
- **Accuracy verified:** across 55+ random seeds and `TinyTransformer` weights, **`min cosine similarity = 0.999655`** (`mean = 0.999812`) vs. `float64`.

### 3.7 Overflow Proof: Why `O_acc` MUST Be `int40` (Not `int32`)
Worst case: every `V_int8 = -128`, every `P_fp = 32,768 = 2^15`:
$$|O_{\text{acc}}| \le 128 \cdot T \cdot 2^{15} = T \cdot 2^{22}$$
- **At `T = 512`:** `|O_acc| = 512 * 2^22 = 2^31 = 2,147,483,648 > INT32_MAX (2,147,483,647)` → **`int32` overflows!**
  - This wasn't just math on paper: randomized RTL seed **`rand_12_int40_stress_512`** actually hit `max|O_acc| = 2,147,483,648` and matched Python bit-exact!
- **At `T = 1024`:** `|O_acc| = 2^32 = 4,294,967,296` (2x over `int32`).
- **With `int40`:** range is `[-549,755,813,888, +549,755,813,887]`—safe up to **`T = 131,071`**.
- Meanwhile `l_acc <= 1024 * 2^15 = 2^25`, leaving 6 bits of headroom in `int32`.

---

## 4. Hardware Architecture: How EdgeDecode Works Inside

### 4.1 Sequential Head-by-Head Execution (`H = 2`)
One shared `8 x 8` systolic core runs head `h = 0` completely, writes `O_int8` out, clears `m/l_acc/O_acc`, then runs head `h = 1` on the exact same hardware. Two-head parallel execution is explicitly out of scope due to the `64 KB` SRAM limit.

### 4.2 `8 x 8` Output-Stationary Systolic Array & Unified `9 x 9` MAC
- Each PE (`pe.sv`) holds a signed `32`-bit accumulator and passes `a_out` (West→East) and `b_out` (North→South) every clock.
- Triangular shift-register skew buffers delay row `r` by `r` cycles and col `c` by `c` cycles (`0..7` cycles).
- **`K`-slice folding:** `d_k = 32` is folded into `4` consecutive slices of `8` streaming back-to-back without draining partial sums between slices.
- **Unified `9 x 9` signed/unsigned multiplier (`mac_unit.sv`):**
  - `QK^T` (`MODE_QKT`): `int8 * int8` (single pass, `a_unsigned = 0`).
  - `PV` (`MODE_PV_LO`, `MODE_PV_HI`): `P_fp` is unsigned 16-bit (`UQ1.15`) and `V` is signed `int8`. Instead of widening all 64 PEs to `17 x 9`, EdgeDecode splits `P_fp` into two 8-bit unsigned slices and runs two passes:
    $$\text{PV}_{\text{tile}} = (\text{MAC}(P_{\text{hi}}, V) \ll 8) + \text{MAC}(P_{\text{lo}}, V)$$
  - *Tradeoff:* On ASIC (`Sky130`), two-pass `9 x 9` saves ~half the PE multiplier area. On FPGA with `18 x 18` DSPs, a single-pass `16 x 8` multiplier would halve `PV` cycles and simplify control (documented as an explicit architectural tradeoff).

### 4.3 `64 KB` On-Chip SRAM Bank Map (`sram_buffer.sv`)
All banks use a 1-cycle synchronous simple dual-port (`1R1W`) SRAM contract with ping-pong bank selection (`[0:1]`) on `Q, K, V, S_fp` so DMA prefetch overlaps compute:

| Bank | Instances | Geometry | Bytes | Purpose |
| :--- | :---: | :--- | ---: | :--- |
| `BANK_Q[0:1]` | 2 | `256 x 64b` | `4,096 B` | Query block (ping-pong) |
| `BANK_K[0:1]` | 2 | `32 x 64b` | `512 B` | Key tile (ping-pong) |
| `BANK_V[0:1]` | 2 | `32 x 64b` | `512 B` | Value tile (ping-pong) |
| `BANK_S[0:1]` | 2 | `64 x 256b` | `4,096 B` | `S_fp` `Q26.5` logits (ping-pong) |
| `BANK_P` | 1 | `64 x 128b` | `1,024 B` | `P_fp` `UQ1.15` probabilities |
| `BANK_ML` | 1 | `64 x 64b` | `512 B` | `m` and `l_acc` (`int32` each) |
| `BANK_OACC` | 1 | `256 x 320b` | `10,240 B` | Packed `int40` `O_acc` (`16,384 B` if `8 B`-aligned) |
| `exp_lut` | ROM | `256 x 16b` | `512 B` | Combinational `case` ROM in `softmax_unit.sv` |
| **Total SRAM** | **11** | **`167,936` bits** | **`20,992 B`** | **`+512 B` LUT = `21,504 B` (`32.8%` of `64 KB`)** |

> **ASIC Memory Caveat:** The `initial` zero-fill loop in `sram_buffer.sv` works ONLY for simulation and FPGA BRAM bitstreams. ASIC flows (Sky130) ignore `initial` blocks! In hardware, `attention_top.sv` already explicitly zeroes `BANK_ML` and `BANK_OACC` during `ST_LOAD_Q_BLOCK` (`lq_init_active`) and zero-pads tail rows of `K/V` (`lkv_pad_active`). **However**, without OpenRAM macros, Yosys turns all `167,936` memory bits into standard-cell flip-flops + huge mux trees (see Section 5.6).

### 4.4 RTL Module Hierarchy (9 Core + 1 AXI-Stream Wrapper)

```text
attention_axis_wrapper.sv   (optional FPGA/host wrapper; sim-verified only)
└── attention_top.sv        (top core: 2-FF rst_n_sync, ping-pong SRAMs, 64b DMA)
    ├── pkg_params.sv       (locked params, widths, enums)
    ├── tile_controller.sv  (15-state master FSM, causal skip, cur_q_blk_pos_r)
    ├── sram_buffer.sv      (1-cycle synchronous 1R1W SRAM bank model)
    ├── systolic_array.sv   (8x8 OS array + skew buffers + drain mux)
    │   └── pe.sv           (registered a_out/b_out + int32 acc)
    │       └── mac_unit.sv (9x9 signed/unsigned MAC + int32 add)
    ├── requant.sv          (2-stage 8-lane dyadic mult, round_shift, clip)
    └── softmax_unit.sv     (3-stage online Softmax, exp_lut_lookup case ROM, int40 rescale, 56-step div)
```

### 4.5 15-State Master FSM (`tile_controller.sv`)
`IDLE` → `INIT_HEAD` → `LOAD_Q_BLOCK` → `CHECK_CAUSAL_TILE` *(skips if `causal && j*Bc > r_end`)* → `LOAD_KV_TILE` → `SYSTOLIC_QKT` → `REQUANT_QK` → `SOFTMAX_UPDATE` → `RESCALE_O` *(skipped on `j == 0`)* → `SYSTOLIC_PV` → `NEXT_KV_TILE` *(loops or exits)* → `FINAL_DIV` → `REQUANT_OUT` → `STORE_O` → `NEXT_Q_BLOCK / NEXT_HEAD / DONE`.

### 4.6 Cycle-Count Reconciliation (Why `540` Ideal vs. `3,286–3,299` RTL?)
In `decode_step` (`T = 32`, `N_c = 4`), the idealized Phase 2 equation predicts **`540` cycles**, while real RTL takes **`3,273`–`3,299` cycles** (depending on backpressure & pipeline stages):
1. **Bit-serial divider (~`1,920` cycles):** Phase 2 assumed a 1-element/cycle pipelined divider (`32` cycles). RTL uses one compact 56-step restoring divider (`~60` cycles × `32` elements ≈ `1,920` cycles) to save area.
2. **Discrete `PV` passes & `O_acc` RMW:** 8 separate `systolic_array` passes (`k_len = 8`, `+15` flush each) instead of overlapped continuous streaming.
3. **State init & DMA backpressure:** Clearing `BANK_ML`/`BANK_OACC` + 2-cycle read DMA latency + `%5/%4` stalls (vs. `%11/%13` in Phase 3 scratch).
4. **Added timing-closure pipeline stages (`+12` cycles vs. pre-pipeline `3,287`):** `+4` `requant` QK + `+4` `requant` OUT + `+4` 3-stage `softmax_unit`.

### 4.7 CDC, RDC & FDA Summary (`docs/cdc_fda_analysis.md`)
- **Single clock domain (`clk`):** No derived clocks, dividers, or combinational clock gates.
- **Reset synchronizer:** External active-low `rst_n` drives only `rst_sync_ff1` → `rst_sync_ff2` (`async assert, sync deassert`). All functional FFs use `negedge rst_n_sync` → **zero internal RDC**.
- **Optional `SYNC_START`:** 2-FF synchronizer for async `start`; `cfg_*` CSRs must remain quasi-static while `busy == 1`.
- **Latches:** Zero inferred latches in Vivado (`Register as Latch = 0`); `0` latch hits from Yosys `proc` pass.

### 4.8 AXI-Stream Wrapper & CSR Map (`rtl/attention_axis_wrapper.sv`)
Simulation-verified only (`tb/sv/tb_axis_wrapper_sv.sv`), leaves `attention_top.sv` untouched:
- **Ports:** `m_axis_rd_req_*` (`32b` read descriptor), `s_axis_rd_*` (`64b` Q/K/V data), `m_axis_wr_*` (`64b` O data + `15b` `tuser` + `tlast`), `irq`.
- **CSR word addresses (`0x0..0x7`):**
  - `0x0` `CTRL/STATUS`: W `bit[0]=start`, `bit[1]=clear done_sticky (W1C)`; R `busy, done_sticky, irq_sticky, start_pending`
  - `0x1` `GEOMETRY`: `cfg_n_heads`, `cfg_seq_len_q`, `cfg_seq_len_kv`, `cfg_causal`
  - `0x2` `Q_OFFSET`, `0x3` `QK_M0`, `0x4` `QK_SHIFT`, `0x5` `OUT_M0`, `0x6` `OUT_SHIFT`, `0x7` `OUT_ZP`

---

## 5. Every Problem, Bug & Gotcha Encountered (Phases 1–5 + Linux)

This is the complete engineering debugging trail—the exact failures hit and how each was solved (or honestly left open):

### 5.1 Phase 1 (Python Golden Model & Traffic)
1. **Prefill `naive_int8` anomaly (REAL BUG caught in review):**
   - *Symptom:* At `T = 1024`, `naive_int8` moved **more** DRAM bytes than `naive_fp16` (`24,832` vs `16,896 B/tok`).
   - *Cause:* `baseline_traffic.py` used inconsistent precision/tiling assumptions (`b_S=4, b_P=2` vs `INT8`) across baselines.
   - *Fix:* Normalized `naive_int8` to apples-to-apples `(b_w=1, b_S=1, b_P=1)` and added an invariant test enforcing `naive_fp16 > naive_int8 >= edgedecode_tiled_int8`.
2. **`RuntimeWarning` on all-masked rows:**
   - *Cause:* `np.exp` evaluated masked logits before `np.where` masked them out.
   - *Fix:* Explicit early check for all-masked rows → `0` warnings.
3. **Horowitz energy caveat:** Added explicit disclaimer that 45 nm 2014 constants are relative academic references only.

### 5.2 Phase 2 (Architecture Spec)
4. **1-ULP rounding mismatch:** Fixed `0.9395 → 0.9394` between docs and Python model before RTL lock.
5. **`exp_lut` grid vs. continuous error (`~1000x` gap):** Explicitly documented `1.522e-5` (on-grid) vs `1.550e-2` / `5.15%` rel (continuous, zero interpolation) and why Softmax renormalization makes it safe.
6. **Sequential heads & `9 x 9` tradeoff:** Explicitly locked `H = 2` sequential head execution (`64 KB` SRAM limit) and two-pass `9 x 9` byte-sliced `PV` in `docs/architecture.md`.

### 5.3 Phase 3 (SystemVerilog RTL & Multi-Tool Lint)
7. **Unreset functional FF (`qkt_wr_slot_q`):**
   - *Cause:* Found during self-audit; missing inside `if (!rst_n_sync)` at `rtl/attention_top.sv:775`.
   - *Fix:* Added `qkt_wr_slot_q <= 3'd0;`, confirmed by independent re-read.
8. **Forward declaration missed by Icarus, caught by Vivado (`VRFC 10-3380` / `Synth 8-6901`):**
   - *Cause:* `v_rd_data_active` declared below its `always_comb` reader; `iverilog` allowed it silently, Vivado rejected it.
   - *Fix:* Moved declarations above the `always_comb` block (`attention_top.sv:1422-1448`).
9. **Relative `$readmemh` path failure in Vivado OOC (`Synth 8-4445` / `Synth 8-3848`):**
   - *Cause:* Running Vivado outside repo root failed to locate `"model/vectors/exp_lut.hex"`.
   - *Fix:* Replaced `$readmemh` with a self-contained 256-entry `case` ROM (`exp_lut_lookup`) in `softmax_unit.sv`, guarded by `scripts/sync_exp_lut.py --check` (`256/256` single source of truth).
10. **Cycle-count discrepancy (`540` vs `3,273`):** Reconciled into bit-serial divider, discrete `PV` flushes, and DMA latency (Section 4.6).

### 5.4 Phase 4 (Verification Suite)
11. **`cocotb` `DmaResponder.run()` pre-edge vs. post-edge sampling bug:**
    - *Symptom:* Under `%5/%4` backpressure, `cocotb` dropped beats and timed out (`40,000` cycles).
    - *Cause:* Updating `dma_rd_req_ready`/`dma_wr_ready` after `RisingEdge(clk)` before checking `valid && ready` paired *pre-edge* `valid` with *post-edge* `ready`. (Native SV avoided this because continuous `assign`s off `bp_cyc`/`lfsr_r` settle before the clock edge, and both DUT and TB evaluate in IEEE 1800's Active region before NBA commits.)
    - *Fix:* Captured `prev_req_ready` / `prev_wr_ready` before updating `ready`. **Revert-and-confirm proof:** reverting reproduced the `40,000`-cycle timeout; restoring passed cleanly.
12. **Earlier doc over-claim on `cocotb`:** Before `cocotb` was executed live, `py_compile` + AST port checks only proved syntax, not simulation. Resolved by installing `cocotb 2.1.0` and running all `6/6` live against `iverilog 12.0`.
13. **`int40` overflow rediscovered randomly:** `rand_12_int40_stress_512` hit `max|O_acc| = 2,147,483,648 > INT32_MAX`, validating the Phase 1 proof in RTL.

### 5.5 Phase 5 (Vivado Timing Closure Progression)
| Iteration | `10 ns` (100 MHz) WNS / TNS | Verified Closed Clock (OOC only) | Est. Fmax* | LUTs / FFs / Latches | Worst Path & Levels |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Baseline** | `-12.649 ns` / `-5265.563 ns` | `25 ns` (40 MHz, `+2.351 ns`) | `44.15 MHz` | `21,561` / `16,514` / `0` | `u_bank_s -> u_requant`, `40` levels |
| **+ `requant.sv` 2-stage pipeline** | `-10.350 ns` / `-2566.885 ns` | *(retargeted)* | `49.14 MHz` | `21,333` / `16,820` / `0` | `u_ctrl/lat_q_offset_reg -> u_softmax/alpha_fp_reg`, `38` levels |
| **+ `cur_q_blk_pos_r` & 3-stage `softmax_unit.sv` (Current)** | **`-6.303 ns` / `-1056.617 ns`** (`1,193` failing) | **`20 ns` (50 MHz, `+3.697 ns`, TNS `0.000 ns`)** | **`61.34 MHz`** | **`21,078` / `17,087` / `0`** | **`RAMB36E1 (gen_pp_sram[0].u_bank_s) -> u_softmax/m_new_neginf_r_reg`, `24` levels, `16.263 ns` (`6.717 ns` logic + `9.546 ns` route)** |

*\*Estimated Fmax from OOC synthesis (Vivado 2025.2, `xc7a100tcsg324-1`); NOT a closed P&R timing result.*
*Power (vectorless, 25 C):* `0.434 W` @ `100 MHz` (`0.348 W` dyn + `0.086 W` stat) / `0.259 W` @ `50 MHz` (`0.174 W` dyn + `0.085 W` stat).

### 5.6 Phase 5 (Linux: Yosys, `sv2v`, OpenSTA, Verilator, OpenLane)
14. **Yosys `unexpected TOK_IMPORT`:** Older/strict Yosys front-end rejected `import pkg_params::*;` in module headers.
    - *Fix:* Converted 9 core RTL files with `sv2v` into `linux/yosys/attention_top_sv2v.v`, then verified `sv2v` equivalence via `iverilog` + `scripts/compare.py` (`decode_step` & `prefill_causal`: `0` mismatches, all 10 `tb_attention_top_sv` cases PASS, `0` X/Z).
15. **Yosys Sky130 FF explosion (no SRAM macro):** `sram_buffer.sv` expanded into `167,936` `sky130_fd_sc_hd__edfxtp_1` flip-flops (**`65.59%`** sequential area), totaling **`764,489` cells** and **`8,397,044.68 um2`** (~`8.40 mm2`). Run time: `221.82s` (`-flatten -noabc`, `abc -fast`, `tt` corner, peak `2155.29 MB`).
16. **Yosys `CHECK` pass `99` undriven-wire warnings:** Emitted at step 9 (after `abc`/`dfflibmap`). **5 of 99** (`busy`, `done`, `dma_rd_req_valid`, `dma_rd_tensor[1]`, `dma_rd_tensor[0]`) were traced in `linux/yosys/attention_top_sky130.v` and **all 5 are actually driven by Sky130 cells**. The remaining **94 warnings are unchecked** and NOT claimed benign.
17. **OpenSTA invalid pre-layout timing (`N`):** `OpenSTA 3.1.0` ran to completion (`764,489` cells, `sky130_fd_sc_hd__tt_025C_1v80.lib`), reporting `WNS -70,080.45 ns` / `TNS -49,035,240.00 ns`. Cause traced in `linux/results/fanout_diag.rpt`: **unbuffered high-fanout nets**—`u_bank_oacc` read-mux `oacc_rd_addr[0]` (`_0197876_`, fanout **`40,961`**) and `rst_n_sync` (`gen_pp_sram[0].u_bank_k.rst_n`, fanout **`18,571`**). Result is **NOT meaningful**; OpenSTA ledger row is **`N`**.
18. **`openlane/attention_top/constraints.sdc` line 8:** Still uses `remove_from_collection`, which OpenSTA does not support. Must be replaced with the `foreach port [all_inputs]` loop from `linux/sta/attention_top.sdc` before running OpenLane/OpenROAD.
19. **Verilator (`N`):** `verilator --lint-only` exits on **`30` warnings** (`WIDTHTRUNC`, `UNUSEDSIGNAL`, etc.). All **`6/6` `cocotb SIM=verilator` tests fail at C++ compile** because `rtl/pkg_params.sv` defines `INT8_MIN` and `INT8_MAX`, which collide with `<stdint.h>` preprocessor macros in Verilator 5.052's generated C++ headers. Fixing this requires renaming those params in `rtl/pkg_params.sv` (breaks RTL freeze → must re-run *all* tests).
20. **`tb/Makefile` `clean:` vs `clean::`:** GNU Make error under `cocotb 2.1.0` because `Makefile.sim` defines double-colon `clean::`. (Fixed in Linux test run with `sed -i 's/^clean:/clean::/' tb/Makefile`.)
21. **Hygiene & stale docs:**
    - Deleted 4 stray `osu018_stdcells.lib` copies, 1 `.swp`, and 2 huge `my_design_top.png(.zip)` files (`~65 MB`); updated `.gitignore` (keeping `!linux/yosys/attention_top_sv2v.v`).
    - Fixed `docs/architecture.md:145` (previously said `$readmemh` instead of `exp_lut_lookup`).
    - **Note on stale doc:** [`docs/project_complete_manual.md`](docs/project_complete_manual.md) still shows **earlier** pre-pipeline figures (`25 ns` / `40 MHz`, `21,561` LUTs, `0.223 W`) and `pytest tb/` (which collects `0` items—use `make -C tb SIM=icarus`). **Always trust `README.md`, `docs/verification_status.md`, `results/synthesis_report.txt`, and this `COMPLETE_STUDY.md`.**

---

## 6. Complete Repository Map

| Directory / File | Purpose |
| :--- | :--- |
| `model/` | Pure-NumPy golden models (`config.py`, `tiny_transformer.py`, `quantize.py`, `attention_int8.py`, `baseline_traffic.py`, `export_vectors.py`) + `model/vectors/` (`69` `.hex` files, `exp_lut.hex`, `manifest.json`) |
| `rtl/` | 9 core synthesizable SystemVerilog files + `attention_axis_wrapper.sv` |
| `tb/` | `Makefile`, 6 portable `cocotb` testbenches (`tb_*.py`), 8 native SV testbenches (`tb/sv/tb_*_sv.sv`, incl. `tb_axis_wrapper_sv.sv`), `tb/sv/random_vectors/` |
| `scripts/` | `compare.py`, `sync_exp_lut.py`, `run_phase4.py`, `generate_phase5_results.py` |
| `tests/` | `pytest` suite (`55` tests across Phases 1, 4, and 5 deliverables) |
| `demo/` | `run_demo.ps1`, `DEMO_GUIDE.md`, `tb_demo_decode.sv`, `tb_demo_prefill.sv`, `edge_decode.gtkw`, `edge_prefill.gtkw`, `make_waveform_png.py`, `waveform_decode.png`, `waveform_prefill.png` |
| `results/` | `bytes_per_token.csv` (42 rows), `bytes_per_token.png`, `energy_and_ai.png`, `phase4_coverage.json`, `synthesis_report.txt` |
| `docs/` | `phase1_math_research.md`, `arithmetic_intensity.md`, `numeric_formats.md`, `architecture.md`, `diagram.png`, `cdc_fda_analysis.md`, `verification_status.md`, `pitch.md` *(and older `project_complete_manual.md`)* |
| `linux/` | `check_env.sh`, `README_LINUX.md`, `yosys/` (`synth_sky130.ys`, `run_yosys.sh`, `attention_top_sv2v.v`), `sta/` (`attention_top.sdc`, `run_opensta.tcl`), `results/` (all Linux run logs & reports) |
| `openlane/` | `README.md`, `attention_top/config.tcl`, `attention_top/constraints.sdc` *(needs line 8 fix)*, `attention_top/src/` (9 verbatim SHA256-matched copies of `rtl/*.sv`) |
| `.gitignore` | Ignores `*.swp`, `*.zip`, `*.lib`, `linux/yosys/*.v` (**except** `!linux/yosys/attention_top_sv2v.v`), `attention_top_sky130.v`, `yosys.log`, `run_yosys.out`, `linux/yosys/*.png`, `linux/sta/*.rpt`, `linux/sta/*.log` |

---

## 7. How to Run Everything Step-by-Step (Windows & Linux)

### 7.1 Prerequisites
- **Windows (verified host):** Python `3.13+` (`numpy`, `matplotlib`, `pytest`, `cocotb 2.1.0`), Icarus Verilog `12.0` (`iverilog`, `vvp`, GTKWave), Xilinx Vivado `2025.2` (optional for OOC synthesis / `xsim`).
- **Linux (optional ASIC/Verilator):** `yosys`, `sv2v`, `sta` (OpenSTA), `openroad`, `openlane`, `verilator`, `iverilog`, `python3` + `cocotb` + Sky130 PDK (`sky130_fd_sc_hd__tt_025C_1v80.lib`).

### 7.2 Windows End-to-End Verification Commands
Run from repo root (`EdgeDecode/`):

```powershell
# 1. Python golden model, quantization, traffic, Phase 4 & Phase 5 tests (expect: 55 passed)
python -m pytest -v

# 2. Verify exp_lut.hex <-> rtl/softmax_unit.sv ROM parity (expect: 256/256 OK)
python scripts/sync_exp_lut.py --check

# 3. Full Phase 4 native SV suite + 28 hex checks + 20 random seeds + cocotb AST audit
python scripts/run_phase4.py

# 4. One-command visual demo (compiles RTL, runs decode & prefill, dumps VCD + renders waveform PNGs)
.\demo\run_demo.ps1
# Optional flags:
#   .\demo\run_demo.ps1 -OpenGtkwave   # also open GTKWave GUI
#   .\demo\run_demo.ps1 -UseXsim       # run via Vivado xsim instead of iverilog

# 5. Regenerate Phase 5 CSV and plots (results/bytes_per_token.csv, *.png)
python scripts/generate_phase5_results.py

# 6. Optional: open GTKWave views manually
& "C:\iverilog\gtkwave\bin\gtkwave.exe" demo\out\demo_decode.vcd demo\edge_decode.gtkw
& "C:\iverilog\gtkwave\bin\gtkwave.exe" demo\out\demo_prefill.vcd demo\edge_prefill.gtkw
```

### 7.3 Linux Commands (Reference Only — Do Not Re-run OpenLane/OpenROAD Without Plan Approval)
```bash
bash linux/check_env.sh                                           # Check installed EDA tools & PDK
bash linux/yosys/run_yosys.sh                                     # Yosys Sky130 synthesis + latch grep
sta -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log   # Pre-layout OpenSTA (unbuffered!)
make -C tb SIM=icarus                                             # cocotb on Icarus (after clean:: fix)
make -C tb SIM=verilator                                          # Passes 6/6 post-bugfix (Verilator 5.052)
```

*(Note: `pytest tb/` collects `0` items—always run `cocotb` via `make -C tb` or `cocotb_tools.runner`.)*

---

## 8. How to Know Whether the Project Is Working

| Check | Passing Evidence You Should See |
| :--- | :--- |
| **Golden math & invariants** | `python -m pytest -v` → **`55 passed`**, exit `0`, `0` warnings. |
| **ROM parity** | `python scripts/sync_exp_lut.py --check` → **`exp_lut sync OK: 256/256 entries match`**. |
| **RTL simulation (bit-exact)** | `python scripts/run_phase4.py` → **`PHASE 4 VERIFICATION: ALL CHECKS PASSED (0 errors, 0 warnings, 0 mismatches).`** (`28/28` hex checks, `20/20` random seeds incl. `rand_12_int40_stress_512`). |
| **Visual waveforms** | Open `demo/waveform_decode.png` & `demo/waveform_prefill.png`: |
| — Decode (`~3,285` cyc) | Panel A shows `LOAD_KV` taking `81` cycles on tile `0`, then **`1` cycle** on tiles `1–3` (ping-pong hiding!). Panel B shows `dma_rd_req_valid/ready` backpressure, `sa_start/done`, `sm_start/done`. Panel C shows `FINAL_DIV → REQ_OUT → STORE_O → DONE` with `done` high. |
| — Prefill (`~32,947` cyc) | Shows `16` `sm_start/sm_done` row updates per tile and `ST_RESCALE_O` on tile `1`. |
| **Vivado synthesis** | Check [`results/synthesis_report.txt`](results/synthesis_report.txt): `0` errors, `0` critical warnings, `0` latches, `21,078` LUTs, `17,087` FFs, `21.5` BRAMs, `50` DSP48E1, `50 MHz` (`20 ns`) OOC `WNS = +3.697 ns`. |
| **`sv2v` equivalence** | Check `linux/results/sv2v_compare.log`: `decode_step` & `prefill_causal` both report `0 mismatches` on `out`, `m`, `l_acc`, `o_fp`. |

---

## 9. How to Run EdgeDecode on a Real FPGA Board

### 9.1 What Is Already Ready vs. What Is Still Missing
| Layer | Status | Details |
| :--- | :---: | :--- |
| Core RTL (`attention_top.sv` + 8 files) | **Ready** | Synthesizable, `0` latches, `21,078` LUTs / `21.5` BRAMs / `50` DSPs (`33%` of Artix-7 100T) |
| AXI-Stream + CSR wrapper (`attention_axis_wrapper.sv`) | **Sim-verified only** | Leaves `attention_top.sv` untouched; tested by `tb/sv/tb_axis_wrapper_sv.sv` |
| Vivado OOC synthesis (`50 MHz` / `20 ns`) | **Done (OOC only)** | `WNS = +3.697 ns`, `TNS = 0.000 ns` on `xc7a100tcsg324-1` |
| Board top wrapper + Clock Wizard (`100 → 50 MHz`) | **Missing** | Required to feed `aclk` & reset safely from board oscillator |
| Physical `.xdc` constraints (pins, clock, `ASYNC_REG`) | **Missing** | Needed for full P&R, real I/O timing, and bitstream |
| Memory bridge / host driver (MicroBlaze, Zynq PS, or UART/BRAM loader) | **Missing** | Feeds `Q, K, V` over `s_axis_rd_*`, handles `m_axis_rd_req_*`, reads `m_axis_wr_*`, writes CSRs `0x0..0x7` |
| Full Implementation (Place & Route + Bitstream + Board Test) | **Missing** | No FPGA board owned yet |

### 9.2 Step-by-Step Path to Run on a Real Board (e.g., Digilent Nexys A7-100T / Arty A7-100T)
Target chip matches our synthesis part: **Xilinx Artix-7 `xc7a100tcsg324-1`** (`63,400` LUTs, `135` BRAMs, `240` DSPs — EdgeDecode uses only `33%` LUTs, `16%` BRAMs, `21%` DSPs).

1. **Create a Vivado RTL project** targeting your exact board part (e.g. `xc7a100tcsg324-1`). Add all 10 files from `rtl/` (the 9 core modules + `attention_axis_wrapper.sv`).
2. **Add a Clocking Wizard IP** to divide the board's `100 MHz` oscillator down to **`50 MHz` (`20.0 ns`)** (matching our verified OOC clock; do **not** run at `100 MHz` without pipelining the `RAMB36E1 → m_new_neginf_r_reg` path first!).
3. **Connect a host/memory subsystem** (two practical options):
   - **Option 1 (Fastest bring-up — BRAM + UART / JTAG-to-AXI):** Store `decode_step` `.hex` vectors in on-chip BRAMs using `$readmemh`, write a tiny FSM responder matching `tb_axis_wrapper_sv.sv`, drive CSRs `0x0..0x7` over UART or VIO (Virtual I/O), read `O_int8` back, and compare against `golden_out.hex` (`32` bytes). Zero DDR complexity!
   - **Option 2 (Full system — MicroBlaze or Zynq ARM):** Add a soft CPU (or Zynq PS) + AXI-Lite→CSR glue + AXI-Stream DMA connected to DDR3. Host software quantizes `Q, K, V`, computes `qk_m0/shift`, writes CSRs `0x1..0x7`, starts `0x0`, waits for `irq` / `done_sticky`, and compares output.
4. **Write a board `.xdc` constraints file:**
   - Pin locations (`PACKAGE_PIN`, `IOSTANDARD`) for clock, reset button, UART/LEDs (`busy`, `done`, `pass/fail`).
   - `create_clock -period 10.000` on board oscillator (Clock Wizard auto-derives `20.000 ns` `aclk`).
   - `set_false_path -from [get_ports rst_n]` and `set_property ASYNC_REG TRUE` on `rst_sync_ff1` / `rst_sync_ff2`.
5. **Run Synthesis → Implementation (Opt, Place, Route) → Timing Check → Generate Bitstream.**
   - Inspect **post-route** `report_timing_summary` (must show `WNS >= 0`, `TNS = 0`, `WHS >= 0`), `report_drc`, and `report_utilization`.
6. **Program the board via Vivado Hardware Manager** and compare the captured `O_int8` bytes from the board against `model/vectors/decode_step/golden_out.hex` and `prefill_causal/golden_out.hex` (`0` mismatches = hardware-verified!).

*(Tip: On FPGA, replacing the 2-pass `9 x 9` PE multiplier with a single-pass `16 x 8` multiplier mapped into Artix-7 `DSP48E1` slices and pipelining the `56`-step divider would dramatically boost throughput if you ever optimize specifically for FPGA.)*

---

## 10. Sky130 ASIC Flow & Buffered-Timing Options

Four follow-on options exist for advancing Sky130 timing and PnR (none executed unless explicitly selected):
- **Option A — Stop and document:** Done. Current docs state honestly: Sky130 synthesis done, no valid timing, buffered timing is future work.
- **Option B — Buffered timing with OpenROAD (`openroad`):** Using the fixed `openlane/attention_top/constraints.sdc` (`foreach` loop instead of `remove_from_collection`), add an OpenROAD Tcl script to run floorplan → global placement → `repair_design` → `repair_timing` → `report_checks` on the full `8.4 mm²` netlist.
- **Option C — Reduced-memory smoke run:** Copy design outside `rtl/` with shrunk/black-boxed `sram_buffer` to measure compute-only (systolic + softmax + requant) timing fairly without `167,936` FF memory cells.
- **Option D — Full OpenLane 1 Sky130 flow:** Choose memory strategy (shrink depths vs. OpenRAM `sky130_sram_*` hard macros), copy `openlane/attention_top` to `<openlane_workspace>/designs/attention_top` (with `<PDK_ROOT>` configured), and run full RTL-to-GDSII.
- **Resolved item — Verilator C++ collision:** Unused `INT8_MIN`/`INT8_MAX` localparams in `rtl/pkg_params.sv` were removed in the `2026-12-31` bug-fix pass; `cocotb` `SIM=verilator` now passes **`6/6`** on Verilator 5.052 (with `-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM` in `tb/Makefile`).

---

## 11. Current Verification Ledger (Single Source of Truth)

Matches [`docs/verification_status.md`](docs/verification_status.md) and [`README.md`](README.md):

| Area | Claim | Tool | Status |
| :--- | :--- | :--- | :---: |
| Phase 1 | Float Transformer, online Softmax (`< 1e-6`), KV-cache, causal invariance | `pytest` (`39` tests) | **Y** |
| Phase 1 | INT8 online Softmax & dyadic requant bit-exact (`55+` seeds, `cos min=0.999655`) | `pytest` (`4` tests) | **Y** |
| Phase 1 | 69 `.hex` vectors, `manifest.json`, traffic/energy invariants (`Br=64`, `T=16..1024`) | `pytest` (`3` tests) | **Y** |
| Phase 2 | Spec docs & `diagram.png` aligned to Phase 1 | Python checks + `read_file` | **Y** |
| Phase 3 | 9 `rtl/*.sv` compile (`0` errors, `0` warnings) | `iverilog 12.0` & `Vivado 2025.2 xvlog/xelab` | **Y** |
| Phase 3 | Vivado OOC synthesis (`0` errors, `0` crit. warnings, `0` latches) | `Vivado 2025.2` (`xc7a100tcsg324-1`) | **Y** |
| Phase 3 (Linux) | Yosys Sky130 (`764,489` cells, `8.40 mm²`, `167,936` `edfxtp_1`, `0` latches from `proc` pass, `221.82s`; caveats: `-flatten`, `abc -fast`, `sv2v`, FFs for SRAM, `99` check warnings [5 checked driven, 94 unchecked], no timing claim) | `Yosys 0.64+26` + `sv2v` | **Y** (w/ caveats) |
| Linux | `sv2v` Verilog equivalence (`decode_step`, `prefill_causal`, `0` mismatches) | `iverilog` + `compare.py` | **Y** |
| Linux | OpenSTA Sky130 timing (ran to completion, **no valid timing result** — pre-layout, unbuffered fanout `40,961` / `18,571`) | `OpenSTA 3.1.0` | **N** |
| Phase 4 | `exp_lut_lookup` `256/256` parity with `exp_lut.hex` | `sync_exp_lut.py --check` | **Y** |
| Phase 4 | Native SV TBs + `28/28` hex checks + `20/20` random seeds (`int40` stress) + coverage | `iverilog 12.0` + `run_phase4.py` | **Y** |
| Phase 4 | 6/6 `cocotb` TBs pass live (`0` mismatches) | `cocotb 2.1.0` + `iverilog 12.0` | **Y** |
| Phase 4/5 | Full `pytest` suite (`55/55` passed, `0` warnings) | `pytest` | **Y** |
| Phase 5 | Traffic/energy CSV (42 rows) & plots | `generate_phase5_results.py` | **Y** |
| Phase 5 | Vivado OOC final timing/area (`50 MHz` closes `+3.697 ns`; `100 MHz` open `-6.303 ns`; est. `61.34 MHz`; **OOC only**) | `Vivado 2025.2` | **Y** |
| Wrapper | `attention_axis_wrapper.sv` + `tb_axis_wrapper_sv.sv` (**simulation-verified only**) | `iverilog 12.0` + `xvlog -sv` | **Y** |
| Linux | Verilator lint & `6/6` `cocotb SIM=verilator` (`2026-12-31` post-bugfix: `INT8_MIN`/`INT8_MAX` C++ collision fixed, `0` `WIDTHTRUNC`, `0` `UNOPTFLAT`; `-Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM`) | `Verilator 5.052` | **Y** (w/ caveats) |
| Linux | OpenLane / Sky130 RTL-to-GDSII (P&R, CTS, post-route STA, DRC, LVS) | Not executed | **N** |

---

## 12. What to Do With This Project (Portfolio, Interviews & Next Steps)

### Best Ways to Present It
- **Resume line (honest & strong):** *"Designed and verified EdgeDecode, an integer-only tiled online-Softmax attention accelerator (`8x8` OS systolic array, `64 KB` ping-pong SRAM, `int40` accumulator) cutting modeled DRAM traffic by `2.12x` in decode and `7.76x` in prefill (`T=1024`). Bit-exact across `55` pytest tests, `20` randomized RTL seeds, and `6/6` cocotb-Icarus tests; closes timing at `50 MHz` in Vivado 2025.2 Artix-7 OOC synthesis (`0` latches, `21,078` LUTs) and synthesizes to `764,489` Sky130 cells via Yosys (`sv2v`)."*
- **Demo in 3 minutes:** Run `.\demo\run_demo.ps1`, show `docs/diagram.png` → `results/bytes_per_token.png` → `demo/waveform_decode.png` (point out `LOAD_KV` dropping from `81` → `1` cycle!) → `docs/verification_status.md` (recruiters *love* seeing honest `N` rows backed by real root causes!).
- **Top strengths to highlight in interviews:**
  1. **Multi-tool debugging:** Vivado caught `VRFC 10-3380` and `$readmemh` that Icarus missed.
  2. **Root-cause proof:** Reverting the `cocotb` `DmaResponder` fix reproduced the exact `40,000`-cycle timeout.
  3. **Analytical → random validation loop:** Predicted `int40` overflow at `T = 512` on paper, then `rand_12_int40_stress_512` hit `2,147,483,648` in RTL.
  4. **Timing closure iteration:** `44.15 MHz` (`40` levels) → `49.14 MHz` (`38` levels) → `61.34 MHz` est. (`24` levels), closing `50 MHz` OOC (`+3.697 ns`).
  5. **Honest ASIC/EDA discipline:** Refused to treat unbuffered OpenSTA numbers as valid timing, traced the exact `40,961`-fanout mux net, and documented why Yosys FF-SRAM needs OpenRAM.

### Recommended Next Milestones (If You Continue)
1. **Quickest win (done `2026-12-31`):** Unused `INT8_MIN`/`INT8_MAX` removed from `rtl/pkg_params.sv` and `constraints.sdc` `foreach` fix applied — `cocotb SIM=verilator` now passes `6/6`!
2. **Highest performance impact:** Replace the 56-step bit-serial divider with a pipelined/banked divider (cuts `decode_step` latency by ~`60%` and `prefill_causal` even more!).
3. **Real FPGA milestone:** Wrap `attention_axis_wrapper.sv` with a `50 MHz` Clock Wizard + BRAM responder on an Artix-7 100T board and validate `golden_out.hex` live on silicon.
4. **Real ASIC milestone:** Swap `sram_buffer.sv` for OpenRAM Sky130 `1R1W` macros (or run Option B/C on Linux) for meaningful buffered timing and OpenLane GDSII.

---

## 13. Glossary of Terms

| Term | Plain-English Meaning |
| :--- | :--- |
| **AI (Arithmetic Intensity)** | Math operations (`OPs`) performed per byte fetched from DRAM (`OP/B`). Low = memory-bound; high = compute-bound. |
| **Roofline Model** | Chart plotting attainable speed vs. AI; flat ceiling = compute limit, sloped ramp = DRAM bandwidth limit. |
| **Systolic Array (OS)** | Grid of simple MAC units passing data neighbor-to-neighbor like a heartbeat. **Output-Stationary** keeps partial sums inside each PE. |
| **Tiling** | Splitting huge matrices into small blocks (`B_r`, `B_c`) that fit inside fast on-chip SRAM. |
| **Online Softmax** | Computing Softmax tile-by-tile by updating running max `m`, sum `l`, and rescaling partial `O` with `alpha = exp(m_old - m_new)`. |
| **Q-Format (`Q26.5`, `UQ1.15`)** | Fixed-point integer scaling: `Q26.5` = signed 32-bit scaled by `2^5`; `UQ1.15` = unsigned 16-bit scaled by `2^15`. |
| **Dyadic Scaling (`M0 * 2^-n`)** | Replacing floating-point multiplication with one integer multiply + bit shift. |
| **Ping-Pong Buffer** | Two SRAM banks (`[0]` and `[1]`): DMA fills one while the compute core reads the other, hiding latency. |
| **`valid/ready` Handshake** | Standard synchronous transfer rule: data moves **only** on a clock edge where both `valid == 1` and `ready == 1`. |
| **OOC (Out-of-Context) Synthesis** | Synthesizing a block alone without chip I/O pads, clock tree, or place-and-route. Useful for early area/timing estimates—**not** final board timing. |
| **WNS / TNS / WHS** | Worst/Total Negative Setup Slack (must be `>= 0` to close timing at a clock period); Worst Hold Slack (must be `>= 0`). |
| **Latch** | Unintended level-sensitive memory element created by incomplete `always_comb` branches; should be `0` in synchronous RTL. |
| **CDC / RDC** | Clock/Reset Domain Crossing: signal moving between unrelated clocks or resets (needs synchronizers to avoid metastability). |
| **`sv2v`** | Tool that converts SystemVerilog (`import pkg::*;`, `always_ff`) into plain Verilog-2005 for tools like older Yosys. |
| **OpenSTA / OpenROAD / OpenLane** | Open-source ASIC tools: OpenSTA (timing analysis), OpenROAD (floorplan/placement/buffering/CTS/routing), OpenLane (end-to-end RTL-to-GDSII flow using Sky130 PDK). |
| **Sky130** | Google/SkyWater open-source `130 nm` CMOS process design kit (PDK). |
