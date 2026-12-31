# EdgeDecode Arithmetic Intensity, Traffic, and Roofline Analysis

This document derives per-stage compute, off-chip DRAM traffic, on-chip SRAM traffic, roofline operating regimes, and Horowitz 45 nm reference energy across context lengths $T \in \{16, 32, 64, 128, 256, 512, 1024\}$ for the EdgeDecode attention accelerator (`model/config.py`, `model/baseline_traffic.py`, `docs/phase1_math_research.md`).

---

## 1. System Configuration & Accounting Conventions

All formulas are anchored to `DEFAULT_CONFIG` (`model/config.py`) for one attention layer ($H$ heads):
- **Model dimensions**: $d_{\text{model}} = D = 64$, $n_{\text{heads}} = H = 2$, $d_k = \text{head\_dim} = 32$ ($D = H \cdot d_k$).
- **Hardware dimensions**: $8 \times 8$ systolic array ($N_{\text{PE}} = 64$ PEs, peak $64$ INT8 MACs/cycle $= 128$ OPs/cycle), K/V inner tile $B_c = 8$, prefill outer query block $B_r = 64$ (decode $B_r = 1$), on-chip SRAM budget $M_{\text{SRAM}} = 65{,}536\text{ B}$ ($64\text{ KB}$).
- **DRAM element byte widths $(b_w, b_S, b_P)$**:
  - `naive_fp16`: $(2, 2, 2)$ — FP16 $Q, K, V, O$ and materialized FP16 $S, P$ in DRAM.
  - `naive_int8`: $(1, 1, 1)$ — INT8 $Q, K, V, O$ and apples-to-apples native-precision materialized `int8` $S$ and `uint8` $P$ in DRAM.
  - `edgedecode_tiled_int8`: $b_w = 1$ — INT8 $Q, K, V, O$ in DRAM; $S_{\text{fp}}$ (`int32`, $b_{S,\text{onchip}}=4$) and $\tilde{P}_{\text{fp}}$ (`UQ1.15`, $b_{P,\text{onchip}}=2$) remain strictly on-chip.
- **OPs convention**: $1\text{ MAC} = 2\text{ OPs}$ (multiply + accumulate). Following `model/baseline_traffic.py`, Roofline OPs count systolic tensor MACs ($QK^T$ and $PV$) directly; Softmax scalar/vector ALU ops are derived separately in Section 2 to quantify their overhead.

---

## 2. Per-Stage OPs, Off-Chip Bytes, and Arithmetic Intensity

Let $N_q = \lceil T / B_r \rceil$ denote the number of outer query blocks in prefill ($N_q = 1$ in decode with $T_q = 1$).

### 2.1 Decode ($T_q = 1$, KV Cache Length $T$, $B_r = 1$)

| Stage | Tensor Compute (MACs / OPs) | Auxiliary ALU Ops | Off-Chip DRAM Bytes (`edgedecode_tiled_int8`) | Off-Chip DRAM Bytes (`naive_fp16` / `naive_int8`) | Stage AI (`edgedecode_tiled_int8`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$QK^T$** | $T D$ MACs ($2 T D$ OPs) | $H T$ dyadic shifts | $D(1 + T)$ ($Q$ + $K$) | $2D(1+T) + 2HT$ / $D(1+T) + HT$ | $\dfrac{2 T D}{D(1+T)} = \dfrac{2T}{1+T} \to 2.0\text{ OP/B}$ |
| **Online Softmax** | $0$ systolic MACs | $\sim 5 H T + 2 D N_{\text{upd}} + D$ | **$0$ B** (on-chip SRAM) | $4HT$ / $2HT$ (read $S$, write $P$) | $\infty$ (0 DRAM bytes; on-chip) |
| **$PV$** | $T D$ MACs ($2 T D$ OPs) | $0$ (merged into $O_{\text{acc}}$) | $D(1 + T)$ ($V$ + $O$) | $2D(1+T) + 2HT$ / $D(1+T) + HT$ | $\dfrac{2 T D}{D(1+T)} = \dfrac{2T}{1+T} \to 2.0\text{ OP/B}$ |
| **Fused Total** | **$2 T D$ MACs ($4 T D$ OPs)** | $\sim 5 H T$ Softmax ops | **$2 D (1 + T)$** | $4D(1+T)+8HT$ / $2D(1+T)+4HT$ | **$\dfrac{2T}{1+T} \to 2.0\text{ OP/B}$** |

- **Why Softmax vector ops do not alter the roofline**: With $D = H d_k$, the $\sim 5 H T$ scalar Softmax ops ($\max$, subtract, LUT, rescale-add) represent $\frac{5 H T}{4 T H d_k} = \frac{5}{4 d_k} = 3.91\%$ of systolic OPs for $d_k = 32$, and require zero DRAM accesses.
- **Standalone vs. fused**: Un-tiled execution forces $2 H T (b_S + b_P)$ extra DRAM bytes between kernels ($+8 H T$ B in `naive_fp16`, $+4 H T$ B in `naive_int8`), depressing `naive_fp16` decode AI to $\frac{4 T D}{4D(1+T)+8HT} \to \frac{D}{D+2H} = 0.9412\text{ OP/B}$ ($0.9403\text{ OP/B}$ at $T=1024$). Fused `edgedecode_tiled_int8` achieves **$1.9980\text{ OP/B}$** at $T=1024$ ($2.125\times$ higher AI).

### 2.2 Prefill ($T_q = T$, KV Length $T$, Outer Query Block $B_r \in \{8, 16, 32, 64\}$)

| Stage | Tensor Compute (MACs / OPs) | Off-Chip DRAM Bytes (`edgedecode_tiled_int8`) | Off-Chip DRAM Bytes (`naive_fp16` / `naive_int8`) | Stage AI (`edgedecode_tiled_int8`) |
| :--- | :--- | :--- | :--- | :--- |
| **$QK^T$** | $T^2 D$ MACs ($2 T^2 D$ OPs) | $T D \left(1 + \lceil T/B_r \rceil\right)$ | $4TD + 2HT^2$ / $2TD + HT^2$ | $\dfrac{2T}{1 + \lceil T/B_r \rceil}$ |
| **Online Softmax** | $0$ systolic MACs ($\sim 5 H T^2$ ALU) | **$0$ B** (on-chip SRAM) | $4HT^2$ / $2HT^2$ | $\infty$ (0 DRAM bytes; on-chip) |
| **$PV$** | $T^2 D$ MACs ($2 T^2 D$ OPs) | $T D \left(1 + \lceil T/B_r \rceil\right)$ | $4TD + 2HT^2$ / $2TD + HT^2$ | $\dfrac{2T}{1 + \lceil T/B_r \rceil}$ |
| **Fused Total** | **$2 T^2 D$ MACs ($4 T^2 D$ OPs)** | **$2 T D \left(1 + \lceil T/B_r \rceil\right)$** | $8TD + 8HT^2$ / $4TD + 4HT^2$ | **$\dfrac{2T}{1 + \lceil T/B_r \rceil}$** |

- **Asymptotic scaling**: For `naive_fp16`, $\text{AI} \to \frac{4 D}{8 H} = \frac{d_k}{2} = 16.0\text{ OP/B}$ (`15.5152 OP/B` at $T=1024$). For `naive_int8`, $\text{AI} \to \frac{4 D}{4 H} = d_k = 32.0\text{ OP/B}$ (`31.0303 OP/B` at $T=1024$). For `edgedecode_tiled_int8`, when $T \gg B_r$, $\lceil T/B_r \rceil \approx T/B_r$ so $\text{AI} \to 2 B_r$ (`128.0 OP/B` asymptotic for $B_r=64$; **`120.4706 OP/B`** at $T=1024$).

### 2.3 On-Chip SRAM Working Set & Prefill $B_r \in \{8, 16, 32, 64\}$ Tradeoff

Per-head SRAM buffer allocation (`compute_sram_working_set_bytes` in `model/baseline_traffic.py`):
$$\text{SRAM}_{\text{head}}(B_r, B_c, d_k) = \underbrace{B_r d_k}_{Q\text{ (1B)}} + \underbrace{2 B_c d_k}_{K,V\text{ (1B)}} + \underbrace{4 B_r B_c}_{S_{\text{fp}}\text{ (4B)}} + \underbrace{2 B_r B_c}_{\tilde{P}_{\text{fp}}\text{ (2B)}} + \underbrace{8 B_r}_{m,\ell\text{ (4B ea)}} + \underbrace{8 B_r d_k}_{O_{\text{acc}}\text{ (8B/int40)}}$$

With $B_c = 8, d_k = 32$, and budget $M_{\text{SRAM}} = 65{,}536\text{ B}$:
- **Decode ($B_r = 1$)**: $32 + 512 + 32 + 16 + 8 + 256 = \mathbf{856\text{ B}}$ per head (`1.3%` of 64 KB SRAM).
- **Prefill ($B_r = 8$)**: $\mathbf{3{,}264\text{ B}}$ (`5.0%`); **$B_r = 16$**: $\mathbf{6{,}016\text{ B}}$ (`9.2%`); **$B_r = 32$**: $\mathbf{11{,}520\text{ B}}$ (`17.6%`); **$B_r = 64$**: $\mathbf{22{,}528\text{ B}}$ (`34.4%` of 64 KB SRAM).

| $B_r$ | SRAM/Head (B) | $T=16$ AI | $T=64$ AI | $T=128$ AI | $T=256$ AI | $T=512$ AI | $T=1024$ DRAM B/tok | $T=1024$ AI (OP/B) | $T=1024$ $E$/tok (nJ) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8** | 3,264 | 10.6667 | 14.2222 | 15.0588 | 15.5152 | 15.7538 | 16,512.0 | 15.8760 | 2,723.427 |
| **16** | 6,016 | 16.0000 | 25.6000 | 28.4444 | 30.1176 | 31.0303 | 8,320.0 | 31.5077 | 1,402.467 |
| **32** | 11,520 | 16.0000 | 42.6667 | 51.2000 | 56.8889 | 60.2353 | 4,224.0 | 62.0606 | 741.987 |
| **64** | 22,528 | 16.0000 | 64.0000 | 85.3333 | 102.4000 | 113.7778 | **2,176.0** | **120.4706** | **411.747** |

---

## 3. Roofline Analysis ($8 \times 8$ Systolic Array)

For the $8 \times 8$ systolic array ($64$ INT8 PEs, $128$ OPs/cycle peak) running at clock frequency $f_{\text{clk}}$ and off-chip DRAM bandwidth $\beta_{\text{DRAM}}$:
$$\Pi_{\text{peak}} = 128 \cdot f_{\text{clk}} \text{ [OP/s]}, \qquad \text{AI}_{\text{ridge}} = \frac{\Pi_{\text{peak}}}{\beta_{\text{DRAM}}} \text{ [OP/B]}, \qquad \Pi_{\text{att}}(\text{AI}) = \min\!\left(\Pi_{\text{peak}}, \; \beta_{\text{DRAM}} \cdot \text{AI}\right)$$

Representative edge and embedded operating points:

| Operating Point | $f_{\text{clk}}$ | $\Pi_{\text{peak}}$ (GOP/s) | $\beta_{\text{DRAM}}$ (GB/s) | $\text{AI}_{\text{ridge}}$ (OP/B) | Decode (`1.998 OP/B`) Regime | Prefill $B_r=64$ (`120.47 OP/B`) Regime |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **Edge Microcontroller / FPGA** | 200 MHz | 25.6 | 1.6 | **16.00** | Bandwidth-bound (`3.20 GOP/s`) | **Compute-bound** (`25.6 GOP/s`) |
| **Edge SoC (LPDDR3 / narrow LPDDR4)** | 200 MHz | 25.6 | 3.2 | **8.00** | Bandwidth-bound (`6.39 GOP/s`) | **Compute-bound** (`25.6 GOP/s`) |
| **Embedded NPU (LPDDR4-3200 1ch)** | 500 MHz | 64.0 | 6.4 | **10.00** | Bandwidth-bound (`12.79 GOP/s`) | **Compute-bound** (`64.0 GOP/s`) |
| **Mobile Edge NPU (LPDDR4X 1ch)** | 1.0 GHz | 128.0 | 12.8 | **10.00** | Bandwidth-bound (`25.58 GOP/s`) | **Compute-bound** (`128.0 GOP/s`) |
| **Constrained Off-Chip Bus** | 1.0 GHz | 128.0 | 3.2 | **40.00** | Bandwidth-bound (`6.39 GOP/s`) | **Compute-bound** (`128.0 GOP/s`) |

**Key Roofline Conclusions**:
1. **Decode is strictly bandwidth-bound ($\text{AI} \le 2.0\text{ OP/B} \ll \text{AI}_{\text{ridge}}$)**: Because each cached $K, V$ byte participates in only 1 MAC ($2$ OPs) per query token, decode sits $4\times$ to $20\times$ below the ridge point. Performance scales linearly with DRAM traffic reduction: cutting DRAM traffic from `278,784 B/tok` (`naive_fp16`) to `131,200 B/tok` (`edgedecode_tiled_int8`) directly yields a **$2.12\times$ decode speedup** at fixed $\beta_{\text{DRAM}}$.
2. **Prefill requires large $B_r$ to become compute-bound**: At $T=1024$, `naive_fp16` (`15.52 OP/B`) and `Br=8` (`15.88 OP/B`) stall below a $16\text{--}40\text{ OP/B}$ ridge point. Raising the SRAM outer query block to **$B_r = 64$** elevates prefill AI to **`120.4706 OP/B`**, saturating $\Pi_{\text{peak}}$ across every representative operating point above ($7.5\times$ above a $16\text{ OP/B}$ ridge, $3.0\times$ above a $40\text{ OP/B}$ ridge).

---

## 4. Context-Length Sweep ($T \in [16..1024]$) Matching `model/baseline_traffic.py`

> **Energy Model Disclaimer**: Energy columns use **Horowitz (ISSCC 2014, 45 nm CMOS @ 0.9 V)** constants (`mac_int8 = 0.23 pJ`, `mac_fp16 = 1.50 pJ`, `sram = 1.25 pJ/B`, `dram = 160.0 pJ/B`) as an old generic academic reference for relative DRAM vs. SRAM vs. MAC comparisons only; they are not calibrated to a specific target silicon process node.

### 4.1 Decode Sweep (`Br = 1`, per layer, $D=64, H=2, d_k=32$)

In decode (`tokens = 1`), layer totals equal per-token quantities.

| $T$ | Scheme | DRAM B/tok | SRAM B/tok | AI (OP/B) | DRAM Red. vs FP16 | $E_{\text{MAC}}$ (nJ) | $E_{\text{SRAM}}$ (nJ) | $E_{\text{DRAM}}$ (nJ) | $E_{\text{tot}}$/tok (nJ) | Energy Red. vs FP16 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16** | `naive_fp16` | 4,608.0 | 4,352.0 | 0.8889 | 1.00x | 3.072 | 5.440 | 737.280 | 745.792 | 1.00x |
| **16** | `naive_int8` | 2,304.0 | 2,176.0 | 1.7778 | 2.00x | 0.471 | 2.720 | 368.640 | 371.831 | 2.01x |
| **16** | `edgedecode_tiled_int8` | 2,176.0 | 2,432.0 | 1.8824 | 2.12x | 0.471 | 3.040 | 348.160 | 351.671 | 2.12x |
| **32** | `naive_fp16` | 8,960.0 | 8,448.0 | 0.9143 | 1.00x | 6.144 | 10.560 | 1,433.600 | 1,450.304 | 1.00x |
| **32** | `naive_int8` | 4,480.0 | 4,224.0 | 1.8286 | 2.00x | 0.942 | 5.280 | 716.800 | 723.022 | 2.01x |
| **32** | `edgedecode_tiled_int8` | 4,224.0 | 4,864.0 | 1.9394 | 2.12x | 0.942 | 6.080 | 675.840 | 682.862 | 2.12x |
| **64** | `naive_fp16` | 17,664.0 | 16,640.0 | 0.9275 | 1.00x | 12.288 | 20.800 | 2,826.240 | 2,859.328 | 1.00x |
| **64** | `naive_int8` | 8,832.0 | 8,320.0 | 1.8551 | 2.00x | 1.884 | 10.400 | 1,413.120 | 1,425.404 | 2.01x |
| **64** | `edgedecode_tiled_int8` | 8,320.0 | 9,728.0 | 1.9692 | 2.12x | 1.884 | 12.160 | 1,331.200 | 1,345.244 | 2.13x |
| **128** | `naive_fp16` | 35,072.0 | 33,024.0 | 0.9343 | 1.00x | 24.576 | 41.280 | 5,611.520 | 5,677.376 | 1.00x |
| **128** | `naive_int8` | 17,536.0 | 16,512.0 | 1.8686 | 2.00x | 3.768 | 20.640 | 2,805.760 | 2,830.168 | 2.01x |
| **128** | `edgedecode_tiled_int8` | 16,512.0 | 19,456.0 | 1.9845 | 2.12x | 3.768 | 24.320 | 2,641.920 | 2,670.008 | 2.13x |
| **256** | `naive_fp16` | 69,888.0 | 65,792.0 | 0.9377 | 1.00x | 49.152 | 82.240 | 11,182.080 | 11,313.472 | 1.00x |
| **256** | `naive_int8` | 34,944.0 | 32,896.0 | 1.8755 | 2.00x | 7.537 | 41.120 | 5,591.040 | 5,639.697 | 2.01x |
| **256** | `edgedecode_tiled_int8` | 32,896.0 | 38,912.0 | 1.9922 | 2.12x | 7.537 | 48.640 | 5,263.360 | 5,319.537 | 2.13x |
| **512** | `naive_fp16` | 139,520.0 | 131,328.0 | 0.9394 | 1.00x | 98.304 | 164.160 | 22,323.200 | 22,585.664 | 1.00x |
| **512** | `naive_int8` | 69,760.0 | 65,664.0 | 1.8789 | 2.00x | 15.073 | 82.080 | 11,161.600 | 11,258.753 | 2.01x |
| **512** | `edgedecode_tiled_int8` | 65,664.0 | 77,824.0 | 1.9961 | 2.12x | 15.073 | 97.280 | 10,506.240 | 10,618.593 | 2.13x |
| **1024** | `naive_fp16` | 278,784.0 | 262,400.0 | 0.9403 | 1.00x | 196.608 | 328.000 | 44,605.440 | 45,130.048 | 1.00x |
| **1024** | `naive_int8` | 139,392.0 | 131,200.0 | 1.8806 | 2.00x | 30.147 | 164.000 | 22,302.720 | 22,496.867 | 2.01x |
| **1024** | `edgedecode_tiled_int8` | **131,200.0** | 155,648.0 | **1.9980** | **2.12x** | 30.147 | 194.560 | 20,992.000 | **21,216.707** | **2.13x** |

### 4.2 Prefill Sweep (`Br = 64`, per layer, $D=64, H=2, d_k=32$)

In prefill (`tokens = T`), $E_{\text{MAC,tot}}$, $E_{\text{SRAM,tot}}$, and $E_{\text{DRAM,tot}}$ are layer totals across $T$ tokens, and $E_{\text{tot}}/\text{tok} = (E_{\text{MAC,tot}} + E_{\text{SRAM,tot}} + E_{\text{DRAM,tot}}) / T$.

| $T$ | Scheme | DRAM B/tok | SRAM B/tok | AI (OP/B) | DRAM Red. vs FP16 | $E_{\text{MAC,tot}}$ (nJ) | $E_{\text{SRAM,tot}}$ (nJ) | $E_{\text{DRAM,tot}}$ (nJ) | $E_{\text{tot}}$/tok (nJ) | Energy Red. vs FP16 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16** | `naive_fp16` | 768.0 | 512.0 | 5.3333 | 1.00x | 49.152 | 10.240 | 1,966.080 | 126.592 | 1.00x |
| **16** | `naive_int8` | 384.0 | 256.0 | 10.6667 | 2.00x | 7.537 | 5.120 | 983.040 | 62.231 | 2.03x |
| **16** | `edgedecode_tiled_int8` | 256.0 | 640.0 | 16.0000 | 3.00x | 7.537 | 12.800 | 655.360 | 42.231 | 3.00x |
| **32** | `naive_fp16` | 1,024.0 | 512.0 | 8.0000 | 1.00x | 196.608 | 20.480 | 5,242.880 | 170.624 | 1.00x |
| **32** | `naive_int8` | 512.0 | 256.0 | 16.0000 | 2.00x | 30.147 | 10.240 | 2,621.440 | 83.182 | 2.05x |
| **32** | `edgedecode_tiled_int8` | 256.0 | 1,024.0 | 32.0000 | 4.00x | 30.147 | 40.960 | 1,310.720 | 43.182 | 3.95x |
| **64** | `naive_fp16` | 1,536.0 | 512.0 | 10.6667 | 1.00x | 786.432 | 40.960 | 15,728.640 | 258.688 | 1.00x |
| **64** | `naive_int8` | 768.0 | 256.0 | 21.3333 | 2.00x | 120.586 | 20.480 | 7,864.320 | 125.084 | 2.07x |
| **64** | `edgedecode_tiled_int8` | 256.0 | 1,792.0 | 64.0000 | 6.00x | 120.586 | 143.360 | 2,621.440 | 45.084 | 5.74x |
| **128** | `naive_fp16` | 2,560.0 | 512.0 | 12.8000 | 1.00x | 3,145.728 | 81.920 | 52,428.800 | 434.816 | 1.00x |
| **128** | `naive_int8` | 1,280.0 | 256.0 | 25.6000 | 2.00x | 482.345 | 40.960 | 26,214.400 | 208.888 | 2.08x |
| **128** | `edgedecode_tiled_int8` | 384.0 | 3,456.0 | 85.3333 | 6.67x | 482.345 | 552.960 | 7,864.320 | 69.528 | 6.25x |
| **256** | `naive_fp16` | 4,608.0 | 512.0 | 14.2222 | 1.00x | 12,582.912 | 163.840 | 188,743.680 | 787.072 | 1.00x |
| **256** | `naive_int8` | 2,304.0 | 256.0 | 28.4444 | 2.00x | 1,929.380 | 81.920 | 94,371.840 | 376.497 | 2.09x |
| **256** | `edgedecode_tiled_int8` | 640.0 | 6,784.0 | 102.4000 | 7.20x | 1,929.380 | 2,170.880 | 26,214.400 | 118.417 | 6.65x |
| **512** | `naive_fp16` | 8,704.0 | 512.0 | 15.0588 | 1.00x | 50,331.648 | 327.680 | 713,031.680 | 1,491.584 | 1.00x |
| **512** | `naive_int8` | 4,352.0 | 256.0 | 30.1176 | 2.00x | 7,717.519 | 163.840 | 356,515.840 | 711.713 | 2.10x |
| **512** | `edgedecode_tiled_int8` | 1,152.0 | 13,440.0 | 113.7778 | 7.56x | 7,717.519 | 8,601.600 | 94,371.840 | 216.193 | 6.90x |
| **1024** | `naive_fp16` | 16,896.0 | 512.0 | 15.5152 | 1.00x | 201,326.592 | 655.360 | 2,768,240.640 | 2,900.608 | 1.00x |
| **1024** | `naive_int8` | 8,448.0 | 256.0 | 31.0303 | 2.00x | 30,870.077 | 327.680 | 1,384,120.320 | 1,382.147 | 2.10x |
| **1024** | `edgedecode_tiled_int8` | **2,176.0** | 26,752.0 | **120.4706** | **7.76x** | 30,870.077 | 34,242.560 | 356,515.840 | **411.747** | **7.04x** |

Notice that across every $T \in [16..1024]$ in both decode and prefill, `naive_fp16 > naive_int8 >= edgedecode_tiled_int8` holds strictly for DRAM bytes/token and energy/token, with DRAM accounting for **98.9%** of decode energy and **84.6%** of prefill energy (`T=1024`) even after eliminating off-chip $S, P$ traffic.
