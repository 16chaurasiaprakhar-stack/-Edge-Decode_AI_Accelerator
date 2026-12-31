# EdgeDecode Phase 1: Mathematical & Hardware-Cost Specification

This document specifies the exact mathematical algorithms, integer/fixed-point bit-widths, dyadic requantization rules, DRAM/SRAM byte-traffic equations, and energy benchmarks for EdgeDecode.

---

## 1. Tiled Online Softmax & FlashAttention Recurrence

Based on **Milakov & Gimelshein (2018)** (*Online normalizer calculation for softmax*) and **Dao et al. (2022/2023)** (*FlashAttention / FlashAttention-2*), exact scaled dot-product attention is computed in a single streaming pass over $K, V$ tiles without materializing the $T_q \times T_k$ score or probability matrices in off-chip DRAM.

### 1.1 Notation & Tile Geometry
- Query block $Q_i \in \mathbb{R}^{B_r \times d_k}$ ($B_r = 1$ for single-token decode; $B_r \ge 1$ for prefill).
- Key/Value tiles $K_j, V_j \in \mathbb{R}^{B_{c,j} \times d_k}$ for tile index $j \in \{0, \dots, N_c - 1\}$, where $N_c = \lceil T / B_c \rceil$ and $B_{c,j} = \min(B_c, T - j B_c)$.
- Causal mask (when `causal=True`): for global query row $r$ and key column $c$, entries with $c > r$ are masked to $-\infty$.

### 1.2 Unnormalized Accumulator Recurrence (Single Final Division)
Initialize per-row state in on-chip SRAM/registers:
$$m^{(0)} = -\infty \in \mathbb{R}^{B_r}, \qquad \ell^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r}, \qquad O_{\text{acc}}^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r \times d_k}$$

For each $K_j, V_j$ tile ($j = 0, \dots, N_c - 1$):
1. **Tile Logits**:
   $$S^{(j)} = \frac{1}{\sqrt{d_k}} \, Q_i K_j^T \in \mathbb{R}^{B_r \times B_{c,j}}$$
   Apply causal mask ($S^{(j)}_{r,c} \leftarrow -\infty$ for $c > r$). If an entire row of tile $j$ is masked ($\max_c S^{(j)}_{r,c} = -\infty$), leave $m_r, \ell_r, O_{\text{acc}, r}$ unchanged for that row.
2. **Running Maximum**:
   $$\tilde{m}^{(j)} = \max_{c} S^{(j)}_{:, c}, \qquad m^{(j+1)} = \max\!\left(m^{(j)}, \, \tilde{m}^{(j)}\right)$$
3. **Correction Factor $\alpha^{(j)}$**:
   $$\alpha^{(j)} = \begin{cases} 0 & \text{if } m^{(j)} = -\infty \\ \exp\!\left(m^{(j)} - m^{(j+1)}\right) \in (0, 1] & \text{otherwise} \end{cases}$$
4. **Tile Unnormalized Weights** (subtracting $m^{(j+1)}$ directly avoids a second per-tile rescale):
   $$\tilde{P}^{(j)} = \exp\!\left(S^{(j)} - m^{(j+1)}\right) \in [0, 1]^{B_r \times B_{c,j}}$$
   (Masked positions have $\tilde{P}^{(j)}_{r,c} = 0$.)
5. **Running Normalizer Sum**:
   $$\ell^{(j+1)} = \alpha^{(j)} \odot \ell^{(j)} + \sum_{c=0}^{B_{c,j}-1} \tilde{P}^{(j)}_{:, c}$$
6. **Unnormalized Output Accumulator**:
   $$O_{\text{acc}}^{(j+1)} = \operatorname{diag}\!\left(\alpha^{(j)}\right) O_{\text{acc}}^{(j)} + \tilde{P}^{(j)} V_j$$

**Single Final Division** (executed once after all $N_c$ tiles):
$$O_i = \operatorname{diag}\!\left(\ell^{(N_c)}\right)^{-1} O_{\text{acc}}^{(N_c)}$$
(With zero-guard: $O_{i, r} = \mathbf{0}$ if $\ell^{(N_c)}_r = 0$.)

---

## 2. Integer-Only Quantization, Dyadic Requantization & Fixed-Point Softmax

Following **Jacob et al. (CVPR 2018)**, **I-BERT (Kim et al., ICML 2021)**, and **Softermax (Stevens et al., ASPLOS 2021)**, the integer attention kernel executes **zero floating-point operations** inside the attention datapath.

### 2.1 Symmetric / Affine INT8 Quantization
- **Target integer range**: signed 8-bit `int8`, $q \in [-128, 127]$.
- **Symmetric quantization** (used for $Q, K, V, O$ in the EdgeDecode kernel; zero-point $Z = 0$):
  $$S_x = \frac{\max(|x|)}{127} \quad (\text{floor } S_x = 1.0 \text{ if } \max(|x|) = 0)$$
  $$q = \operatorname{clip}\!\left(\operatorname{round\_half\_even}\!\left(\frac{x}{S_x}\right), \, -128, \, 127\right), \qquad \hat{x} = S_x \cdot q$$
- **Affine quantization** (supported for general activations):
  $$S_x = \frac{x_{\max} - x_{\min}}{255}, \qquad Z_x = \operatorname{clip}\!\left(\operatorname{round\_half\_even}\!\left(-128 - \frac{x_{\min}}{S_x}\right), \, -128, \, 127\right)$$
  $$q = \operatorname{clip}\!\left(\operatorname{round\_half\_even}\!\left(\frac{x}{S_x}\right) + Z_x, \, -128, \, 127\right), \qquad \hat{x} = S_x \cdot (q - Z_x)$$

### 2.2 `int32` $QK^T$ Accumulator & Folding $1/\sqrt{d_k}$
For symmetric `int8` inputs $Q_{\text{int8}}, K_{\text{int8}}$ with scales $S_Q, S_K$:
$$S_{\text{int32}} = Q_{\text{int8}} K_{\text{int8}}^T \in \text{int32}$$
- **Bit-width bound**: $|S_{\text{int32}}| \le d_k \cdot 128^2$. For $d_k = 32$, $\max |S_{\text{int32}}| = 524{,}288$ (fits in signed 20 bits; zero `int32` overflow for all $d_k \le 131{,}071$).
- **Real score with $1/\sqrt{d_k}$ folded**:
  $$S_{\text{real}} = \left(\frac{S_Q \, S_K}{\sqrt{d_k}}\right) S_{\text{int32}}$$

### 2.3 Dyadic Requantization ($M = M_0 \cdot 2^{-n}$) & Deterministic Rounding
Any positive real scale ratio $M > 0$ is decomposed into a normalized **31-bit integer multiplier** $M_0$ (`int32`) and a non-negative shift $n$:
$$M \approx M_0 \cdot 2^{-n}, \qquad M_0 \in [2^{30}, \, 2^{31} - 1], \qquad n \in \mathbb{Z}_{\ge 0}$$
Specifically, let $e = \lfloor \log_2 M \rfloor$; set $n = 30 - e$ and $M_0 = \operatorname{round}(M \cdot 2^n)$. (If $M_0 = 2^{31}$, divide $M_0$ by $2$ and decrement $n$ by $1$ so $M_0 \le 2^{31} - 1$.) This gives relative multiplier error $< 2^{-30} \approx 9.3 \times 10^{-10}$, and $n \ge 0$ for all $M < 2^{30}$. *(If $M \ge 2^{30}$, left-shift by $-n$.)*

**Deterministic rounding right-shift** (branchless in two's complement `int64` and Verilog `$signed`):
$$\operatorname{round\_shift}(x, n) = \begin{cases} x & \text{if } n = 0 \\ (x + 2^{n-1}) \gg n & \text{if } n > 0 \end{cases}$$
where $x \in \text{int64}$ is formed as `int64(val) * int64(M0)` prior to shifting.

### 2.4 Fixed-Point Score Domain & Exp LUT Specification
To convert $S_{\text{int32}}$ into the fixed-point Softmax logit domain with **$F_{\text{in}} = 5$ fractional bits** ($\Delta_{\text{logit}} = 2^{-5} = 0.03125$, i.e., `Q(26, 5)` in `int32`):
$$M_{\text{qk}} = \frac{S_Q \, S_K}{\sqrt{d_k} \cdot 2^{-5}} = \frac{32 \, S_Q \, S_K}{\sqrt{d_k}} \approx M_{0,\text{qk}} \cdot 2^{-n_{\text{qk}}}$$
$$S_{\text{fp}} = \operatorname{round\_shift}\!\left(\operatorname{int64}(S_{\text{int32}}) \cdot \operatorname{int64}(M_{0,\text{qk}}), \; n_{\text{qk}}\right) \in \text{int32}$$
- **Intermediate overflow bound**: $|\operatorname{int64}(S_{\text{int32}}) \cdot M_{0,\text{qk}}| \le 524{,}288 \times 2^{31} = 2^{50} \ll 2^{63} - 1$ (zero `int64` wrap).
- **Masked sentinel**: `NEG_INF_INT32 = -(1 << 30)` (`-1073741824`).

**Exponential Look-Up Table (`exp_lut`)** for non-positive inputs $\delta_{\text{fp}} = s_{\text{fp}} - m_{\text{fp}} \le 0$:
- **Entries**: **$N_{\text{lut}} = 256$** (`idx = -delta_fp` for $0 \le -\delta_{\text{fp}} \le 255$).
- **Input domain**: $\delta = \delta_{\text{fp}} \cdot 2^{-5} \in [-7.96875, \, 0.0]$; for $-\delta_{\text{fp}} \ge 256$ ($\delta \le -8.0$), output saturates cleanly to **`0`**. *(Why `[-7.96875, 0]` suffices: max-subtraction guarantees $\delta \le 0$, and any $\delta \le -8.0$ has $\exp(\delta) \le e^{-8} \approx 3.35 \times 10^{-4}$, contributing negligible/zero weight relative to the dominant $\delta = 0$ peak.)*
- **Output format**: **`UQ1.15`** (`uint16`, $F_{\text{exp}} = 15$ fractional bits, unit scale $2^{15} = 32{,}768$, matching Softermax $Q(1,15)$):
  $$\text{exp\_lut}[\text{idx}] = \operatorname{uint16}\!\left(\operatorname{round\_half\_even}\!\left(2^{15} \cdot \exp\!\left(-\frac{\text{idx}}{32}\right)\right)\right), \qquad \text{idx} \in \{0, \dots, 255\}$$
  - `exp_lut[0] = 32768` (`0x8000`)
  - `exp_lut[255] = 11` (`0x000B`)

### 2.5 Integer Online Softmax Kernel & Explicit Bit-Width Bounds
For each tile $j$ (all operations strictly integer):
1. Tile max: `m_tile = max(S_fp_tile)` (`int32`; `NEG_INF_INT32` if entire row is masked).
2. Running max: `m_new = max(m_old, m_tile)` (`int32`).
3. Alpha (`uint16` `UQ1.15` in `[0, 32768]`):
   $$\alpha_{\text{fp}} = \begin{cases} 0 & \text{if } m_{\text{old}} = \text{NEG\_INF\_INT32} \\ \text{lookup\_exp}(m_{\text{old}} - m_{\text{new}}) & \text{otherwise} \end{cases}$$
4. Tile weights (`uint16` `UQ1.15` in `[0, 32768]`):
   $$\tilde{P}_{\text{fp}} = \text{lookup\_exp}(S_{\text{fp\_tile}} - m_{\text{new}}) \quad (0 \text{ where masked})$$
5. Running sum **`l_acc`** (`int32`, exact bound $\le T \cdot 2^{15} = 2^{25}$ for $T \le 1024 \ll 2^{31}-1$):
   $$\ell_{\text{new}} = \operatorname{round\_shift}\!\left(\operatorname{int64}(\ell_{\text{old}}) \cdot \operatorname{int64}(\alpha_{\text{fp}}), \; 15\right) + \sum_{c} \operatorname{int32}(\tilde{P}_{\text{fp}, :, c})$$
6. Output accumulator **`O_acc`** (`int64`, modeling a signed **40-bit hardware accumulator `int40`**, exact bound $|O_{\text{acc}}| \le 128 \cdot T \cdot 2^{15} = 2^{32}$ for $T \le 1024$):
   $$O_{\text{acc, new}} = \operatorname{round\_shift}\!\left(\operatorname{int64}(O_{\text{acc, old}}) \cdot \operatorname{int64}(\alpha_{\text{fp}}), \; 15\right) + \operatorname{int64}(\tilde{P}_{\text{fp}}) \cdot \operatorname{int64}(V_{\text{int8}})$$
   *(Product $\operatorname{int64}(O_{\text{acc, old}}) \cdot \alpha_{\text{fp}}$ is bounded by $2^{32} \cdot 2^{15} = 2^{47} \ll 2^{63} - 1$; zero `int64` wrap.)*
7. **Single Final Integer Division** (fixed-point $F_{\text{div}} = 15$ fractional bits, `int32` output bounded in $[-128 \cdot 2^{15}, 127 \cdot 2^{15}]$):
   - Let $\text{num} = \operatorname{int64}(O_{\text{acc}}) \ll 15$ (bounded by $2^{47} \ll 2^{63}-1$) and $\text{den} = \operatorname{int64}(\ell_{\text{acc}}) > 0$.
   - Rounded integer division (round-half-away-from-zero):
     $$O_{\text{fp}} = \begin{cases} 0 & \text{if } \text{den} = 0 \\ (\text{num} + \lfloor \text{den}/2 \rfloor) \mathbin{//} \text{den} & \text{if } \text{num} \ge 0 \\ -\big((-\text{num} + \lfloor \text{den}/2 \rfloor) \mathbin{//} \text{den}\big) & \text{if } \text{num} < 0 \end{cases}$$
8. **Final Dyadic Output Requantization** to `int8` at output scale $S_O$:
   $$M_{\text{out}} = \frac{S_V}{2^{15} \, S_O} \approx M_{0,\text{out}} \cdot 2^{-n_{\text{out}}}$$
   $$O_{\text{int8}} = \operatorname{clip}\!\left(\operatorname{round\_shift}\!\left(\operatorname{int64}(O_{\text{fp}}) \cdot \operatorname{int64}(M_{0,\text{out}}), \; n_{\text{out}}\right), \; -128, \; 127\right)$$
   *(When $S_O = S_V$, $M_{\text{out}} = 2^{-15}$ directly.)*

---

## 3. Off-Chip DRAM vs. On-Chip SRAM Traffic & Energy Model

Let $T$ = sequence / KV-cache length, $H = n_{\text{heads}}$, $d_k = \text{head\_dim}$, $D = H \cdot d_k = d_{\text{model}}$.
Distinguish the **SRAM outer query-block size** $B_r = 64$ for prefill (sized to a $64\text{ KB}$ on-chip SRAM budget; decode uses $B_r = 1$) from the **$8 \times 8$ systolic array / $B_c = 8$ K,V tile** ($K,V$ tiles of $B_c \times d_k$ streamed inside each $B_r$ query block).
Let element DRAM byte widths be $b_w$ (input/output tensors $Q, K, V, O$), $b_S$ (materialized score tensor $S$), and $b_P$ (materialized probability tensor $P$).

### 3.1 Attention Byte Traffic per Layer (All $H$ Heads)

| Regime & Mode | Off-Chip DRAM Bytes Formula | Concrete Byte Widths |
| :--- | :--- | :--- |
| **Decode — Naive FP16** | $2 D \, b_w (1 + T) + 2 H T (b_S + b_P)$ | $b_w=2, \, b_S=2, \, b_P=2 \implies 4D(1+T) + 8HT$ |
| **Decode — Naive Un-tiled INT8** | $2 D \, b_w (1 + T) + 2 H T (b_S + b_P)$ | $b_w=1, \, b_S=1\,(\text{int8}), \, b_P=1\,(\text{uint8}) \implies 2D(1+T) + 4HT$ |
| **Decode — EdgeDecode Tiled INT8** | $2 D \, b_w (1 + T)$ | $b_w=1$, $S,P$ on-chip $\implies 2D(1+T)$ |
| **Prefill — Naive FP16** | $4 T D \, b_w + 2 H T^2 (b_S + b_P)$ | $b_w=2, \, b_S=2, \, b_P=2 \implies 8TD + 8HT^2$ |
| **Prefill — Naive Un-tiled INT8** | $4 T D \, b_w + 2 H T^2 (b_S + b_P)$ | $b_w=1, \, b_S=1\,(\text{int8}), \, b_P=1\,(\text{uint8}) \implies 4TD + 4HT^2$ |
| **Prefill — EdgeDecode Tiled INT8** | $2 T D \, b_w \left(1 + \left\lceil \dfrac{T}{B_r} \right\rceil\right)$ | $b_w=1$, $B_r=64$: $Q$ read once, $O$ written once, $K,V$ read $\lceil T/64 \rceil$ times, zero $T^2$ DRAM |

*(Apples-to-apples spill rule: `naive_int8` spills native-precision quantized `int8` $S$ and `uint8` $P$ to DRAM—$2\text{ B}$ total for $S+P$ vs. $4\text{ B}$ in `naive_fp16`—guaranteeing $\text{Bytes}_{\text{naive\_fp16}} > \text{Bytes}_{\text{naive\_int8}} \ge \text{Bytes}_{\text{edgedecode\_tiled\_int8}}$ across all $T \in [16, 1024]$ in both decode and prefill.)*

**Bytes per Token**:
- **Decode**: `bytes_per_token = DRAM_bytes_decode` (1 query token attends over $T$ cached tokens).
- **Prefill**: `bytes_per_token = DRAM_bytes_prefill / T`.

**On-Chip SRAM Working-Set & Traffic (EdgeDecode Tiled INT8)**:
- **SRAM capacity needed per head**: $B_r d_k$ ($Q$ tile, 1B) $+ 2 B_c d_k$ ($K,V$ tiles, 1B) $+ 4 B_r B_c$ ($S_{\text{fp}}$ tile, 4B) $+ 2 B_r B_c$ ($\tilde{P}$ tile, 2B) $+ 8 B_r$ ($m, \ell$, 4B each) $+ 8 B_r d_k$ ($O_{\text{acc}}$, 8B/40-bit).
  - Decode ($B_r = 1, B_c = 8, d_k = 32$): **$856\text{ B}$** per head.
  - Prefill ($B_r = 64, B_c = 8, d_k = 32$): **$22{,}528\text{ B}$** per head ($\le 65{,}536\text{ B}$ / $64\text{ KB}$ on-chip SRAM budget).
- **On-chip SRAM accesses** (reading/writing tiles during MACs & online Softmax):
  - Decode ($B_r = 1$): $2 D T \, b_w + 2 H T (b_{S,\text{onchip}} + b_{P,\text{onchip}}) = 2DT + 12HT$ bytes ($b_{S,\text{onchip}}=4, b_{P,\text{onchip}}=2$, keeping high-precision intermediates strictly on-chip).
  - Prefill: $2 \lceil T/B_c \rceil T D \, b_w + 2 H T^2 (b_{S,\text{onchip}} + b_{P,\text{onchip}})$ bytes (or $4 T D + 12 H T^2$ when $Q, O$ tiles stay resident in the $B_r=64$ SRAM block).

### 3.2 Compute OPs & Arithmetic Intensity ($\text{OPs}/\text{byte}$)
Counting $1\text{ MAC} = 2\text{ OPs}$ (1 multiply + 1 accumulate):
- **Decode attention compute** (per token): $2 T D$ MACs ($QK^T$ and $PV$) $= 4 T D$ OPs (plus $\sim 5 H T$ Softmax ops).
- **Prefill attention compute** (total dense; causal halves active pairs to $\sim 2 T^2 D$): $4 T^2 D$ OPs ($4 T D$ OPs/token).
- **Arithmetic Intensity**:
  $$\text{AI} = \frac{\text{Total Attention OPs}}{\text{Off-Chip DRAM Bytes}}$$
  For decode as $T \to \infty$: Naive FP16 $\text{AI} \to \frac{4D}{4D + 8H} < 1.0\text{ OPs/byte}$; EdgeDecode Tiled INT8 $\text{AI} \to \frac{4D}{2D} = 2.0\text{ OPs/byte}$ (over $2\times$ higher arithmetic intensity and $>2.1\times$ lower DRAM traffic per token).

### 3.3 Energy-per-Op & Memory Energy Benchmarks (Horowitz ISSCC 2014, 45 nm CMOS @ 0.9 V)

| Operation / Memory Access | Horowitz 45nm Energy | Normalized Constant for `baseline_traffic.py` |
| :--- | :--- | :--- |
| **8-bit int ADD** | $0.03\text{ pJ}$ | — |
| **8-bit int MULT** | $0.20\text{ pJ}$ | **$E_{\text{MAC, INT8}} = 0.23\text{ pJ}$** ($0.20 + 0.03\text{ pJ}$; or $0.30\text{ pJ}$ w/ `int32` acc) |
| **16-bit FP16 FAdd** | $0.40\text{ pJ}$ | — |
| **16-bit FP16 FMult** | $1.10\text{ pJ}$ | **$E_{\text{MAC, FP16}} = 1.50\text{ pJ}$** ($1.10 + 0.40\text{ pJ}$) |
| **32-bit int ADD / MULT** | $0.10\text{ pJ}$ / $3.10\text{ pJ}$ | — |
| **32-bit FP32 FAdd / FMult** | $0.90\text{ pJ}$ / $3.70\text{ pJ}$ | $E_{\text{MAC, FP32}} = 4.60\text{ pJ}$ |
| **On-chip SRAM (32-bit, ~32 KB)** | $5.0\text{ pJ}$ per 32-bit word | **$E_{\text{SRAM}} = 1.25\text{ pJ/byte}$** ($5.0\text{ pJ} / 4\text{ B}$) |
| **Off-chip DRAM (64-bit, w/ I/O)** | $640\text{ pJ}$ (array) to $1.28\text{ nJ}$ ($20\text{ pJ/bit}$ I/O+array) | **$E_{\text{DRAM}} = 160.0\text{ pJ/byte}$** ($20\text{ pJ/bit} \times 8$; array-only lower bound $80.0\text{ pJ/byte}$) |

*(Note: Horowitz ISSCC 2014 45 nm, 0.9 V constants are an old generic academic reference used strictly for relative DRAM vs. SRAM vs. MAC architectural comparisons, not calibrated to a specific target silicon process node. On mature nodes such as 130 nm / SKY130, active logic and SRAM capacitances scale up by roughly $3\text{--}5\times$, whereas off-chip DRAM I/O remains board/package-capacitance-dominated, further amplifying the relative savings of avoiding off-chip DRAM accesses.)*

**Total Attention Energy Formula**:
$$E_{\text{total}} = N_{\text{MAC}} \cdot E_{\text{MAC}} + B_{\text{SRAM}} \cdot E_{\text{SRAM}} + B_{\text{DRAM}} \cdot E_{\text{DRAM}}$$

---

## 4. Implementation Alignment Summary (`model/config.py`)

- **Exp LUT & Dyadic Config**: `DEFAULT_CONFIG.quant` (`QuantFixedPointSpec`) uses `exp_lut_entries=256`, `exp_lut_input_frac_bits=5` (`exp_lut_min_delta=-8.0`, step `0.03125`), `exp_lut_output_bits=16` (`UQ1.15`), `dyadic_m0_bits=31`, and `dyadic_shift_bits=6` (supporting shifts `0..62` for small scales $M < 0.5$).
- **Tile & Array Config**: `tile_br=64` (SRAM outer query block for prefill, `22,528 B <= 65,536 B`), `tile_bc=8` (K,V tile width), `array_size=8` ($8 \times 8$ systolic MAC array), `sram_bytes=65536`.
- **Accumulator Widths**: `l_acc` fits in `int32` ($\le 2^{25}$ for $T \le 1024$), while `O_acc` uses `int40`/`int64` (`<= 2^{32}` at $T=1024$).
- **Energy Constants**: `DEFAULT_CONFIG.energy` (`EnergyPlaceholders`) uses the Horowitz 45 nm academic reference (`0.23 / 1.50 / 1.25 / 160.0` pJ).

