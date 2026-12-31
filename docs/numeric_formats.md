# EdgeDecode Numeric Formats & Fixed-Point Arithmetic Contract

This document locks the bit-widths, Q-formats, rounding/saturation rules, overflow proofs, and LUT error bounds for the EdgeDecode RTL datapath. All definitions match `model/config.py` (`DEFAULT_CONFIG.quant`), `model/quantize.py`, `model/attention_int8.py`, and `model/vectors/manifest.json`.

---

## 1. Signal & Register Bit-Width Contract

Every signal inside the attention datapath uses strictly integer/fixed-point arithmetic (`0` floating-point operations).

| Signal / Parameter | Dtype / RTL Width | Signedness | Fixed-Point Format | Numerical Range | Hex Width | Source Definition |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Q_int8`, `K_int8`, `V_int8`, `O_int8` | `int8` (`[7:0]`) | Signed | `Q7.0` (scaled) | `[-128, 127]` | 2 hex | `config.py` (`INT8_MIN..MAX`) |
| `S_int32` (`Q_int8 @ K_int8^T`) | `int32` (`[31:0]`) | Signed | Integer MAC | `[-524288, 524288]` ($d_k=32$) | 8 hex | `attention_int8.py` |
| `S_fp`, `m`, `m_tile`, `m_new` | `int32` (`[31:0]`) | Signed | `Q26.5` ($\Delta = 2^{-5}$) | $> \text{NEG\_INF\_INT32}$ | 8 hex | `quantize.py` (`F_in=5`) |
| `NEG_INF_INT32` (masked sentinel) | `int32` (`[31:0]`) | Signed | Sentinel | `-1073741824` (`-(1 << 30)`) | 8 hex | `quantize.py` (`0xC0000000`) |
| `exp_lut` entries, `P_fp`, `alpha_fp` | `uint16` (`[15:0]`) | Unsigned | `UQ1.15` ($\Delta = 2^{-15}$) | `[0, 32768]` (`0x0000..0x8000`) | 4 hex | `quantize.py` (`build_exp_lut`) |
| `l_acc` (running normalizer) | `int32` (`[31:0]`) | Signed | `Q16.15` | `[0, 33554432]` ($T \le 1024$) | 8 hex | `attention_int8.py` |
| `O_acc` (unnormalized output) | `int40` (`[39:0]`) | Signed | `Q24.15` | `[-2^39, 2^39 - 1]` | 10 hex | `quantize.py` (`INT40_MIN..MAX`) |
| `O_fp` (post-division output) | `int32` (`[31:0]`) | Signed | `Q16.15` | `[-128*2^15, 127*2^15]` | 8 hex | `attention_int8.py` |
| `M0_qk`, `M0_out` (dyadic mult) | `int32` (`[30:0]`/`[31:0]`) | Signed (`>0`) | Normalized 31-bit | `[2^30, 2^31 - 1]` | — | `quantize.py` (`dyadic_m0_bits=31`) |
| `n_qk`, `n_out` (dyadic shift) | `uint6` (`[5:0]`) | Unsigned | Right-shift count | `[0, 62]` | — | `quantize.py` (`dyadic_shift_bits=6`) |

*Note on `O_acc` modeling*: Python/NumPy stores `O_acc` in `np.int64` with explicit runtime assertions enforcing `[INT40_MIN, INT40_MAX] = [-549755813888, 549755813887]`. RTL implements `O_acc` directly as a signed 40-bit register (`logic signed [39:0]`).

---

## 2. INT8 Quantization & Scale Folding

Activation quantization and scale computation run outside the integer attention kernel (host/compiler pre-pass):

- **Symmetric quantization** ($Z = 0$, used for `Q`, `K`, `V`, `O`):
  $$S_x = \begin{cases} 1.0 & \text{if } \max(|x|) = 0 \\ \dfrac{\max(|x|)}{127} & \text{otherwise} \end{cases}, \qquad q = \operatorname{clip}\!\left(\operatorname{round\_half\_even}\!\left(\frac{x}{S_x}\right), -128, 127\right)$$
- **Affine quantization** (general activation support in `quantize_affine_int8`):
  $$S_x = \frac{x_{\max} - x_{\min}}{255}, \qquad Z_x = \operatorname{clip}\!\left(\operatorname{round\_half\_even}\!\left(-128 - \frac{x_{\min}}{S_x}\right), -128, 127\right)$$
  *(For constant non-zero arrays $x_{\max} = x_{\min} = c \neq 0$, `quantize.py` sets $S_x = |c|/127, Z_x = 0$ so $\hat{x} = c$ without error.)*
- **Folding $1/\sqrt{d_k}$ and $F_{\text{in}} = 5$ into $QK^T$ dyadic scale**:
  $$M_{\text{qk}} = \frac{S_Q \, S_K \cdot 2^{F_{\text{in}}}}{\sqrt{d_k}} = \frac{32 \, S_Q \, S_K}{\sqrt{d_k}} \approx M_{0,\text{qk}} \cdot 2^{-n_{\text{qk}}}$$
- **Output scale & $M_{\text{out}}$**: Because Softmax weights satisfy $P_{r,c} \ge 0$ and $\sum_c P_{r,c} = 1$, every output element is a convex combination of $V$ rows ($|O_{r,k}| \le \max_c |V_{c,k}|$). Setting $S_O = S_V$ is saturation-free and simplifies the output dyadic ratio to an exact power of two:
  $$M_{\text{out}} = \frac{S_V}{2^{15} \, S_O} \xrightarrow{S_O = S_V} 2^{-15} \implies M_{0,\text{out}} = 2^{30} = 1{,}073{,}741{,}824, \quad n_{\text{out}} = 45$$
  (Verified in `model/vectors/manifest.json` under `decode_step.out_dyadic` and `prefill_causal.out_dyadic`.)

---

## 3. Dyadic Requantization, Rounding & Saturation Rules

### 3.1 Dyadic Decomposition ($M = M_0 \cdot 2^{-n}$)
For any positive scale $M \in (0, 2^{30})$, decompose $M = m \cdot 2^e$ via `math.frexp` ($m \in [0.5, 1.0)$):
1. $n = 31 - e$, $\quad M_0 = \operatorname{round\_half\_even}(m \cdot 2^{31})$.
2. If $M_0 = 2^{31}$, set $M_0 \leftarrow 2^{30}$ and $n \leftarrow n - 1$.

This guarantees $M_0 \in [2^{30}, 2^{31} - 1]$ (fits in unsigned 31-bit / positive signed 32-bit) and relative scale error $|M - M_0 \cdot 2^{-n}| / M < 2^{-30} \approx 9.31 \times 10^{-10}$. Shift $n$ requires 6 bits (`[0, 62]`); for example, `decode_step` in `manifest.json` uses `n_qk = 44` (`m0 = 1684590666`) and `n_out = 45` (`m0 = 1073741824`).

### 3.2 RTL Arithmetic Rounding Right-Shift (`round_shift_int64`)
All dyadic multiplications (`S_int32 -> S_fp`, `O_fp -> O_int8`) and online Softmax `UQ1.15` rescalings (`l_acc * alpha_fp >> 15`, `O_acc * alpha_fp >> 15`) use the branchless two's-complement rounding shift:
$$\operatorname{round\_shift}(x, n) = \begin{cases} x & \text{if } n = 0 \\ (x + 2^{n-1}) \ggg n & \text{if } n > 0 \end{cases}$$
where $\ggg$ is arithmetic right-shift on signed two's-complement integers (Verilog `$signed(x + half) >>> n`, with `half = 64'sd1 <<< (n - 1)`).

- **Host vs. RTL rounding note**: Float-to-INT8 input quantization on the host uses IEEE-754 `round_half_even` (`np.rint`). Inside the RTL integer datapath, `round_shift` implements deterministic add-half arithmetic right-shift (round-half-towards-$+\infty$ on exact ties, zero hardware comparator overhead).

### 3.3 Single Final Rounded Integer Division (`round_div_int64`)
Executed once per output row after all $K, V$ tiles complete, producing `O_fp` in `Q16.15` (`int32`):
$$\text{num} = \operatorname{int64}(O_{\text{acc}}) \ll 15, \qquad \text{den} = \operatorname{int64}(\ell_{\text{acc}})$$
$$O_{\text{fp}} = \begin{cases} 0 & \text{if } \text{den} \le 0 \\ \left(|\text{num}| + (\text{den} \gg 1)\right) \mathbin{//} \text{den} & \text{if } \text{den} > 0, \; \text{num} \ge 0 \\ -\big(\left(|\text{num}| + (\text{den} \gg 1)\right) \mathbin{//} \text{den}\big) & \text{if } \text{den} > 0, \; \text{num} < 0 \end{cases}$$
This is exact round-half-away-from-zero with zero sign bias and explicit zero-denominator guard (for fully masked rows).

### 3.4 Saturation Order (`requantize_int32_to_int8`)
RTL must execute operations in strict order without intermediate narrowing or pre-shift clamping:
1. **Widen & multiply**: `prod = signed_64(O_fp) * signed_64(M0_out)` (bounded within `int64`).
2. **Rounding right-shift**: `shifted = round_shift(prod, n_out)`.
3. **Optional zero-point offset**: `biased = shifted + signed_64(Z_O)` (`Z_O = 0` for symmetric EdgeDecode).
4. **Signed INT8 saturation (last step only)**: `O_int8 = clip(biased, -128, 127)`.

---

## 4. `exp_lut` (`UQ1.15`) Contract & Approximation Error

### 4.1 Table Construction & Indexing
- **Dimensions**: 256 entries $\times$ 16-bit unsigned (`uint16`), `exp_lut.hex` (`0x8000` down to `0x000B`).
- **Input domain**: Fixed-point difference $\delta_{\text{fp}} = x_{\text{fp}} - m_{\text{new}} \le 0$ in `Q26.5` ($\delta = \delta_{\text{fp}} \cdot 2^{-5}$, grid step $\Delta = 2^{-5} = 0.03125$).
- **Lookup rule**: Direct **nearest-grid-index lookup (`idx = -delta_fp`, zero interpolation)** over $\text{idx} \in \{0, \dots, 255\}$, covering $\delta \in [-7.96875, 0.0]$:
  $$\text{exp\_lut}[\text{idx}] = \operatorname{uint16}\!\left(\operatorname{round\_half\_even}\!\left(2^{15} \cdot \exp\!\left(-\frac{\text{idx}}{32}\right)\right)\right)$$
- **Boundary values**: `lut[0] = 32768` (`0x8000`), `lut[1] = 31760`, `lut[32] = 12055`, `lut[255] = 11` (`0x000B`).
- **Saturation**: For $-\delta_{\text{fp}} \ge 256$ ($\delta \le -8.0$), `lookup_exp_lut` saturates cleanly to `0`.

### 4.2 Quantitative Approximation Error vs. `float64` $\exp(x)$
Measured against exact `np.exp` in `float64`:
1. **At exact `Q26.5` grid points** ($\delta = -\text{idx}/32$, $\text{idx} \in \{0,\dots,255\}$, `UQ1.15` output quantization only):
   - Max absolute error: **$1.522 \times 10^{-5}$** (at $\text{idx}=152$, $\delta=-4.75$; bounded by $\frac{1}{2} \cdot 2^{-15} = 1.526 \times 10^{-5}$).
   - RMS absolute error: **$8.917 \times 10^{-6}$**.
   - Max relative error: **$3.661 \times 10^{-2}$** ($3.66\%$ at $\text{idx}=252$, $\delta=-7.875$, where $\exp(-7.875) = 3.80 \times 10^{-4}$).
2. **Over continuous $\delta \in [-7.96875, 0.0]$** (nearest-grid-index lookup with `Q26.5` input step $2^{-5}$, so $|\delta - \delta_q| \le 2^{-6} = 0.015625$):
   - Max absolute error: **$1.550 \times 10^{-2}$** ($\approx 1 - \exp(-2^{-6})$ near $\delta=0$).
   - RMS absolute error: **$2.260 \times 10^{-3}$**.
   - Max relative error: **$5.151 \times 10^{-2}$** ($5.15\%$).
3. **Out-of-range tail** ($\delta \le -8.0$):
   - Clamped to `0`, bounded by $\exp(-8.0) = \mathbf{3.355 \times 10^{-4}}$ ($\approx 10.99 / 32768$).

**Design-decision note (why zero-interpolation LUT is sufficient):** The $\sim 1000\times$ gap between on-grid `UQ1.15` error ($1.522 \times 10^{-5}$) and continuous-input error ($1.550 \times 10^{-2}$ max abs, $5.15\%$ max rel) comes entirely from snapping continuous logits onto the $2^{-5}$ `Q26.5` grid with zero linear interpolation. This avoids an extra multiplier and subtractor per Softmax element in RTL and is numerically benign for attention: post-max subtraction keeps all inputs $\delta \le 0$ ($\exp(\delta) \in [0, 1]$), and dividing by $\ell_{\text{acc}} = \sum_c \tilde{P}_{\text{fp}, c}$ renormalizes any common-mode scaling error across keys. Across 55 random seeds and `TinyTransformer` activations (`tests/test_int8_quant_and_softmax.py`), this preserves `min cosine similarity = 0.999655` (`mean = 0.999812`) against `float64` attention.

---

## 5. Worst-Case Overflow Proofs (`d_k = 32`, `T = 1024`)

Assume worst-case signed INT8 operands: $Q_{r,k}, K_{c,k}, V_{c,k} \in [-128, 127]$ so $|Q_{r,k} K_{c,k}| \le 128^2 = 16{,}384$, and LUT weights $\tilde{P}_{\text{fp}}, \alpha_{\text{fp}} \in [0, 32{,}768] = [0, 2^{15}]$.

1. **$QK^T$ Accumulator (`S_int32`, `int32`)**:
   $$|S_{\text{int32}}| \le d_k \cdot 128^2 = 32 \cdot 16{,}384 = 524{,}288 = 2^{19}$$
   Fits in signed 21-bit (`[-2^20, 2^20 - 1]`), leaving 11 bits of headroom in `int32` (safe for all $d_k \le \lfloor (2^{31}-1)/16{,}384 \rfloor = 131{,}071$).

2. **Logit Scaling & Sentinel Safety (`S_fp`, `int32`)**:
   - Intermediate product: $|S_{\text{int32}} \cdot M_{0,\text{qk}}| \le 2^{19} \cdot (2^{31} - 1) < 2^{50} \ll 2^{63} - 1$ (requires at most signed 51-bit / `int64`, zero wrap).
   - Subtraction guard: `m_old - m_new` and `s_fp - m_new` must be evaluated in wider signed arithmetic (33-bit / `int64` in `attention_int8.py`) if $|S_{\text{fp}}|$ approaches $2^{30}$, and masked entries (`is_masked` or `m_old == NEG_INF_INT32`) must bypass `exp_lut` directly so `NEG_INF_INT32 - NEG_INF_INT32 = 0` never returns `lut[0] = 32768`.

3. **Running Sum (`l_acc`, `int32`)**:
   At each tile, rescaling by $\alpha_{\text{fp}}/2^{15} \le 1$ preserves the invariant that $\ell_{\text{acc}} \le \sum_{c=0}^{T-1} 2^{15} + \epsilon_{\text{round}}$. Even under worst-case uniform scores ($\tilde{P}_{\text{fp}} = 2^{15}$ for all $T$ keys) across $N_c = \lceil T/B_c \rceil = 128$ tiles ($B_c = 8$):
   $$\ell_{\text{acc}} \le T \cdot 2^{15} = 1024 \cdot 32{,}768 = 33{,}554{,}432 = 2^{25} \ll 2^{31} - 1 = 2{,}147{,}483{,}647$$
   Fits in signed 27-bit / `int32` with 6 bits ($64\times$) of headroom (safe up to $T = 65{,}535$).

4. **Output Accumulator (`O_acc`, signed `int40` — why `int32` fails at $T \ge 512$)**:
   With worst-case $V_{c,k} = -128$ and $\tilde{P}_{\text{fp}} = 2^{15}$ for all $T$ keys:
   $$|O_{\text{acc}}| \le 128 \cdot T \cdot 2^{15} = T \cdot 2^{22}$$
   - **At $T = 512$**: $|O_{\text{acc}}| = 512 \cdot 2^{22} = 2^{31} = 2{,}147{,}483{,}648 > \text{INT32\_MAX}$ ($2^{31} - 1 = 2{,}147{,}483{,}647$). A signed `int32` accumulator cannot represent $+2^{31}$ (wraps at $T = 512$ for positive magnitude or $T = 513$ for negative $-128 \cdot 513 \cdot 2^{15} = -2{,}151{,}677{,}952 < \text{INT32\_MIN}$).
   - **At $T = 1024$**: $|O_{\text{acc}}| = 1024 \cdot 2^{22} = 2^{32} = 4{,}294{,}967{,}296$ (exceeds `int32` by $2\times$; verified in `test_edge_cases_and_overflow_stress` with `l_acc = 33,554,432` and `O_acc = -4,294,967,296`).
   - **Signed `int40` bound**: $[-2^{39}, 2^{39} - 1] = [-549{,}755{,}813{,}888, +549{,}755{,}813{,}887]$ provides **7 bits ($128\times$) of headroom** at $T = 1024$ and remains overflow-free up to $T = 131{,}071$.

5. **Rescaling & Final Division Intermediates**:
   - Tile rescale product (`O_acc * alpha_fp`): bounded by $2^{32} \cdot 2^{15} = 2^{47}$ at $T = 1024$ (fits in signed 49-bit / `int64` with 16 bits to spare).
   - Final division numerator (`O_acc << 15`): bounded by $2^{32} \cdot 2^{15} = 2^{47} \ll 2^{63} - 1$ (fits in signed 48-bit / `int64`).
   - Final quotient (`O_fp`): bounded by $[-128 \cdot 2^{15}, 127 \cdot 2^{15}] = [-4{,}194{,}304, +4{,}161{,}536]$, fitting in signed 24-bit / `int32`.

---

## 6. Hex Vector Encoding (`model/vectors/manifest.json`)

All `.hex` files generated by `model/export_vectors.py` use Verilog `$readmemh`-compatible big-endian two's-complement hexadecimal formatting, one scalar element per line in row-major order:

| Element Type | Bit Width | Signed | Hex Digits / Line | Encoding Formula | Example |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `int8` | 8 | Yes | 2 | `val & 0xFF` | `-1 -> FF` |
| `uint16` | 16 | No | 4 | `val & 0xFFFF` | `32768 -> 8000` (`lut[0]`) |
| `int32` | 32 | Yes | 8 | `val & 0xFFFFFFFF` | `-1 -> FFFFFFFF` |
| `int40` | 40 | Yes | 10 | `val & 0xFFFFFFFFFF` | `-1 -> FFFFFFFFFF` |

Canonical `manifest.json` parameters for `decode_step` ($T_q=1, T_k=32, B_c=8$) and `prefill_causal` ($T_q=16, T_k=16, B_c=8$):
- `quant_spec`: `exp_lut_entries=256`, `exp_lut_input_frac_bits=5`, `exp_lut_output_bits=16`, `exp_lut_output_frac_bits=15`, `exp_lut_min_delta=-8.0`, `dyadic_m0_bits=31`, `dyadic_shift_bits=6`, `round_mode="round_half_even"`.
- `decode_step`: `qk_dyadic = {m0: 1684590666, shift: 44}`, `out_dyadic = {m0: 1073741824, shift: 45}`.
- `prefill_causal`: `qk_dyadic = {m0: 1829159800, shift: 44}`, `out_dyadic = {m0: 1073741824, shift: 45}`.
