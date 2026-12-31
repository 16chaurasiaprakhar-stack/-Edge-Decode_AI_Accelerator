"""Deterministic INT8 quantization, dyadic scaling, and integer-only fixed-point primitives.

Follows the EdgeDecode Phase 1 mathematical specification (docs/phase1_math_research.md):
- Signed INT8 symmetric/affine quantization in [-128, 127] with deterministic rounding
- Dyadic scale decomposition M = M0 * 2^(-n) with 31-bit M0 in [2^30, 2^31 - 1]
- Folding 1/sqrt(head_dim) and fixed-point logit scaling into QK^T dyadic scale
- Branchless integer-only rounding right-shift and rounded integer division
- UQ1.15 exp(delta) LUT builder and integer-only lookup for delta <= 0
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from model.config import (
    DEFAULT_CONFIG,
    INT8_MAX,
    INT8_MIN,
    INT32_MAX,
    INT32_MIN,
    QuantFixedPointSpec,
)

# Explicit hardware bit-width bounds
INT40_MIN: int = -(1 << 39)
INT40_MAX: int = (1 << 39) - 1
INT64_MAX: int = (1 << 63) - 1
INT64_MIN: int = -(1 << 63)

# Masked logit sentinel in Q(26, 5) fixed-point int32 domain
NEG_INF_INT32: int = -(1 << 30)

# Single-source-of-truth reference to verified Phase 1 hardware fixed-point defaults
DEFAULT_QUANT_SPEC: QuantFixedPointSpec = DEFAULT_CONFIG.quant


@dataclass(frozen=True)
class QuantParams:
    """Parameters describing a uniform INT8 quantization mapping."""

    scale: float
    zero_point: int = 0
    symmetric: bool = True
    q_min: int = INT8_MIN
    q_max: int = INT8_MAX


@dataclass(frozen=True)
class DyadicScale:
    """Dyadic fixed-point multiplier M ~= m0 * 2^(-shift) with 31-bit signed m0."""

    m0: int
    shift: int
    real_scale: float

    def __post_init__(self) -> None:
        if self.m0 <= 0 or self.m0 > INT32_MAX:
            raise ValueError(f"m0 must be in [1, {INT32_MAX}], got {self.m0}")
        if self.shift < 0 or self.shift > 62:
            raise ValueError(f"shift must be in [0, 62], got {self.shift}")


def round_half_even(x: np.ndarray | float) -> np.ndarray:
    """Deterministic IEEE-754 round-to-nearest-even returning float64 array."""
    arr = np.asarray(x, dtype=np.float64)
    return np.rint(arr)


def round_half_away_from_zero(x: np.ndarray | float) -> np.ndarray:
    """Deterministic round-half-away-from-zero returning float64 array."""
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.floor(np.abs(arr) + 0.5)


def _apply_float_rounding(x: np.ndarray, round_mode: str) -> np.ndarray:
    if round_mode == "round_half_even":
        return round_half_even(x)
    if round_mode == "round_half_away_from_zero":
        return round_half_away_from_zero(x)
    raise ValueError(f"Unsupported round_mode: {round_mode!r}")


def _validate_real_array(x: np.ndarray, name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values")
    return arr


def compute_symmetric_scale(x: np.ndarray, q_max: int = INT8_MAX) -> float:
    """Compute positive symmetric scale S_x = max(|x|) / q_max (floor 1.0 on all-zero)."""
    if q_max <= 0:
        raise ValueError(f"q_max must be positive, got {q_max}")
    arr = _validate_real_array(x)
    if arr.size == 0:
        return 1.0
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return 1.0
    scale = max_abs / float(q_max)
    return scale if scale > 0.0 else 1.0


def quantize_symmetric_int8(
    x: np.ndarray,
    scale: float | None = None,
    round_mode: str = "round_half_even",
    q_min: int = INT8_MIN,
    q_max: int = INT8_MAX,
) -> tuple[np.ndarray, float]:
    """Deterministically quantize a float array to signed INT8 symmetrically (Z = 0)."""
    arr = _validate_real_array(x)
    s = compute_symmetric_scale(arr, q_max=q_max) if scale is None else float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {s}")
    rounded = _apply_float_rounding(arr / s, round_mode)
    clipped = np.clip(rounded, q_min, q_max)
    return clipped.astype(np.int8), s


def quantize_affine_int8(
    x: np.ndarray,
    scale: float | None = None,
    zero_point: int | None = None,
    round_mode: str = "round_half_even",
    q_min: int = INT8_MIN,
    q_max: int = INT8_MAX,
) -> tuple[np.ndarray, float, int]:
    """Deterministically quantize a float array to signed INT8 with affine zero-point."""
    arr = _validate_real_array(x)
    if arr.size == 0:
        s = 1.0 if scale is None else float(scale)
        zp = 0 if zero_point is None else int(zero_point)
        return np.zeros(arr.shape, dtype=np.int8), s, zp

    if scale is None or zero_point is None:
        x_min = float(np.min(arr))
        x_max = float(np.max(arr))
        if x_max == x_min:
            s = 1.0 if x_max == 0.0 else abs(x_max) / float(q_max)
            zp = 0
        else:
            s = (x_max - x_min) / float(q_max - q_min)
            zp_raw = float(_apply_float_rounding(np.asarray(float(q_min) - x_min / s), round_mode))
            zp = int(np.clip(zp_raw, q_min, q_max))
        if scale is not None:
            s = float(scale)
        if zero_point is not None:
            zp = int(zero_point)
    else:
        s = float(scale)
        zp = int(zero_point)

    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {s}")
    if zp < q_min or zp > q_max:
        raise ValueError(f"zero_point must be in [{q_min}, {q_max}], got {zp}")

    rounded = _apply_float_rounding(arr / s, round_mode) + float(zp)
    clipped = np.clip(rounded, q_min, q_max)
    return clipped.astype(np.int8), s, zp


def dequantize_int8(q: np.ndarray, scale: float, zero_point: int = 0) -> np.ndarray:
    """Dequantize signed INT8 array back to float64: S * (q - zero_point)."""
    q_arr = np.asarray(q)
    if not np.issubdtype(q_arr.dtype, np.integer):
        raise TypeError(f"q must be an integer array, got dtype {q_arr.dtype}")
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {s}")
    return (q_arr.astype(np.float64) - float(zero_point)) * s


def compute_dyadic_scale(
    real_scale: float,
    m0_bits: int = 31,
    max_shift: int = 62,
) -> DyadicScale:
    """Decompose positive real_scale into dyadic M = M0 * 2^(-n).

    M0 is normalized into [2^(m0_bits - 1), 2^m0_bits - 1] (for m0_bits=31,
    [2^30, 2^31 - 1], fitting in signed int32).
    """
    m = float(real_scale)
    if not math.isfinite(m) or m <= 0.0:
        raise ValueError(f"real_scale must be finite and positive, got {m}")
    if m0_bits < 2 or m0_bits > 31:
        raise ValueError(f"m0_bits must be in [2, 31], got {m0_bits}")
    if max_shift < 0 or max_shift > 62:
        raise ValueError(f"max_shift must be in [0, 62], got {max_shift}")

    mantissa, exp = math.frexp(m)  # m = mantissa * 2^exp, mantissa in [0.5, 1.0)
    n = m0_bits - exp
    m0 = int(round(mantissa * float(1 << m0_bits)))
    upper = 1 << m0_bits
    if m0 == upper:
        m0 >>= 1
        n -= 1

    if n < 0:
        raise ValueError(
            f"real_scale {m} is too large for non-negative shift with m0_bits={m0_bits} (n={n})"
        )
    if n > max_shift:
        # Preserve hardware shift bound by shifting m0 down if scale is extremely small
        excess = n - max_shift
        if excess >= m0_bits:
            raise ValueError(
                f"real_scale {m} underflows m0_bits={m0_bits} with max_shift={max_shift} (n={n})"
            )
        m0 = int((m0 + (1 << (excess - 1))) >> excess)
        n = max_shift

    return DyadicScale(m0=m0, shift=n, real_scale=m)


def compute_qk_dyadic_scale(
    scale_q: float,
    scale_k: float,
    head_dim: int,
    input_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_input_frac_bits,
    m0_bits: int = DEFAULT_QUANT_SPEC.dyadic_m0_bits,
    max_shift: int = min((1 << DEFAULT_QUANT_SPEC.dyadic_shift_bits) - 1, 62),
) -> DyadicScale:
    """Compute dyadic scale M_qk folding 1/sqrt(head_dim) and logit frac bits F_in.

    M_qk = (S_Q * S_K * 2^F_in) / sqrt(head_dim)
    """
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if input_frac_bits < 0 or input_frac_bits > 16:
        raise ValueError(f"input_frac_bits must be in [0, 16], got {input_frac_bits}")
    sq = float(scale_q)
    sk = float(scale_k)
    if not math.isfinite(sq) or sq <= 0.0 or not math.isfinite(sk) or sk <= 0.0:
        raise ValueError(f"scale_q and scale_k must be positive finite floats, got {sq}, {sk}")

    m_qk = (sq * sk * float(1 << input_frac_bits)) / math.sqrt(float(head_dim))
    return compute_dyadic_scale(m_qk, m0_bits=m0_bits, max_shift=max_shift)


def compute_output_dyadic_scale(
    scale_v: float,
    scale_o: float | None = None,
    exp_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_output_frac_bits,
    m0_bits: int = DEFAULT_QUANT_SPEC.dyadic_m0_bits,
    max_shift: int = min((1 << DEFAULT_QUANT_SPEC.dyadic_shift_bits) - 1, 62),
) -> DyadicScale:
    """Compute dyadic scale M_out = S_V / (2^F_div * S_O) for final INT8 requantization.

    Defaults to S_O = S_V (convex combination bound |O| <= max|V|), giving M_out = 2^(-F_div).
    """
    sv = float(scale_v)
    so = sv if scale_o is None else float(scale_o)
    if not math.isfinite(sv) or sv <= 0.0 or not math.isfinite(so) or so <= 0.0:
        raise ValueError(f"scale_v and scale_o must be positive finite floats, got {sv}, {so}")
    if exp_frac_bits < 0 or exp_frac_bits > 30:
        raise ValueError(f"exp_frac_bits must be in [0, 30], got {exp_frac_bits}")

    m_out = sv / (float(1 << exp_frac_bits) * so)
    return compute_dyadic_scale(m_out, m0_bits=m0_bits, max_shift=max_shift)


def round_shift_int64(val: np.ndarray | int, shift: int) -> np.ndarray:
    """Branchless integer-only arithmetic rounding right-shift in two's complement int64.

    Computes val if shift == 0 else (val + 2^(shift - 1)) >> shift.
    """
    if not isinstance(shift, (int, np.integer)):
        raise TypeError(f"shift must be an integer, got {type(shift)}")
    n = int(shift)
    if n < 0 or n > 62:
        raise ValueError(f"shift must be in [0, 62], got {n}")

    arr = np.asarray(val)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"val must have integer dtype, got {arr.dtype}")
    x = arr.astype(np.int64, copy=False)
    if n == 0:
        return x.copy()

    half = np.int64(1) << np.int64(n - 1)
    if x.size > 0 and int(np.max(x)) > INT64_MAX - int(half):
        raise OverflowError("int64 overflow before rounding shift")
    return (x + half) >> np.int64(n)


def round_div_int64(num: np.ndarray | int, den: np.ndarray | int) -> np.ndarray:
    """Strictly integer-only rounded division (round-half-away-from-zero, zero-guarded).

    Returns 0 wherever den <= 0.
    """
    num_arr = np.asarray(num)
    den_arr = np.asarray(den)
    if not np.issubdtype(num_arr.dtype, np.integer) or not np.issubdtype(den_arr.dtype, np.integer):
        raise TypeError("num and den must have integer dtypes")

    n64 = num_arr.astype(np.int64, copy=False)
    d64 = den_arr.astype(np.int64, copy=False)

    half_d = d64 >> np.int64(1)
    safe_d = np.where(d64 > np.int64(0), d64, np.int64(1))
    abs_n = np.where(n64 >= np.int64(0), n64, -n64)

    if abs_n.size > 0 and half_d.size > 0:
        max_sum = int(np.max(abs_n)) + int(np.max(half_d))
        if max_sum > INT64_MAX:
            raise OverflowError("int64 overflow in round_div_int64")

    mag = (abs_n + half_d) // safe_d
    signed_res = np.where(n64 >= np.int64(0), mag, -mag)
    return np.where(d64 > np.int64(0), signed_res, np.int64(0))


def _checked_mul_int64(x_int64: np.ndarray, m0: int) -> np.ndarray:
    """Multiply int64 array by positive scalar m0 with explicit int64 overflow check."""
    if x_int64.size > 0:
        max_abs = max(abs(int(np.min(x_int64))), abs(int(np.max(x_int64))))
        if max_abs > INT64_MAX // int(m0):
            raise OverflowError(
                f"int64 overflow in dyadic multiply: max|x|={max_abs}, m0={m0}"
            )
    return x_int64 * np.int64(m0)


def requantize_int32_to_int32(x: np.ndarray, dyadic: DyadicScale) -> np.ndarray:
    """Strictly integer-only dyadic scaling of int32 accumulator to bounded int32."""
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"x must have integer dtype, got {arr.dtype}")
    if arr.size > 0:
        if int(np.min(arr)) < INT32_MIN or int(np.max(arr)) > INT32_MAX:
            raise OverflowError("Input exceeds signed int32 range")

    prod = _checked_mul_int64(arr.astype(np.int64), dyadic.m0)
    shifted = round_shift_int64(prod, dyadic.shift)
    if shifted.size > 0:
        s_min = int(np.min(shifted))
        s_max = int(np.max(shifted))
        if s_min <= NEG_INF_INT32 or s_max > INT32_MAX:
            raise OverflowError(
                f"Scaled int32 result [{s_min}, {s_max}] collides with NEG_INF_INT32 or INT32_MAX"
            )
    return shifted.astype(np.int32)


def requantize_int32_to_int8(
    x: np.ndarray,
    dyadic: DyadicScale,
    zero_point: int = 0,
    q_min: int = INT8_MIN,
    q_max: int = INT8_MAX,
) -> np.ndarray:
    """Strictly integer-only dyadic requantization from int32 to clipped signed int8."""
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"x must have integer dtype, got {arr.dtype}")
    if arr.size > 0:
        if int(np.min(arr)) < INT32_MIN or int(np.max(arr)) > INT32_MAX:
            raise OverflowError("Input exceeds signed int32 range")

    prod = _checked_mul_int64(arr.astype(np.int64), dyadic.m0)
    shifted = round_shift_int64(prod, dyadic.shift)
    if zero_point != 0:
        shifted = shifted + np.int64(zero_point)
    return np.clip(shifted, np.int64(q_min), np.int64(q_max)).astype(np.int8)


def build_exp_lut(
    entries: int = DEFAULT_QUANT_SPEC.exp_lut_entries,
    input_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_input_frac_bits,
    output_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_output_frac_bits,
) -> np.ndarray:
    """Build deterministic UQ1.15 exp(delta) LUT for non-positive fixed-point deltas.

    Index idx in [0, entries - 1] represents delta = -idx / 2^input_frac_bits <= 0.
    """
    if entries <= 0:
        raise ValueError(f"entries must be positive, got {entries}")
    if input_frac_bits < 0 or input_frac_bits > 16:
        raise ValueError(f"input_frac_bits must be in [0, 16], got {input_frac_bits}")
    if output_frac_bits < 1 or output_frac_bits > 15:
        raise ValueError(f"output_frac_bits must be in [1, 15], got {output_frac_bits}")

    idx = np.arange(entries, dtype=np.float64)
    delta = -idx / float(1 << input_frac_bits)
    scale = float(1 << output_frac_bits)
    vals = round_half_even(scale * np.exp(delta))
    clipped = np.clip(vals, 0.0, float(1 << output_frac_bits))
    return clipped.astype(np.uint16)


def lookup_exp_lut(delta_fp: np.ndarray, exp_lut: np.ndarray) -> np.ndarray:
    """Strictly integer-only exp LUT lookup for delta_fp <= 0.

    Saturates to 0 for delta_fp <= -len(exp_lut).
    """
    arr = np.asarray(delta_fp)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"delta_fp must have integer dtype, got {arr.dtype}")
    lut = np.asarray(exp_lut)
    if lut.dtype != np.uint16 or lut.ndim != 1:
        raise TypeError(f"exp_lut must be a 1D uint16 array, got {lut.dtype}, shape {lut.shape}")

    neg_delta = -arr.astype(np.int64, copy=False)
    if neg_delta.size > 0 and int(np.min(neg_delta)) < 0:
        raise ValueError("lookup_exp_lut requires delta_fp <= 0")

    n_entries = np.int64(lut.shape[0])
    in_range = neg_delta < n_entries
    safe_idx = np.where(in_range, neg_delta, np.int64(0))
    return np.where(in_range, lut[safe_idx], np.uint16(0)).astype(np.uint16, copy=False)
