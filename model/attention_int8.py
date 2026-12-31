"""Strictly integer-only INT8 attention reference and tiled online Softmax kernels.

Zero floating-point operations or float casts are executed inside
`attention_int8_reference` and `attention_int8_tiled_online`. All accumulators use
explicitly bounded NumPy integer dtypes:
- Q_int8, K_int8, V_int8, O_int8: np.int8 ([-128, 127])
- QK^T MAC & fixed-point logits S_fp, running max m, normalizer l_acc: np.int32
- Exp LUT weights P_fp, alpha_fp: np.uint16 (UQ1.15 in [0, 32768])
- Unnormalized output accumulator O_acc: np.int64 (explicitly bounded to signed int40)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from model.config import (
    INT32_MAX,
    INT32_MIN,
    QuantFixedPointSpec,
)
from model.quantize import (
    DEFAULT_QUANT_SPEC,
    INT40_MAX,
    INT40_MIN,
    INT64_MAX,
    NEG_INF_INT32,
    DyadicScale,
    build_exp_lut,
    compute_output_dyadic_scale,
    compute_qk_dyadic_scale,
    dequantize_int8,
    lookup_exp_lut,
    quantize_symmetric_int8,
    requantize_int32_to_int8,
    requantize_int32_to_int32,
    round_div_int64,
    round_shift_int64,
)

# Max head_dim such that d_k * 128^2 <= INT32_MAX
_MAX_INT32_MAC_DIM: int = INT32_MAX // (128 * 128)


def _validate_int8_qkv(
    Q_int8: np.ndarray,
    K_int8: np.ndarray,
    V_int8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes and strict np.int8 dtypes for Q, K, V."""
    q_arr = np.asarray(Q_int8)
    k_arr = np.asarray(K_int8)
    v_arr = np.asarray(V_int8)

    if q_arr.dtype != np.int8 or k_arr.dtype != np.int8 or v_arr.dtype != np.int8:
        raise TypeError(
            "Integer attention kernels require np.int8 inputs, got "
            f"Q={q_arr.dtype}, K={k_arr.dtype}, V={v_arr.dtype}"
        )
    if q_arr.ndim not in (2, 3, 4):
        raise ValueError(f"Q_int8 must be 2D, 3D, or 4D, got shape {q_arr.shape}")
    if k_arr.ndim != q_arr.ndim or v_arr.ndim != q_arr.ndim:
        raise ValueError(
            f"Q, K, V must have identical ndim, got {q_arr.ndim}, {k_arr.ndim}, {v_arr.ndim}"
        )
    if q_arr.shape[:-2] != k_arr.shape[:-2] or q_arr.shape[:-2] != v_arr.shape[:-2]:
        raise ValueError(
            f"Leading dimensions of Q, K, V must match, got {q_arr.shape[:-2]}, "
            f"{k_arr.shape[:-2]}, {v_arr.shape[:-2]}"
        )
    if q_arr.shape[-1] != k_arr.shape[-1]:
        raise ValueError(
            f"Q and K head_dim must match, got {q_arr.shape[-1]} and {k_arr.shape[-1]}"
        )
    if k_arr.shape[-2] != v_arr.shape[-2]:
        raise ValueError(
            f"K and V sequence lengths must match, got {k_arr.shape[-2]} and {v_arr.shape[-2]}"
        )
    if q_arr.shape[-1] > _MAX_INT32_MAC_DIM:
        raise OverflowError(
            f"head_dim={q_arr.shape[-1]} exceeds int32 MAC safe bound {_MAX_INT32_MAC_DIM}"
        )
    return q_arr, k_arr, v_arr


def _validate_exp_lut(exp_lut: np.ndarray, exp_frac_bits: int) -> np.ndarray:
    """Validate UQ1.15 exp_lut array and bounds."""
    lut = np.asarray(exp_lut)
    if lut.dtype != np.uint16 or lut.ndim != 1 or lut.shape[0] == 0:
        raise TypeError(f"exp_lut must be a non-empty 1D uint16 array, got {lut.dtype}, {lut.shape}")
    if not isinstance(exp_frac_bits, (int, np.integer)) or int(exp_frac_bits) < 1 or int(exp_frac_bits) > 15:
        raise ValueError(f"exp_frac_bits must be an int in [1, 15], got {exp_frac_bits}")
    max_allowed = 1 << int(exp_frac_bits)
    if int(np.max(lut)) > max_allowed:
        raise ValueError(f"exp_lut entry exceeds 2^{exp_frac_bits}={max_allowed}")
    return lut


def _compute_qk_tile_fp(
    q_int8: np.ndarray,
    k_tile_int8: np.ndarray,
    qk_dyadic: DyadicScale,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute int32 QK^T MACs and scale to fixed-point int32 logits S_fp."""
    q_i32 = q_int8.astype(np.int32, copy=False)
    k_i32_t = np.swapaxes(k_tile_int8.astype(np.int32, copy=False), -1, -2)
    s_int32 = np.matmul(q_i32, k_i32_t).astype(np.int32, copy=False)
    s_fp = requantize_int32_to_int32(s_int32, qk_dyadic)
    return s_int32, s_fp


def _apply_causal_mask_int32(
    s_fp: np.ndarray,
    q_pos: np.ndarray,
    k_start: int,
    k_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask future keys (k_pos > q_pos) to NEG_INF_INT32."""
    k_pos = np.arange(k_start, k_end, dtype=np.int64)[None, :]
    is_masked = k_pos > q_pos
    s_masked = np.where(is_masked, np.int32(NEG_INF_INT32), s_fp).astype(np.int32, copy=False)
    return s_masked, is_masked


def _finalize_output_int8(
    o_acc: np.ndarray,
    l_acc: np.ndarray,
    out_dyadic: DyadicScale,
    exp_frac_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute single final integer division and dyadic INT8 requantization."""
    if o_acc.size > 0:
        max_abs_o = max(abs(int(np.min(o_acc))), abs(int(np.max(o_acc))))
        if max_abs_o > (INT64_MAX >> int(exp_frac_bits)):
            raise OverflowError(
                f"O_acc magnitude {max_abs_o} overflows int64 after << {exp_frac_bits}"
            )
    num = o_acc << np.int64(exp_frac_bits)
    o_fp_i64 = round_div_int64(num, l_acc.astype(np.int64, copy=False))
    if o_fp_i64.size > 0:
        if int(np.min(o_fp_i64)) < INT32_MIN or int(np.max(o_fp_i64)) > INT32_MAX:
            raise OverflowError("Final O_fp exceeds signed int32 range")
    o_fp = o_fp_i64.astype(np.int32, copy=False)
    o_int8 = requantize_int32_to_int8(o_fp, out_dyadic)
    return o_int8, o_fp


def attention_int8_reference(
    Q_int8: np.ndarray,
    K_int8: np.ndarray,
    V_int8: np.ndarray,
    qk_dyadic: DyadicScale,
    out_dyadic: DyadicScale,
    exp_lut: np.ndarray,
    causal: bool = True,
    q_offset: int | None = None,
    exp_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_output_frac_bits,
    return_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Strictly integer-only non-tiled INT8 scaled dot-product attention reference."""
    q_arr, k_arr, v_arr = _validate_int8_qkv(Q_int8, K_int8, V_int8)
    lut = _validate_exp_lut(exp_lut, exp_frac_bits)

    t_q = q_arr.shape[-2]
    t_k = k_arr.shape[-2]
    d_k = q_arr.shape[-1]
    d_v = v_arr.shape[-1]
    prefix = q_arr.shape[:-2]

    if t_q == 0 or t_k == 0 or d_k == 0:
        out_empty = np.zeros((*prefix, t_q, d_v), dtype=np.int8)
        if return_state:
            return out_empty, {}
        return out_empty

    s_int32, s_fp = _compute_qk_tile_fp(q_arr, k_arr, qk_dyadic)
    if causal:
        offset = (t_k - t_q) if q_offset is None else int(q_offset)
        q_pos = (offset + np.arange(t_q, dtype=np.int64))[:, None]
        s_fp, is_masked = _apply_causal_mask_int32(s_fp, q_pos, 0, t_k)
    else:
        is_masked = np.zeros(s_fp.shape, dtype=bool)

    m_row = np.max(s_fp, axis=-1, keepdims=True).astype(np.int32, copy=False)
    delta_i64 = np.where(
        is_masked,
        np.int64(0),
        s_fp.astype(np.int64, copy=False) - m_row.astype(np.int64, copy=False),
    )
    p_raw = lookup_exp_lut(delta_i64, lut)
    p_fp = np.where(is_masked | (m_row == np.int32(NEG_INF_INT32)), np.uint16(0), p_raw).astype(
        np.uint16, copy=False
    )

    l_i64 = np.sum(p_fp.astype(np.int64, copy=False), axis=-1, keepdims=True)
    if int(np.max(l_i64)) > INT32_MAX:
        raise OverflowError(f"l_acc {int(np.max(l_i64))} exceeds signed int32")
    l_acc = l_i64.astype(np.int32, copy=False)

    o_acc = np.matmul(
        p_fp.astype(np.int64, copy=False),
        v_arr.astype(np.int64, copy=False),
    ).astype(np.int64, copy=False)
    if o_acc.size > 0:
        if int(np.min(o_acc)) < INT40_MIN or int(np.max(o_acc)) > INT40_MAX:
            raise OverflowError("O_acc exceeds signed int40 accumulator bounds")

    o_int8, o_fp = _finalize_output_int8(o_acc, l_acc, out_dyadic, int(exp_frac_bits))
    if not return_state:
        return o_int8

    return o_int8, {
        "S_int32": s_int32,
        "S_fp": s_fp,
        "m": m_row,
        "P_fp": p_fp,
        "l_acc": l_acc,
        "O_acc": o_acc,
        "O_fp": o_fp,
    }


def attention_int8_tiled_online(
    Q_int8: np.ndarray,
    K_int8: np.ndarray,
    V_int8: np.ndarray,
    qk_dyadic: DyadicScale,
    out_dyadic: DyadicScale,
    exp_lut: np.ndarray,
    tile_bc: int = 8,
    causal: bool = True,
    q_offset: int | None = None,
    exp_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_output_frac_bits,
    return_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Strictly integer-only tiled online Softmax INT8 attention kernel.

    Streams K/V in tiles of size `tile_bc`, maintaining running max `m` (int32),
    correction factor `alpha_fp` (uint16 UQ1.15), running sum `l_acc` (int32),
    and rescaled unnormalized output `O_acc` (int64, signed int40 bounded),
    followed by a single final integer division and dyadic INT8 requantization.
    """
    if not isinstance(tile_bc, (int, np.integer)) or int(tile_bc) <= 0:
        raise ValueError(f"tile_bc must be a positive integer, got {tile_bc}")
    bc = int(tile_bc)

    q_arr, k_arr, v_arr = _validate_int8_qkv(Q_int8, K_int8, V_int8)
    lut = _validate_exp_lut(exp_lut, exp_frac_bits)
    f_exp = int(exp_frac_bits)

    t_q = q_arr.shape[-2]
    t_k = k_arr.shape[-2]
    d_k = q_arr.shape[-1]
    d_v = v_arr.shape[-1]
    prefix = q_arr.shape[:-2]

    if t_q == 0 or t_k == 0 or d_k == 0:
        out_empty = np.zeros((*prefix, t_q, d_v), dtype=np.int8)
        if return_state:
            return out_empty, {}
        return out_empty

    offset = (t_k - t_q) if q_offset is None else int(q_offset)
    q_pos = (offset + np.arange(t_q, dtype=np.int64))[:, None]

    m = np.full((*prefix, t_q, 1), NEG_INF_INT32, dtype=np.int32)
    l_acc = np.zeros((*prefix, t_q, 1), dtype=np.int32)
    o_acc = np.zeros((*prefix, t_q, d_v), dtype=np.int64)
    tile_traces: list[dict[str, np.ndarray]] = []

    for start in range(0, t_k, bc):
        end = min(start + bc, t_k)
        k_tile = k_arr[..., start:end, :]
        v_tile = v_arr[..., start:end, :]

        s_tile_int32, s_tile_fp = _compute_qk_tile_fp(q_arr, k_tile, qk_dyadic)
        if causal:
            s_tile_fp, is_masked = _apply_causal_mask_int32(s_tile_fp, q_pos, start, end)
        else:
            is_masked = np.zeros(s_tile_fp.shape, dtype=bool)

        m_tile = np.max(s_tile_fp, axis=-1, keepdims=True).astype(np.int32, copy=False)
        m_new = np.maximum(m, m_tile).astype(np.int32, copy=False)

        m_was_neg_inf = m == np.int32(NEG_INF_INT32)
        alpha_delta = np.where(
            m_was_neg_inf,
            np.int64(0),
            m.astype(np.int64, copy=False) - m_new.astype(np.int64, copy=False),
        )
        alpha_raw = lookup_exp_lut(alpha_delta, lut)
        alpha_fp = np.where(m_was_neg_inf, np.uint16(0), alpha_raw).astype(np.uint16, copy=False)

        p_delta = np.where(
            is_masked,
            np.int64(0),
            s_tile_fp.astype(np.int64, copy=False) - m_new.astype(np.int64, copy=False),
        )
        p_raw = lookup_exp_lut(p_delta, lut)
        p_tile = np.where(
            is_masked | (m_new == np.int32(NEG_INF_INT32)),
            np.uint16(0),
            p_raw,
        ).astype(np.uint16, copy=False)

        alpha_i64 = alpha_fp.astype(np.int64, copy=False)
        l_scaled = round_shift_int64(l_acc.astype(np.int64, copy=False) * alpha_i64, f_exp)
        l_new_i64 = l_scaled + np.sum(p_tile.astype(np.int64, copy=False), axis=-1, keepdims=True)
        if int(np.max(l_new_i64)) > INT32_MAX:
            raise OverflowError(f"l_acc {int(np.max(l_new_i64))} exceeds signed int32")
        l_new = l_new_i64.astype(np.int32, copy=False)

        o_scaled = round_shift_int64(o_acc * alpha_i64, f_exp)
        pv_tile = np.matmul(
            p_tile.astype(np.int64, copy=False),
            v_tile.astype(np.int64, copy=False),
        )
        o_new = (o_scaled + pv_tile).astype(np.int64, copy=False)
        if o_new.size > 0:
            if int(np.min(o_new)) < INT40_MIN or int(np.max(o_new)) > INT40_MAX:
                raise OverflowError("O_acc exceeds signed int40 accumulator bounds")

        m = m_new
        l_acc = l_new
        o_acc = o_new

        if return_state:
            tile_traces.append(
                {
                    "S_int32": s_tile_int32,
                    "S_fp": s_tile_fp,
                    "m_tile": m_tile,
                    "m_new": m_new,
                    "alpha_fp": alpha_fp,
                    "P_fp": p_tile,
                    "l_acc": l_new,
                    "O_acc": o_new,
                }
            )

    o_int8, o_fp = _finalize_output_int8(o_acc, l_acc, out_dyadic, f_exp)
    if not return_state:
        return o_int8

    return o_int8, {
        "m": m,
        "l_acc": l_acc,
        "O_acc": o_acc,
        "O_fp": o_fp,
        "tile_traces": tile_traces,
    }


def quantized_attention_int8(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    tile_bc: int = 8,
    causal: bool = True,
    q_offset: int | None = None,
    use_tiled: bool = True,
    spec: QuantFixedPointSpec = DEFAULT_QUANT_SPEC,
    scale_q: float | None = None,
    scale_k: float | None = None,
    scale_v: float | None = None,
    scale_o: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Float-to-INT8-to-float wrapper around the strictly integer-only attention kernels."""
    q_int8, sq = quantize_symmetric_int8(Q, scale=scale_q, round_mode=spec.round_mode)
    k_int8, sk = quantize_symmetric_int8(K, scale=scale_k, round_mode=spec.round_mode)
    v_int8, sv = quantize_symmetric_int8(V, scale=scale_v, round_mode=spec.round_mode)
    so = sv if scale_o is None else float(scale_o)

    max_shift = min((1 << spec.dyadic_shift_bits) - 1, 62)
    head_dim = q_int8.shape[-1]
    qk_dyadic = compute_qk_dyadic_scale(
        sq,
        sk,
        head_dim=head_dim,
        input_frac_bits=spec.exp_lut_input_frac_bits,
        m0_bits=spec.dyadic_m0_bits,
        max_shift=max_shift,
    )
    out_dyadic = compute_output_dyadic_scale(
        sv,
        scale_o=so,
        exp_frac_bits=spec.exp_lut_output_frac_bits,
        m0_bits=spec.dyadic_m0_bits,
        max_shift=max_shift,
    )
    exp_lut = build_exp_lut(
        entries=spec.exp_lut_entries,
        input_frac_bits=spec.exp_lut_input_frac_bits,
        output_frac_bits=spec.exp_lut_output_frac_bits,
    )

    if use_tiled:
        o_int8, state = attention_int8_tiled_online(
            q_int8,
            k_int8,
            v_int8,
            qk_dyadic=qk_dyadic,
            out_dyadic=out_dyadic,
            exp_lut=exp_lut,
            tile_bc=tile_bc,
            causal=causal,
            q_offset=q_offset,
            exp_frac_bits=spec.exp_lut_output_frac_bits,
            return_state=True,
        )
    else:
        o_int8, state = attention_int8_reference(
            q_int8,
            k_int8,
            v_int8,
            qk_dyadic=qk_dyadic,
            out_dyadic=out_dyadic,
            exp_lut=exp_lut,
            causal=causal,
            q_offset=q_offset,
            exp_frac_bits=spec.exp_lut_output_frac_bits,
            return_state=True,
        )

    o_float = dequantize_int8(o_int8, scale=so, zero_point=0)
    return o_float, {
        "Q_int8": q_int8,
        "K_int8": k_int8,
        "V_int8": v_int8,
        "O_int8": o_int8,
        "scale_q": sq,
        "scale_k": sk,
        "scale_v": sv,
        "scale_o": so,
        "qk_dyadic": qk_dyadic,
        "out_dyadic": out_dyadic,
        "exp_lut": exp_lut,
        "state": state,
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two arrays, returning 1.0 if both are zero."""
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    norm_a = float(np.linalg.norm(a_flat))
    norm_b = float(np.linalg.norm(b_flat))
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a_flat, b_flat) / (norm_a * norm_b))


def _run_self_test() -> None:
    """Verify quantize.py and attention_int8.py accuracy, bit-exactness, and edge cases."""
    from model.quantize import quantize_affine_int8
    from model.tiny_transformer import TinyTransformer, attention_float

    rng = np.random.default_rng(123)

    # 1. Quantization & dyadic scale checks
    zeros = np.zeros((4, 8), dtype=np.float64)
    q_z, s_z = quantize_symmetric_int8(zeros)
    assert s_z == 1.0 and np.all(q_z == 0)

    q_aff, s_aff, zp_aff = quantize_affine_int8(np.array([-3.0, 0.0, 5.0]))
    deq_aff = dequantize_int8(q_aff, s_aff, zp_aff)
    assert np.max(np.abs(deq_aff - np.array([-3.0, 0.0, 5.0]))) < 0.05

    lut = build_exp_lut()
    assert lut.dtype == np.uint16 and lut.shape == (256,)
    assert int(lut[0]) == 32768 and int(lut[255]) == 11

    dy = compute_qk_dyadic_scale(0.05, 0.04, head_dim=32)
    rel_err = abs(dy.real_scale - dy.m0 * (2.0 ** (-dy.shift))) / dy.real_scale
    assert rel_err < 2.0 ** (-30), f"Dyadic relative error too high: {rel_err}"

    # 2. Integer-only tiled vs reference & float cosine similarity across shapes/causal
    cos_scores: list[float] = []
    for causal in (True, False):
        for t_q, t_k, tile_bc in ((17, 17, 8), (1, 25, 8), (13, 13, 5), (32, 32, 8)):
            q = rng.normal(0.0, 1.5, size=(2, t_q, 32))
            k = rng.normal(0.0, 1.5, size=(2, t_k, 32))
            v = rng.normal(0.0, 1.0, size=(2, t_k, 32))

            o_float = attention_float(q, k, v, causal=causal)
            o_tiled, meta_tiled = quantized_attention_int8(q, k, v, tile_bc=tile_bc, causal=causal)
            o_ref, meta_ref = quantized_attention_int8(
                q, k, v, tile_bc=tile_bc, causal=causal, use_tiled=False
            )

            cos_tiled = cosine_similarity(o_float, o_tiled)
            cos_ref = cosine_similarity(o_float, o_ref)
            cos_scores.append(cos_tiled)
            max_lsb_diff = int(np.max(np.abs(meta_tiled["O_int8"].astype(np.int32) - meta_ref["O_int8"].astype(np.int32))))
            assert cos_tiled >= 0.99, f"Low cosine sim ({t_q}, {t_k}, tile={tile_bc}, causal={causal}): {cos_tiled}"
            assert cos_ref >= 0.99, f"Low ref cosine sim: {cos_ref}"
            assert max_lsb_diff <= 1, f"Tiled vs ref LSB diff too high: {max_lsb_diff}"

            # Single-tile exact match check
            o_single = attention_int8_tiled_online(
                meta_ref["Q_int8"],
                meta_ref["K_int8"],
                meta_ref["V_int8"],
                qk_dyadic=meta_ref["qk_dyadic"],
                out_dyadic=meta_ref["out_dyadic"],
                exp_lut=meta_ref["exp_lut"],
                tile_bc=max(t_k, 8),
                causal=causal,
            )
            assert np.array_equal(o_single, meta_ref["O_int8"]), "Single-tile must match reference bit-for-bit"

    # 3. TinyTransformer real Q, K, V activations (prefill & decode)
    model = TinyTransformer(dtype=np.float64, seed=42)
    tokens = rng.integers(0, model.config.vocab_size, size=(29,), dtype=np.int64)
    x = model.wte[tokens] + model.wpe[np.arange(len(tokens))]
    from model.tiny_transformer import _layer_norm

    for block in model.blocks:
        x_norm = _layer_norm(x, block.ln1_w, block.ln1_b, model.config.norm_eps)
        q_blk, k_blk, v_blk = block.project_qkv(x_norm)
        o_flt = attention_float(q_blk, k_blk, v_blk, causal=True)
        o_qnt, _ = quantized_attention_int8(q_blk, k_blk, v_blk, tile_bc=model.config.tile_bc, causal=True)
        cos_blk = cosine_similarity(o_flt, o_qnt)
        cos_scores.append(cos_blk)
        assert cos_blk >= 0.99, f"TinyTransformer attention cosine sim too low: {cos_blk}"
        x, _, _ = block.forward_prefill(x)

    # 4. Corner cases: zeros, -128/127 saturation, non-divisible T, fully masked row
    qk_dy = compute_qk_dyadic_scale(0.05, 0.05, head_dim=32)
    out_dy = compute_output_dyadic_scale(0.05)

    z_i8 = np.zeros((11, 32), dtype=np.int8)
    o_zero = attention_int8_tiled_online(z_i8, z_i8, z_i8, qk_dy, out_dy, lut, tile_bc=5)
    assert np.all(o_zero == 0)

    ext_q = np.full((13, 32), 127, dtype=np.int8)
    ext_k = np.full((13, 32), -128, dtype=np.int8)
    ext_v = np.full((13, 32), -128, dtype=np.int8)
    o_ext_tiled = attention_int8_tiled_online(ext_q, ext_k, ext_v, qk_dy, out_dy, lut, tile_bc=5)
    o_ext_ref = attention_int8_reference(ext_q, ext_k, ext_v, qk_dy, out_dy, lut)
    assert np.array_equal(o_ext_tiled, o_ext_ref) and np.all(o_ext_tiled == -128)

    # Fully masked query row (q_offset=-1 -> row 0 sees no keys)
    o_masked = attention_int8_tiled_online(ext_q[:3], ext_k[:3], ext_v[:3], qk_dy, out_dy, lut, tile_bc=2, causal=True, q_offset=-1)
    assert np.all(o_masked[0] == 0)

    # Strict integer-input check
    try:
        attention_int8_tiled_online(
            np.zeros((4, 32), dtype=np.float32), ext_k[:4], ext_v[:4], qk_dy, out_dy, lut
        )
    except TypeError:
        pass
    else:
        raise AssertionError("Expected TypeError when passing float32 to integer kernel")

    print(
        f"attention_int8.py self-test PASSED "
        f"(min cosine similarity={min(cos_scores):.6f}, mean={np.mean(cos_scores):.6f})"
    )


if __name__ == "__main__":
    _run_self_test()
