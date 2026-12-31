"""Independent verification of INT8 quantization, dyadic requantization, and integer online Softmax."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attention_int8 import (
    attention_int8_reference,
    attention_int8_tiled_online,
    cosine_similarity,
    quantized_attention_int8,
)
from model.config import EdgeDecodeConfig
from model.quantize import (
    DEFAULT_QUANT_SPEC,
    INT40_MAX,
    INT40_MIN,
    NEG_INF_INT32,
    DyadicScale,
    build_exp_lut,
    compute_dyadic_scale,
    compute_output_dyadic_scale,
    compute_qk_dyadic_scale,
    dequantize_int8,
    quantize_affine_int8,
    quantize_symmetric_int8,
    round_div_int64,
    round_shift_int64,
)
from model.tiny_transformer import TinyTransformer, _layer_norm, attention_float


def _py_round_shift(val: int, n: int) -> int:
    """Pure Python int independent reference for branchless rounding right-shift."""
    if n == 0:
        return val
    return (val + (1 << (n - 1))) >> n


def _py_round_div(num: int, den: int) -> int:
    """Pure Python int independent reference for round-half-away-from-zero integer division."""
    if den <= 0:
        return 0
    half = den >> 1
    if num >= 0:
        return (num + half) // den
    return -((-num + half) // den)


def _py_clip(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def _independent_py_tiled_online_attention_2d(
    q_i8: np.ndarray,
    k_i8: np.ndarray,
    v_i8: np.ndarray,
    m0_qk: int,
    n_qk: int,
    m0_out: int,
    n_out: int,
    lut: list[int],
    tile_bc: int,
    causal: bool,
    q_offset: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent pure-Python-int re-derivation of tiled integer online Softmax (2D)."""
    t_q, d_k = q_i8.shape
    t_k, d_v = v_i8.shape
    offset = (t_k - t_q) if q_offset is None else q_offset
    f_exp = 15

    q_py = [[int(q_i8[i, d]) for d in range(d_k)] for i in range(t_q)]
    k_py = [[int(k_i8[j, d]) for d in range(d_k)] for j in range(t_k)]
    v_py = [[int(v_i8[j, d]) for d in range(d_v)] for j in range(t_k)]

    m_state = [NEG_INF_INT32 for _ in range(t_q)]
    l_state = [0 for _ in range(t_q)]
    o_state = [[0 for _ in range(d_v)] for _ in range(t_q)]

    for start in range(0, t_k, tile_bc):
        end = min(start + tile_bc, t_k)
        for r in range(t_q):
            q_pos = offset + r
            s_row: list[int] = []
            masked_row: list[bool] = []
            for c in range(start, end):
                if causal and c > q_pos:
                    s_row.append(NEG_INF_INT32)
                    masked_row.append(True)
                else:
                    acc = 0
                    for d in range(d_k):
                        acc += q_py[r][d] * k_py[c][d]
                    s_fp = _py_round_shift(acc * m0_qk, n_qk)
                    s_row.append(s_fp)
                    masked_row.append(False)

            m_tile = max(s_row)
            m_old = m_state[r]
            m_new = m_old if m_old >= m_tile else m_tile

            if m_old == NEG_INF_INT32:
                alpha_fp = 0
            else:
                neg_delta = m_new - m_old
                alpha_fp = lut[neg_delta] if neg_delta < len(lut) else 0

            p_row: list[int] = []
            for idx_c, s_fp in enumerate(s_row):
                if masked_row[idx_c] or m_new == NEG_INF_INT32:
                    p_row.append(0)
                else:
                    neg_delta = m_new - s_fp
                    p_row.append(lut[neg_delta] if neg_delta < len(lut) else 0)

            l_scaled = _py_round_shift(l_state[r] * alpha_fp, f_exp)
            l_state[r] = l_scaled + sum(p_row)

            for d in range(d_v):
                o_scaled = _py_round_shift(o_state[r][d] * alpha_fp, f_exp)
                pv = 0
                for idx_c, c in enumerate(range(start, end)):
                    pv += p_row[idx_c] * v_py[c][d]
                o_state[r][d] = o_scaled + pv
                assert INT40_MIN <= o_state[r][d] <= INT40_MAX

            m_state[r] = m_new

    o_fp_out = np.zeros((t_q, d_v), dtype=np.int32)
    o_i8_out = np.zeros((t_q, d_v), dtype=np.int8)
    for r in range(t_q):
        for d in range(d_v):
            o_fp = _py_round_div(o_state[r][d] << f_exp, l_state[r])
            o_fp_out[r, d] = o_fp
            o_i8_out[r, d] = _py_clip(_py_round_shift(o_fp * m0_out, n_out), -128, 127)

    return (
        o_i8_out,
        o_fp_out,
        np.asarray(o_state, dtype=np.int64),
        np.asarray(l_state, dtype=np.int32)[:, None],
        np.asarray(m_state, dtype=np.int32)[:, None],
    )


def test_quantization_and_dyadic_math_primitives() -> None:
    # Symmetric quantization & zero edge case
    z = np.zeros((5, 7), dtype=np.float64)
    qz, sz = quantize_symmetric_int8(z)
    assert sz == 1.0 and qz.dtype == np.int8 and np.all(qz == 0)

    # Round-half-even ties check
    arr = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64)
    q_arr, _ = quantize_symmetric_int8(arr, scale=1.0)
    assert np.array_equal(q_arr, np.array([-2, -2, 0, 0, 2, 2], dtype=np.int8))

    # Affine quantization check
    x_aff = np.array([-3.2, -1.1, 0.0, 2.4, 7.9], dtype=np.float64)
    qa, sa, zpa = quantize_affine_int8(x_aff)
    assert qa.dtype == np.int8 and -128 <= zpa <= 127
    deqa = dequantize_int8(qa, sa, zpa)
    assert float(np.max(np.abs(deqa - x_aff))) < sa

    # Exp LUT UQ1.15 exact values (F_in = 5)
    lut = build_exp_lut(entries=256, input_frac_bits=5, output_frac_bits=15)
    assert lut.dtype == np.uint16 and lut.shape == (256,)
    assert int(lut[0]) == 32768
    assert int(lut[32]) == round(32768 * math.exp(-1.0))  # 12055
    assert int(lut[255]) == round(32768 * math.exp(-255 / 32.0))  # 11
    assert np.all(lut[:-1] >= lut[1:])  # monotonically non-increasing

    # Dyadic decomposition precision across scales
    for scale in (1e-6, 1e-4, 0.0123, 0.5, 1.0, 3.14159, 100.0):
        dy = compute_dyadic_scale(scale, m0_bits=31, max_shift=62)
        assert (1 << 30) <= dy.m0 <= (1 << 31) - 1
        approx = dy.m0 * (2.0 ** (-dy.shift))
        assert abs(approx - scale) / scale < 2.0 ** (-30)

    # Folded 1/sqrt(head_dim) check
    dy_qk = compute_qk_dyadic_scale(0.03, 0.07, head_dim=32, input_frac_bits=5)
    expected_qk = (0.03 * 0.07 * 32.0) / math.sqrt(32.0)
    assert abs(dy_qk.real_scale - expected_qk) < 1e-15

    # Output dyadic default S_O = S_V -> 2^-15
    dy_out = compute_output_dyadic_scale(0.125)
    assert abs(dy_out.m0 * (2.0 ** (-dy_out.shift)) - (2.0 ** (-15))) < 1e-14

    # round_shift_int64 & round_div_int64 vs independent pure-Python
    test_vals = [-100000, -17, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 17, 100000]
    for shift in (0, 1, 4, 15, 30):
        got = round_shift_int64(np.array(test_vals, dtype=np.int64), shift)
        exp = [_py_round_shift(v, shift) for v in test_vals]
        assert list(got) == exp

    for den in (0, 1, 2, 3, 7, 32768):
        got_d = round_div_int64(
            np.array(test_vals, dtype=np.int64),
            np.full(len(test_vals), den, dtype=np.int64),
        )
        exp_d = [_py_round_div(v, den) for v in test_vals]
        assert list(got_d) == exp_d


def test_bit_exact_integer_online_softmax_55_random_seeds() -> None:
    """Verify bit-for-bit match against independent pure-Python integer derivation across 55 seeds."""
    lut = build_exp_lut()
    lut_list = [int(x) for x in lut]
    cos_scores: list[float] = []

    for seed in range(55):
        rng = np.random.default_rng(seed + 1000)
        causal = (seed % 2) == 0
        # Include non-divisible T_k, decode T_q=1, and varied tile_bc
        if seed % 5 == 0:
            t_q, t_k, d_k, tile_bc = 1, 19, 32, 8
        elif seed % 5 == 1:
            t_q, t_k, d_k, tile_bc = 13, 13, 32, 5
        elif seed % 5 == 2:
            t_q, t_k, d_k, tile_bc = 17, 17, 16, 6
        elif seed % 5 == 3:
            t_q, t_k, d_k, tile_bc = 9, 23, 32, 7
        else:
            t_q, t_k, d_k, tile_bc = 25, 25, 32, 8

        q_flt = rng.normal(0.0, 1.4, size=(t_q, d_k))
        k_flt = rng.normal(0.0, 1.4, size=(t_k, d_k))
        v_flt = rng.normal(0.0, 1.1, size=(t_k, d_k))

        q_i8, sq = quantize_symmetric_int8(q_flt)
        k_i8, sk = quantize_symmetric_int8(k_flt)
        v_i8, sv = quantize_symmetric_int8(v_flt)

        qk_dy = compute_qk_dyadic_scale(sq, sk, head_dim=d_k)
        out_dy = compute_output_dyadic_scale(sv)

        o_tiled, st_tiled = attention_int8_tiled_online(
            q_i8,
            k_i8,
            v_i8,
            qk_dyadic=qk_dy,
            out_dyadic=out_dy,
            exp_lut=lut,
            tile_bc=tile_bc,
            causal=causal,
            return_state=True,
        )
        (
            py_o_i8,
            py_o_fp,
            py_o_acc,
            py_l_acc,
            py_m,
        ) = _independent_py_tiled_online_attention_2d(
            q_i8,
            k_i8,
            v_i8,
            m0_qk=qk_dy.m0,
            n_qk=qk_dy.shift,
            m0_out=out_dy.m0,
            n_out=out_dy.shift,
            lut=lut_list,
            tile_bc=tile_bc,
            causal=causal,
            q_offset=None,
        )

        # Bit-for-bit equality on every state tensor and final int8 output
        assert np.array_equal(o_tiled, py_o_i8), f"Seed {seed}: O_int8 mismatch"
        assert np.array_equal(st_tiled["O_fp"], py_o_fp), f"Seed {seed}: O_fp mismatch"
        assert np.array_equal(st_tiled["O_acc"], py_o_acc), f"Seed {seed}: O_acc mismatch"
        assert np.array_equal(st_tiled["l_acc"], py_l_acc), f"Seed {seed}: l_acc mismatch"
        assert np.array_equal(st_tiled["m"], py_m), f"Seed {seed}: m mismatch"

        # Single-tile tiled online must match non-tiled attention_int8_reference bit-for-bit
        o_ref, st_ref = attention_int8_reference(
            q_i8,
            k_i8,
            v_i8,
            qk_dyadic=qk_dy,
            out_dyadic=out_dy,
            exp_lut=lut,
            causal=causal,
            return_state=True,
        )
        o_single = attention_int8_tiled_online(
            q_i8,
            k_i8,
            v_i8,
            qk_dyadic=qk_dy,
            out_dyadic=out_dy,
            exp_lut=lut,
            tile_bc=max(t_k, 1),
            causal=causal,
        )
        assert np.array_equal(o_single, o_ref), f"Seed {seed}: single-tile vs ref mismatch"
        assert int(np.max(np.abs(o_tiled.astype(np.int32) - o_ref.astype(np.int32)))) <= 1

        # Cosine similarity vs float attention >= 0.99
        o_float = attention_float(q_flt, k_flt, v_flt, causal=causal)
        o_deq = dequantize_int8(o_tiled, scale=sv)
        cos = cosine_similarity(o_float, o_deq)
        cos_scores.append(cos)
        assert cos >= 0.99, f"Seed {seed}: cosine similarity {cos:.6f} < 0.99"

    assert min(cos_scores) >= 0.99


def test_transformer_weights_int8_attention_cosine_and_bit_exactness() -> None:
    """Verify integer attention bit-exactness and >=0.99 cosine similarity on TinyTransformer activations."""
    cfg = EdgeDecodeConfig()
    model = TinyTransformer(config=cfg, dtype=np.float64, seed=42)
    lut = build_exp_lut()
    lut_list = [int(x) for x in lut]

    for seq_seed in (0, 1, 2, 3, 4):
        rng = np.random.default_rng(200 + seq_seed)
        t_len = 29
        tokens = rng.integers(0, cfg.vocab_size, size=(t_len,), dtype=np.int64)
        x = model.wte[tokens] + model.wpe[np.arange(t_len)]

        for block in model.blocks:
            x_norm = _layer_norm(x, block.ln1_w, block.ln1_b, cfg.norm_eps)
            q_blk, k_blk, v_blk = block.project_qkv(x_norm)

            # Prefill causal attention
            o_flt = attention_float(q_blk, k_blk, v_blk, causal=True)
            o_qnt, meta = quantized_attention_int8(
                q_blk, k_blk, v_blk, tile_bc=cfg.tile_bc, causal=True
            )
            cos = cosine_similarity(o_flt, o_qnt)
            assert cos >= 0.99, f"Prefill block cosine sim {cos:.6f} < 0.99"

            # Verify each head bit-for-bit against pure-Python integer derivation
            for h in range(cfg.n_heads):
                py_o_i8, _, _, _, _ = _independent_py_tiled_online_attention_2d(
                    meta["Q_int8"][h],
                    meta["K_int8"][h],
                    meta["V_int8"][h],
                    m0_qk=meta["qk_dyadic"].m0,
                    n_qk=meta["qk_dyadic"].shift,
                    m0_out=meta["out_dyadic"].m0,
                    n_out=meta["out_dyadic"].shift,
                    lut=lut_list,
                    tile_bc=cfg.tile_bc,
                    causal=True,
                    q_offset=None,
                )
                assert np.array_equal(meta["O_int8"][h], py_o_i8)

            # Decode step (last query token vs all keys)
            q_dec = q_blk[:, -1:, :]
            o_dec_flt = attention_float(q_dec, k_blk, v_blk, causal=True)
            o_dec_qnt, meta_dec = quantized_attention_int8(
                q_dec, k_blk, v_blk, tile_bc=cfg.tile_bc, causal=True
            )
            cos_dec = cosine_similarity(o_dec_flt, o_dec_qnt)
            assert cos_dec >= 0.99, f"Decode block cosine sim {cos_dec:.6f} < 0.99"
            for h in range(cfg.n_heads):
                py_o_i8, _, _, _, _ = _independent_py_tiled_online_attention_2d(
                    meta_dec["Q_int8"][h],
                    meta_dec["K_int8"][h],
                    meta_dec["V_int8"][h],
                    m0_qk=meta_dec["qk_dyadic"].m0,
                    n_qk=meta_dec["qk_dyadic"].shift,
                    m0_out=meta_dec["out_dyadic"].m0,
                    n_out=meta_dec["out_dyadic"].shift,
                    lut=lut_list,
                    tile_bc=cfg.tile_bc,
                    causal=True,
                    q_offset=None,
                )
                assert np.array_equal(meta_dec["O_int8"][h], py_o_i8)

            x, _, _ = block.forward_prefill(x)


def test_edge_cases_and_overflow_stress() -> None:
    """Test zeros, -128/127 extremes, T=1024 int40 stress, non-divisible T, masked rows, and strict dtypes."""
    lut = build_exp_lut()
    qk_dy = compute_qk_dyadic_scale(0.05, 0.05, head_dim=32)
    out_dy = compute_output_dyadic_scale(0.05)

    # 1. All zeros
    z = np.zeros((2, 11, 32), dtype=np.int8)
    o_z, st_z = attention_int8_tiled_online(z, z, z, qk_dy, out_dy, lut, tile_bc=5, return_state=True)
    assert o_z.dtype == np.int8 and np.all(o_z == 0)
    assert np.all(st_z["m"] == 0)

    # 2. Extreme -128 / 127 across T=1024 (int40 stress: |O_acc| = 128 * 1024 * 32768 = 2^32 > INT32_MAX)
    t_stress = 1024
    q_max = np.full((1, 32), 127, dtype=np.int8)
    k_min = np.full((t_stress, 32), -128, dtype=np.int8)
    v_min = np.full((t_stress, 32), -128, dtype=np.int8)
    o_stress, st_stress = attention_int8_tiled_online(
        q_max, k_min, v_min, qk_dy, out_dy, lut, tile_bc=128, causal=False, return_state=True
    )
    assert int(st_stress["l_acc"][0, 0]) == t_stress * 32768
    assert int(st_stress["O_acc"][0, 0]) == -128 * t_stress * 32768
    assert abs(int(st_stress["O_acc"][0, 0])) > (1 << 31) - 1  # confirms int40 needed, int32 would overflow
    assert np.all(o_stress == -128)

    # 3. Positive +127 extreme and alternating -128 / +127 scores (delta >> 256 saturation)
    q_alt = np.full((3, 32), 127, dtype=np.int8)
    k_alt = np.empty((19, 32), dtype=np.int8)
    k_alt[0::2] = 127
    k_alt[1::2] = -128
    v_alt = np.empty((19, 32), dtype=np.int8)
    v_alt[0::2] = 127
    v_alt[1::2] = -128
    o_alt_tiled = attention_int8_tiled_online(
        q_alt, k_alt, v_alt, qk_dy, out_dy, lut, tile_bc=4, causal=True
    )
    o_alt_ref = attention_int8_reference(
        q_alt, k_alt, v_alt, qk_dy, out_dy, lut, causal=True
    )
    assert np.array_equal(o_alt_tiled, o_alt_ref)

    # 4. Fully masked row via q_offset=-1 (row 0 has all keys masked)
    o_m, st_m = attention_int8_tiled_online(
        q_alt, k_alt[:5], v_alt[:5], qk_dy, out_dy, lut, tile_bc=2, causal=True, q_offset=-1, return_state=True
    )
    assert np.all(o_m[0] == 0)
    assert int(st_m["l_acc"][0, 0]) == 0
    assert int(st_m["m"][0, 0]) == NEG_INF_INT32

    # 5. Strict dtype & overflow guards
    with pytest.raises(TypeError):
        attention_int8_tiled_online(
            np.zeros((4, 32), dtype=np.float32), k_alt[:4], v_alt[:4], qk_dy, out_dy, lut
        )
    with pytest.raises(TypeError):
        attention_int8_reference(
            q_alt, k_alt.astype(np.int32), v_alt, qk_dy, out_dy, lut
        )
    with pytest.raises(ValueError):
        attention_int8_tiled_online(q_alt, k_alt, v_alt, qk_dy, out_dy, lut, tile_bc=0)

    # 6. Check config spec compatibility (DEFAULT_CONFIG.quant with F_in=4, max_shift=31)
    cfg = EdgeDecodeConfig()
    rng = np.random.default_rng(33)
    qf = rng.normal(size=(2, 15, 32))
    kf = rng.normal(size=(2, 15, 32))
    vf = rng.normal(size=(2, 15, 32))
    o_flt = attention_float(qf, kf, vf, causal=True)
    o_cfg, _ = quantized_attention_int8(qf, kf, vf, tile_bc=cfg.tile_bc, causal=True, spec=cfg.quant)
    assert cosine_similarity(o_flt, o_cfg) >= 0.99
