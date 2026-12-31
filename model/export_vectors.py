"""Deterministic .hex stimulus/golden vector exporter for EdgeDecode RTL & verification.

Generates Verilog `$readmemh`-compatible `.hex` files, `exp_lut.hex`, and
`manifest.json` under `model/vectors/` covering:
- `exp_lut.hex`: 256-entry UQ1.15 exp(delta) LUT
- Unit blocks: `unit_mac`, `unit_softmax`, `unit_requant`
- Full TinyTransformer attention: `decode_step`, `prefill_causal`
- Corner cases: `corner_zeros`, `corner_minmax`, `corner_extreme_scores`,
  `corner_masked_row`, `corner_back_to_back_tiles`
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from model.attention_int8 import (
    attention_int8_reference,
    attention_int8_tiled_online,
)
from model.config import (
    DEFAULT_CONFIG,
    INT8_MAX,
    INT8_MIN,
    INT32_MAX,
    INT32_MIN,
    EdgeDecodeConfig,
    QuantFixedPointSpec,
)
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
    lookup_exp_lut,
    quantize_symmetric_int8,
    requantize_int32_to_int8,
    requantize_int32_to_int32,
    round_div_int64,
    round_shift_int64,
)
from model.tiny_transformer import TinyTransformer, _layer_norm

DEFAULT_VECTORS_DIR: Path = Path(__file__).resolve().parent / "vectors"

_DTYPE_SPECS: dict[tuple[int, bool], tuple[str, np.dtype[Any], int, int]] = {
    (8, True): ("int8", np.dtype(np.int8), INT8_MIN, INT8_MAX),
    (16, False): ("uint16", np.dtype(np.uint16), 0, (1 << 16) - 1),
    (32, True): ("int32", np.dtype(np.int32), INT32_MIN, INT32_MAX),
    (40, True): ("int40", np.dtype(np.int64), INT40_MIN, INT40_MAX),
    (64, True): ("int64", np.dtype(np.int64), -(1 << 63), (1 << 63) - 1),
}


def encode_hex_lines(arr: np.ndarray, bit_width: int, signed: bool = True) -> list[str]:
    """Encode an integer NumPy array into fixed-width two's-complement hex lines."""
    if (bit_width, signed) not in _DTYPE_SPECS:
        raise ValueError(f"Unsupported (bit_width={bit_width}, signed={signed})")
    _, _, min_val, max_val = _DTYPE_SPECS[(bit_width, signed)]

    int_arr = np.asarray(arr)
    if not np.issubdtype(int_arr.dtype, np.integer):
        raise TypeError(f"Expected integer array, got {int_arr.dtype}")

    flat = int_arr.ravel()
    if flat.size > 0:
        f_min = int(np.min(flat))
        f_max = int(np.max(flat))
        if f_min < min_val or f_max > max_val:
            raise OverflowError(
                f"Values [{f_min}, {f_max}] exceed {bit_width}-bit "
                f"{'signed' if signed else 'unsigned'} range [{min_val}, {max_val}]"
            )

    mask = (1 << bit_width) - 1
    n_hex = bit_width // 4
    return [f"{int(v) & mask:0{n_hex}X}" for v in flat]


def write_hex_file(
    path: Path,
    arr: np.ndarray,
    bit_width: int,
    signed: bool = True,
) -> dict[str, Any]:
    """Write an integer array to a `.hex` file and return its manifest descriptor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = encode_hex_lines(arr, bit_width=bit_width, signed=signed)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dtype_name, _, _, _ = _DTYPE_SPECS[(bit_width, signed)]
    return {
        "path": path.relative_to(path.parents[1]).as_posix()
        if path.parent.name != "vectors"
        else path.name,
        "shape": list(arr.shape),
        "dtype": dtype_name,
        "bit_width": bit_width,
        "signed": signed,
        "count": len(lines),
    }


def decode_hex_file(
    path: Path,
    shape: tuple[int, ...] | list[int],
    bit_width: int,
    signed: bool = True,
) -> np.ndarray:
    """Parse a `$readmemh`-compatible `.hex` file back into a typed NumPy array."""
    if (bit_width, signed) not in _DTYPE_SPECS:
        raise ValueError(f"Unsupported (bit_width={bit_width}, signed={signed})")
    _, np_dtype, _, _ = _DTYPE_SPECS[(bit_width, signed)]

    raw_lines = [
        line.split("//", 1)[0].split("#", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    hex_tokens = [tok for tok in raw_lines if tok]
    sign_bit = 1 << (bit_width - 1)
    modulus = 1 << bit_width

    values: list[int] = []
    for tok in hex_tokens:
        val = int(tok, 16)
        if signed and val >= sign_bit:
            val -= modulus
        values.append(val)

    arr = np.asarray(values, dtype=np_dtype)
    expected = int(np.prod(shape))
    if arr.size != expected:
        raise ValueError(
            f"{path.name}: expected {expected} elements for shape {tuple(shape)}, got {arr.size}"
        )
    return arr.reshape(tuple(shape))


def _dyadic_dict(dyadic: DyadicScale) -> dict[str, Any]:
    return {
        "m0": int(dyadic.m0),
        "shift": int(dyadic.shift),
        "real_scale": float(dyadic.real_scale),
    }


def _export_attention_case(
    vectors_dir: Path,
    case_name: str,
    q_int8: np.ndarray,
    k_int8: np.ndarray,
    v_int8: np.ndarray,
    qk_dyadic: DyadicScale,
    out_dyadic: DyadicScale,
    exp_lut: np.ndarray,
    tile_bc: int,
    causal: bool,
    q_offset: int | None,
    spec: QuantFixedPointSpec,
    scales: dict[str, float],
    description: str,
) -> dict[str, Any]:
    """Run integer tiled online attention and write stimulus + golden `.hex` files."""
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

    case_dir = vectors_dir / case_name
    files = {
        "q_int8": write_hex_file(case_dir / "q_int8.hex", q_int8, 8, signed=True),
        "k_int8": write_hex_file(case_dir / "k_int8.hex", k_int8, 8, signed=True),
        "v_int8": write_hex_file(case_dir / "v_int8.hex", v_int8, 8, signed=True),
        "golden_out": write_hex_file(case_dir / "golden_out.hex", o_int8, 8, signed=True),
        "golden_m_int32": write_hex_file(
            case_dir / "golden_m_int32.hex", state["m"], 32, signed=True
        ),
        "golden_l_acc_int32": write_hex_file(
            case_dir / "golden_l_acc_int32.hex", state["l_acc"], 32, signed=True
        ),
        "golden_o_acc_int40": write_hex_file(
            case_dir / "golden_o_acc_int40.hex", state["O_acc"], 40, signed=True
        ),
        "golden_o_fp_int32": write_hex_file(
            case_dir / "golden_o_fp_int32.hex", state["O_fp"], 32, signed=True
        ),
    }

    return {
        "case_type": "attention",
        "description": description,
        "tile_bc": int(tile_bc),
        "causal": bool(causal),
        "q_offset": None if q_offset is None else int(q_offset),
        "exp_frac_bits": int(spec.exp_lut_output_frac_bits),
        "qk_dyadic": _dyadic_dict(qk_dyadic),
        "out_dyadic": _dyadic_dict(out_dyadic),
        "scales": scales,
        "files": files,
    }


def _export_unit_mac(vectors_dir: Path, rng: np.random.Generator) -> dict[str, Any]:
    """Export 8x32 x 8x32 -> 8x8 INT8->INT32 MAC unit block vectors."""
    a_int8 = rng.integers(-128, 128, size=(8, 32), dtype=np.int8)
    b_int8 = rng.integers(-128, 128, size=(8, 32), dtype=np.int8)
    a_int8[0, :] = 127
    b_int8[0, :] = -128
    a_int8[1, :] = 0

    c_int32 = np.matmul(a_int8.astype(np.int32), b_int8.astype(np.int32).T).astype(np.int32)
    case_dir = vectors_dir / "unit_mac"
    files = {
        "a_int8": write_hex_file(case_dir / "a_int8.hex", a_int8, 8, signed=True),
        "b_int8": write_hex_file(case_dir / "b_int8.hex", b_int8, 8, signed=True),
        "golden_out": write_hex_file(case_dir / "golden_out.hex", c_int32, 32, signed=True),
    }
    return {
        "case_type": "unit_mac",
        "description": "8x32 INT8 matrix-multiply MAC block yielding 8x8 INT32 outputs",
        "files": files,
    }


def run_unit_softmax_kernel(
    s_fp: np.ndarray,
    v_int8: np.ndarray,
    exp_lut: np.ndarray,
    tile_bc: int = 8,
    exp_frac_bits: int = DEFAULT_QUANT_SPEC.exp_lut_output_frac_bits,
) -> dict[str, np.ndarray]:
    """Strictly integer-only tiled online Softmax + PV unit block reference."""
    t_q, t_k = s_fp.shape
    d_v = v_int8.shape[1]
    m = np.full((t_q, 1), NEG_INF_INT32, dtype=np.int32)
    l_acc = np.zeros((t_q, 1), dtype=np.int32)
    o_acc = np.zeros((t_q, d_v), dtype=np.int64)

    for start in range(0, t_k, tile_bc):
        end = min(start + tile_bc, t_k)
        s_tile = s_fp[:, start:end]
        v_tile = v_int8[start:end, :]

        m_tile = np.max(s_tile, axis=-1, keepdims=True).astype(np.int32)
        m_new = np.maximum(m, m_tile).astype(np.int32)
        m_was_neg_inf = m == np.int32(NEG_INF_INT32)
        alpha_delta = np.where(
            m_was_neg_inf,
            np.int64(0),
            m.astype(np.int64) - m_new.astype(np.int64),
        )
        alpha_fp = np.where(
            m_was_neg_inf, np.uint16(0), lookup_exp_lut(alpha_delta, exp_lut)
        ).astype(np.uint16)

        p_delta = s_tile.astype(np.int64) - m_new.astype(np.int64)
        p_tile = lookup_exp_lut(p_delta, exp_lut)

        alpha_i64 = alpha_fp.astype(np.int64)
        l_scaled = round_shift_int64(l_acc.astype(np.int64) * alpha_i64, exp_frac_bits)
        l_acc = (l_scaled + np.sum(p_tile.astype(np.int64), axis=-1, keepdims=True)).astype(
            np.int32
        )

        o_scaled = round_shift_int64(o_acc * alpha_i64, exp_frac_bits)
        pv = np.matmul(p_tile.astype(np.int64), v_tile.astype(np.int64))
        o_acc = (o_scaled + pv).astype(np.int64)
        m = m_new

    o_fp = round_div_int64(o_acc << np.int64(exp_frac_bits), l_acc.astype(np.int64)).astype(
        np.int32
    )
    return {"m": m, "l_acc": l_acc, "O_acc": o_acc, "O_fp": o_fp}


def _export_unit_softmax(
    vectors_dir: Path,
    exp_lut: np.ndarray,
    spec: QuantFixedPointSpec,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Export 2-tile online Softmax unit block vectors (S_fp + V_int8 -> O_fp)."""
    s_fp = rng.integers(-160, 160, size=(4, 16), dtype=np.int32)
    # Row 1: tile 1 jumps high so alpha_fp < 1 on tile 1; Row 2: delta <= -256 saturation
    s_fp[1, :8] = -40
    s_fp[1, 8:] = 120
    s_fp[2, :8] = 100
    s_fp[2, 8:] = -300

    v_int8 = rng.integers(-128, 128, size=(16, 32), dtype=np.int8)
    state = run_unit_softmax_kernel(
        s_fp,
        v_int8,
        exp_lut=exp_lut,
        tile_bc=8,
        exp_frac_bits=spec.exp_lut_output_frac_bits,
    )

    case_dir = vectors_dir / "unit_softmax"
    files = {
        "s_fp_int32": write_hex_file(case_dir / "s_fp_int32.hex", s_fp, 32, signed=True),
        "v_int8": write_hex_file(case_dir / "v_int8.hex", v_int8, 8, signed=True),
        "golden_m_int32": write_hex_file(
            case_dir / "golden_m_int32.hex", state["m"], 32, signed=True
        ),
        "golden_l_acc_int32": write_hex_file(
            case_dir / "golden_l_acc_int32.hex", state["l_acc"], 32, signed=True
        ),
        "golden_o_acc_int40": write_hex_file(
            case_dir / "golden_o_acc_int40.hex", state["O_acc"], 40, signed=True
        ),
        "golden_out": write_hex_file(case_dir / "golden_out.hex", state["O_fp"], 32, signed=True),
    }
    return {
        "case_type": "unit_softmax",
        "description": "2-tile (tile_bc=8) online Softmax + PV unit block with alpha & LUT saturation",
        "tile_bc": 8,
        "exp_frac_bits": int(spec.exp_lut_output_frac_bits),
        "files": files,
    }


def _export_unit_requant(vectors_dir: Path, spec: QuantFixedPointSpec) -> dict[str, Any]:
    """Export dyadic requantization unit vectors (INT32 -> INT8 and INT32 -> INT32)."""
    dyadic_i8 = compute_output_dyadic_scale(
        0.045,
        scale_o=0.05,
        exp_frac_bits=spec.exp_lut_output_frac_bits,
        m0_bits=spec.dyadic_m0_bits,
        max_shift=min((1 << spec.dyadic_shift_bits) - 1, 62),
    )
    dyadic_i32 = compute_dyadic_scale(
        0.00125,
        m0_bits=spec.dyadic_m0_bits,
        max_shift=min((1 << spec.dyadic_shift_bits) - 1, 62),
    )

    in_vals = np.array(
        [
            0,
            1,
            -1,
            16384,
            -16384,
            32768,
            -32768,
            127 * 32768,
            -128 * 32768,
            5000000,
            -5000000,
            INT32_MAX // 2,
            INT32_MIN // 2,
        ],
        dtype=np.int32,
    )
    rng = np.random.default_rng(101)
    extra = rng.integers(-6_000_000, 6_000_000, size=(64 - in_vals.size,), dtype=np.int32)
    in_int32 = np.concatenate([in_vals, extra]).astype(np.int32)

    out_int8 = requantize_int32_to_int8(in_int32, dyadic_i8)
    out_int32 = requantize_int32_to_int32(in_int32, dyadic_i32)

    case_dir = vectors_dir / "unit_requant"
    files = {
        "in_int32": write_hex_file(case_dir / "in_int32.hex", in_int32, 32, signed=True),
        "golden_out": write_hex_file(case_dir / "golden_out.hex", out_int8, 8, signed=True),
        "golden_out_int32": write_hex_file(
            case_dir / "golden_out_int32.hex", out_int32, 32, signed=True
        ),
    }
    return {
        "case_type": "unit_requant",
        "description": "Dyadic M0*2^-n requantization block (INT32->INT8 saturation & INT32->INT32)",
        "dyadic_int8": _dyadic_dict(dyadic_i8),
        "dyadic_int32": _dyadic_dict(dyadic_i32),
        "files": files,
    }


def _extract_tiny_transformer_qkv(
    config: EdgeDecodeConfig,
    seq_len: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract layer-0 head-0 float64 Q, K, V projections from TinyTransformer."""
    model = TinyTransformer(config=config, dtype=np.float64, seed=seed)
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, config.vocab_size, size=(seq_len,), dtype=np.int64)
    x = model.wte[tokens] + model.wpe[np.arange(seq_len)]
    blk = model.blocks[0]
    x_norm = _layer_norm(x, blk.ln1_w, blk.ln1_b, config.norm_eps)
    q, k, v = blk.project_qkv(x_norm)
    return q[0], k[0], v[0]


def export_all_vectors(
    vectors_dir: Path = DEFAULT_VECTORS_DIR,
    config: EdgeDecodeConfig = DEFAULT_CONFIG,
    spec: QuantFixedPointSpec | None = None,
) -> dict[str, Any]:
    """Generate all deterministic `.hex` vectors, `exp_lut.hex`, and `manifest.json`."""
    vectors_dir.mkdir(parents=True, exist_ok=True)
    if spec is None:
        spec = config.quant
    max_shift = min((1 << spec.dyadic_shift_bits) - 1, 62)

    exp_lut = build_exp_lut(
        entries=spec.exp_lut_entries,
        input_frac_bits=spec.exp_lut_input_frac_bits,
        output_frac_bits=spec.exp_lut_output_frac_bits,
    )
    lut_desc = write_hex_file(vectors_dir / "exp_lut.hex", exp_lut, 16, signed=False)
    lut_desc["path"] = "exp_lut.hex"

    rng = np.random.default_rng(config.seed)
    cases: dict[str, Any] = {}

    # 1. Unit blocks
    cases["unit_mac"] = _export_unit_mac(vectors_dir, rng)
    cases["unit_softmax"] = _export_unit_softmax(vectors_dir, exp_lut, spec, rng)
    cases["unit_requant"] = _export_unit_requant(vectors_dir, spec)

    # 2. Full decode attention (T_q=1, T_k=32 from TinyTransformer)
    q_dec_f, k_dec_f, v_dec_f = _extract_tiny_transformer_qkv(config, seq_len=32, seed=config.seed)
    q_dec_i8, sq_dec = quantize_symmetric_int8(q_dec_f[-1:, :], round_mode=spec.round_mode)
    k_dec_i8, sk_dec = quantize_symmetric_int8(k_dec_f, round_mode=spec.round_mode)
    v_dec_i8, sv_dec = quantize_symmetric_int8(v_dec_f, round_mode=spec.round_mode)
    cases["decode_step"] = _export_attention_case(
        vectors_dir,
        "decode_step",
        q_dec_i8,
        k_dec_i8,
        v_dec_i8,
        qk_dyadic=compute_qk_dyadic_scale(
            sq_dec, sk_dec, config.head_dim, spec.exp_lut_input_frac_bits, spec.dyadic_m0_bits, max_shift
        ),
        out_dyadic=compute_output_dyadic_scale(
            sv_dec, sv_dec, spec.exp_lut_output_frac_bits, spec.dyadic_m0_bits, max_shift
        ),
        exp_lut=exp_lut,
        tile_bc=config.tile_bc,
        causal=True,
        q_offset=31,
        spec=spec,
        scales={"scale_q": sq_dec, "scale_k": sk_dec, "scale_v": sv_dec, "scale_o": sv_dec},
        description="TinyTransformer layer-0 head-0 decode step (T_q=1, T_k=32, tile_bc=8)",
    )

    # 3. Full prefill attention (T_q=16, T_k=16 from TinyTransformer)
    q_pre_f, k_pre_f, v_pre_f = _extract_tiny_transformer_qkv(config, seq_len=16, seed=config.seed)
    q_pre_i8, sq_pre = quantize_symmetric_int8(q_pre_f, round_mode=spec.round_mode)
    k_pre_i8, sk_pre = quantize_symmetric_int8(k_pre_f, round_mode=spec.round_mode)
    v_pre_i8, sv_pre = quantize_symmetric_int8(v_pre_f, round_mode=spec.round_mode)
    cases["prefill_causal"] = _export_attention_case(
        vectors_dir,
        "prefill_causal",
        q_pre_i8,
        k_pre_i8,
        v_pre_i8,
        qk_dyadic=compute_qk_dyadic_scale(
            sq_pre, sk_pre, config.head_dim, spec.exp_lut_input_frac_bits, spec.dyadic_m0_bits, max_shift
        ),
        out_dyadic=compute_output_dyadic_scale(
            sv_pre, sv_pre, spec.exp_lut_output_frac_bits, spec.dyadic_m0_bits, max_shift
        ),
        exp_lut=exp_lut,
        tile_bc=config.tile_bc,
        causal=True,
        q_offset=0,
        spec=spec,
        scales={"scale_q": sq_pre, "scale_k": sk_pre, "scale_v": sv_pre, "scale_o": sv_pre},
        description="TinyTransformer layer-0 head-0 causal prefill (T_q=16, T_k=16, tile_bc=8)",
    )

    # Helper dyadic scales for synthetic corner cases
    qk_corner = compute_qk_dyadic_scale(
        0.04, 0.04, config.head_dim, spec.exp_lut_input_frac_bits, spec.dyadic_m0_bits, max_shift
    )
    out_corner = compute_output_dyadic_scale(
        0.04, 0.04, spec.exp_lut_output_frac_bits, spec.dyadic_m0_bits, max_shift
    )
    corner_scales = {"scale_q": 0.04, "scale_k": 0.04, "scale_v": 0.04, "scale_o": 0.04}

    # 4. Corner case: all zeros
    zeros_q = np.zeros((8, config.head_dim), dtype=np.int8)
    zeros_kv = np.zeros((16, config.head_dim), dtype=np.int8)
    cases["corner_zeros"] = _export_attention_case(
        vectors_dir,
        "corner_zeros",
        zeros_q,
        zeros_kv,
        zeros_kv,
        qk_dyadic=qk_corner,
        out_dyadic=out_corner,
        exp_lut=exp_lut,
        tile_bc=config.tile_bc,
        causal=True,
        q_offset=8,
        spec=spec,
        scales=corner_scales,
        description="All-zero Q/K/V corner case verifying zero-guard & neutral output",
    )

    # 5. Corner case: -128 / 127 saturation & int40 accumulator stress
    mm_q = np.where((np.arange(8)[:, None] + np.arange(config.head_dim)[None, :]) % 2 == 0, 127, -128).astype(np.int8)
    mm_k = np.full((16, config.head_dim), -128, dtype=np.int8)
    mm_k[8:, :] = 127
    mm_v = np.broadcast_to(
        np.where(np.arange(16)[:, None] % 2 == 0, -128, 127),
        (16, config.head_dim),
    ).astype(np.int8)
    cases["corner_minmax"] = _export_attention_case(
        vectors_dir,
        "corner_minmax",
        mm_q,
        mm_k,
        mm_v,
        qk_dyadic=qk_corner,
        out_dyadic=out_corner,
        exp_lut=exp_lut,
        tile_bc=config.tile_bc,
        causal=True,
        q_offset=8,
        spec=spec,
        scales=corner_scales,
        description="Alternating -128/127 extreme INT8 saturation & int40 accumulator stress",
    )

    # 6. Corner case: extreme scores across tiles (alpha_fp -> 0 jump & LUT underflow -> 0)
    ext_q = np.full((8, config.head_dim), 127, dtype=np.int8)
    ext_k = np.zeros((24, config.head_dim), dtype=np.int8)
    ext_k[:8, :] = -10     # tile 0: moderate negative scores
    ext_k[8:16, :] = 127   # tile 1: extreme positive jump -> m_old - m_new <= -256 -> alpha_fp = 0
    ext_k[16:, :] = -128   # tile 2: extreme negative -> delta_fp <= -256 -> P_fp = 0
    ext_v = rng.integers(-128, 128, size=(24, config.head_dim), dtype=np.int8)
    cases["corner_extreme_scores"] = _export_attention_case(
        vectors_dir,
        "corner_extreme_scores",
        ext_q,
        ext_k,
        ext_v,
        qk_dyadic=qk_corner,
        out_dyadic=out_corner,
        exp_lut=exp_lut,
        tile_bc=config.tile_bc,
        causal=True,
        q_offset=16,
        spec=spec,
        scales=corner_scales,
        description="Extreme score jumps forcing alpha_fp=0 rescale and exp_lut saturation to 0",
    )

    # 7. Corner case: fully masked row (q_offset=-1 -> row 0 sees no keys)
    mask_q = rng.integers(-64, 64, size=(4, config.head_dim), dtype=np.int8)
    mask_k = rng.integers(-64, 64, size=(8, config.head_dim), dtype=np.int8)
    mask_v = rng.integers(-64, 64, size=(8, config.head_dim), dtype=np.int8)
    cases["corner_masked_row"] = _export_attention_case(
        vectors_dir,
        "corner_masked_row",
        mask_q,
        mask_k,
        mask_v,
        qk_dyadic=qk_corner,
        out_dyadic=out_corner,
        exp_lut=exp_lut,
        tile_bc=4,
        causal=True,
        q_offset=-1,
        spec=spec,
        scales=corner_scales,
        description="Causal attention with q_offset=-1 so query row 0 is fully masked",
    )

    # 8. Corner case: back-to-back tiles with non-divisible T_k=21, tile_bc=8 (8+8+5)
    btb_q = rng.integers(-128, 128, size=(11, config.head_dim), dtype=np.int8)
    btb_k = rng.integers(-128, 128, size=(21, config.head_dim), dtype=np.int8)
    btb_v = rng.integers(-128, 128, size=(21, config.head_dim), dtype=np.int8)
    cases["corner_back_to_back_tiles"] = _export_attention_case(
        vectors_dir,
        "corner_back_to_back_tiles",
        btb_q,
        btb_k,
        btb_v,
        qk_dyadic=qk_corner,
        out_dyadic=out_corner,
        exp_lut=exp_lut,
        tile_bc=8,
        causal=True,
        q_offset=10,
        spec=spec,
        scales=corner_scales,
        description="Non-divisible T_k=21 across 3 back-to-back tiles (8+8+5) with T_q=11",
    )

    manifest = {
        "schema_version": "1.0",
        "seed": int(config.seed),
        "head_dim": int(config.head_dim),
        "quant_spec": asdict(spec),
        "exp_lut": lut_desc,
        "cases": cases,
    }
    manifest_path = vectors_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_round_trip(vectors_dir: Path = DEFAULT_VECTORS_DIR) -> tuple[int, int]:
    """Read back every `.hex` file via `manifest.json` and verify 0 mismatches."""
    manifest = json.loads((vectors_dir / "manifest.json").read_text(encoding="utf-8"))
    lut_desc = manifest["exp_lut"]
    exp_lut = decode_hex_file(
        vectors_dir / lut_desc["path"],
        lut_desc["shape"],
        lut_desc["bit_width"],
        lut_desc["signed"],
    )
    assert exp_lut.shape == (256,) and int(exp_lut[0]) == 32768 and int(exp_lut[255]) == 11

    total_files = 1  # exp_lut.hex
    total_cases = 0

    for name, case in manifest["cases"].items():
        total_cases += 1
        files = case["files"]
        total_files += len(files)
        ctype = case["case_type"]

        if ctype == "unit_mac":
            a = decode_hex_file(vectors_dir / files["a_int8"]["path"], files["a_int8"]["shape"], 8, True)
            b = decode_hex_file(vectors_dir / files["b_int8"]["path"], files["b_int8"]["shape"], 8, True)
            g = decode_hex_file(vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 32, True)
            got = np.matmul(a.astype(np.int32), b.astype(np.int32).T).astype(np.int32)
            assert np.array_equal(got, g), f"{name}: MAC mismatch"

        elif ctype == "unit_softmax":
            s_fp = decode_hex_file(vectors_dir / files["s_fp_int32"]["path"], files["s_fp_int32"]["shape"], 32, True)
            v = decode_hex_file(vectors_dir / files["v_int8"]["path"], files["v_int8"]["shape"], 8, True)
            g = decode_hex_file(vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 32, True)
            st = run_unit_softmax_kernel(
                s_fp, v, exp_lut=exp_lut, tile_bc=case["tile_bc"], exp_frac_bits=case["exp_frac_bits"]
            )
            assert np.array_equal(st["O_fp"], g), f"{name}: Softmax O_fp mismatch"

        elif ctype == "unit_requant":
            x = decode_hex_file(vectors_dir / files["in_int32"]["path"], files["in_int32"]["shape"], 32, True)
            g8 = decode_hex_file(vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 8, True)
            g32 = decode_hex_file(
                vectors_dir / files["golden_out_int32"]["path"], files["golden_out_int32"]["shape"], 32, True
            )
            dy8 = DyadicScale(**case["dyadic_int8"])
            dy32 = DyadicScale(**case["dyadic_int32"])
            assert np.array_equal(requantize_int32_to_int8(x, dy8), g8), f"{name}: INT8 requant mismatch"
            assert np.array_equal(requantize_int32_to_int32(x, dy32), g32), f"{name}: INT32 requant mismatch"

        elif ctype == "attention":
            q = decode_hex_file(vectors_dir / files["q_int8"]["path"], files["q_int8"]["shape"], 8, True)
            k = decode_hex_file(vectors_dir / files["k_int8"]["path"], files["k_int8"]["shape"], 8, True)
            v = decode_hex_file(vectors_dir / files["v_int8"]["path"], files["v_int8"]["shape"], 8, True)
            g_out = decode_hex_file(vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 8, True)
            g_m = decode_hex_file(vectors_dir / files["golden_m_int32"]["path"], files["golden_m_int32"]["shape"], 32, True)
            g_l = decode_hex_file(
                vectors_dir / files["golden_l_acc_int32"]["path"], files["golden_l_acc_int32"]["shape"], 32, True
            )
            g_oacc = decode_hex_file(
                vectors_dir / files["golden_o_acc_int40"]["path"], files["golden_o_acc_int40"]["shape"], 40, True
            )
            g_ofp = decode_hex_file(
                vectors_dir / files["golden_o_fp_int32"]["path"], files["golden_o_fp_int32"]["shape"], 32, True
            )

            qk_dy = DyadicScale(**case["qk_dyadic"])
            out_dy = DyadicScale(**case["out_dyadic"])
            o_int8, st = attention_int8_tiled_online(
                q,
                k,
                v,
                qk_dyadic=qk_dy,
                out_dyadic=out_dy,
                exp_lut=exp_lut,
                tile_bc=case["tile_bc"],
                causal=case["causal"],
                q_offset=case["q_offset"],
                exp_frac_bits=case["exp_frac_bits"],
                return_state=True,
            )
            assert np.array_equal(o_int8, g_out), f"{name}: O_int8 mismatch"
            assert np.array_equal(st["m"], g_m), f"{name}: m mismatch"
            assert np.array_equal(st["l_acc"], g_l), f"{name}: l_acc mismatch"
            assert np.array_equal(st["O_acc"], g_oacc), f"{name}: O_acc mismatch"
            assert np.array_equal(st["O_fp"], g_ofp), f"{name}: O_fp mismatch"

            # Cross-check against reference when single-tile or general <=1 LSB
            o_ref = attention_int8_reference(
                q,
                k,
                v,
                qk_dyadic=qk_dy,
                out_dyadic=out_dy,
                exp_lut=exp_lut,
                causal=case["causal"],
                q_offset=case["q_offset"],
                exp_frac_bits=case["exp_frac_bits"],
            )
            max_lsb = int(np.max(np.abs(o_int8.astype(np.int32) - o_ref.astype(np.int32))))
            assert max_lsb <= 1, f"{name}: reference LSB diff {max_lsb} > 1"
        else:
            raise ValueError(f"Unknown case_type {ctype!r} for {name}")

    return total_cases, total_files


def main() -> None:
    """Export all vectors and verify round-trip hex fidelity."""
    manifest = export_all_vectors()
    n_cases, n_files = verify_round_trip()
    print(
        f"Exported & round-trip verified {n_cases} vector cases "
        f"({n_files} .hex files + manifest.json) in {DEFAULT_VECTORS_DIR}"
    )
    for name, case in manifest["cases"].items():
        g_desc = case["files"]["golden_out"]
        print(f"  - {name:<26} [{case['case_type']}] golden_out={g_desc['shape']} ({g_desc['dtype']})")


if __name__ == "__main__":
    main()
