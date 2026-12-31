"""Independent verification of .hex vector round-trip fidelity and baseline traffic algebra."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attention_int8 import attention_int8_reference, attention_int8_tiled_online
from model.baseline_traffic import (
    ALL_MODES,
    ALL_SCHEMES,
    HOROWITZ_45NM_ENERGY,
    compute_attention_traffic,
    compute_sram_working_set_bytes,
    format_traffic_table,
    sweep_context_lengths,
)
from model.config import DEFAULT_CONFIG, DEFAULT_CONTEXT_LENGTHS
from model.export_vectors import (
    DEFAULT_VECTORS_DIR,
    run_unit_softmax_kernel,
    verify_round_trip,
)
from model.quantize import (
    DyadicScale,
    requantize_int32_to_int8,
    requantize_int32_to_int32,
)


def _independent_parse_hex(path: Path, shape: list[int], bit_width: int, signed: bool) -> np.ndarray:
    """Independent raw .hex parser checking exact hex width, two's complement, and count."""
    assert path.exists(), f"Missing hex file: {path}"
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_hex_chars = bit_width // 4
    expected_count = int(np.prod(shape))
    assert len(lines) == expected_count, (
        f"{path}: line count {len(lines)} != expected {expected_count}"
    )

    sign_bit = 1 << (bit_width - 1)
    modulus = 1 << bit_width
    vals: list[int] = []
    for idx, ln in enumerate(lines):
        assert len(ln) == expected_hex_chars, (
            f"{path} line {idx + 1}: expected {expected_hex_chars} hex digits, got {ln!r}"
        )
        v = int(ln, 16)
        if signed and v >= sign_bit:
            v -= modulus
        vals.append(v)

    dtype = np.uint16 if (bit_width == 16 and not signed) else (
        np.int8 if bit_width == 8 else (np.int32 if bit_width == 32 else np.int64)
    )
    return np.asarray(vals, dtype=dtype).reshape(tuple(shape))


def test_hex_files_on_disk_and_manifest_round_trip() -> None:
    """Parse every raw .hex file on disk, re-run kernels, and assert 0 mismatches vs golden_out.hex."""
    vectors_dir = DEFAULT_VECTORS_DIR
    manifest_path = vectors_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify exp_lut.hex independently
    lut_desc = manifest["exp_lut"]
    exp_lut = _independent_parse_hex(
        vectors_dir / lut_desc["path"],
        lut_desc["shape"],
        lut_desc["bit_width"],
        lut_desc["signed"],
    )
    assert exp_lut.shape == (256,)
    assert int(exp_lut[0]) == 32768
    assert int(exp_lut[255]) == 11

    expected_cases = {
        "unit_mac",
        "unit_softmax",
        "unit_requant",
        "decode_step",
        "prefill_causal",
        "corner_zeros",
        "corner_minmax",
        "corner_extreme_scores",
        "corner_masked_row",
        "corner_back_to_back_tiles",
    }
    assert set(manifest["cases"].keys()) == expected_cases

    total_hex_files = 1  # exp_lut.hex
    for name, case in manifest["cases"].items():
        files = case["files"]
        total_hex_files += len(files)
        ctype = case["case_type"]

        if ctype == "unit_mac":
            a = _independent_parse_hex(
                vectors_dir / files["a_int8"]["path"], files["a_int8"]["shape"], 8, True
            )
            b = _independent_parse_hex(
                vectors_dir / files["b_int8"]["path"], files["b_int8"]["shape"], 8, True
            )
            golden = _independent_parse_hex(
                vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 32, True
            )
            got = np.matmul(a.astype(np.int32), b.astype(np.int32).T).astype(np.int32)
            assert np.array_equal(got, golden), f"{name}: MAC mismatch"

        elif ctype == "unit_softmax":
            s_fp = _independent_parse_hex(
                vectors_dir / files["s_fp_int32"]["path"], files["s_fp_int32"]["shape"], 32, True
            )
            v = _independent_parse_hex(
                vectors_dir / files["v_int8"]["path"], files["v_int8"]["shape"], 8, True
            )
            g_m = _independent_parse_hex(
                vectors_dir / files["golden_m_int32"]["path"], files["golden_m_int32"]["shape"], 32, True
            )
            g_l = _independent_parse_hex(
                vectors_dir / files["golden_l_acc_int32"]["path"], files["golden_l_acc_int32"]["shape"], 32, True
            )
            g_oacc = _independent_parse_hex(
                vectors_dir / files["golden_o_acc_int40"]["path"], files["golden_o_acc_int40"]["shape"], 40, True
            )
            g_out = _independent_parse_hex(
                vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 32, True
            )
            st = run_unit_softmax_kernel(
                s_fp,
                v,
                exp_lut=exp_lut,
                tile_bc=case["tile_bc"],
                exp_frac_bits=case["exp_frac_bits"],
            )
            assert np.array_equal(st["m"], g_m)
            assert np.array_equal(st["l_acc"], g_l)
            assert np.array_equal(st["O_acc"], g_oacc)
            assert np.array_equal(st["O_fp"], g_out)

        elif ctype == "unit_requant":
            x = _independent_parse_hex(
                vectors_dir / files["in_int32"]["path"], files["in_int32"]["shape"], 32, True
            )
            g8 = _independent_parse_hex(
                vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 8, True
            )
            g32 = _independent_parse_hex(
                vectors_dir / files["golden_out_int32"]["path"], files["golden_out_int32"]["shape"], 32, True
            )
            dy8 = DyadicScale(**case["dyadic_int8"])
            dy32 = DyadicScale(**case["dyadic_int32"])
            assert np.array_equal(requantize_int32_to_int8(x, dy8), g8)
            assert np.array_equal(requantize_int32_to_int32(x, dy32), g32)

        elif ctype == "attention":
            q = _independent_parse_hex(
                vectors_dir / files["q_int8"]["path"], files["q_int8"]["shape"], 8, True
            )
            k = _independent_parse_hex(
                vectors_dir / files["k_int8"]["path"], files["k_int8"]["shape"], 8, True
            )
            v = _independent_parse_hex(
                vectors_dir / files["v_int8"]["path"], files["v_int8"]["shape"], 8, True
            )
            g_out = _independent_parse_hex(
                vectors_dir / files["golden_out"]["path"], files["golden_out"]["shape"], 8, True
            )
            g_m = _independent_parse_hex(
                vectors_dir / files["golden_m_int32"]["path"], files["golden_m_int32"]["shape"], 32, True
            )
            g_l = _independent_parse_hex(
                vectors_dir / files["golden_l_acc_int32"]["path"], files["golden_l_acc_int32"]["shape"], 32, True
            )
            g_oacc = _independent_parse_hex(
                vectors_dir / files["golden_o_acc_int40"]["path"], files["golden_o_acc_int40"]["shape"], 40, True
            )
            g_ofp = _independent_parse_hex(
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
            assert np.array_equal(o_int8, g_out), f"{name}: golden_out mismatch"
            assert np.array_equal(st["m"], g_m), f"{name}: golden_m mismatch"
            assert np.array_equal(st["l_acc"], g_l), f"{name}: golden_l_acc mismatch"
            assert np.array_equal(st["O_acc"], g_oacc), f"{name}: golden_o_acc mismatch"
            assert np.array_equal(st["O_fp"], g_ofp), f"{name}: golden_o_fp mismatch"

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
            assert int(np.max(np.abs(o_int8.astype(np.int32) - o_ref.astype(np.int32)))) <= 1
        else:
            pytest.fail(f"Unexpected case_type {ctype!r}")

    assert total_hex_files == 69
    n_cases, n_files = verify_round_trip(vectors_dir)
    assert n_cases == 10 and n_files == 69


def test_baseline_traffic_algebra_and_invariants() -> None:
    """Verify exact closed-form DRAM/SRAM byte traffic, AI, and Horowitz energy equations."""
    cfg = DEFAULT_CONFIG
    d = cfg.d_model
    h = cfg.n_heads
    b_r = cfg.tile_br
    e = HOROWITZ_45NM_ENERGY

    assert DEFAULT_CONTEXT_LENGTHS == (16, 32, 64, 128, 256, 512, 1024)
    assert cfg.tile_br == 64 and cfg.tile_bc == 8 and cfg.array_size == 8
    assert compute_sram_working_set_bytes(cfg, is_decode=True) == 856
    assert compute_sram_working_set_bytes(cfg, is_decode=False) == 22528
    assert compute_sram_working_set_bytes(cfg, is_decode=True) <= cfg.sram_bytes
    assert compute_sram_working_set_bytes(cfg, is_decode=False) <= cfg.sram_bytes

    all_metrics = sweep_context_lengths()
    assert len(all_metrics) == len(ALL_MODES) * len(DEFAULT_CONTEXT_LENGTHS) * len(ALL_SCHEMES)

    for m in all_metrics:
        t = m.context_len
        tokens = 1 if m.mode == "decode" else t

        if m.mode == "decode":
            expected_macs = 2 * t * d
            if m.scheme == "naive_fp16":
                expected_dram = 4 * d * (1 + t) + 8 * h * t
                expected_sram = 4 * d * (1 + t)
            elif m.scheme == "naive_int8":
                expected_dram = 2 * d * (1 + t) + 4 * h * t
                expected_sram = 2 * d * (1 + t)
            else:
                expected_dram = 2 * d * (1 + t)
                expected_sram = 2 * d * t + 12 * h * t
        else:
            expected_macs = 2 * t * t * d
            if m.scheme == "naive_fp16":
                expected_dram = 8 * t * d + 8 * h * t * t
                expected_sram = 8 * t * d
            elif m.scheme == "naive_int8":
                expected_dram = 4 * t * d + 4 * h * t * t
                expected_sram = 4 * t * d
            else:
                expected_dram = 2 * t * d * (1 + math.ceil(t / b_r))
                expected_sram = expected_dram + 12 * h * t * t

        assert m.macs_total == expected_macs
        assert m.ops_total == 2 * expected_macs
        assert m.dram_bytes_total == expected_dram
        assert m.sram_bytes_total == expected_sram
        assert m.dram_bytes_per_token == pytest.approx(expected_dram / tokens, rel=1e-12)
        assert m.sram_bytes_per_token == pytest.approx(expected_sram / tokens, rel=1e-12)
        assert m.arithmetic_intensity == pytest.approx(m.ops_total / expected_dram, rel=1e-12)

        e_mac_unit = e.mac_fp16_pj if m.scheme == "naive_fp16" else e.mac_int8_pj
        assert m.mac_energy_pj == pytest.approx(expected_macs * e_mac_unit, rel=1e-12)
        assert m.sram_energy_pj == pytest.approx(expected_sram * e.sram_pj_per_byte, rel=1e-12)
        assert m.dram_energy_pj == pytest.approx(expected_dram * e.dram_pj_per_byte, rel=1e-12)
        assert m.total_energy_pj == pytest.approx(
            m.mac_energy_pj + m.sram_energy_pj + m.dram_energy_pj, rel=1e-12
        )
        assert m.energy_per_token_pj == pytest.approx(m.total_energy_pj / tokens, rel=1e-12)

    # Check naive_fp16 > naive_int8 >= edgedecode_tiled_int8 across ALL T and BOTH modes
    for mode in ALL_MODES:
        for t in DEFAULT_CONTEXT_LENGTHS:
            fp16 = compute_attention_traffic(mode, "naive_fp16", t, cfg)
            nint8 = compute_attention_traffic(mode, "naive_int8", t, cfg)
            ed = compute_attention_traffic(mode, "edgedecode_tiled_int8", t, cfg)

            assert fp16.dram_bytes_per_token > nint8.dram_bytes_per_token >= ed.dram_bytes_per_token
            assert fp16.energy_per_token_pj > nint8.energy_per_token_pj >= ed.energy_per_token_pj
            assert ed.arithmetic_intensity >= nint8.arithmetic_intensity > fp16.arithmetic_intensity
            if mode == "decode":
                assert fp16.arithmetic_intensity < 1.0
                assert ed.arithmetic_intensity < 2.0

    # Asymptotic T=1024 decode & prefill checks
    ed_dec_1024 = compute_attention_traffic("decode", "edgedecode_tiled_int8", 1024, cfg)
    fp16_dec_1024 = compute_attention_traffic("decode", "naive_fp16", 1024, cfg)
    assert ed_dec_1024.dram_bytes_per_token == 131200.0
    assert fp16_dec_1024.dram_bytes_per_token == 278784.0
    assert ed_dec_1024.arithmetic_intensity == pytest.approx(1.99804878, rel=1e-6)
    assert fp16_dec_1024.dram_bytes_per_token / ed_dec_1024.dram_bytes_per_token > 2.12

    ed_pre_1024 = compute_attention_traffic("prefill", "edgedecode_tiled_int8", 1024, cfg)
    fp16_pre_1024 = compute_attention_traffic("prefill", "naive_fp16", 1024, cfg)
    assert ed_pre_1024.dram_bytes_per_token == 2176.0
    assert fp16_pre_1024.dram_bytes_per_token == 16896.0
    assert ed_pre_1024.arithmetic_intensity == pytest.approx(120.470588, rel=1e-6)

    table = format_traffic_table(all_metrics, cfg)
    assert "DECODE" in table and "PREFILL" in table and "EdgeDecode vs Naive FP16" in table


def test_single_source_of_truth_config_alignment() -> None:
    """Verify config.py, quantize.py, baseline_traffic.py, and manifest.json agree."""
    from dataclasses import asdict
    from model.quantize import DEFAULT_QUANT_SPEC

    assert DEFAULT_CONFIG.quant == DEFAULT_QUANT_SPEC
    assert DEFAULT_CONFIG.quant.exp_lut_input_frac_bits == 5
    assert DEFAULT_CONFIG.quant.exp_lut_min_delta == -8.0
    assert DEFAULT_CONFIG.quant.dyadic_shift_bits == 6

    assert DEFAULT_CONFIG.energy.mac_int8_pj == HOROWITZ_45NM_ENERGY.mac_int8_pj == 0.23
    assert DEFAULT_CONFIG.energy.mac_fp16_pj == HOROWITZ_45NM_ENERGY.mac_fp16_pj == 1.50
    assert DEFAULT_CONFIG.energy.sram_read_pj_per_byte == HOROWITZ_45NM_ENERGY.sram_pj_per_byte == 1.25
    assert DEFAULT_CONFIG.energy.dram_read_pj_per_byte == HOROWITZ_45NM_ENERGY.dram_pj_per_byte == 160.0

    manifest = json.loads((DEFAULT_VECTORS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["quant_spec"] == asdict(DEFAULT_CONFIG.quant)
