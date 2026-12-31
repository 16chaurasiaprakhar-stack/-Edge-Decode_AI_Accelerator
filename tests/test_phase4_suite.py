"""Phase 4 verification suite checks for RTL/SV/cocotb testbenches, scripts, and coverage."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare import compare_hex_files, main as compare_main, parse_hex_file
from scripts.run_phase4 import (
    COVERAGE_PATH,
    RANDOM_SUITE,
    RANDOM_VECTORS_DIR,
    TOP_SINGLE_HEAD_CASES,
    VECTORS_DIR,
    _extract_dut_attrs,
    _extract_rtl_ports,
)
from scripts.sync_exp_lut import check_exp_lut_sync, load_exp_lut_hex


def test_sync_exp_lut_256_parity() -> None:
    """Verify rtl/softmax_unit.sv exp_lut_lookup matches model/vectors/exp_lut.hex 256/256."""
    expected = load_exp_lut_hex()
    assert len(expected) == 256
    assert expected[0] == 0x8000
    assert expected[255] == 0x000B
    mismatches = check_exp_lut_sync()
    assert mismatches == []


def test_compare_hex_files_pass_and_fail_paths(tmp_path: Path) -> None:
    """Verify scripts/compare.py pass, mismatch, count-error, X/Z, and CLI exit codes."""
    # 1. Signed 40-bit and 8-bit pass with comments and @addr markers
    gold40 = tmp_path / "gold40.hex"
    rtl40 = tmp_path / "rtl40.hex"
    gold40.write_text("0000000001\nFFFFFFFFFF\n8000000000\n", encoding="utf-8")
    rtl40.write_text("@0000\n0000000001 // pos\nFFFFFFFFFF # neg1\n8000000000\n", encoding="utf-8")

    arr40 = parse_hex_file(rtl40, bit_width=40, signed=True)
    assert list(arr40) == [1, -1, -(1 << 39)]
    res_ok = compare_hex_files(rtl40, gold40, bit_width=40, signed=True)
    assert res_ok.passed and res_ok.mismatches == 0 and res_ok.rtl_count == 3
    assert compare_main([str(rtl40), str(gold40), "--bits", "40", "--quiet"]) == 0

    # 2. Unsigned 16-bit pass
    gold16 = tmp_path / "gold16.hex"
    rtl16 = tmp_path / "rtl16.hex"
    gold16.write_text("8000\n000B\n", encoding="utf-8")
    rtl16.write_text("8000\n000B\n", encoding="utf-8")
    assert compare_main([str(rtl16), str(gold16), "--bits", "16", "--unsigned", "--quiet"]) == 0

    # 3. Value mismatch -> passed=False, exit 1
    bad8 = tmp_path / "bad8.hex"
    good8 = tmp_path / "good8.hex"
    good8.write_text("7F\n80\n00\n", encoding="utf-8")
    bad8.write_text("7F\n81\n00\n", encoding="utf-8")
    res_bad = compare_hex_files(bad8, good8, bit_width=8, signed=True)
    assert not res_bad.passed and res_bad.mismatches == 1
    assert res_bad.first_mismatches[0].index == 1
    assert res_bad.first_mismatches[0].rtl_val == -127
    assert res_bad.first_mismatches[0].golden_val == -128
    assert compare_main([str(bad8), str(good8), "--bits", "8"]) == 1

    # 4. X/Z rejection -> passed=False, exit 2
    xz8 = tmp_path / "xz8.hex"
    xz8.write_text("7F\nXX\n00\n", encoding="utf-8")
    res_xz = compare_hex_files(xz8, good8, bit_width=8, signed=True)
    assert not res_xz.passed and res_xz.error is not None and "X/Z" in res_xz.error
    assert compare_main([str(xz8), str(good8), "--bits", "8"]) == 2

    # 5. Count mismatch & missing file -> exit 2
    short8 = tmp_path / "short8.hex"
    short8.write_text("7F\n", encoding="utf-8")
    assert compare_main([str(short8), str(good8), "--bits", "8"]) == 2
    assert compare_main([str(tmp_path / "missing.hex"), str(good8), "--bits", "8"]) == 2


def test_cocotb_tbs_syntax_and_rtl_port_parity() -> None:
    """Verify all tb/tb_*.py compile cleanly and only access real ports on rtl/*.sv."""
    tb_dir = ROOT / "tb"
    rtl_dir = ROOT / "rtl"
    expected_map = {
        "tb_mac_unit.py": "mac_unit.sv",
        "tb_pe.py": "pe.sv",
        "tb_systolic_array.py": "systolic_array.sv",
        "tb_softmax_unit.py": "softmax_unit.sv",
        "tb_attention_top.py": "attention_top.sv",
        "tb_random.py": "attention_top.sv",
    }

    for py_name, sv_name in expected_map.items():
        py_path = tb_dir / py_name
        sv_path = rtl_dir / sv_name
        assert py_path.is_file(), f"Missing cocotb testbench {py_path}"
        assert sv_path.is_file(), f"Missing RTL file {sv_path}"

        py_compile.compile(str(py_path), doraise=True)
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

        rtl_ports = _extract_rtl_ports(sv_path)
        dut_attrs = _extract_dut_attrs(py_path)
        assert len(dut_attrs) > 0, f"{py_name} accesses no dut attributes"
        unknown = sorted(dut_attrs - rtl_ports)
        assert unknown == [], f"{py_name} references unknown ports on {sv_name}: {unknown}"


def test_sv_testbenches_makefile_and_dumped_outputs() -> None:
    """Verify native SV testbenches, Makefile targets, and dumped Phase 4 RTL hex outputs."""
    sv_dir = ROOT / "tb" / "sv"
    for fn in (
        "tb_mac_unit_sv.sv",
        "tb_pe_sv.sv",
        "tb_systolic_array_sv.sv",
        "tb_requant_sv.sv",
        "tb_softmax_unit_sv.sv",
        "tb_attention_top_sv.sv",
        "tb_random_sv.sv",
    ):
        assert (sv_dir / fn).is_file(), f"Missing SV testbench {fn}"

    makefile = (ROOT / "tb" / "Makefile").read_text(encoding="utf-8")
    for target in (
        "test_mac",
        "test_pe",
        "test_systolic",
        "test_softmax",
        "test_top",
        "test_random",
        "sv_unit",
        "sv_top",
        "sv_random",
        "sv_all",
        "vivado_lint",
        "sync_check",
    ):
        assert target in makefile, f"Missing target {target!r} in tb/Makefile"

    # Verify all 28 dumped attention_top hex files match Phase 1 goldens
    top_dumps_dir = ROOT / "tb" / "sim_build" / "top_dumps"
    assert top_dumps_dir.is_dir(), "Missing tb/sim_build/top_dumps (run scripts/run_phase4.py)"
    for case_name in TOP_SINGLE_HEAD_CASES:
        gold_dir = VECTORS_DIR / case_name
        for rtl_fn, gold_fn, bits in (
            (f"{case_name}_rtl_out.hex", "golden_out.hex", 8),
            (f"{case_name}_rtl_m.hex", "golden_m_int32.hex", 32),
            (f"{case_name}_rtl_l.hex", "golden_l_acc_int32.hex", 32),
            (f"{case_name}_rtl_ofp.hex", "golden_o_fp_int32.hex", 32),
        ):
            res = compare_hex_files(top_dumps_dir / rtl_fn, gold_dir / gold_fn, bit_width=bits, signed=True)
            assert res.passed, f"Mismatch on {case_name}/{rtl_fn}: {res.error or res.first_mismatches}"


def test_phase4_random_coverage_and_vectors() -> None:
    """Verify results/phase4_coverage.json invariants and all 20 randomized seed hex outputs."""
    assert COVERAGE_PATH.is_file(), f"Missing {COVERAGE_PATH}"
    cov = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))

    assert cov["total_cases"] == len(RANDOM_SUITE) == 20
    assert cov["passed_cases"] == 20
    assert len(cov["cases"]) == 20

    expected_buckets = {
        "decode_tq1",
        "prefill_tq_gt_1",
        "causal_true",
        "causal_false",
        "non_divisible_tk",
        "single_head_h1",
        "multi_head_h2",
        "zeros",
        "minmax_extremes",
        "exp_lut_saturation",
        "int40_gt_int32",
        "all_masked_rows",
        "back_to_back",
        "dma_backpressure",
        "nonzero_out_zp",
    }
    assert set(cov["buckets"].keys()) == expected_buckets
    for bname, bcount in cov["buckets"].items():
        assert bcount > 0, f"Coverage bucket {bname} is 0"

    has_int40_gt_int32 = False
    for case in cov["cases"]:
        assert case["mismatches"] == 0
        assert case["elements_verified"] > 0
        if case["max_abs_o_acc"] > ((1 << 31) - 1):
            has_int40_gt_int32 = True

        case_dir = RANDOM_VECTORS_DIR / case["name"]
        res = compare_hex_files(
            case_dir / "rtl_out.hex",
            case_dir / "golden_out.hex",
            bit_width=8,
            signed=True,
        )
        assert res.passed and res.rtl_count == case["elements_verified"]

    assert has_int40_gt_int32
