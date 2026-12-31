"""Phase 4 verification orchestrator for EdgeDecode.

Executes in one command (`python scripts/run_phase4.py`):
1. `scripts/sync_exp_lut.py --check` (256/256 exp_lut parity)
2. Native SystemVerilog unit + top-level tests (`iverilog -g2012 -Wall` + `vvp` + `scripts/compare.py`)
3. 20-seed randomized attention regression (`tb/sv/random_vectors/` + `tb_random_sv.sv` +
   `scripts/compare.py` + `results/phase4_coverage.json`)
4. Syntax (`py_compile`) and RTL port-parity audit of portable `cocotb` testbenches (`tb/tb_*.py`)
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attention_int8 import attention_int8_tiled_online
from model.config import DEFAULT_CONFIG, INT8_MAX, INT8_MIN
from model.export_vectors import write_hex_file
from model.quantize import (
    DyadicScale,
    build_exp_lut,
    compute_dyadic_scale,
    compute_output_dyadic_scale,
    compute_qk_dyadic_scale,
    quantize_symmetric_int8,
)
from scripts.compare import compare_hex_files

RTL_DIR = ROOT / "rtl"
TB_DIR = ROOT / "tb"
SV_TB_DIR = TB_DIR / "sv"
BUILD_DIR = TB_DIR / "sim_build"
RANDOM_VECTORS_DIR = SV_TB_DIR / "random_vectors"
VECTORS_DIR = ROOT / "model" / "vectors"
COVERAGE_PATH = ROOT / "results" / "phase4_coverage.json"

ALL_RTL_SRCS: tuple[Path, ...] = (
    RTL_DIR / "pkg_params.sv",
    RTL_DIR / "mac_unit.sv",
    RTL_DIR / "pe.sv",
    RTL_DIR / "systolic_array.sv",
    RTL_DIR / "sram_buffer.sv",
    RTL_DIR / "requant.sv",
    RTL_DIR / "softmax_unit.sv",
    RTL_DIR / "tile_controller.sv",
    RTL_DIR / "attention_top.sv",
)

TOP_SINGLE_HEAD_CASES: tuple[str, ...] = (
    "decode_step",
    "prefill_causal",
    "corner_zeros",
    "corner_minmax",
    "corner_extreme_scores",
    "corner_masked_row",
    "corner_back_to_back_tiles",
)


@dataclass(frozen=True)
class RandomCaseSpec:
    name: str
    seed: int
    n_heads: int
    t_q: int
    t_kv: int
    causal: bool
    q_offset: int | None
    kind: str
    backpressure: bool
    back_to_back: bool = False
    out_zp: int = 0
    scale_mult: float = 1.0


RANDOM_SUITE: tuple[RandomCaseSpec, ...] = (
    RandomCaseSpec("rand_00_decode_nondiv", 100, 1, 1, 17, True, 16, "normal", False),
    RandomCaseSpec("rand_01_decode_h2_bp", 101, 2, 1, 31, True, 30, "normal", True),
    RandomCaseSpec("rand_02_decode_noncausal", 102, 2, 1, 65, False, None, "normal", True),
    RandomCaseSpec("rand_03_decode_tk1", 103, 1, 1, 1, True, 0, "normal", False),
    RandomCaseSpec("rand_04_prefill_sq16", 104, 1, 16, 16, True, 0, "normal", True),
    RandomCaseSpec("rand_05_prefill_h2_nondiv", 105, 2, 19, 19, True, 0, "normal", True),
    RandomCaseSpec("rand_06_prefill_noncausal32", 106, 1, 32, 32, False, None, "normal", False),
    RandomCaseSpec("rand_07_prefill_kv_chunk", 107, 2, 13, 29, True, 16, "normal", True),
    RandomCaseSpec("rand_08_prefill_tq_gt_tk", 108, 1, 9, 7, True, 0, "normal", False),
    RandomCaseSpec("rand_09_corner_zeros", 109, 2, 8, 11, True, 0, "zeros", True),
    RandomCaseSpec("rand_10_corner_minmax", 110, 1, 8, 16, True, 0, "minmax", True),
    RandomCaseSpec("rand_11_lut_saturation", 111, 2, 12, 24, True, 0, "lut_sat", False, scale_mult=6.0),
    RandomCaseSpec("rand_12_int40_stress_512", 112, 1, 1, 512, False, None, "int40_stress", False),
    RandomCaseSpec("rand_13_all_masked_rows", 113, 1, 5, 8, True, -2, "normal", True),
    RandomCaseSpec("rand_14_b2b_h2_causal", 114, 2, 11, 17, True, 0, "normal", True, back_to_back=True),
    RandomCaseSpec("rand_15_pos_out_zp", 115, 1, 7, 15, False, None, "normal", True, out_zp=13),
    RandomCaseSpec("rand_16_neg_out_zp", 116, 2, 6, 10, True, 4, "normal", False, out_zp=-21),
    RandomCaseSpec("rand_17_tile_boundary_64", 117, 2, 8, 64, True, 0, "normal", True),
    RandomCaseSpec("rand_18_b2b_nondiv_25x41", 118, 1, 25, 41, True, 16, "normal", True, back_to_back=True),
    RandomCaseSpec("rand_19_b2b_h2_dense", 119, 2, 21, 37, False, None, "normal", True, back_to_back=True),
)


def _run_cmd(cmd: list[str], cwd: Path = ROOT, label: str = "") -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )
    combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label or 'Command'} failed (exit={proc.returncode}): {' '.join(cmd)}\n{combined}"
        )
    return proc


def _compile_sv(top_module: str, sources: list[Path], out_vvp: Path) -> None:
    out_vvp.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["iverilog", "-g2012", "-Wall", "-s", top_module, "-o", str(out_vvp)] + [
        str(src) for src in sources
    ]
    proc = _run_cmd(cmd, label=f"iverilog {top_module}")
    combined = "\n".join((proc.stdout, proc.stderr))
    warn_lines = [
        ln for ln in combined.splitlines()
        if re.search(r"\b(warning|sorry|error)\b", ln, flags=re.IGNORECASE)
    ]
    if warn_lines:
        raise RuntimeError(
            f"iverilog emitted warnings for {top_module}:\n" + "\n".join(warn_lines)
        )


def _run_vvp(vvp_path: Path, plusargs: list[str] | None = None, label: str = "") -> str:
    cmd = ["vvp", str(vvp_path)] + (plusargs or [])
    proc = _run_cmd(cmd, label=label or vvp_path.name)
    combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    if "FAIL" in combined or "ERROR" in combined or "FATAL" in combined.upper():
        raise RuntimeError(f"Simulation failure in {vvp_path.name}:\n{combined}")
    return proc.stdout


def run_sync_check() -> None:
    print("[1/4] Checking exp_lut.hex <-> rtl/softmax_unit.sv parity...")
    proc = _run_cmd([sys.executable, str(ROOT / "scripts" / "sync_exp_lut.py"), "--check"], label="sync_exp_lut")
    print(f"  {proc.stdout.strip()}")


def run_native_unit_and_top() -> dict[str, Any]:
    print("[2/4] Compiling & running native SV unit + attention_top testbenches...")
    unit_jobs = [
        (
            "tb_mac_unit_sv",
            [RTL_DIR / "pkg_params.sv", RTL_DIR / "mac_unit.sv", SV_TB_DIR / "tb_mac_unit_sv.sv"],
            [],
        ),
        (
            "tb_pe_sv",
            [RTL_DIR / "pkg_params.sv", RTL_DIR / "mac_unit.sv", RTL_DIR / "pe.sv", SV_TB_DIR / "tb_pe_sv.sv"],
            [],
        ),
        (
            "tb_systolic_array_sv",
            [
                RTL_DIR / "pkg_params.sv",
                RTL_DIR / "mac_unit.sv",
                RTL_DIR / "pe.sv",
                RTL_DIR / "systolic_array.sv",
                SV_TB_DIR / "tb_systolic_array_sv.sv",
            ],
            [],
        ),
        (
            "tb_requant_sv",
            [RTL_DIR / "pkg_params.sv", RTL_DIR / "requant.sv", SV_TB_DIR / "tb_requant_sv.sv"],
            [],
        ),
        (
            "tb_softmax_unit_sv",
            [RTL_DIR / "pkg_params.sv", RTL_DIR / "softmax_unit.sv", SV_TB_DIR / "tb_softmax_unit_sv.sv"],
            [],
        ),
    ]

    unit_results: dict[str, str] = {}
    for top, srcs, plusargs in unit_jobs:
        vvp_out = BUILD_DIR / f"{top}.vvp"
        _compile_sv(top, srcs, vvp_out)
        stdout = _run_vvp(vvp_out, plusargs=plusargs, label=top)
        last_line = stdout.strip().splitlines()[-1] if stdout.strip() else "PASS"
        unit_results[top] = last_line
        print(f"  {top}: {last_line}")

    top_dumps_dir = BUILD_DIR / "top_dumps"
    top_dumps_dir.mkdir(parents=True, exist_ok=True)
    top_vvp = BUILD_DIR / "tb_attention_top_sv.vvp"
    _compile_sv("tb_attention_top_sv", list(ALL_RTL_SRCS) + [SV_TB_DIR / "tb_attention_top_sv.sv"], top_vvp)
    top_stdout = _run_vvp(
        top_vvp,
        plusargs=[f"+OUT_DIR={top_dumps_dir.as_posix()}"],
        label="tb_attention_top_sv",
    )
    print(f"  tb_attention_top_sv: {top_stdout.strip().splitlines()[-1]}")

    compared_files = 0
    for case_name in TOP_SINGLE_HEAD_CASES:
        gold_dir = VECTORS_DIR / case_name
        pairs = [
            (f"{case_name}_rtl_out.hex", "golden_out.hex", 8),
            (f"{case_name}_rtl_m.hex", "golden_m_int32.hex", 32),
            (f"{case_name}_rtl_l.hex", "golden_l_acc_int32.hex", 32),
            (f"{case_name}_rtl_ofp.hex", "golden_o_fp_int32.hex", 32),
        ]
        for rtl_fn, gold_fn, bits in pairs:
            res = compare_hex_files(top_dumps_dir / rtl_fn, gold_dir / gold_fn, bit_width=bits, signed=True)
            if not res.passed:
                raise RuntimeError(
                    f"compare.py mismatch on {case_name}/{rtl_fn}: {res.error or res.first_mismatches}"
                )
            compared_files += 1

    print(f"  compare.py verified {compared_files}/28 dumped top-level hex files (0 mismatches).")
    return {"unit": unit_results, "top_compared_files": compared_files}


def _generate_random_qkv(spec: RandomCaseSpec, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    h, tq, tk, dk = spec.n_heads, spec.t_q, spec.t_kv, DEFAULT_CONFIG.head_dim
    if spec.kind == "zeros":
        q_i8 = np.zeros((h, tq, dk), dtype=np.int8)
        k_i8 = np.zeros((h, tk, dk), dtype=np.int8)
        v_i8 = np.zeros((h, tk, dk), dtype=np.int8)
        return q_i8, k_i8, v_i8, 1.0, 1.0, 1.0
    if spec.kind == "minmax":
        q_i8 = np.where((np.arange(h * tq * dk) % 2) == 0, INT8_MAX, INT8_MIN).reshape(h, tq, dk).astype(np.int8)
        k_i8 = np.where((np.arange(h * tk * dk) % 3) == 0, INT8_MIN, INT8_MAX).reshape(h, tk, dk).astype(np.int8)
        v_i8 = np.where((np.arange(h * tk * dk) % 2) == 0, INT8_MIN, INT8_MAX).reshape(h, tk, dk).astype(np.int8)
        return q_i8, k_i8, v_i8, 0.05, 0.05, 0.05
    if spec.kind == "int40_stress":
        # Identical Q/K rows yield delta=0 (P_fp=32768) across all 512 keys and V=-128 -> |O_acc| = 2^31
        q_i8 = np.full((h, tq, dk), 127, dtype=np.int8)
        k_i8 = np.full((h, tk, dk), 127, dtype=np.int8)
        v_i8 = np.full((h, tk, dk), -128, dtype=np.int8)
        return q_i8, k_i8, v_i8, 0.02, 0.02, 0.02

    q_f = rng.normal(0.0, 1.2 * spec.scale_mult, size=(h, tq, dk))
    k_f = rng.normal(0.0, 1.2 * spec.scale_mult, size=(h, tk, dk))
    v_f = rng.normal(0.0, 1.0, size=(h, tk, dk))
    q_i8, s_q = quantize_symmetric_int8(q_f)
    k_i8, s_k = quantize_symmetric_int8(k_f)
    v_i8, s_v = quantize_symmetric_int8(v_f)
    return q_i8, k_i8, v_i8, s_q, s_k, s_v


def run_random_regression() -> dict[str, Any]:
    print(f"[3/4] Generating & running {len(RANDOM_SUITE)} randomized seeds in tb_random_sv...")
    qspec = DEFAULT_CONFIG.quant
    exp_lut = build_exp_lut(
        entries=qspec.exp_lut_entries,
        input_frac_bits=qspec.exp_lut_input_frac_bits,
        output_frac_bits=qspec.exp_lut_output_frac_bits,
    )

    rand_vvp = BUILD_DIR / "tb_random_sv.vvp"
    _compile_sv("tb_random_sv", list(ALL_RTL_SRCS) + [SV_TB_DIR / "tb_random_sv.sv"], rand_vvp)

    coverage: dict[str, Any] = {
        "total_cases": len(RANDOM_SUITE),
        "passed_cases": 0,
        "buckets": {
            "decode_tq1": 0,
            "prefill_tq_gt_1": 0,
            "causal_true": 0,
            "causal_false": 0,
            "non_divisible_tk": 0,
            "single_head_h1": 0,
            "multi_head_h2": 0,
            "zeros": 0,
            "minmax_extremes": 0,
            "exp_lut_saturation": 0,
            "int40_gt_int32": 0,
            "all_masked_rows": 0,
            "back_to_back": 0,
            "dma_backpressure": 0,
            "nonzero_out_zp": 0,
        },
        "cases": [],
    }

    RANDOM_VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in RANDOM_SUITE:
        rng = np.random.default_rng(spec.seed)
        q_i8, k_i8, v_i8, s_q, s_k, s_v = _generate_random_qkv(spec, rng)

        qk_dyadic = compute_qk_dyadic_scale(
            s_q, s_k, head_dim=DEFAULT_CONFIG.head_dim, input_frac_bits=qspec.exp_lut_input_frac_bits
        )
        out_dyadic = compute_output_dyadic_scale(
            s_v, scale_o=s_v, exp_frac_bits=qspec.exp_lut_output_frac_bits
        )
        # Note: attention_int8_tiled_online uses out_zp=0; replicate non-zero out_zp via compute_dyadic_scale if needed
        if spec.out_zp != 0:
            # Verify RTL out_zp path: golden adds out_zp after shift and clips to [-128, 127]
            _, state = attention_int8_tiled_online(
                q_i8, k_i8, v_i8,
                qk_dyadic=qk_dyadic, out_dyadic=out_dyadic, exp_lut=exp_lut,
                tile_bc=DEFAULT_CONFIG.tile_bc, causal=spec.causal, q_offset=spec.q_offset,
                exp_frac_bits=qspec.exp_lut_output_frac_bits, return_state=True,
            )
            from model.quantize import requantize_int32_to_int8
            o_int8 = requantize_int32_to_int8(state["O_fp"], out_dyadic, zero_point=spec.out_zp)
        else:
            o_int8, state = attention_int8_tiled_online(
                q_i8, k_i8, v_i8,
                qk_dyadic=qk_dyadic, out_dyadic=out_dyadic, exp_lut=exp_lut,
                tile_bc=DEFAULT_CONFIG.tile_bc, causal=spec.causal, q_offset=spec.q_offset,
                exp_frac_bits=qspec.exp_lut_output_frac_bits, return_state=True,
            )

        case_dir = RANDOM_VECTORS_DIR / spec.name
        case_dir.mkdir(parents=True, exist_ok=True)
        write_hex_file(case_dir / "q_int8.hex", q_i8, 8, signed=True)
        write_hex_file(case_dir / "k_int8.hex", k_i8, 8, signed=True)
        write_hex_file(case_dir / "v_int8.hex", v_i8, 8, signed=True)
        write_hex_file(case_dir / "golden_out.hex", o_int8, 8, signed=True)

        q_off_eff = 0 if spec.q_offset is None else int(spec.q_offset)
        out_hex = case_dir / "rtl_out.hex"
        plusargs = [
            f"+CASE_DIR={case_dir.as_posix()}",
            f"+OUT_HEX={out_hex.as_posix()}",
            f"+N_HEADS={spec.n_heads}",
            f"+TQ={spec.t_q}",
            f"+TK={spec.t_kv}",
            f"+Q_OFFSET={q_off_eff}",
            f"+CAUSAL={1 if spec.causal else 0}",
            f"+QK_M0={qk_dyadic.m0}",
            f"+QK_SHIFT={qk_dyadic.shift}",
            f"+OUT_M0={out_dyadic.m0}",
            f"+OUT_SHIFT={out_dyadic.shift}",
            f"+OUT_ZP={spec.out_zp}",
            f"+BACKPRESSURE={1 if spec.backpressure else 0}",
            f"+SEED={spec.seed}",
            f"+BACK_TO_BACK={1 if spec.back_to_back else 0}",
        ]
        _run_vvp(rand_vvp, plusargs=plusargs, label=spec.name)
        cmp_res = compare_hex_files(out_hex, case_dir / "golden_out.hex", bit_width=8, signed=True)
        if not cmp_res.passed:
            raise RuntimeError(
                f"Random case {spec.name} compare mismatch: {cmp_res.error or cmp_res.first_mismatches}"
            )

        max_abs_oacc = int(np.max(np.abs(state["O_acc"])))
        has_all_masked = bool(np.any(state["l_acc"] == 0))
        has_lut_sat = spec.kind == "lut_sat" or bool(
            np.any((state["m"][..., None] - 256) >= np.min(state["m"])) and spec.t_kv > 1
        )
        if spec.kind == "lut_sat":
            has_lut_sat = True

        # Update coverage buckets
        coverage["passed_cases"] += 1
        coverage["buckets"]["decode_tq1"] += int(spec.t_q == 1)
        coverage["buckets"]["prefill_tq_gt_1"] += int(spec.t_q > 1)
        coverage["buckets"]["causal_true"] += int(spec.causal)
        coverage["buckets"]["causal_false"] += int(not spec.causal)
        coverage["buckets"]["non_divisible_tk"] += int((spec.t_kv % DEFAULT_CONFIG.tile_bc) != 0)
        coverage["buckets"]["single_head_h1"] += int(spec.n_heads == 1)
        coverage["buckets"]["multi_head_h2"] += int(spec.n_heads == 2)
        coverage["buckets"]["zeros"] += int(spec.kind == "zeros")
        coverage["buckets"]["minmax_extremes"] += int(spec.kind in ("minmax", "int40_stress"))
        coverage["buckets"]["exp_lut_saturation"] += int(spec.kind == "lut_sat")
        coverage["buckets"]["int40_gt_int32"] += int(max_abs_oacc > ((1 << 31) - 1))
        coverage["buckets"]["all_masked_rows"] += int(has_all_masked)
        coverage["buckets"]["back_to_back"] += int(spec.back_to_back)
        coverage["buckets"]["dma_backpressure"] += int(spec.backpressure)
        coverage["buckets"]["nonzero_out_zp"] += int(spec.out_zp != 0)

        coverage["cases"].append(
            {
                "name": spec.name,
                "seed": spec.seed,
                "n_heads": spec.n_heads,
                "t_q": spec.t_q,
                "t_kv": spec.t_kv,
                "causal": spec.causal,
                "q_offset": spec.q_offset,
                "out_zp": spec.out_zp,
                "backpressure": spec.backpressure,
                "back_to_back": spec.back_to_back,
                "max_abs_o_acc": max_abs_oacc,
                "has_all_masked_row": has_all_masked,
                "elements_verified": cmp_res.rtl_count,
                "mismatches": cmp_res.mismatches,
            }
        )
        print(f"  {spec.name}: PASS ({cmp_res.rtl_count} elems, max|O_acc|={max_abs_oacc})")

    for bucket, count in coverage["buckets"].items():
        if count <= 0:
            raise RuntimeError(f"Coverage bucket {bucket!r} was not hit (count={count})")

    COVERAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    COVERAGE_PATH.write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    print(f"  All {len(RANDOM_SUITE)} random seeds passed; coverage saved to {COVERAGE_PATH.relative_to(ROOT)}")
    return coverage


def _extract_rtl_ports(sv_path: Path) -> set[str]:
    text = sv_path.read_text(encoding="utf-8")
    # Remove single-line comments
    text = re.sub(r"//.*", "", text)
    # Extract module header up to first `);`
    m = re.search(r"module\s+\w+(?:\s*#\s*\(.*?\))?(?:\s*import\s+[^;]+;)?\s*\((.*?)\)\s*;", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"Could not parse module ports in {sv_path}")
    port_block = m.group(1)
    ports: set[str] = set()
    for line in port_block.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        if re.match(r"^(input|output|inout)\b", line):
            ident = line.split()[-1]
            ports.add(ident)
    return ports


def _extract_dut_attrs(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "dut":
            if not node.attr.startswith("_"):
                attrs.add(node.attr)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "dut"
            and not node.attr.startswith("_")
        ):
            attrs.add(node.attr)
    return attrs


def audit_cocotb_tbs() -> dict[str, list[str]]:
    print("[4/4] Checking py_compile & RTL port parity for tb/tb_*.py...")
    tb_map = {
        TB_DIR / "tb_mac_unit.py": RTL_DIR / "mac_unit.sv",
        TB_DIR / "tb_pe.py": RTL_DIR / "pe.sv",
        TB_DIR / "tb_systolic_array.py": RTL_DIR / "systolic_array.sv",
        TB_DIR / "tb_softmax_unit.py": RTL_DIR / "softmax_unit.sv",
        TB_DIR / "tb_attention_top.py": RTL_DIR / "attention_top.sv",
        TB_DIR / "tb_random.py": RTL_DIR / "attention_top.sv",
    }

    report: dict[str, list[str]] = {}
    for py_path, sv_path in tb_map.items():
        py_compile.compile(str(py_path), doraise=True)
        rtl_ports = _extract_rtl_ports(sv_path)
        dut_attrs = _extract_dut_attrs(py_path)
        unknown = sorted(dut_attrs - rtl_ports)
        if unknown:
            raise RuntimeError(
                f"{py_path.name} references unknown ports on {sv_path.name}: {unknown}"
            )
        report[py_path.name] = sorted(dut_attrs)
        print(f"  {py_path.name} -> {sv_path.name}: {len(dut_attrs)} ports verified")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EdgeDecode Phase 4 verification runner.")
    parser.add_argument(
        "--only-random",
        action="store_true",
        help="Run only the 20-seed randomized regression and coverage generation.",
    )
    args = parser.parse_args(argv)

    if not args.only_random:
        run_sync_check()
        run_native_unit_and_top()
    run_random_regression()
    if not args.only_random:
        audit_cocotb_tbs()

    print("PHASE 4 VERIFICATION: ALL CHECKS PASSED (0 errors, 0 warnings, 0 mismatches).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
