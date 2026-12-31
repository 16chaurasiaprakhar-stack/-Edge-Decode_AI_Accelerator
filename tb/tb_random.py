"""Cocotb randomized regression suite with corner-case coverage tracking for attention_top."""

from __future__ import annotations

from pathlib import Path
import sys

import cocotb
from cocotb.clock import Clock
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attention_int8 import attention_int8_tiled_online
from model.config import DEFAULT_CONFIG
from model.quantize import (
    DEFAULT_QUANT_SPEC,
    build_exp_lut,
    compute_output_dyadic_scale,
    compute_qk_dyadic_scale,
)
from tb.tb_attention_top import HEAD_DIM, execute_attention_run, reset_dut


@cocotb.test()
async def test_randomized_attention_regression(dut: object) -> None:
    """Run 20+ randomized seeds across decode/prefill, causal/dense, H=1/2, and corners."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset_dut(dut)

    spec = DEFAULT_QUANT_SPEC
    max_shift = min((1 << spec.dyadic_shift_bits) - 1, 62)
    exp_lut = build_exp_lut(
        entries=spec.exp_lut_entries,
        input_frac_bits=spec.exp_lut_input_frac_bits,
        output_frac_bits=spec.exp_lut_output_frac_bits,
    )

    coverage: dict[str, int] = {
        "decode": 0,
        "prefill": 0,
        "causal": 0,
        "non_causal": 0,
        "non_divisible_tk": 0,
        "multi_head_h2": 0,
        "zeros": 0,
        "extreme_int8": 0,
        "backpressure": 0,
    }

    configs = [
        # (seed, n_heads, t_q, t_k, causal, q_offset, mode_tag)
        (100, 1, 1, 17, True, 16, "decode"),
        (101, 2, 1, 24, True, 23, "decode"),
        (102, 1, 1, 32, False, 0, "decode"),
        (103, 1, 9, 13, True, 4, "prefill"),
        (104, 2, 8, 16, True, 8, "prefill"),
        (105, 1, 12, 21, False, 0, "prefill"),
        (106, 1, 16, 16, True, 0, "prefill"),
        (107, 1, 5, 19, True, -1, "masked"),
        (108, 1, 8, 16, True, 8, "zeros"),
        (109, 1, 8, 24, True, 16, "extreme"),
        (110, 2, 11, 21, True, 10, "prefill"),
        (111, 1, 19, 25, True, 6, "prefill"),
        (112, 1, 1, 41, True, 40, "decode"),
        (113, 2, 1, 15, False, 0, "decode"),
        (114, 1, 14, 14, False, 0, "prefill"),
        (115, 1, 7, 29, True, 22, "prefill"),
        (116, 2, 6, 11, True, 5, "prefill"),
        (117, 1, 3, 23, True, 20, "extreme"),
        (118, 1, 15, 15, True, 0, "prefill"),
        (119, 2, 1, 33, True, 32, "decode"),
    ]

    for seed, n_heads, t_q, t_k, causal, q_offset, tag in configs:
        rng = np.random.default_rng(seed)
        if tag == "zeros":
            q = np.zeros((n_heads, t_q, HEAD_DIM), dtype=np.int8)
            k = np.zeros((n_heads, t_k, HEAD_DIM), dtype=np.int8)
            v = np.zeros((n_heads, t_k, HEAD_DIM), dtype=np.int8)
            coverage["zeros"] += 1
        elif tag == "extreme":
            q = rng.choice(np.array([-128, 127], dtype=np.int8), size=(n_heads, t_q, HEAD_DIM))
            k = rng.choice(np.array([-128, 127], dtype=np.int8), size=(n_heads, t_k, HEAD_DIM))
            v = rng.choice(np.array([-128, 127], dtype=np.int8), size=(n_heads, t_k, HEAD_DIM))
            coverage["extreme_int8"] += 1
        else:
            q = rng.integers(-128, 128, size=(n_heads, t_q, HEAD_DIM), dtype=np.int8)
            k = rng.integers(-128, 128, size=(n_heads, t_k, HEAD_DIM), dtype=np.int8)
            v = rng.integers(-128, 128, size=(n_heads, t_k, HEAD_DIM), dtype=np.int8)

        sq = float(rng.uniform(0.02, 0.06))
        sk = float(rng.uniform(0.02, 0.06))
        sv = float(rng.uniform(0.02, 0.06))
        qk_dy = compute_qk_dyadic_scale(sq, sk, HEAD_DIM, spec.exp_lut_input_frac_bits, spec.dyadic_m0_bits, max_shift)
        out_dy = compute_output_dyadic_scale(sv, sv, spec.exp_lut_output_frac_bits, spec.dyadic_m0_bits, max_shift)

        golden = attention_int8_tiled_online(
            q,
            k,
            v,
            qk_dyadic=qk_dy,
            out_dyadic=out_dy,
            exp_lut=exp_lut,
            tile_bc=DEFAULT_CONFIG.tile_bc,
            causal=causal,
            q_offset=q_offset,
            exp_frac_bits=spec.exp_lut_output_frac_bits,
        )

        use_bp = (seed % 2 == 0)
        est_cycles = n_heads * (
            t_q * 2100 + ((t_k + 7) // 8) * (((t_q + 7) // 8) * 500 + t_q * 70)
        )
        timeout_cyc = max(40_000, 10 * est_cycles)
        cycles = await execute_attention_run(
            dut,
            q,
            k,
            v,
            golden,
            n_heads=n_heads,
            t_q=t_q,
            t_k=t_k,
            q_offset=q_offset,
            causal=causal,
            qk_m0=qk_dy.m0,
            qk_shift=qk_dy.shift,
            out_m0=out_dy.m0,
            out_shift=out_dy.shift,
            backpressure=use_bp,
            seed=seed,
            timeout_cycles=timeout_cyc,
        )

        coverage["decode" if t_q == 1 else "prefill"] += 1
        coverage["causal" if causal else "non_causal"] += 1
        if t_k % DEFAULT_CONFIG.tile_bc != 0:
            coverage["non_divisible_tk"] += 1
        if n_heads == 2:
            coverage["multi_head_h2"] += 1
        if use_bp:
            coverage["backpressure"] += 1

        dut._log.info(f"Seed {seed} (H={n_heads}, Tq={t_q}, Tk={t_k}, causal={causal}) PASSED in {cycles} cyc")

    for key, val in coverage.items():
        assert val > 0, f"Coverage bucket {key!r} remained 0"
    dut._log.info(f"Randomized cocotb coverage summary: {coverage}")
