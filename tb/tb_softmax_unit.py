"""Cocotb verification testbench for rtl/softmax_unit.sv."""

from __future__ import annotations

from pathlib import Path
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.quantize import NEG_INF_INT32  # noqa: E402

VECTORS_DIR = REPO_ROOT / "model" / "vectors"


def _load_hex(path: Path, bit_width: int, signed: bool) -> list[int]:
    """Load newline-delimited hex values with optional two's-complement decoding."""
    vals: list[int] = []
    sign_bit = 1 << (bit_width - 1)
    modulus = 1 << bit_width
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        v = int(s, 16)
        if signed and (v & sign_bit):
            v -= modulus
        vals.append(v)
    return vals


def _to_signed(raw: int, bit_width: int) -> int:
    """Convert raw unsigned integer from cocotb signal value to signed Python int."""
    mask = (1 << bit_width) - 1
    v = raw & mask
    sign_bit = 1 << (bit_width - 1)
    return v - (1 << bit_width) if (v & sign_bit) else v


def _pack_lanes(vals: list[int], bit_width: int) -> int:
    """Pack lane values into a single 1D packed integer (lane 0 in LSBs)."""
    mask = (1 << bit_width) - 1
    packed = 0
    for idx, v in enumerate(vals):
        packed |= (int(v) & mask) << (idx * bit_width)
    return packed


def _unpack_lanes(packed: int, n_lanes: int, bit_width: int, signed: bool) -> list[int]:
    """Unpack 1D packed integer into a list of lane ints."""
    mask = (1 << bit_width) - 1
    out: list[int] = []
    for idx in range(n_lanes):
        raw = (packed >> (idx * bit_width)) & mask
        out.append(_to_signed(raw, bit_width) if signed else raw)
    return out


async def _reset_dut(dut) -> None:
    """Initialize inputs and assert synchronous-clean active-low reset."""
    dut.rst_n.value = 0
    dut.sm_start.value = 0
    dut.sm_valid_mask.value = 0
    dut.s_fp_flat.value = 0
    dut.m_old.value = NEG_INF_INT32 & 0xFFFFFFFF
    dut.l_old.value = 0
    dut.resc_start.value = 0
    dut.resc_alpha_fp.value = 0
    dut.o_acc_in_flat.value = 0
    dut.accum_start.value = 0
    dut.accum_o_in_flat.value = 0
    dut.accum_pv_in_flat.value = 0
    dut.div_start.value = 0
    dut.div_o_acc.value = 0
    dut.div_l_acc.value = 0

    for _ in range(3):
        await RisingEdge(dut.clk)
    assert int(dut.sm_done.value) == 0
    assert int(dut.resc_done.value) == 0
    assert int(dut.accum_done.value) == 0
    assert int(dut.div_done.value) == 0
    assert int(dut.div_busy.value) == 0
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def _run_sm_tile(
    dut,
    s_tile: list[int],
    m_old: int,
    l_old: int,
    valid_mask: int = 0xFF,
) -> tuple[int, int, list[int], int]:
    """Execute one 8-lane row Softmax update on softmax_unit."""
    dut.sm_valid_mask.value = valid_mask
    dut.s_fp_flat.value = _pack_lanes(s_tile, 32)
    dut.m_old.value = m_old & 0xFFFFFFFF
    dut.l_old.value = l_old & 0xFFFFFFFF
    dut.sm_start.value = 1
    await RisingEdge(dut.clk)
    dut.sm_start.value = 0

    while int(dut.sm_done.value) == 0:
        await RisingEdge(dut.clk)

    m_new = _to_signed(int(dut.m_new.value), 32)
    alpha_fp = int(dut.alpha_fp.value)
    p_tile = _unpack_lanes(int(dut.p_fp_flat.value), 8, 16, signed=False)
    l_new = _to_signed(int(dut.l_new.value), 32)
    return m_new, alpha_fp, p_tile, l_new


async def _run_div(dut, o_acc: int, l_acc: int) -> int:
    """Execute sequential final integer division on softmax_unit."""
    dut.div_o_acc.value = o_acc & ((1 << 40) - 1)
    dut.div_l_acc.value = l_acc & 0xFFFFFFFF
    dut.div_start.value = 1
    await RisingEdge(dut.clk)
    dut.div_start.value = 0

    while int(dut.div_done.value) == 0:
        await RisingEdge(dut.clk)
    return _to_signed(int(dut.div_o_fp.value), 32)


@cocotb.test()
async def test_exp_lut_and_saturation(dut) -> None:
    """Verify all 256 exp_lut entries and delta <= -256 / NEG_INF_INT32 masking."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await _reset_dut(dut)

    exp_lut = _load_hex(VECTORS_DIR / "exp_lut.hex", 16, signed=False)
    assert len(exp_lut) == 256

    for idx, expected in enumerate(exp_lut):
        s_vec = [-idx] + [NEG_INF_INT32] * 7
        _, _, p_tile, _ = await _run_sm_tile(dut, s_vec, m_old=0, l_old=0, valid_mask=0x01)
        assert p_tile[0] == expected, f"exp_lut[{idx}]: got {p_tile[0]}, expected {expected}"

    # delta <= -256 saturation
    s_sat = [0, -256, -1000] + [NEG_INF_INT32] * 5
    _, _, p_sat, l_sat = await _run_sm_tile(dut, s_sat, m_old=0, l_old=100, valid_mask=0x07)
    assert p_sat[0] == 32768 and p_sat[1] == 0 and p_sat[2] == 0
    assert l_sat == 100 + 32768

    # All-masked row
    m_msk, alpha_msk, p_msk, l_msk = await _run_sm_tile(
        dut, [NEG_INF_INT32] * 8, m_old=NEG_INF_INT32, l_old=0, valid_mask=0x00
    )
    assert m_msk == NEG_INF_INT32 and alpha_msk == 0 and l_msk == 0 and all(v == 0 for v in p_msk)


@cocotb.test()
async def test_unit_softmax_vectors_and_div_corners(dut) -> None:
    """Bit-exact check against model/vectors/unit_softmax/*.hex and divider edge cases."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await _reset_dut(dut)

    s_dir = VECTORS_DIR / "unit_softmax"
    s_fp = np.array(_load_hex(s_dir / "s_fp_int32.hex", 32, signed=True), dtype=np.int32).reshape(4, 16)
    v_int8 = np.array(_load_hex(s_dir / "v_int8.hex", 8, signed=True), dtype=np.int8).reshape(16, 32)
    gold_m = _load_hex(s_dir / "golden_m_int32.hex", 32, signed=True)
    gold_l = _load_hex(s_dir / "golden_l_acc_int32.hex", 32, signed=True)
    gold_o_acc = np.array(_load_hex(s_dir / "golden_o_acc_int40.hex", 40, signed=True), dtype=np.int64).reshape(4, 32)
    gold_o_fp = np.array(_load_hex(s_dir / "golden_out.hex", 32, signed=True), dtype=np.int32).reshape(4, 32)

    for r in range(4):
        m_cur = NEG_INF_INT32
        l_cur = 0
        o_cur = [0] * 32

        for t in range(2):
            c0 = t * 8
            m_cur, alpha_fp, p_tile, l_cur = await _run_sm_tile(
                dut, [int(x) for x in s_fp[r, c0 : c0 + 8]], m_old=m_cur, l_old=l_cur
            )

            p_arr = np.array(p_tile, dtype=np.int64)
            v_arr = v_int8[c0 : c0 + 8, :].astype(np.int64)
            pv_tile = [int(x) for x in (p_arr @ v_arr)]

            for blk in range(4):
                sl = slice(blk * 8, (blk + 1) * 8)
                dut.resc_alpha_fp.value = alpha_fp
                dut.o_acc_in_flat.value = _pack_lanes(o_cur[sl], 40)
                dut.resc_start.value = 1
                await RisingEdge(dut.clk)
                dut.resc_start.value = 0
                while int(dut.resc_done.value) == 0:
                    await RisingEdge(dut.clk)

                dut.accum_o_in_flat.value = int(dut.o_acc_resc_flat.value)
                dut.accum_pv_in_flat.value = _pack_lanes(pv_tile[sl], 40)
                dut.accum_start.value = 1
                await RisingEdge(dut.clk)
                dut.accum_start.value = 0
                while int(dut.accum_done.value) == 0:
                    await RisingEdge(dut.clk)

                o_cur[sl] = _unpack_lanes(int(dut.o_acc_accum_flat.value), 8, 40, signed=True)

        assert m_cur == gold_m[r]
        assert l_cur == gold_l[r]
        for d in range(32):
            assert o_cur[d] == int(gold_o_acc[r, d])
            o_fp_got = await _run_div(dut, o_cur[d], l_cur)
            assert o_fp_got == int(gold_o_fp[r, d])

    # T=1024 int40 division, l_acc <= 0 guard, and rounding ties
    assert await _run_div(dut, -4294967296, 33554432) == -4194304
    assert await _run_div(dut, 12345, 0) == 0
    assert await _run_div(dut, 12345, -5) == 0
    assert await _run_div(dut, 1, 3) == 10923
    assert await _run_div(dut, -1, 2) == -16384
    assert await _run_div(dut, 1, 2) == 16384
