"""Cocotb unit testbench for rtl/systolic_array.sv."""

from __future__ import annotations

from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, Timer

ARRAY_SIZE = 8
MODE_QKT = 0
MODE_PV_LO = 1
MODE_PV_HI = 2


def _to_signed(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    val &= mask
    sign_bit = 1 << (bits - 1)
    return val - (1 << bits) if (val & sign_bit) else val


def _read_hex(path: Path, bits: int, signed: bool) -> list[int]:
    vals: list[int] = []
    sign_bit = 1 << (bits - 1)
    modulus = 1 << bits
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        v = int(s, 16)
        if signed and (v & sign_bit):
            v -= modulus
        vals.append(v)
    return vals


def _pack_8b_vec(items: list[int]) -> int:
    packed = 0
    for idx, val in enumerate(items):
        packed |= (val & 0xFF) << (idx * 8)
    return packed


def _unpack_c_mat(c_mat_val: int) -> list[int]:
    out: list[int] = []
    for idx in range(ARRAY_SIZE * ARRAY_SIZE):
        raw = (c_mat_val >> (idx * 32)) & 0xFFFF_FFFF
        if raw & 0x8000_0000:
            raw -= 1 << 32
        out.append(raw)
    return out


async def _run_pass(
    dut,
    mode: int,
    clear_acc: int,
    a_steps: list[list[int]],
    b_steps: list[list[int]],
    bubble_steps: set[int] | None = None,
) -> list[int]:
    k_steps = len(a_steps)
    dut.mode.value = mode
    dut.clear_acc.value = clear_acc
    dut.k_len.value = k_steps
    dut.in_valid.value = 0
    dut.a_vec.value = 0
    dut.b_vec.value = 0
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    await Timer(1, units="ns")
    assert int(dut.in_ready.value) == 1

    bubbled: set[int] = set()
    step = 0
    while step < k_steps:
        if bubble_steps and (step in bubble_steps) and (step not in bubbled):
            bubbled.add(step)
            dut.in_valid.value = 0
            dut.a_vec.value = 0
            dut.b_vec.value = 0
            await RisingEdge(dut.clk)
        else:
            dut.in_valid.value = 1
            dut.a_vec.value = _pack_8b_vec(a_steps[step])
            dut.b_vec.value = _pack_8b_vec(b_steps[step])
            step += 1
            await RisingEdge(dut.clk)

    dut.in_valid.value = 0
    dut.a_vec.value = 0
    dut.b_vec.value = 0

    for _ in range(200):
        await Timer(1, units="ns")
        if int(dut.done.value) == 1:
            assert int(dut.busy.value) == 0
            return _unpack_c_mat(int(dut.c_mat_out.value))
        await RisingEdge(dut.clk)

    raise AssertionError("Timed out waiting for systolic_array.done")


@cocotb.test()
async def test_systolic_array_unit_mac_and_pv(dut) -> None:
    """Verify unit_mac single-pass, 4x8 K-slice folding, bubbles, and 2-pass PV."""
    repo_root = Path(__file__).resolve().parents[1]
    vec_dir = repo_root / "model" / "vectors" / "unit_mac"
    a_flat = _read_hex(vec_dir / "a_int8.hex", 8, signed=False)
    b_flat = _read_hex(vec_dir / "b_int8.hex", 8, signed=False)
    golden = _read_hex(vec_dir / "golden_out.hex", 32, signed=True)

    a_steps = [[a_flat[r * 32 + k] for r in range(ARRAY_SIZE)] for k in range(32)]
    b_steps = [[b_flat[c * 32 + k] for c in range(ARRAY_SIZE)] for k in range(32)]

    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.clear_acc.value = 0
    dut.mode.value = MODE_QKT
    dut.k_len.value = 0
    dut.in_valid.value = 0
    dut.a_vec.value = 0
    dut.b_vec.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1

    # 1. Single-pass unit_mac (8x32 * 32x8)
    got_single = await _run_pass(dut, MODE_QKT, 1, a_steps, b_steps)
    assert got_single == golden, "Single-pass unit_mac mismatch"

    # 2. 4x K-slice folding (k_len=8, clear_acc=0 on slices 1..3)
    got_kslice: list[int] = []
    for sl in range(4):
        got_kslice = await _run_pass(
            dut,
            MODE_QKT,
            1 if sl == 0 else 0,
            a_steps[sl * 8 : (sl + 1) * 8],
            b_steps[sl * 8 : (sl + 1) * 8],
        )
    assert got_kslice == golden, "4x8 K-slice folding mismatch"

    # 3. Mid-stream in_valid=0 bubbles
    got_bubble = await _run_pass(dut, MODE_QKT, 1, a_steps, b_steps, bubble_steps={3, 17})
    assert got_bubble == golden, "Bubble tolerance mismatch"

    # 4. Two-pass byte-sliced PV (MODE_PV_LO + MODE_PV_HI)
    p_mat = [
        [
            0x8000 if r == 0 else (0x000B if (r == 1 and c == 7) else ((r * 4096 + c * 513) & 0x7FFF))
            for c in range(ARRAY_SIZE)
        ]
        for r in range(ARRAY_SIZE)
    ]
    v_mat = [
        [
            -128 if c == 0 else _to_signed((r * 29 - c * 17) & 0xFF, 8)
            for c in range(ARRAY_SIZE)
        ]
        for r in range(ARRAY_SIZE)
    ]
    p_lo_steps = [[p_mat[r][k] & 0xFF for r in range(ARRAY_SIZE)] for k in range(ARRAY_SIZE)]
    p_hi_steps = [[(p_mat[r][k] >> 8) & 0xFF for r in range(ARRAY_SIZE)] for k in range(ARRAY_SIZE)]
    v_steps = [[v_mat[k][c] & 0xFF for c in range(ARRAY_SIZE)] for k in range(ARRAY_SIZE)]

    pv_lo = await _run_pass(dut, MODE_PV_LO, 1, p_lo_steps, v_steps)
    pv_hi = await _run_pass(dut, MODE_PV_HI, 1, p_hi_steps, v_steps)

    for r in range(ARRAY_SIZE):
        for c in range(ARRAY_SIZE):
            idx = r * ARRAY_SIZE + c
            got_pv = (pv_hi[idx] << 8) + pv_lo[idx]
            exp_pv = sum(p_mat[r][k] * v_mat[k][c] for k in range(ARRAY_SIZE))
            assert got_pv == exp_pv, f"2-pass PV mismatch at ({r},{c}): got={got_pv}, exp={exp_pv}"
