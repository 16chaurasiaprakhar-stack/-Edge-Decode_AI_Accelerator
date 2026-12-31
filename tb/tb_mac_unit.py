"""Cocotb unit testbench for rtl/mac_unit.sv."""

from __future__ import annotations

import random

import cocotb
from cocotb.triggers import Timer


def _to_signed(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    val &= mask
    sign_bit = 1 << (bits - 1)
    return val - (1 << bits) if (val & sign_bit) else val


@cocotb.test()
async def test_mac_unit_signed_unsigned_corners(dut) -> None:
    """Verify signed int8*int8 and unsigned uint8*int8 corners and acc_in extremes."""
    cases = [
        # (a_raw_8b, b_signed, a_unsigned, acc_in)
        (0x80, -128, 0, 0),
        (0x80, -128, 0, 0x7FFF_BFFF),
        (0x7F, -128, 0, -100000),
        (0x7F, 127, 0, 0),
        (0x00, -128, 0, -0x7FFF_FFFF),
        (0xFF, -128, 1, 0),
        (0x80, -128, 1, 0),
        (0xFF, 127, 1, 123456),
        (0x00, 127, 1, -524288),
    ]

    rng = random.Random(0x13572468)
    for idx in range(200):
        cases.append(
            (
                rng.randrange(0, 256),
                rng.randint(-128, 127),
                idx & 1,
                rng.randint(-(1 << 27), (1 << 27) - 1),
            )
        )

    for a_raw, b_val, a_uns, acc_in in cases:
        dut.a_in.value = a_raw & 0xFF
        dut.b_in.value = b_val & 0xFF
        dut.a_unsigned.value = a_uns
        dut.acc_in.value = acc_in & 0xFFFF_FFFF
        await Timer(1, units="ns")

        a_op = (a_raw & 0xFF) if a_uns else _to_signed(a_raw, 8)
        exp = _to_signed(acc_in + a_op * b_val, 32)
        got = _to_signed(int(dut.acc_out.value), 32)
        assert got == exp, (
            f"mac_unit mismatch a=0x{a_raw:02x} b={b_val} uns={a_uns} "
            f"acc_in={acc_in}: got={got}, exp={exp}"
        )
