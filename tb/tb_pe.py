"""Cocotb unit testbench for rtl/pe.sv."""

from __future__ import annotations

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge, Timer


def _to_signed(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    val &= mask
    sign_bit = 1 << (bits - 1)
    return val - (1 << bits) if (val & sign_bit) else val


@cocotb.test()
async def test_pe_datapath_and_control(dut) -> None:
    """Verify reset, clear_acc, en hold, 1-cycle pass-through, and signed/unsigned MAC."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    dut.rst_n.value = 0
    dut.clear_acc.value = 0
    dut.en.value = 0
    dut.a_unsigned.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    await Timer(1, units="ns")

    assert int(dut.a_out.value) == 0
    assert _to_signed(int(dut.b_out.value), 8) == 0
    assert _to_signed(int(dut.acc_out.value), 32) == 0

    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1

    # Signed int8*int8 stream with 1-cycle pass-through check
    stream = [(0x80, -128), (0x7F, -128), (0x05, 11), (0xF6, 10)]
    sw_acc = 0
    dut.a_unsigned.value = 0
    dut.en.value = 1
    for a_raw, b_val in stream:
        dut.a_in.value = a_raw
        dut.b_in.value = b_val & 0xFF
        await RisingEdge(dut.clk)
        await Timer(1, units="ns")
        sw_acc = _to_signed(sw_acc + _to_signed(a_raw, 8) * b_val, 32)
        assert int(dut.a_out.value) == a_raw
        assert _to_signed(int(dut.b_out.value), 8) == b_val
        assert _to_signed(int(dut.acc_out.value), 32) == sw_acc

    # Hold state when en == 0 while inputs change
    dut.en.value = 0
    dut.a_in.value = 0x55
    dut.b_in.value = (-42) & 0xFF
    for _ in range(3):
        await RisingEdge(dut.clk)
        await Timer(1, units="ns")
        assert int(dut.a_out.value) == stream[-1][0]
        assert _to_signed(int(dut.b_out.value), 8) == stream[-1][1]
        assert _to_signed(int(dut.acc_out.value), 32) == sw_acc

    # Synchronous clear_acc
    dut.clear_acc.value = 1
    dut.en.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, units="ns")
    assert int(dut.a_out.value) == 0
    assert _to_signed(int(dut.b_out.value), 8) == 0
    assert _to_signed(int(dut.acc_out.value), 32) == 0

    # Unsigned mode (a_unsigned == 1)
    dut.clear_acc.value = 0
    dut.a_unsigned.value = 1
    for a_raw, b_val, exp_acc in [(0xFF, -128, -32640), (0x80, -128, -49024)]:
        dut.a_in.value = a_raw
        dut.b_in.value = b_val & 0xFF
        await RisingEdge(dut.clk)
        await Timer(1, units="ns")
        assert _to_signed(int(dut.acc_out.value), 32) == exp_acc

    # Async reset mid-operation
    dut.rst_n.value = 0
    await Timer(1, units="ns")
    assert int(dut.a_out.value) == 0
    assert _to_signed(int(dut.b_out.value), 8) == 0
    assert _to_signed(int(dut.acc_out.value), 32) == 0
