"""Cocotb verification suite for EdgeDecode top-level attention_top accelerator.

Drives CSR configuration, 2-cycle pipelined Read/Write DMA responders with
backpressure, and checks all 7 Phase 1 exported vector cases plus H=2
sequential multi-head execution and back-to-back runs without reset.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.export_vectors import decode_hex_file

VECTORS_DIR = ROOT / "model" / "vectors"
HEAD_DIM = 32


def _pack_8_int8(arr_slice: np.ndarray) -> int:
    """Pack 8 signed int8 elements little-endian into a 64-bit unsigned integer."""
    word = 0
    for idx in range(8):
        word |= (int(arr_slice[idx]) & 0xFF) << (8 * idx)
    return word


def _unpack_8_int8(word: int) -> list[int]:
    """Unpack a 64-bit DMA word into 8 signed Python integers in [-128, 127]."""
    out: list[int] = []
    for idx in range(8):
        b = (word >> (8 * idx)) & 0xFF
        out.append(b - 256 if b >= 128 else b)
    return out


class DmaResponder:
    """2-cycle pipelined DRAM responder with optional pseudo-random backpressure."""

    def __init__(
        self,
        dut: object,
        q_arr: np.ndarray,
        k_arr: np.ndarray,
        v_arr: np.ndarray,
        n_heads: int,
        t_q: int,
        t_k: int,
        backpressure: bool = False,
        seed: int = 0,
    ) -> None:
        self.dut = dut
        self.q_arr = q_arr.reshape(n_heads, t_q, HEAD_DIM)
        self.k_arr = k_arr.reshape(n_heads, t_k, HEAD_DIM)
        self.v_arr = v_arr.reshape(n_heads, t_k, HEAD_DIM)
        self.o_arr = np.zeros((n_heads, t_q, HEAD_DIM), dtype=np.int8)
        self.backpressure = backpressure
        self.rng = random.Random(seed)
        self.running = True

    async def run(self) -> None:
        prev_req_ready = 1
        prev_wr_ready = 1
        p1_valid = 0
        p1_data = 0
        cyc = 0
        self.dut.dma_rd_req_ready.value = prev_req_ready
        self.dut.dma_rd_valid.value = 0
        self.dut.dma_rd_data.value = 0
        self.dut.dma_wr_ready.value = prev_wr_ready

        while self.running:
            await RisingEdge(self.dut.clk)
            cyc += 1

            # Sample DUT handshakes using the pre-edge ready values seen at this RisingEdge
            req_v = int(self.dut.dma_rd_req_valid.value)
            wr_v = int(self.dut.dma_wr_valid.value)

            # Drive 2-cycle pipelined read response onto DUT inputs
            self.dut.dma_rd_valid.value = p1_valid
            self.dut.dma_rd_data.value = p1_data

            if req_v and prev_req_ready:
                tensor = int(self.dut.dma_rd_tensor.value)
                head = int(self.dut.dma_rd_head.value)
                row = int(self.dut.dma_rd_row.value)
                slc = int(self.dut.dma_rd_slice.value)
                col0 = slc * 8
                if tensor == 0:
                    p1_data = _pack_8_int8(self.q_arr[head, row, col0 : col0 + 8])
                elif tensor == 1:
                    p1_data = _pack_8_int8(self.k_arr[head, row, col0 : col0 + 8])
                else:
                    p1_data = _pack_8_int8(self.v_arr[head, row, col0 : col0 + 8])
                p1_valid = 1
            else:
                p1_valid = 0
                p1_data = 0

            # Capture Write DMA beat
            if wr_v and prev_wr_ready:
                head = int(self.dut.dma_wr_head.value)
                row = int(self.dut.dma_wr_row.value)
                slc = int(self.dut.dma_wr_slice.value)
                vals = _unpack_8_int8(int(self.dut.dma_wr_data.value))
                self.o_arr[head, row, slc * 8 : slc * 8 + 8] = np.asarray(vals, dtype=np.int8)

            next_req_ready = 1 if (not self.backpressure or (cyc % 5 != 0)) else 0
            next_wr_ready = 1 if (not self.backpressure or (cyc % 4 != 0)) else 0
            self.dut.dma_rd_req_ready.value = next_req_ready
            self.dut.dma_wr_ready.value = next_wr_ready
            prev_req_ready = next_req_ready
            prev_wr_ready = next_wr_ready


async def reset_dut(dut: object, cycles: int = 5) -> None:
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.cfg_n_heads.value = 1
    dut.cfg_seq_len_q.value = 1
    dut.cfg_seq_len_kv.value = 1
    dut.cfg_q_offset.value = 0
    dut.cfg_causal.value = 1
    dut.cfg_qk_m0.value = 0
    dut.cfg_qk_shift.value = 0
    dut.cfg_out_m0.value = 0
    dut.cfg_out_shift.value = 0
    dut.cfg_out_zp.value = 0
    dut.dma_rd_req_ready.value = 1
    dut.dma_rd_valid.value = 0
    dut.dma_rd_data.value = 0
    dut.dma_wr_ready.value = 1
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(cycles):
        await RisingEdge(dut.clk)


async def execute_attention_run(
    dut: object,
    q_arr: np.ndarray,
    k_arr: np.ndarray,
    v_arr: np.ndarray,
    golden: np.ndarray,
    n_heads: int,
    t_q: int,
    t_k: int,
    q_offset: int,
    causal: bool,
    qk_m0: int,
    qk_shift: int,
    out_m0: int,
    out_shift: int,
    out_zp: int = 0,
    backpressure: bool = True,
    seed: int = 0,
    timeout_cycles: int = 350_000,
) -> int:
    dma = DmaResponder(dut, q_arr, k_arr, v_arr, n_heads, t_q, t_k, backpressure=backpressure, seed=seed)
    dma_task = cocotb.start_soon(dma.run())

    dut.cfg_n_heads.value = n_heads
    dut.cfg_seq_len_q.value = t_q
    dut.cfg_seq_len_kv.value = t_k
    dut.cfg_q_offset.value = q_offset & 0xFFF
    dut.cfg_causal.value = int(causal)
    dut.cfg_qk_m0.value = qk_m0
    dut.cfg_qk_shift.value = qk_shift
    dut.cfg_out_m0.value = out_m0
    dut.cfg_out_shift.value = out_shift
    dut.cfg_out_zp.value = out_zp & 0xFF
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    cycles = 0
    while int(dut.done.value) == 0:
        await RisingEdge(dut.clk)
        cycles += 1
        assert cycles < timeout_cycles, (
            f"Timeout waiting for attention_top.done (cycles={cycles}, limit={timeout_cycles})"
        )

    await RisingEdge(dut.clk)
    dma.running = False
    await dma_task

    exp = golden.reshape(n_heads, t_q, HEAD_DIM)
    assert np.array_equal(dma.o_arr, exp), (
        f"RTL O_int8 mismatch: max diff={np.max(np.abs(dma.o_arr.astype(np.int32) - exp.astype(np.int32)))}"
    )
    return cycles


@cocotb.test()
async def test_phase1_exported_vectors_and_multihead(dut: object) -> None:
    """Run all 7 exported Phase 1 attention cases + H=2 sequential multi-head back-to-back."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset_dut(dut)

    manifest = json.loads((VECTORS_DIR / "manifest.json").read_text(encoding="utf-8"))
    case_specs = [
        ("decode_step", 40_000),
        ("prefill_causal", 350_000),
        ("corner_zeros", 40_000),
        ("corner_minmax", 200_000),
        ("corner_extreme_scores", 200_000),
        ("corner_masked_row", 80_000),
        ("corner_back_to_back_tiles", 250_000),
    ]

    for idx, (name, timeout_cyc) in enumerate(case_specs):
        case = manifest["cases"][name]
        files = case["files"]
        q = decode_hex_file(VECTORS_DIR / files["q_int8"]["path"], files["q_int8"]["shape"], 8, True)
        k = decode_hex_file(VECTORS_DIR / files["k_int8"]["path"], files["k_int8"]["shape"], 8, True)
        v = decode_hex_file(VECTORS_DIR / files["v_int8"]["path"], files["v_int8"]["shape"], 8, True)
        g = decode_hex_file(VECTORS_DIR / files["golden_out"]["path"], files["golden_out"]["shape"], 8, True)
        tq = q.shape[0]
        tk = k.shape[0]
        q_off = (tk - tq) if case["q_offset"] is None else int(case["q_offset"])

        cycles = await execute_attention_run(
            dut,
            q,
            k,
            v,
            g,
            n_heads=1,
            t_q=tq,
            t_k=tk,
            q_offset=q_off,
            causal=bool(case["causal"]),
            qk_m0=int(case["qk_dyadic"]["m0"]),
            qk_shift=int(case["qk_dyadic"]["shift"]),
            out_m0=int(case["out_dyadic"]["m0"]),
            out_shift=int(case["out_dyadic"]["shift"]),
            backpressure=(idx % 2 == 0),
            seed=idx,
            timeout_cycles=timeout_cyc,
        )
        dut._log.info(f"Case {name} PASSED in {cycles} cycles")

    # H=2 sequential multi-head back-to-back without reset (head 0=minmax, head 1=zeros)
    mm = manifest["cases"]["corner_minmax"]
    zr = manifest["cases"]["corner_zeros"]
    q_h2 = np.stack([
        decode_hex_file(VECTORS_DIR / mm["files"]["q_int8"]["path"], mm["files"]["q_int8"]["shape"], 8, True),
        decode_hex_file(VECTORS_DIR / zr["files"]["q_int8"]["path"], zr["files"]["q_int8"]["shape"], 8, True),
    ])
    k_h2 = np.stack([
        decode_hex_file(VECTORS_DIR / mm["files"]["k_int8"]["path"], mm["files"]["k_int8"]["shape"], 8, True),
        decode_hex_file(VECTORS_DIR / zr["files"]["k_int8"]["path"], zr["files"]["k_int8"]["shape"], 8, True),
    ])
    v_h2 = np.stack([
        decode_hex_file(VECTORS_DIR / mm["files"]["v_int8"]["path"], mm["files"]["v_int8"]["shape"], 8, True),
        decode_hex_file(VECTORS_DIR / zr["files"]["v_int8"]["path"], zr["files"]["v_int8"]["shape"], 8, True),
    ])
    g_h2 = np.stack([
        decode_hex_file(VECTORS_DIR / mm["files"]["golden_out"]["path"], mm["files"]["golden_out"]["shape"], 8, True),
        decode_hex_file(VECTORS_DIR / zr["files"]["golden_out"]["path"], zr["files"]["golden_out"]["shape"], 8, True),
    ])
    cyc_h2 = await execute_attention_run(
        dut,
        q_h2,
        k_h2,
        v_h2,
        g_h2,
        n_heads=2,
        t_q=8,
        t_k=16,
        q_offset=8,
        causal=True,
        qk_m0=int(mm["qk_dyadic"]["m0"]),
        qk_shift=int(mm["qk_dyadic"]["shift"]),
        out_m0=int(mm["out_dyadic"]["m0"]),
        out_shift=int(mm["out_dyadic"]["shift"]),
        backpressure=True,
        seed=99,
        timeout_cycles=200_000,
    )
    dut._log.info(f"H=2 sequential multi-head PASSED in {cyc_h2} cycles")
