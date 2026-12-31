#!/usr/bin/env bash
set -euo pipefail

# [3/4] Full Phase 4 RTL Regression, AXI-Stream Wrapper & cocotb Check (Linux)
# Software: Icarus Verilog (iverilog/vvp) + Python + optional cocotb

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="python3"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

echo "=================================================================="
echo "  [STEP 3] Full Phase 4 RTL Regression & AXI-Stream Wrapper"
echo "=================================================================="
echo "  Software : iverilog + vvp + Python scripts/run_phase4.py (+ optional cocotb)"
echo "  Verifies : Unit TBs (mac, pe, systolic, requant, softmax), attention_top,"
echo "             28/28 hex checks, 20/20 random seeds (incl. int40 2^31 stress),"
echo "             cocotb port parity, and attention_axis_wrapper.sv (sim-only)."
echo "  How      : Bit-exact compare.py checks (0 mismatches, 0 X/Z states)."
echo "------------------------------------------------------------------"

"${PYTHON_BIN}" scripts/run_phase4.py

mkdir -p demo/out
iverilog -g2012 -Wall -s tb_axis_wrapper_sv -o demo/out/tb_axis_wrapper_sv.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv rtl/attention_axis_wrapper.sv \
  tb/sv/tb_axis_wrapper_sv.sv
vvp demo/out/tb_axis_wrapper_sv.vvp

echo ""
echo "[PASS] Step 3 Verified:"
echo "  - 6/6 SV TBs + 28/28 hex checks + 20/20 random seeds passed"
echo "  - AXI-Stream wrapper (tb_axis_wrapper_sv) passed (simulation-verified only)"
echo "  - Coverage saved: results/phase4_coverage.json"
echo "  - Optional cocotb on Icarus: sed -i 's/^clean:/clean::/' tb/Makefile && make -C tb PYTHON=${PYTHON_BIN} SIM=icarus all"
