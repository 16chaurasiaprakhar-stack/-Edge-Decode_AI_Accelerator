#!/usr/bin/env bash
set -euo pipefail

# [2/4] Live RTL Waveform Simulation & Snapshot Rendering (Linux)
# Software: Icarus Verilog (iverilog/vvp) + Python matplotlib (+ optional GTKWave)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

OPEN_GTKWAVE=0
for arg in "$@"; do
  case "${arg}" in
    --gtkwave) OPEN_GTKWAVE=1 ;;
    *) echo "Unknown option: ${arg}" >&2; exit 1 ;;
  esac
done

PYTHON_BIN="python3"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

echo "=================================================================="
echo "  [STEP 2] Live RTL Waveforms (decode_step & prefill_causal)"
echo "=================================================================="
echo "  Software : iverilog + vvp + Python matplotlib + GTKWave (optional)"
echo "  Verifies : Full 9-module attention_top RTL under DMA backpressure,"
echo "             ping-pong SRAM overlap (LOAD_KV 81 -> 1 cycle), and golden match."
echo "  How      : Self-checking SV testbenches compare RTL O_int8/m/l/O_fp vs .hex."
echo "------------------------------------------------------------------"

mkdir -p demo/out
RTL_SRCS=(
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv
  rtl/tile_controller.sv rtl/attention_top.sv
)

iverilog -g2012 -Wall -s tb_demo_decode -o demo/out/tb_demo_decode.vvp \
  "${RTL_SRCS[@]}" demo/tb_demo_decode.sv
vvp demo/out/tb_demo_decode.vvp

iverilog -g2012 -Wall -s tb_demo_prefill -o demo/out/tb_demo_prefill.vvp \
  "${RTL_SRCS[@]}" demo/tb_demo_prefill.sv
vvp demo/out/tb_demo_prefill.vvp

"${PYTHON_BIN}" demo/make_waveform_png.py

if [[ "${OPEN_GTKWAVE}" -eq 1 ]]; then
  if command -v gtkwave >/dev/null 2>&1; then
    gtkwave demo/out/demo_decode.vcd demo/edge_decode.gtkw &
  else
    echo "WARNING: gtkwave not found in PATH; view demo/waveform_decode.png instead." >&2
  fi
fi

echo ""
echo "[PASS] Step 2 Verified:"
echo "  - decode_step & prefill_causal passed with 0 errors"
echo "  - VCDs: demo/out/demo_decode.vcd, demo/out/demo_prefill.vcd"
echo "  - PNGs: demo/waveform_decode.png, demo/waveform_prefill.png"
