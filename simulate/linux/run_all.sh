#!/usr/bin/env bash
set -euo pipefail

# MASTER RUNNER (Linux): Runs all EdgeDecode verification & waveform scripts in order.
# Usage:
#   bash simulate/linux/run_all.sh            # Steps 1, 2, 3 (Python + Waveforms + Full RTL Regression)
#   bash simulate/linux/run_all.sh --quick    # Steps 1, 2 only (Python + Waveforms/PNGs)
#   bash simulate/linux/run_all.sh --with-eda # Also runs Step 4 (check_env + Yosys Sky130 + OpenSTA)
#   bash simulate/linux/run_all.sh --gtkwave  # Opens GTKWave GUI after Step 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUICK=0
WITH_EDA=0
OPEN_GTKWAVE=0

for arg in "$@"; do
  case "${arg}" in
    --quick)    QUICK=1 ;;
    --with-eda) WITH_EDA=1 ;;
    --gtkwave)  OPEN_GTKWAVE=1 ;;
    -h|--help)
      echo "Usage: bash simulate/linux/run_all.sh [--quick] [--with-eda] [--gtkwave]"
      exit 0
      ;;
    *) echo "Unknown option: ${arg}" >&2; exit 1 ;;
  esac
done

echo "##################################################################"
echo "  EdgeDecode Master Verification Runner (Linux)"
echo "##################################################################"

bash "${SCRIPT_DIR}/01_golden_model.sh"
if [[ "${OPEN_GTKWAVE}" -eq 1 ]]; then
  bash "${SCRIPT_DIR}/02_waveforms.sh" --gtkwave
else
  bash "${SCRIPT_DIR}/02_waveforms.sh"
fi

if [[ "${QUICK}" -eq 0 ]]; then
  bash "${SCRIPT_DIR}/03_full_rtl_regression.sh"
fi

if [[ "${WITH_EDA}" -eq 1 ]]; then
  bash "${SCRIPT_DIR}/04_eda_yosys_sta.sh"
fi

echo ""
echo "##################################################################"
echo "  MASTER SUMMARY (LINUX): ALL REQUESTED CHECKS FINISHED"
echo "##################################################################"
echo "  Verified :"
echo "    [Y] Step 1: Python golden model (55/55 pytest) + exp_lut (256/256) + Phase 5 CSV/PNGs"
echo "    [Y] Step 2: Live waveforms (demo/out/demo_*.vcd + demo/waveform_*.png)"
if [[ "${QUICK}" -eq 0 ]]; then
echo "    [Y] Step 3: Phase 4 SV regression (28/28 hex, 20/20 random seeds) + AXIS wrapper"
fi
if [[ "${WITH_EDA}" -eq 1 ]]; then
echo "    [~] Step 4: Yosys Sky130 (Y w/ caveats) + OpenSTA (ran, N = pre-layout unbuffered)"
fi
echo "  Scope Note: Simulation verified; OpenSTA pre-layout timing is N;"
echo "              OpenLane GDSII and FPGA board runs remain future work."
echo "##################################################################"
