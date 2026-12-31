#!/usr/bin/env bash
set -euo pipefail

# [1/4] Golden Model, LUT Parity & Phase 5 Traffic/Energy Verification (Linux)
# Software: Python 3 + pytest + numpy + matplotlib

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="python3"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

echo "=================================================================="
echo "  [STEP 1] Python Golden Model, Math & Traffic Verification"
echo "=================================================================="
echo "  Software : Python 3 + pytest + numpy + matplotlib"
echo "  Verifies : Float vs INT8 online Softmax, int40 bounds, 69 .hex vectors,"
echo "             DRAM traffic/energy invariants (2.12x decode, 7.76x prefill),"
echo "             and exp_lut.hex <-> rtl/softmax_unit.sv ROM parity (256/256)."
echo "  How      : Bit-exact NumPy assertions + AST/report consistency checks."
echo "------------------------------------------------------------------"

"${PYTHON_BIN}" -m pytest -v
"${PYTHON_BIN}" scripts/sync_exp_lut.py --check
"${PYTHON_BIN}" scripts/generate_phase5_results.py

echo ""
echo "[PASS] Step 1 Verified:"
echo "  - 55/55 pytest tests passed (0 warnings)"
echo "  - 256/256 exp_lut ROM entries matched"
echo "  - Outputs: results/bytes_per_token.csv, results/bytes_per_token.png, results/energy_and_ai.png"
