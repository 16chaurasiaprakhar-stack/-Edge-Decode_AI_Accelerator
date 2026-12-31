#!/usr/bin/env bash
set -euo pipefail

# [4/4 Optional] Linux EDA Flow: Check Env -> sv2v -> Yosys Sky130 -> OpenSTA
# Software: sv2v + Yosys + OpenSTA (sta) + Sky130 PDK

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

echo "=================================================================="
echo "  [STEP 4] Linux EDA Flow (sv2v -> Yosys Sky130 -> OpenSTA)"
echo "=================================================================="
echo "  Software : sv2v + yosys + sta (OpenSTA) + sky130_fd_sc_hd__tt_025C_1v80.lib"
echo "  Verifies : Tool availability, sv2v netlist flattening, Sky130 cell/area"
echo "             synthesis & proc latch check, plus pre-layout OpenSTA check."
echo "  Note     : OpenSTA here runs on an UNBUFFERED pre-layout netlist (status N;"
echo "             no valid Sky130 timing result until buffered placement/CTS)."
echo "------------------------------------------------------------------"

bash linux/check_env.sh
bash linux/yosys/run_yosys.sh
sta -no_init -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log

echo ""
echo "[DONE] Step 4 Finished:"
echo "  - Yosys netlist : linux/yosys/attention_top_sky130.v"
echo "  - Yosys log     : linux/yosys/yosys.log (check stat & latch count)"
echo "  - OpenSTA log   : linux/sta/opensta.log (pre-layout unbuffered; N in ledger)"
