#!/usr/bin/env bash
set -euo pipefail

# Run Yosys Sky130 synthesis on attention_top, capture yosys.log, and report
# any inferred latches. Supports automatic sv2v fallback if Yosys reports
# TOK_IMPORT when parsing SystemVerilog package imports in module headers.
#
# Environment variables:
#   SKY130_LIB  Path to sky130_fd_sc_hd__tt_025C_1v80.lib (optional if PDK_ROOT
#               or standard install paths are present).
#   PDK_ROOT    Sky130 PDK root directory containing sky130A/.
#   USE_SV2V    auto (default) | 1 (force sv2v) | 0 (disable sv2v fallback).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
YS_TEMPLATE="${SCRIPT_DIR}/synth_sky130.ys"
LOG_FILE="${SCRIPT_DIR}/yosys.log"
NETLIST_FILE="${SCRIPT_DIR}/attention_top_sky130.v"
SV2V_OUT="${SCRIPT_DIR}/attention_top_sv2v.v"
USE_SV2V="${USE_SV2V:-auto}"

RTL_FILES=(
    "rtl/pkg_params.sv"
    "rtl/mac_unit.sv"
    "rtl/pe.sv"
    "rtl/systolic_array.sv"
    "rtl/sram_buffer.sv"
    "rtl/requant.sv"
    "rtl/softmax_unit.sv"
    "rtl/tile_controller.sv"
    "rtl/attention_top.sv"
)

if ! command -v yosys >/dev/null 2>&1; then
    echo "ERROR: 'yosys' not found in PATH." >&2
    exit 1
fi

if [[ ! -f "${YS_TEMPLATE}" ]]; then
    echo "ERROR: Missing synthesis script: ${YS_TEMPLATE}" >&2
    exit 1
fi

# Resolve SKY130_LIB
resolve_sky130_lib() {
    if [[ -n "${SKY130_LIB:-}" ]]; then
        printf '%s\n' "${SKY130_LIB}"
        return 0
    fi
    local candidates=(
        "${PDK_ROOT:-}/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
        "${HOME}/.volare/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
        "/usr/share/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
        "/opt/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
    )
    local p
    for p in "${candidates[@]}"; do
        if [[ -n "${p}" && -f "${p}" ]]; then
            printf '%s\n' "${p}"
            return 0
        fi
    done
    return 1
}

if ! SKY130_LIB_RESOLVED="$(resolve_sky130_lib)"; then
    echo "ERROR: Could not locate sky130_fd_sc_hd__tt_025C_1v80.lib." >&2
    echo "Set SKY130_LIB=/path/to/sky130_fd_sc_hd__tt_025C_1v80.lib (or PDK_ROOT) and retry." >&2
    exit 1
fi

if [[ ! -f "${SKY130_LIB_RESOLVED}" ]]; then
    echo "ERROR: SKY130_LIB does not exist: ${SKY130_LIB_RESOLVED}" >&2
    exit 1
fi

if [[ "$(basename "${SKY130_LIB_RESOLVED}")" != *sky130_fd_sc_hd__tt_025C_1v80* ]]; then
    echo "ERROR: SKY130_LIB must point to sky130_fd_sc_hd__tt_025C_1v80.lib, got: ${SKY130_LIB_RESOLVED}" >&2
    exit 1
fi

TMP_YS="$(mktemp "${SCRIPT_DIR}/.synth_resolved.XXXXXX.ys")"
TMP_SV2V_YS="$(mktemp "${SCRIPT_DIR}/.synth_sv2v.XXXXXX.ys")"
cleanup() {
    rm -f "${TMP_YS}" "${TMP_SV2V_YS}"
}
trap cleanup EXIT

# Substitute $SKY130_LIB safely without sed delimiter issues
generate_ys() {
    local dst="$1"
    local use_sv2v_file="$2"
    local replaced_reads=0
    : > "${dst}"
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${use_sv2v_file}" == "1" && "${line}" =~ ^read_verilog[[:space:]]+-sv[[:space:]]+rtl/ ]]; then
            if [[ "${replaced_reads}" -eq 0 ]]; then
                printf 'read_verilog linux/yosys/attention_top_sv2v.v\n' >> "${dst}"
                replaced_reads=1
            fi
            continue
        fi
        printf '%s\n' "${line//\$SKY130_LIB/${SKY130_LIB_RESOLVED}}" >> "${dst}"
    done < "${YS_TEMPLATE}"
}

run_with_sv2v() {
    if ! command -v sv2v >/dev/null 2>&1; then
        echo "ERROR: 'sv2v' is required for SystemVerilog package-import fallback, but was not found in PATH." >&2
        echo "Install sv2v or upgrade Yosys to a build with TOK_IMPORT / slang support, then retry." >&2
        return 1
    fi
    echo ">>> Running sv2v on core RTL files -> linux/yosys/attention_top_sv2v.v"
    sv2v --write="${SV2V_OUT}" "${RTL_FILES[@]}"
    generate_ys "${TMP_SV2V_YS}" "1"
    echo ">>> Running Yosys on sv2v-converted netlist (log: linux/yosys/yosys.log)"
    yosys -s "${TMP_SV2V_YS}" 2>&1 | tee "${LOG_FILE}"
}

cd "${REPO_ROOT}"

echo ">>> Using SKY130_LIB: ${SKY130_LIB_RESOLVED}"

if [[ "${USE_SV2V}" == "1" ]]; then
    run_with_sv2v
else
    generate_ys "${TMP_YS}" "0"
    echo ">>> Running Yosys directly on linux/yosys/synth_sky130.ys (log: linux/yosys/yosys.log)"
    if ! yosys -s "${TMP_YS}" 2>&1 | tee "${LOG_FILE}"; then
        if [[ "${USE_SV2V}" == "auto" ]] && grep -q "TOK_IMPORT" "${LOG_FILE}"; then
            echo ""
            echo ">>> Detected Yosys TOK_IMPORT error on 'import pkg_params::*;'."
            echo ">>> Falling back to sv2v automatically..."
            echo ""
            run_with_sv2v
        else
            echo "ERROR: Yosys synthesis failed. Inspect ${LOG_FILE} for details." >&2
            exit 1
        fi
    fi
fi

# Parse final `stat` cell table and report latch count, $mem count, and cell prefixes
echo ""
echo "=== Post-Synthesis Checks (${LOG_FILE}) ==="

# 1. Inferred latch check (exclude benign Yosys/ABC header and skipped-cell lines)
LATCH_COUNT="$(grep -viE 'No latch inferred|Executing PROC_DLATCH|Scl_LibertyReadGenlib\(\) skipped' "${LOG_FILE}" | grep -ciE '\$dlatch|inferred latch|creating latch|sky130_fd_sc_hd__dl(x[a-z0-9_]*|rbp|rtp|clkp|rbn|rtn)|dlxtp|lpflow_inputisolatch' || true)"
echo "Inferred latch count: ${LATCH_COUNT}"
if [[ "${LATCH_COUNT}" -gt 0 ]]; then
    echo "ERROR: Non-zero inferred latches detected in ${LOG_FILE}!" >&2
    grep -niE '\$dlatch|inferred latch|creating latch|sky130_fd_sc_hd__dl(x[a-z0-9_]*|rbp|rtp|clkp|rbn|rtn)|dlxtp|lpflow_inputisolatch' "${LOG_FILE}" | grep -viE 'No latch inferred|Executing PROC_DLATCH|Scl_LibertyReadGenlib\(\) skipped' >&2 || true
    exit 1
fi

# 2. Extract final `stat` section for attention_top cell table
#    Supports both 2-column (`<count> <cell_name>`) and 3-column `stat -liberty`
#    (`<count> <area> <cell_name>`) rows.
STAT_CELLS="$(awk '
    /=== attention_top ===/ { in_top=1; in_cells=0; block=""; next }
    in_top && /^[[:space:]]+[0-9]+[[:space:]]+[^[:space:]]+[[:space:]]+cells[[:space:]]*$/ { in_cells=1; next }
    in_top && /Number of cells:/ { in_cells=1; next }
    in_top && in_cells && /^[[:space:]]+[0-9]+[[:space:]]+([0-9.eE+-]+[[:space:]]+)?[^[:space:]]+[[:space:]]*$/ {
        block = block $0 "\n"
        next
    }
    in_top && in_cells && (/Chip area/ || /^$/ || /^===/) {
        last_block = block
        in_cells=0
        if (/^===/) in_top=0
        next
    }
    END { printf "%s", last_block }
' "${LOG_FILE}")"

# Count $mem cells in final stat output (sum counts of any $mem* cell types)
MEM_COUNT="$(printf '%s\n' "${STAT_CELLS}" | awk '$NF ~ /^\$mem/ { sum += $1 } END { print sum + 0 }')"
echo "\$mem cell count (final stat): ${MEM_COUNT}"

if [[ -z "${STAT_CELLS}" ]]; then
    echo "ERROR: Could not parse cell table from final 'stat' output in ${LOG_FILE}." >&2
    exit 1
fi

# Fail if any cell name in final stat output does not start with sky130_fd_sc_hd__
NON_SKY130_CELLS="$(printf '%s\n' "${STAT_CELLS}" | awk '$NF !~ /^sky130_fd_sc_hd__/ { print $NF " (" $1 ")" }')"
if [[ -n "${NON_SKY130_CELLS}" ]]; then
    echo "ERROR: Found cell(s) in final 'stat' output not starting with 'sky130_fd_sc_hd__':" >&2
    printf '%s\n' "${NON_SKY130_CELLS}" | sed 's/^/  - /' >&2
    exit 1
fi
echo "Cell prefix check: all final stat cells start with sky130_fd_sc_hd__"

if [[ -f "${NETLIST_FILE}" ]]; then
    echo ""
    echo ">>> Wrote netlist: ${NETLIST_FILE}"
else
    echo ""
    echo "WARNING: Expected netlist not found: ${NETLIST_FILE}" >&2
    exit 1
fi
