#!/usr/bin/env bash
set -uo pipefail

# Check required EDA tools and Python packages for EdgeDecode Linux flows.

printf '%-20s %-11s %s\n' "Tool / Package" "Status" "Version / Notes"
printf '%-20s %-11s %s\n' "--------------------" "-----------" "------------------------------"

check_cmd() {
    local name="$1"
    local version_cmd="$2"
    if command -v "${name}" >/dev/null 2>&1; then
        local ver
        ver="$(eval "${version_cmd}" 2>&1 | head -n 1 | tr -d '\r' || true)"
        if [[ -z "${ver}" ]]; then
            ver="$(command -v "${name}")"
        fi
        printf '%-20s %-11s %s\n' "${name}" "Available" "${ver}"
    else
        printf '%-20s %-11s %s\n' "${name}" "Missing" "-"
    fi
}

check_cmd "yosys"     "yosys -V"
check_cmd "sta"       "sta -version"
check_cmd "openlane"  "openlane help"
check_cmd "verilator" "verilator --version"
check_cmd "sv2v"      "sv2v --version"
check_cmd "iverilog"  "iverilog -V"
check_cmd "python3"   "python3 --version"

check_py_pkg() {
    local pkg="$1"
    if ! command -v python3 >/dev/null 2>&1; then
        printf '%-20s %-11s %s\n' "python:${pkg}" "Missing" "python3 not found"
        return 0
    fi
    local ver
    if ver="$(python3 -c "
import importlib, importlib.metadata
pkg = '${pkg}'
mod = importlib.import_module(pkg)
try:
    print(importlib.metadata.version(pkg))
except Exception:
    print(getattr(mod, '__version__', 'installed'))
" 2>/dev/null | head -n 1 | tr -d '\r')"; then
        printf '%-20s %-11s %s\n' "python:${pkg}" "Available" "${ver}"
    else
        printf '%-20s %-11s %s\n' "python:${pkg}" "Missing" "-"
    fi
}

check_py_pkg "numpy"
check_py_pkg "matplotlib"
check_py_pkg "pytest"
check_py_pkg "cocotb"

echo ""
echo "=== Sky130 PDK Environment ==="
if [[ -n "${SKY130_LIB:-}" ]]; then
    if [[ -f "${SKY130_LIB}" ]]; then
        printf '%-20s %-11s %s\n' "SKY130_LIB" "Available" "${SKY130_LIB}"
    else
        printf '%-20s %-11s %s\n' "SKY130_LIB" "Missing" "${SKY130_LIB} (file not found)"
    fi
else
    printf '%-20s %-11s %s\n' "SKY130_LIB" "Unset" "defaults searched by scripts"
fi

if [[ -n "${PDK_ROOT:-}" ]]; then
    if [[ -d "${PDK_ROOT}" ]]; then
        printf '%-20s %-11s %s\n' "PDK_ROOT" "Available" "${PDK_ROOT}"
    else
        printf '%-20s %-11s %s\n' "PDK_ROOT" "Missing" "${PDK_ROOT} (dir not found)"
    fi
else
    printf '%-20s %-11s %s\n' "PDK_ROOT" "Unset" "e.g. ~/.volare or /usr/share/pdk"
fi
