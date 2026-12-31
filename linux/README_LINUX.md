# EdgeDecode — Linux EDA Execution Guide

> **EXECUTION STATUS (Updated `2026-12-31`)**
>
> All Linux flows except OpenLane RTL-to-GDSII have been executed on a Linux environment (results archived in `linux/results/` and summarized in [`../docs/verification_status.md`](../docs/verification_status.md)):
> - **Executed & PASS:** `pytest` (`55/55`), `sv2v` equivalence (`10/10` SV TB cases, `28/28` hex), `cocotb` `SIM=icarus` (`6/6`) and `SIM=verilator` (`6/6`, post-bugfix with Verilator `5.052` after removing unused `INT8_MIN`/`INT8_MAX` localparams).
> - **Executed w/ caveats:** `Yosys 0.64+26` Sky130 synthesis (`764,597` cells, `8,397,343.72 um2`, `0` inferred latches from `proc` pass, `0` `$mem`; caveats: `-flatten -noabc`, `abc -fast`, `sv2v` netlist, SRAM mapped to FFs, `99` `check` warnings, no Sky130 timing claim).
> - **Not valid / Not executed (`N`):** `OpenSTA 3.1.0` ran to completion, but pre-layout unbuffered high-fanout timing is **invalid** (`N`). OpenLane `1.0.2` RTL-to-GDSII P&R/CTS/DRC/LVS has **not been executed** (`N`).
>
> Follow the steps below to reproduce the flow on your own Linux machine.

Declared target: 50 MHz (20.0 ns). Estimated Fmax 61 MHz from OOC synthesis. 100 MHz is open future work.

## Prerequisites & Transfer Note

If you copied this repository from Windows, make the shell scripts executable first (and strip CRLF line endings if a transfer tool added them):

```bash
chmod +x linux/check_env.sh linux/yosys/run_yosys.sh
# Optional, only if bash complains about '\r':
# sed -i 's/\r$//' linux/check_env.sh linux/yosys/run_yosys.sh
```

Run all commands below **from the repository root** (`EdgeDecode/`).

---

## Step 1: Environment & Install Check

```bash
bash linux/check_env.sh
```

This checks PATH availability and prints versions for `yosys`, `sta`, `openlane`, `verilator`, `sv2v`, `iverilog`, `python3`, Python packages (`numpy`, `matplotlib`, `pytest`, `cocotb`), and the `SKY130_LIB` / `PDK_ROOT` environment variables.

**Expected stdout shape:**

```text
Tool / Package       Status      Version / Notes
-------------------- ----------- ------------------------------
yosys                Available   Yosys 0.xx ...
sta                  Available   2.x.x ...
openlane             Available   1.0.2 ...
verilator            Available   Verilator 5.xxx ...
sv2v                 Available   sv2v v0.0.xx ...
iverilog             Available   Icarus Verilog version 12.x ...
python3              Available   Python 3.xx.x
python:numpy         Available   ...
python:matplotlib    Available   ...
python:pytest        Available   ...
python:cocotb        Available   ...

=== Sky130 PDK Environment ===
SKY130_LIB           Unset       defaults searched by scripts
PDK_ROOT             Available   /path/to/pdk
```

**What a good result looks like:**
- `yosys`, `sta`, `verilator`, `python3`, and `python:cocotb` all report `Available`.
- `sv2v` reports `Available` (strongly recommended as a fallback if your Yosys build rejects `import pkg_params::*;`).
- Either `SKY130_LIB` points directly to `sky130_fd_sc_hd__tt_025C_1v80.lib` (`Available`), or `PDK_ROOT` / `~/.volare` / `/usr/share/pdk` / `/opt/pdk` contains `sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib`.
- `openlane` is only required for the optional Step 5.

---

## Step 2: Yosys Sky130 Synthesis & Latch Check

If `SKY130_LIB` is not in one of the default search paths (`$PDK_ROOT`, `~/.volare`, `/usr/share/pdk`, `/opt/pdk`), export it first:

```bash
export SKY130_LIB=/path/to/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
bash linux/yosys/run_yosys.sh
```

`linux/yosys/run_yosys.sh` resolves `$SKY130_LIB`, executes `linux/yosys/synth_sky130.ys` (which reads the 9 core `rtl/*.sv` files, excludes optional `rtl/attention_axis_wrapper.sv`, runs `hierarchy -check -top attention_top`, `proc`, `synth -top attention_top`, `dfflibmap -liberty`, `abc -liberty`, `opt_clean -purge`, `stat -liberty`, `check`, and `write_verilog -noattr`), logs stdout/stderr to `linux/yosys/yosys.log`, and checks the log for latch keywords.

**Expected output files:**
- `linux/yosys/yosys.log` — full Yosys synthesis, `stat -liberty`, and `check` output.
- `linux/yosys/attention_top_sky130.v` — gate-level Sky130 HD netlist (`write_verilog -noattr`).
- `linux/yosys/attention_top_sv2v.v` — only created if the `sv2v` fallback runs.

**What a good result looks like:**
- Script exits `0` and prints `>>> Wrote netlist: .../linux/yosys/attention_top_sky130.v`.
- `=== Latch Check (linux/yosys/yosys.log) ===` reports `Inferred latch keyword matches (latch | $dlatch | LATCH): 0`. (Note: the script greps log text, so if a count `> 0` appears, inspect the printed matching lines and verify no `$dlatch` or Sky130 latch cells such as `dlxtp`/`dlclkp` exist in `stat` or the netlist.)
- Yosys `check` reports `Found and reported 0 problems.`
- `stat -liberty` prints cell counts and chip area summary.

**`sv2v` fallback for `unexpected TOK_IMPORT`:**
- `rtl/mac_unit.sv`, `rtl/pe.sv`, `rtl/systolic_array.sv`, and `rtl/tile_controller.sv` use `import pkg_params::*;` in their module headers. Older Yosys builds fail on this with `unexpected TOK_IMPORT`.
- `run_yosys.sh` defaults to `USE_SV2V=auto`: if direct `read_verilog -sv` fails and `yosys.log` contains `TOK_IMPORT`, it automatically converts the 9 core RTL files via `sv2v --write=linux/yosys/attention_top_sv2v.v` and re-runs Yosys on the converted Verilog file.
- You can also control this explicitly: `USE_SV2V=1 bash linux/yosys/run_yosys.sh` (force `sv2v`) or `USE_SV2V=0 bash linux/yosys/run_yosys.sh` (disable fallback).

**SRAM runtime/area warning:** `rtl/sram_buffer.sv` infers synchronous `1R1W` arrays (`20,992 B` / `167,936` bits total across 11 instances in `attention_top`). Without SRAM hard macros, Yosys maps all arrays to Sky130 flip-flops plus large mux trees, so expect high FF count, area, and synthesis runtime.

---

## Step 3: OpenSTA Static Timing Analysis

Using the Sky130 netlist from Step 2 and the `20.0 ns` (`50 MHz`) constraints in `linux/sta/attention_top.sdc`:

```bash
SKY130_LIB=/path/to/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib \
  sta -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log
```

(`SKY130_LIB` may be omitted if it is already exported or located under `$PDK_ROOT`, `~/.volare`, `/usr/share/pdk`, or `/opt/pdk`.)

**Expected output files / stdout:**
- OpenSTA writes directly to stdout (the `| tee linux/sta/opensta.log` above saves a copy optionally).
- Four report sections printed in order:
  1. `=== Worst Setup Path (report_checks -path_delay max) ===`
  2. `=== Worst Hold Path (report_checks -path_delay min) ===`
  3. `=== Total Negative Slack (report_tns) ===`
  4. `=== Worst Negative Slack (report_wns) ===`

**What a good result looks like:**
- Netlist links cleanly (`link_design attention_top`) with no unresolved cells or missing ports.
- `report_checks -path_delay max -digits 3` ends with `MET` (non-negative setup slack against `20.0 ns` clock).
- `report_checks -path_delay min -digits 3` ends with `MET` (non-negative hold slack).
- `tns 0.00` (or `>= 0`) and `wns 0.00` (or `>= 0`).
- If setup slack is negative at `20.0 ns`, record the reported `WNS`, `TNS`, and startpoint/endpoint (recall that Vivado 2025.2 Artix-7 OOC synthesis after `requant.sv` pipelining reported the critical path in `u_ctrl/lat_q_offset_reg[5]/C -> u_softmax/alpha_fp_reg[0]/D`).

---

## Step 4: Verilator + cocotb Simulation

Run from the repository root using `tb/Makefile` with `SIM=verilator`:

```bash
make -C tb SIM=verilator all
```

Or run individual targets:

```bash
make -C tb SIM=verilator test_mac
make -C tb SIM=verilator test_pe
make -C tb SIM=verilator test_systolic
make -C tb SIM=verilator test_softmax
make -C tb SIM=verilator test_top
make -C tb SIM=verilator test_random
```

### Exact `tb/Makefile` cocotb + Verilator rules (verbatim, lines 42–75)

```makefile
ifdef TOPLEVEL
VERILOG_SOURCES := $(RTL_SRCS)
export PYTHONPATH := $(ROOT_DIR):$(TB_DIR):$(PYTHONPATH)
ifeq ($(SIM),verilator)
EXTRA_ARGS += --Wall -Wno-DECLFILENAME --assert
endif
ifeq ($(SIM),icarus)
COMPILE_ARGS += -g2012 -Wall
endif
include $(shell cocotb-config --makefiles)/Makefile.sim
endif

.PHONY: all test_mac test_pe test_systolic test_softmax test_top test_random \
        sv_unit sv_top sv_random sv_all vivado_lint sync_check clean

all: test_mac test_pe test_systolic test_softmax test_top test_random

test_mac:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=mac_unit MODULE=tb_mac_unit SIM=$(SIM)

test_pe:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=pe MODULE=tb_pe SIM=$(SIM)

test_systolic:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=systolic_array MODULE=tb_systolic_array SIM=$(SIM)

test_softmax:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=softmax_unit MODULE=tb_softmax_unit SIM=$(SIM)

test_top:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=attention_top MODULE=tb_attention_top SIM=$(SIM)

test_random:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=attention_top MODULE=tb_random SIM=$(SIM)
```

### Verilator 5.x / `tb/Makefile` Notes (Updated `2026-12-31`)

All three items below were resolved in the `2026-12-31` bug-fix pass and verified live on Linux (`Verilator 5.052` + `cocotb 2.1.0`, `6/6` PASS):

1. **`clean:` vs `clean::` rule conflict:** Updated `tb/Makefile` to `clean::` for `cocotb 2.1.0` compatibility.
2. **`-Wno-UNUSEDPARAM` / `-Wno-UNUSEDSIGNAL` under `--Wall`:** Added to `EXTRA_ARGS` in `tb/Makefile` for `SIM=verilator`, with isolated per-target `SIM_BUILD` directories (`$(BUILD_DIR)/cocotb_*`).
3. **`INT8_MIN` / `INT8_MAX` collision with `<stdint.h>`:** Removed the unused `INT8_MIN` / `INT8_MAX` localparams from `rtl/pkg_params.sv` (`INT8_MIN_Q` / `INT8_MAX_Q` remain).

**What a good result looks like:**
- All 6 cocotb targets (`test_mac`, `test_pe`, `test_systolic`, `test_softmax`, `test_top`, `test_random`) compile cleanly with Verilator and finish with `PASS` / `0` failures in `tb/results.xml`.
- For reference, on Windows with `cocotb 2.1.0` + `iverilog 12.0` (`SIM=icarus`), all 6/6 testbenches pass (see `docs/verification_status.md`).

---

## Step 5 (Optional): OpenLane 1.0.2 Sky130 RTL-to-GDSII Run

Read [`../openlane/README.md`](../openlane/README.md) before running OpenLane.

```bash
flow.tcl -design openlane/attention_top -tag sky130_run1
```

(Exact invocation depends on your OpenLane 1.0.2 install—e.g. inside the OpenLane Docker container, mount the repo and point `-design` at `openlane/attention_top`.)

**SRAM-to-FF warning:** `openlane/attention_top/src/sram_buffer.sv` infers behavioral synchronous `1R1W` memory (`initial` zero-fill is ignored in ASIC; `BANK_ML`/`BANK_OACC` are hardware-zeroed in `attention_top.sv`). Across the 11 instances (**20,992 B / 167,936 bits**), Sky130 Yosys will expand them into flip-flops and large mux trees—expect very large die area, routing congestion, and long runtimes (or OOM on smaller machines). For a smoke run, see the reduced-geometry and OpenRAM options in [`../openlane/README.md`](../openlane/README.md).

**`sv2v` note:** If OpenLane 1.0.2's bundled Yosys fails on `import pkg_params::*;`, flatten `openlane/attention_top/src/*.sv` with `sv2v` as shown in [`../openlane/README.md`](../openlane/README.md) and update `VERILOG_FILES` in `openlane/attention_top/config.tcl`.

**Expected `runs/` artifacts** (under `openlane/attention_top/runs/sky130_run1/`):
- `reports/` — synthesis, floorplan, CTS, routing, timing (STA), DRC, and LVS summary reports.
- `results/final/gds/` — final GDSII layout (`attention_top.gds`).
- `logs/` — per-stage logs (`synthesis/`, `floorplan/`, `placement/`, `cts/`, `routing/`, `signoff/`).

---

## Quick File Map

| Path | Role |
| --- | --- |
| `linux/check_env.sh` | Step 1: Tool, Python package, and Sky130 PDK environment check |
| `linux/yosys/synth_sky130.ys` | Step 2: Yosys Sky130 synthesis script for `attention_top` |
| `linux/yosys/run_yosys.sh` | Step 2: Wrapper script (`SKY130_LIB` lookup, `sv2v` fallback, `yosys.log`, latch grep) |
| `linux/sta/attention_top.sdc` | Step 3: `20.0 ns` (`50 MHz`) SDC constraints |
| `linux/sta/run_opensta.tcl` | Step 3: OpenSTA setup/hold/TNS/WNS timing script |
| `tb/Makefile` | Step 4: cocotb + Verilator (`SIM=verilator`) testbench Makefile |
| `openlane/README.md` | Step 5: OpenLane 1.0.2 caveats (SRAM-to-FF, `sv2v`, floorplan notes) |
| `openlane/attention_top/config.tcl` | Step 5: OpenLane 1.0.2 configuration (`20.0 ns`, `FP_CORE_UTIL=25`) |
| `openlane/attention_top/constraints.sdc` | Step 5: OpenLane SDC constraints |
| `openlane/attention_top/src/` | Step 5: Verbatim copies of the 9 core `rtl/*.sv` files |
