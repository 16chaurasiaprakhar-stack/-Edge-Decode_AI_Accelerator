# EdgeDecode — Linux Run Sheet (Waveform to STA)

> **Purpose:** Step-by-step Linux command sheet covering everything possible on a Linux EDA machine from **waveform generation** through **Python golden tests, RTL simulation, `cocotb`, `sv2v` equivalence, Yosys Sky130 synthesis, and OpenSTA**.
>
> **Honest Status Note:**
> - **Green on Linux (`Y`):** `pytest` (`55/55`), `sync_exp_lut.py --check` (`256/256`), `run_phase4.py` (`28/28` hex checks + `20/20` random seeds), VCD waveforms + PNGs, `cocotb` (`SIM=icarus` after `clean::` fix), `sv2v` equivalence (`0` mismatches), `Yosys` Sky130 synthesis (`Y` with caveats).
> - **Not green / invalid (`N`):** `OpenSTA` runs to completion but produces **no valid timing result** (pre-layout, unbuffered high-fanout nets). `Verilator` fails C++ build (`INT8_MIN`/`INT8_MAX` macro collision with `<stdint.h>`). `OpenLane` / `OpenROAD` are **not** included here (see the saved buffered timing plan before running those).

---

## 0. One-Time Setup & Environment Check

Run everything from the repository root (`EdgeDecode/`):

```bash
cd /path/to/EdgeDecode

# Make shell scripts executable (and strip CRLF if copied from Windows)
chmod +x linux/check_env.sh linux/yosys/run_yosys.sh
# Only if bash complains about '\r':
# sed -i 's/\r$//' linux/check_env.sh linux/yosys/run_yosys.sh

# Check installed tools, Python packages, and Sky130 PDK paths
bash linux/check_env.sh
```

If `SKY130_LIB` is not auto-detected under `$PDK_ROOT`, `~/.volare`, `/usr/share/pdk`, or `/opt/pdk`, export it once for your shell session:

```bash
export SKY130_LIB=/path/to/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
```

---

## 1. Waveforms & GTKWave (`.vcd` → `.gtkw` / `.png`)

Generate the `decode_step` and `prefill_causal` VCD waveforms with Icarus Verilog, inspect them in GTKWave, or render headless PNGs:

```bash
mkdir -p demo/out

# 1A. Compile & run decode_step waveform TB (creates demo/out/demo_decode.vcd)
iverilog -g2012 -Wall -s tb_demo_decode -o demo/out/tb_demo_decode.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_decode.sv
vvp demo/out/tb_demo_decode.vvp

# 1B. Compile & run prefill_causal waveform TB (creates demo/out/demo_prefill.vcd)
iverilog -g2012 -Wall -s tb_demo_prefill -o demo/out/tb_demo_prefill.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_prefill.sv
vvp demo/out/tb_demo_prefill.vvp

# 1C. Render headless waveform PNGs (demo/waveform_decode.png & demo/waveform_prefill.png)
python3 demo/make_waveform_png.py

# 1D. Open interactively in GTKWave (requires X11 / desktop session)
gtkwave demo/out/demo_decode.vcd demo/edge_decode.gtkw &
gtkwave demo/out/demo_prefill.vcd demo/edge_prefill.gtkw &
```

**Expected output:** `PASS_DEMO decode_step ... errs=0` and `PASS_DEMO prefill_causal ... errs=0`. In `demo/waveform_decode.png`, `LOAD_KV` takes `81` cycles on tile `0` and drops to **`1` cycle** on tiles `1–3` due to ping-pong DMA overlap.

---

## 2. Python Golden Model, LUT Parity & Phase 5 Plots

```bash
# 2A. Full pytest suite (expect: 55 passed, 0 warnings)
python3 -m pytest -v

# 2B. Verify exp_lut.hex <-> rtl/softmax_unit.sv ROM parity (expect: 256/256 OK)
python3 scripts/sync_exp_lut.py --check

# 2C. Regenerate traffic/energy CSV & PNG plots (results/bytes_per_token.csv, *.png)
python3 scripts/generate_phase5_results.py
```

---

## 3. Native SystemVerilog Suite + 20-Seed Random Regression

```bash
# 3A. Full Phase 4 suite: exp_lut check + 6 native SV TBs + 28 hex checks + 20 random seeds + AST check
python3 scripts/run_phase4.py

# 3B. Optional: test AXI-Stream + CSR wrapper standalone (simulation-verified only)
mkdir -p tb/sim_build
iverilog -g2012 -Wall -s tb_axis_wrapper_sv -o tb/sim_build/tb_axis_wrapper_sv.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv rtl/attention_axis_wrapper.sv \
  tb/sv/tb_axis_wrapper_sv.sv
vvp tb/sim_build/tb_axis_wrapper_sv.vvp
```

**Expected output:** `PHASE 4 VERIFICATION: ALL CHECKS PASSED (0 errors, 0 warnings, 0 mismatches).`

---

## 4. `cocotb` Simulation (`SIM=icarus`)

> **Important:** Do **not** run `pytest tb/` (it collects `0` items). Use `make -C tb`.
> Also, GNU Make requires double-colon `clean::` when `cocotb` includes `Makefile.sim`.

```bash
# Fix clean: -> clean:: in tb/Makefile (safe one-time local fix if Makefile errors on clean)
sed -i 's/^clean:/clean::/' tb/Makefile

# Run all 6 cocotb testbenches on Icarus Verilog
make -C tb PYTHON=python3 SIM=icarus all

# Or run individually:
make -C tb PYTHON=python3 SIM=icarus test_mac
make -C tb PYTHON=python3 SIM=icarus test_pe
make -C tb PYTHON=python3 SIM=icarus test_systolic
make -C tb PYTHON=python3 SIM=icarus test_softmax
make -C tb PYTHON=python3 SIM=icarus test_top
make -C tb PYTHON=python3 SIM=icarus test_random
```

### Why `SIM=verilator` Fails Right Now (`N`)
```bash
# Lint check (reports 30 warnings)
verilator --lint-only --Wall -Wno-DECLFILENAME --top-module attention_top \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv

# Running cocotb SIM=verilator FAILS at C++ compile because INT8_MIN/INT8_MAX
# in rtl/pkg_params.sv collide with <stdint.h> macros in Verilator's C++ build:
# make -C tb PYTHON=python3 SIM=verilator all   # <- Expected to fail until renamed
```

---

## 5. `sv2v` Conversion & Verilog Equivalence Check

`rtl/mac_unit.sv`, `pe.sv`, `systolic_array.sv`, and `tile_controller.sv` use `import pkg_params::*;` in module headers, which Yosys rejects with `unexpected TOK_IMPORT`. Convert to plain Verilog-2005 with `sv2v` and prove equivalence against the golden `.hex` files:

```bash
# 5A. Flatten the 9 core RTL files into linux/yosys/attention_top_sv2v.v
sv2v \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv \
  --top=attention_top > linux/yosys/attention_top_sv2v.v

# 5B. Compile & simulate the sv2v netlist using the SV top testbench
mkdir -p /tmp/sv2v_sim
iverilog -g2012 -s tb_attention_top_sv -o /tmp/sv2v_sim/sv2v_top.vvp \
  linux/yosys/attention_top_sv2v.v tb/sv/tb_attention_top_sv.sv
vvp /tmp/sv2v_sim/sv2v_top.vvp

# 5C. Verify bit-exact equivalence (example: decode_step & prefill_causal)
python3 scripts/compare.py decode_step_rtl_out.hex model/vectors/decode_step/golden_out.hex --bits 8 --signed
python3 scripts/compare.py prefill_causal_rtl_out.hex model/vectors/prefill_causal/golden_out.hex --bits 8 --signed
```

*(Note: `tb_attention_top_sv.sv` writes `*_rtl_*.hex` in the current working directory; compare outputs match `linux/results/sv2v_compare.log` with `0` mismatches.)*

---

## 6. Yosys Sky130 Synthesis (`attention_top_sky130.v`)

```bash
# Uses linux/yosys/synth_sky130.ys (auto-falls back to sv2v on TOK_IMPORT)
bash linux/yosys/run_yosys.sh
```

**What this produces:**
- `linux/yosys/yosys.log` — full Yosys synthesis, `stat -liberty`, and `check` log.
- `linux/yosys/attention_top_sky130.v` — gate-level Sky130 HD netlist (~`106 MB`, gitignored).
- `linux/yosys/attention_top_sv2v.v` — `sv2v` intermediate Verilog-2005 file (`84,824 B`, tracked).

**Verified reference numbers (`Y` with caveats):**
- `764,489` cells, `8,397,044.68 um2` chip area, `167,936` `sky130_fd_sc_hd__edfxtp_1` flip-flops (`65.59%` sequential), `0` inferred latches (from `proc` pass), `221.82s` runtime.
- **Caveats:** Behavioral `sram_buffer.sv` is mapped to flip-flops (no OpenRAM macro), run used `-flatten -noabc`, `abc -fast`, and an `sv2v`-converted netlist, `check` prints `99` undriven-wire warnings (`5` checked and driven by Sky130 cells; `94` unchecked), and there is **no Sky130 timing claim**.

---

## 7. OpenSTA Static Timing Analysis (`50 MHz` / `20.0 ns` SDC)

```bash
# Runs OpenSTA on linux/yosys/attention_top_sky130.v with linux/sta/attention_top.sdc
sta -no_init -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log
```

**What to expect (and why OpenSTA status is `N`):**
- OpenSTA loads `sky130_fd_sc_hd__tt_025C_1v80.lib`, links `764,489` leaf cells, reads `linux/sta/attention_top.sdc` (`20.0 ns` clock, `2.0 ns` I/O delays, `rst_n` false path), and runs to completion.
- **However, the timing result is NOT valid (`N`):** Because the netlist is pre-layout and unbuffered, single gates drive tens of thousands of loads (`oacc_rd_addr[0]` fanout `40,961`, `rst_n_sync` fanout `18,571`), producing meaningless `WNS -70,080.45 ns` / `TNS -49,035,240.00 ns`. Valid Sky130 timing requires buffered placement/CTS (see saved plan `Option B` or `Option C`).

---

## 8. All-in-One Linux Script (`run_all_linux.sh` — Waveform → STA)

Save as `run_all_linux.sh` in the repo root and run `chmod +x run_all_linux.sh && ./run_all_linux.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

echo "=== [0/7] Environment Check ==="
bash linux/check_env.sh

echo "=== [1/7] Waveforms (VCD + PNG) ==="
mkdir -p demo/out
iverilog -g2012 -Wall -s tb_demo_decode -o demo/out/tb_demo_decode.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_decode.sv
vvp demo/out/tb_demo_decode.vvp

iverilog -g2012 -Wall -s tb_demo_prefill -o demo/out/tb_demo_prefill.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv demo/tb_demo_prefill.sv
vvp demo/out/tb_demo_prefill.vvp
python3 demo/make_waveform_png.py

echo "=== [2/7] Python Golden Model & LUT Parity ==="
python3 -m pytest -v
python3 scripts/sync_exp_lut.py --check
python3 scripts/generate_phase5_results.py

echo "=== [3/7] Native SV Suite + 20-Seed Random Regression ==="
python3 scripts/run_phase4.py

echo "=== [4/7] AXI-Stream Wrapper Simulation ==="
mkdir -p tb/sim_build
iverilog -g2012 -Wall -s tb_axis_wrapper_sv -o tb/sim_build/tb_axis_wrapper_sv.vvp \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv rtl/attention_axis_wrapper.sv \
  tb/sv/tb_axis_wrapper_sv.sv
vvp tb/sim_build/tb_axis_wrapper_sv.vvp

echo "=== [5/7] sv2v Conversion ==="
sv2v \
  rtl/pkg_params.sv rtl/mac_unit.sv rtl/pe.sv rtl/systolic_array.sv \
  rtl/sram_buffer.sv rtl/requant.sv rtl/softmax_unit.sv \
  rtl/tile_controller.sv rtl/attention_top.sv \
  --top=attention_top > linux/yosys/attention_top_sv2v.v

echo "=== [6/7] Yosys Sky130 Synthesis ==="
bash linux/yosys/run_yosys.sh

echo "=== [7/7] OpenSTA (Pre-layout Unbuffered Check) ==="
sta -no_init -exit linux/sta/run_opensta.tcl | tee linux/sta/opensta.log

echo "=== DONE: Waveform to STA complete (see OpenSTA caveat in Section 7) ==="
```

---

## 9. Quick Linux Troubleshooting Table

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `bash: $'\r': command not found` | Windows CRLF line endings | `sed -i 's/\r$//' linux/check_env.sh linux/yosys/run_yosys.sh` |
| `pytest tb/` → `collected 0 items` | `cocotb` TBs are not `pytest` tests | Use `make -C tb PYTHON=python3 SIM=icarus all` |
| `Makefile:105: target 'clean' has both : and ::` | `cocotb` `Makefile.sim` uses `clean::` | `sed -i 's/^clean:/clean::/' tb/Makefile` |
| `ERROR: unexpected TOK_IMPORT` in Yosys | Yosys lacks SV package header `import` | `run_yosys.sh` auto-runs `sv2v` (`USE_SV2V=auto`) |
| `Could not locate sky130_fd_sc_hd__tt_025C_1v80.lib` | PDK not in default search path | `export SKY130_LIB=/path/to/sky130_fd_sc_hd__tt_025C_1v80.lib` |
| `Verilator` fails C++ compile on `INT8_MIN` | Macro collision with `<stdint.h>` | Known open issue (`N`); requires renaming in `rtl/pkg_params.sv` |
| `OpenSTA` shows `-70,080 ns` WNS | Pre-layout netlist has no fanout buffers | Expected (`N`); valid timing requires buffered P&R (`Option B`/`C`/`D`) |
