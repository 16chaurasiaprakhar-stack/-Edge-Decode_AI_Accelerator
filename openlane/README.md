# EdgeDecode OpenLane 1.0.2 Preparation (`attention_top`)

> **Status: UNTESTED / NOT EXECUTED.**
> This directory was prepared on a Windows host without OpenLane, Yosys, OpenSTA, or the Sky130 PDK installed. Nothing in `openlane/` has been synthesized, placed, routed, or timing-analyzed. Do not treat these files as verified sign-off collateral.

Declared target: 50 MHz (20.0 ns). Estimated Fmax 61 MHz from OOC synthesis. 100 MHz is open future work.

## Contents

| Path | Description |
| --- | --- |
| `attention_top/config.tcl` | OpenLane 1.0.2 Tcl configuration (`attention_top`, 20.0 ns / 50 MHz, `FP_CORE_UTIL=25`, `PL_TARGET_DENSITY=0.35`, relative floorplan sizing) |
| `attention_top/constraints.sdc` | Base SDC constraints (20.0 ns `clk`, 2.0 ns I/O delays, `rst_n` false path, Sky130 uncertainty/transition/load defaults) |
| `attention_top/src/` | Verbatim byte-for-byte copies of the 9 core RTL files from `rtl/` (SHA256 matched; `rtl/` is untouched) |

Copied files in `attention_top/src/` (listed in `VERILOG_FILES` dependency order):

1. `pkg_params.sv`
2. `mac_unit.sv`
3. `pe.sv`
4. `systolic_array.sv`
5. `sram_buffer.sv`
6. `requant.sv`
7. `softmax_unit.sv`
8. `tile_controller.sv`
9. `attention_top.sv`

(`rtl/attention_axis_wrapper.sv` is intentionally excluded because it is the AXI-Stream FPGA/board wrapper, not the core `attention_top` ASIC boundary.)

Note on Softmax LUT: `softmax_unit.sv` already implements `exp_lut_lookup` as a pure combinational `case` table rather than `$readmemh`, so `model/vectors/exp_lut.hex` is not required for synthesis.

## Critical Caveat: Inferred SRAM Arrays (`sram_buffer.sv`)

`sram_buffer.sv` models synchronous 1-cycle simple dual-port (`1R1W`) memory using a behavioral unpacked array (`logic [DATA_WIDTH-1:0] mem [0:DEPTH-1]`).

- **Initial block caveat:** The `initial` zero-fill loop in `sram_buffer.sv` applies only to RTL simulation and FPGA BRAM bitstreams; it is ignored in ASIC flows (Sky130). Note that `attention_top.sv` already explicitly zeroes `BANK_ML` and `BANK_OACC` in hardware during `ST_LOAD_Q_BLOCK` (`lq_init_active`), while `Q`/`K`/`V`/`S`/`P` are written before being read.
- **Flip-flop expansion:** Because no Sky130 SRAM hard macros are instantiated yet, Yosys will synthesize all `sram_buffer` instances into standard-cell flip-flops plus large read/write mux trees. Across the 11 instances in `attention_top.sv`, this totals **20,992 bytes (167,936 memory bits)** before counting muxes, systolic PEs, control registers, or buffering:

  | Bank | Instances | Geometry | Total Bits | Total Bytes |
  | --- | --- | --- | --- | --- |
  | `u_bank_q` (`BANK_Q[0:1]`) | 2 | `256 x 64b` | 32,768 | 4,096 B |
  | `u_bank_k` (`BANK_K[0:1]`) | 2 | `32 x 64b` | 4,096 | 512 B |
  | `u_bank_v` (`BANK_V[0:1]`) | 2 | `32 x 64b` | 4,096 | 512 B |
  | `u_bank_s` (`BANK_S[0:1]`) | 2 | `64 x 256b` | 32,768 | 4,096 B |
  | `u_bank_p` (`BANK_P`) | 1 | `64 x 128b` | 8,192 | 1,024 B |
  | `u_bank_ml` (`BANK_ML`) | 1 | `64 x 64b` | 4,096 | 512 B |
  | `u_bank_oacc` (`BANK_OACC`) | 1 | `256 x 320b` | 81,920 | 10,240 B |
  | **Total** | **11** | — | **167,936** | **20,992 B** |

  Synthesizing ~168k flip-flops (plus 320-bit/256-bit mux trees) into Sky130 standard cells will produce a **very large die area**, **severe routing congestion**, and **long OpenLane runtimes** (potentially exhausting memory on modest machines).

### Recommended Options

- **(a) Smoke run with reduced depths / tile sizes:** For an initial end-to-end ASIC flow sanity check (synthesis, floorplan, CTS, PnR, DRC/LVS), create a temporary reduced-geometry configuration (e.g., smaller `TILE_BR`, `HEAD_DIM`, and correspondingly shrunk `BANK_Q`, `BANK_S`, `BANK_P`, `BANK_ML`, and `BANK_OACC` depths in a separate ASIC smoke branch/copy—do not alter the verified RTL without re-running simulation).
- **(b) Replace `sram_buffer.sv` with OpenRAM Sky130 SRAM macros:** For a realistic full-size tapeout/area estimate, swap the behavioral banks in `sram_buffer.sv` (or per-bank wrappers) with generated OpenRAM `sky130_sram_*` `1R1W` hard macros (banking wide memories such as the 256-bit `BANK_S` and 320-bit `BANK_OACC` across multiple macro slices), add their `EXTRA_LEFS`, `EXTRA_GDS_FILES`, and `EXTRA_LIBS` in `config.tcl`, enable `SYNTH_READ_BLACKBOX_LIB 1`, and switch to explicit `FP_SIZING "absolute"` with a macro placement config.

## SystemVerilog-2012 Compatibility Note (`sv2v`)

OpenLane 1.0.2's bundled Yosys front-end may reject SystemVerilog features used in these source files—particularly `import pkg_params::*;` (including module-header package imports in `mac_unit.sv`, `pe.sv`, `systolic_array.sv`, and `tile_controller.sv`), `typedef enum logic`, and `always_ff`/`always_comb`.

If OpenLane fails during synthesis (`read_verilog`), flatten the 9 copied source files into a single Verilog-2005 file using `sv2v` (inside `openlane/attention_top/src/`, leaving `rtl/` untouched) and update `VERILOG_FILES` in `config.tcl`:

```sh
cd openlane/attention_top
sv2v \
  src/pkg_params.sv src/mac_unit.sv src/pe.sv src/systolic_array.sv \
  src/sram_buffer.sv src/requant.sv src/softmax_unit.sv \
  src/tile_controller.sv src/attention_top.sv \
  --top=attention_top > src/attention_top_sv2v.v
```

Then set in `config.tcl`:

```tcl
set ::env(VERILOG_FILES) [list "$::env(DESIGN_DIR)/src/attention_top_sv2v.v"]
```

## Additional Floorplan Note

`attention_top` exposes wide external I/O (including two 64-bit DMA data buses plus control/CSR ports), which may require increasing `DIE_AREA` / switching to `FP_SIZING "absolute"` if the relative floorplan hits pin-placement density limits.
