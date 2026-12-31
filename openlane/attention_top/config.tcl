# OpenLane 1.0.2 configuration for EdgeDecode attention_top (Sky130).
# Status: UNTESTED template prepared on Windows; not executed through OpenLane/Yosys.
#
# WARNING (SRAM): sram_buffer.sv infers synchronous 1R1W memories (~20,992 B /
# 167,936 bits across 11 instances). Sky130 Yosys will expand these into standard
# cell flip-flops, causing very large die area, congestion, and long runtimes.
# See openlane/README.md for smoke-run shrinking and OpenRAM macro options.

set ::env(DESIGN_NAME) "attention_top"

# Explicit dependency order (do not replace with unsorted glob).
set ::env(VERILOG_FILES) [list \
    "$::env(DESIGN_DIR)/src/pkg_params.sv" \
    "$::env(DESIGN_DIR)/src/mac_unit.sv" \
    "$::env(DESIGN_DIR)/src/pe.sv" \
    "$::env(DESIGN_DIR)/src/systolic_array.sv" \
    "$::env(DESIGN_DIR)/src/sram_buffer.sv" \
    "$::env(DESIGN_DIR)/src/requant.sv" \
    "$::env(DESIGN_DIR)/src/softmax_unit.sv" \
    "$::env(DESIGN_DIR)/src/tile_controller.sv" \
    "$::env(DESIGN_DIR)/src/attention_top.sv" \
]

# Clocking: 20.0 ns period (50 MHz)
set ::env(CLOCK_PORT) "clk"
set ::env(CLOCK_PERIOD) "20.0"
set ::env(BASE_SDC_FILE) "$::env(DESIGN_DIR)/constraints.sdc"

# Conservative floorplan & placement settings for routing headroom
set ::env(FP_CORE_UTIL) 25
set ::env(PL_TARGET_DENSITY) 0.35

# Explicit relative floorplan sizing is used by default (derived from FP_CORE_UTIL).
# If the design hits pin-density limits or you integrate OpenRAM SRAM macros,
# switch to absolute sizing and specify a DIE_AREA large enough for I/O pins and macros:
#   set ::env(FP_SIZING) "absolute"
#   set ::env(DIE_AREA) "0 0 2500 2500"
set ::env(FP_SIZING) "relative"

# Sky130 blackbox / Liberty reading note:
# OpenLane 1.0.2 sets SYNTH_READ_BLACKBOX_LIB to 0 by default so Yosys maps
# standard cells cleanly via ABC. Only enable it (1) when elaborating blackbox
# hard macros (such as OpenRAM Sky130 SRAMs) together with their LIB/LEF/GDS:
#   set ::env(SYNTH_READ_BLACKBOX_LIB) 1
#   set ::env(EXTRA_LEFS) [glob $::env(DESIGN_DIR)/macros/lef/*.lef]
#   set ::env(EXTRA_GDS_FILES) [glob $::env(DESIGN_DIR)/macros/gds/*.gds]
#   set ::env(EXTRA_LIBS) [glob $::env(DESIGN_DIR)/macros/lib/*.lib]

# SystemVerilog-2012 note (sv2v flattening):
# OpenLane 1.0.2 ships an older Yosys front-end that may reject SystemVerilog
# `import pkg_params::*;` (especially module-header imports in mac_unit.sv,
# pe.sv, systolic_array.sv, and tile_controller.sv), `typedef enum logic`, or
# `always_ff`/`always_comb`. If synthesis fails at read_verilog, pre-convert the
# 9 files into a single Verilog-2005 file with sv2v (outside rtl/) and point
# VERILOG_FILES at the flattened output:
#   sv2v \
#       src/pkg_params.sv src/mac_unit.sv src/pe.sv src/systolic_array.sv \
#       src/sram_buffer.sv src/requant.sv src/softmax_unit.sv \
#       src/tile_controller.sv src/attention_top.sv \
#       --top=attention_top > src/attention_top_sv2v.v
#   set ::env(VERILOG_FILES) [list "$::env(DESIGN_DIR)/src/attention_top_sv2v.v"]
