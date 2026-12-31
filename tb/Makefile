# EdgeDecode Phase 4 Verification Makefile
# Supports cocotb (SIM=verilator | icarus) on Linux/CI and native SystemVerilog
# simulation (iverilog -g2012 -Wall + vvp) and Vivado xvlog lint on Windows/Linux.

TB_DIR      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
ROOT_DIR    := $(abspath $(TB_DIR)/..)
RTL_DIR     := $(ROOT_DIR)/rtl
SV_TB_DIR   := $(TB_DIR)/sv
SCRIPTS_DIR := $(ROOT_DIR)/scripts
BUILD_DIR   := $(TB_DIR)/sim_build

PYTHON      ?= python
IVERILOG    ?= iverilog
VVP         ?= vvp
XVLOG       ?= xvlog
SIM         ?= verilator
TOPLEVEL_LANG ?= verilog

RTL_SRCS := \
	$(RTL_DIR)/pkg_params.sv \
	$(RTL_DIR)/mac_unit.sv \
	$(RTL_DIR)/pe.sv \
	$(RTL_DIR)/systolic_array.sv \
	$(RTL_DIR)/sram_buffer.sv \
	$(RTL_DIR)/requant.sv \
	$(RTL_DIR)/softmax_unit.sv \
	$(RTL_DIR)/tile_controller.sv \
	$(RTL_DIR)/attention_top.sv

SV_TB_SRCS := \
	$(SV_TB_DIR)/tb_mac_unit_sv.sv \
	$(SV_TB_DIR)/tb_pe_sv.sv \
	$(SV_TB_DIR)/tb_systolic_array_sv.sv \
	$(SV_TB_DIR)/tb_requant_sv.sv \
	$(SV_TB_DIR)/tb_softmax_unit_sv.sv \
	$(SV_TB_DIR)/tb_attention_top_sv.sv \
	$(SV_TB_DIR)/tb_random_sv.sv

# ---------------------------------------------------------------------------
# cocotb runner (invoked recursively with TOPLEVEL & MODULE set)
# ---------------------------------------------------------------------------
ifdef TOPLEVEL
VERILOG_SOURCES := $(RTL_SRCS)
export PYTHONPATH := $(ROOT_DIR):$(TB_DIR):$(PYTHONPATH)
ifeq ($(SIM),verilator)
EXTRA_ARGS += --Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --assert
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
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=mac_unit MODULE=tb_mac_unit SIM=$(SIM) SIM_BUILD="$(BUILD_DIR)/cocotb_mac_unit"

test_pe:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=pe MODULE=tb_pe SIM=$(SIM) SIM_BUILD="$(BUILD_DIR)/cocotb_pe"

test_systolic:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=systolic_array MODULE=tb_systolic_array SIM=$(SIM) SIM_BUILD="$(BUILD_DIR)/cocotb_systolic_array"

test_softmax:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=softmax_unit MODULE=tb_softmax_unit SIM=$(SIM) SIM_BUILD="$(BUILD_DIR)/cocotb_softmax_unit"

test_top:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=attention_top MODULE=tb_attention_top SIM=$(SIM) SIM_BUILD="$(BUILD_DIR)/cocotb_attention_top"

test_random:
	$(MAKE) -f $(lastword $(MAKEFILE_LIST)) sim TOPLEVEL=attention_top MODULE=tb_random SIM=$(SIM) SIM_BUILD="$(BUILD_DIR)/cocotb_random"

# ---------------------------------------------------------------------------
# Native SystemVerilog targets (iverilog -g2012 -Wall + vvp)
# ---------------------------------------------------------------------------
sync_check:
	cd "$(ROOT_DIR)" && $(PYTHON) "$(SCRIPTS_DIR)/sync_exp_lut.py" --check

$(BUILD_DIR):
	mkdir -p "$(BUILD_DIR)"

sv_unit: $(BUILD_DIR) sync_check
	cd "$(ROOT_DIR)" && $(IVERILOG) -g2012 -Wall -s tb_mac_unit_sv -o "$(BUILD_DIR)/tb_mac_unit_sv.vvp" $(RTL_DIR)/pkg_params.sv $(RTL_DIR)/mac_unit.sv $(SV_TB_DIR)/tb_mac_unit_sv.sv && $(VVP) "$(BUILD_DIR)/tb_mac_unit_sv.vvp"
	cd "$(ROOT_DIR)" && $(IVERILOG) -g2012 -Wall -s tb_pe_sv -o "$(BUILD_DIR)/tb_pe_sv.vvp" $(RTL_DIR)/pkg_params.sv $(RTL_DIR)/mac_unit.sv $(RTL_DIR)/pe.sv $(SV_TB_DIR)/tb_pe_sv.sv && $(VVP) "$(BUILD_DIR)/tb_pe_sv.vvp"
	cd "$(ROOT_DIR)" && $(IVERILOG) -g2012 -Wall -s tb_systolic_array_sv -o "$(BUILD_DIR)/tb_systolic_array_sv.vvp" $(RTL_DIR)/pkg_params.sv $(RTL_DIR)/mac_unit.sv $(RTL_DIR)/pe.sv $(RTL_DIR)/systolic_array.sv $(SV_TB_DIR)/tb_systolic_array_sv.sv && $(VVP) "$(BUILD_DIR)/tb_systolic_array_sv.vvp"
	cd "$(ROOT_DIR)" && $(IVERILOG) -g2012 -Wall -s tb_requant_sv -o "$(BUILD_DIR)/tb_requant_sv.vvp" $(RTL_DIR)/pkg_params.sv $(RTL_DIR)/requant.sv $(SV_TB_DIR)/tb_requant_sv.sv && $(VVP) "$(BUILD_DIR)/tb_requant_sv.vvp"
	cd "$(ROOT_DIR)" && $(IVERILOG) -g2012 -Wall -s tb_softmax_unit_sv -o "$(BUILD_DIR)/tb_softmax_unit_sv.vvp" $(RTL_DIR)/pkg_params.sv $(RTL_DIR)/softmax_unit.sv $(SV_TB_DIR)/tb_softmax_unit_sv.sv && $(VVP) "$(BUILD_DIR)/tb_softmax_unit_sv.vvp"

sv_top: $(BUILD_DIR) sync_check
	cd "$(ROOT_DIR)" && $(IVERILOG) -g2012 -Wall -s tb_attention_top_sv -o "$(BUILD_DIR)/tb_attention_top_sv.vvp" $(RTL_SRCS) $(SV_TB_DIR)/tb_attention_top_sv.sv && $(VVP) "$(BUILD_DIR)/tb_attention_top_sv.vvp"

sv_random: $(BUILD_DIR)
	cd "$(ROOT_DIR)" && $(PYTHON) "$(SCRIPTS_DIR)/run_phase4.py" --only-random

sv_all:
	cd "$(ROOT_DIR)" && $(PYTHON) "$(SCRIPTS_DIR)/run_phase4.py"

vivado_lint:
	cd "$(ROOT_DIR)" && $(XVLOG) -sv $(RTL_SRCS) $(SV_TB_SRCS)

clean::
	rm -rf "$(BUILD_DIR)" "$(TB_DIR)/__pycache__" "$(TB_DIR)/results.xml" "$(ROOT_DIR)/xsim.dir" "$(ROOT_DIR)/xvlog.pb" "$(ROOT_DIR)/xvlog.log"
