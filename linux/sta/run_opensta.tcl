# OpenSTA static timing analysis script for EdgeDecode (attention_top).
#
# Usage (from repository root):
#   SKY130_LIB=/path/to/sky130_fd_sc_hd__tt_025C_1v80.lib \
#     sta -exit linux/sta/run_opensta.tcl

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir .. ..]]
set netlist    [file join $repo_root linux yosys attention_top_sky130.v]
set sdc_file   [file join $repo_root linux sta attention_top.sdc]

# Resolve Sky130 HD Liberty file
set sky130_lib ""
if {[info exists ::env(SKY130_LIB)] && $::env(SKY130_LIB) ne ""} {
    set sky130_lib $::env(SKY130_LIB)
} else {
    set candidates [list]
    if {[info exists ::env(PDK_ROOT)] && $::env(PDK_ROOT) ne ""} {
        lappend candidates [file join $::env(PDK_ROOT) sky130A libs.ref sky130_fd_sc_hd lib sky130_fd_sc_hd__tt_025C_1v80.lib]
    }
    if {[info exists ::env(HOME)] && $::env(HOME) ne ""} {
        lappend candidates [file join $::env(HOME) .volare sky130A libs.ref sky130_fd_sc_hd lib sky130_fd_sc_hd__tt_025C_1v80.lib]
    }
    lappend candidates "/usr/share/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
    lappend candidates "/opt/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"

    foreach cand $candidates {
        if {[file exists $cand]} {
            set sky130_lib $cand
            break
        }
    }
}

if {$sky130_lib eq "" || ![file exists $sky130_lib]} {
    puts stderr "ERROR: Sky130 Liberty file not found."
    puts stderr "Set SKY130_LIB=/path/to/sky130_fd_sc_hd__tt_025C_1v80.lib (or PDK_ROOT) and retry."
    exit 1
}

if {![string match "*sky130_fd_sc_hd__tt_025C_1v80*" [file tail $sky130_lib]]} {
    puts stderr "ERROR: Liberty file does not look like sky130_fd_sc_hd__tt_025C_1v80.lib: $sky130_lib"
    puts stderr "Refusing to run with a non-Sky130 HD tt corner library (e.g., osu018)."
    exit 1
}

if {![file exists $netlist]} {
    puts stderr "ERROR: Gate-level netlist not found: $netlist"
    puts stderr "Run 'bash linux/yosys/run_yosys.sh' first."
    exit 1
}

if {![file exists $sdc_file]} {
    puts stderr "ERROR: SDC constraints file not found: $sdc_file"
    exit 1
}

puts ">>> Loading Liberty: $sky130_lib"
read_liberty $sky130_lib

puts ">>> Reading netlist: $netlist"
read_verilog $netlist

puts ">>> Linking design: attention_top"
link_design attention_top

# Verify resolved library name, non-zero cell count, and sky130_fd_sc_hd__ cell prefix
set loaded_libs [get_libs *]
set lib_names [list]
foreach lib $loaded_libs {
    lappend lib_names [get_property $lib name]
}
puts ">>> Resolved library name(s): $lib_names"

set leaf_cells [get_cells -hierarchical -filter "is_hierarchical == 0"]
set cell_count [llength $leaf_cells]
puts ">>> Linked leaf cell count: $cell_count"

if {$cell_count == 0} {
    puts stderr "ERROR: Linked design has 0 leaf cells. Check Yosys netlist and Liberty file."
    exit 1
}

set bad_cells [list]
foreach cell $leaf_cells {
    set ref_name [get_property $cell ref_name]
    if {![string match "sky130_fd_sc_hd__*" $ref_name]} {
        if {[llength $bad_cells] < 10} {
            lappend bad_cells "[get_property $cell full_name] ($ref_name)"
        }
    }
}
if {[llength $bad_cells] > 0} {
    puts stderr "ERROR: Found cell(s) whose ref_name does not start with 'sky130_fd_sc_hd__':"
    foreach bc $bad_cells {
        puts stderr "  - $bc"
    }
    exit 1
}

puts ">>> Reading SDC: $sdc_file"
read_sdc $sdc_file

puts ""
puts "=== Worst Setup Path (report_checks -path_delay max) ==="
report_checks -path_delay max -digits 3

puts ""
puts "=== Worst Hold Path (report_checks -path_delay min) ==="
report_checks -path_delay min -digits 3

puts ""
puts "=== Total Negative Slack (report_tns) ==="
report_tns

puts ""
puts "=== Worst Negative Slack (report_wns) ==="
report_wns

exit
