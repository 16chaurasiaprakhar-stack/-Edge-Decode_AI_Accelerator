# Base SDC timing constraints for EdgeDecode attention_top (Sky130).
# Status: UNTESTED template prepared on Windows; not executed through OpenSTA/OpenLane.

# Primary clock: 20.0 ns (50 MHz)
create_clock -name clk -period 20.0 [get_ports clk]

# Input / output delays: 2.0 ns (10% of 20.0 ns clock period)
# Use foreach loop (OpenSTA does not support remove_from_collection)
foreach port [all_inputs] {
    set port_name [get_property $port name]
    if {$port_name ne "clk" && $port_name ne "rst_n"} {
        set_input_delay 2.0 -clock [get_clocks clk] $port
    }
}
set_output_delay 2.0 -clock [get_clocks clk] [all_outputs]

# Asynchronous active-low reset (feeds 2-FF reset synchronizer inside attention_top)
set_false_path -from [get_ports rst_n]

# Reasonable Sky130 defaults
set_clock_uncertainty 0.25 [get_clocks clk]
set_max_transition 0.75 [current_design]
set_load 0.03344 [all_outputs]
