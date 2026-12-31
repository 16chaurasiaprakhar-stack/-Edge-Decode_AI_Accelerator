# OpenSTA SDC timing constraints for EdgeDecode (attention_top) on Sky130 HD.
# Target clock: 20.0 ns period (50.0 MHz).

# Primary clock
create_clock -name clk -period 20.0 [get_ports clk]

# Clock uncertainty margin (250 ps)
set_clock_uncertainty 0.25 [get_clocks clk]

# Input delay: 2.0 ns on all inputs except clock and async active-low reset
foreach port [all_inputs] {
    set port_name [get_property $port name]
    if {$port_name ne "clk" && $port_name ne "rst_n"} {
        set_input_delay 2.0 -clock clk $port
    }
}

# Output delay: 2.0 ns on all outputs
set_output_delay 2.0 -clock clk [all_outputs]

# Asynchronous active-low reset (synchronized internally via 2-FF bridge)
set_false_path -from [get_ports rst_n]
