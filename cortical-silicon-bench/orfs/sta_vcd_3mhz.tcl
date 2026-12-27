read_liberty /OpenROAD-flow-scripts/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_db /scratch/results/sky130hd/bci_ternary_core/base/6_final.odb
read_spef /scratch/results/sky130hd/bci_ternary_core/base/6_final.spef

# 3.0 MHz Tier-1 BCI implant clock (333.333 ns period)
create_clock -name core_clock -period 333.333 [get_ports clk]
set_propagated_clock [get_clocks core_clock]
set non_clock_inputs [all_inputs -no_clocks]
set_input_delay 20.0 -clock core_clock $non_clock_inputs
set_output_delay 20.0 -clock core_clock [all_outputs]

puts "=== POST-ROUTE TIMING @ 3.0 MHz (TT 25C 1.80V) ==="
report_wns
report_tns
report_worst_slack -max
report_worst_slack -min
report_clock_min_period

puts "=== POST-ROUTE POWER @ 3.0 MHz (DEFAULT ACTIVITY) ==="
report_power

puts "=== POST-ROUTE POWER @ 3.0 MHz (VERILATOR VCD 58,993-CYCLE EVAL BIN) ==="
read_vcd -scope TOP/bci_ternary_core /scratch/eval_bin_3mhz.vcd
report_activity_annotation
report_power
exit
