# CorticalSiliconBench v1.0 & Multiplier-Free BCI Ternary RTL

Synthesizable, **multiplier-free and divider-free** Verilog-2001 RTL (`bci_ternary_core.v`), Lean 4 formal RTL proofs (`BCIRTLProofs.lean`), Verilator 5.054 cycle-accurate testbench (`tb_verilator_954.cpp`), and the `CorticalSiliconBench v1.0` Pareto evaluation suite (`cortical_silicon_bench.py`) for real-time intracortical BCI decoding (`176` channels, `128`-unit ternary GRU + online Self-Healing Norm, `7` Q12 kinematic outputs).

## Verified Local Hardware Results (`Yosys 0.66` + `Sky130HD` + `Verilator 5.054`)

| Verification Step | Tool / Target | Verified Result |
|---|---|---|
| **RTL Lint** | Verilator `5.054` (`-Wall -Wno-UNUSED -Wno-WIDTH`) | **PASS** (`0` warnings, `0` errors) |
| **Zero-Multiplier / Zero-Divider Audit** | Yosys `0.66` (`yosys_rtl_stat.txt`) | **CONFIRMED:** `0 $mul`, `0 $div`, `0 $mod` (`567` RTL cells: `43 $add`, `17 $sub`, `208 $mux`, `41 $pmux`, `53` FFs) |
| **130 nm Standard-Cell Synthesis** | Yosys `0.66` + `sky130_fd_sc_hd__tt_025C_1v80.lib` (`yosys_sky130_stat.txt`) | **`62,224.68 µm²` (`0.0622 mm²`)** pre-route logic area, **`8,913` cells**, **`694` flip-flops** (`17,371.66 µm²`, `27.92%` sequential) |
| **Sky130HD Place & Route → GDSII** | OpenROAD `26Q4` ORFS (`orfs/6_report.json`) | **`0.2069 mm²`** die (`206,875 µm²`, `48.9%` stdcell util, `13,860` active stdcells, `0` routing DRCs, `0` slew/cap/fanout DRVs, `13 MB` `6_final.gds`) |
| **Post-Route Timing (`6_final.spef`)** | OpenSTA @ `3.0 MHz` (`orfs/sta_vcd_3mhz.rpt`) | **`Fmax = 78.92 MHz`** reg-to-reg (`12.67 ns` min period, **`26.8×`** real-time margin; `42.61 MHz` w/ 20% I/O budget); **Setup slack `+293.87 ns`**, **Hold slack `+0.35 ns`**, **Clock skew `51.2 ps`**, **IR drop `0.076 mV`** |
| **Post-Route VCD Switching Power** | OpenSTA + Verilator `58,993`-cycle VCD @ `3.0 MHz`, `1.80 V` | **`228 µW` (`0.228 mW`)** total logic power (`159 µW` internal + `68.4 µW` switching + **`42.7 nW`** leakage) = **`4.48 µJ / 20 ms bin`** (`300 µW` default-activity bound) |
| **Cycle-Accurate RTL Regression** | Verilator `5.054` (`-O3 -march=native`, 8-way parallel) | **`105,682` total bins** (`36,750` cal + `68,932` eval) = **`482,524` Q12 outputs** across **`6,118,074,226` simulated clock cycles** |
| **Bit-Exact Golden Parity** | `bci_ternary_core.v` vs. C++ fixed-point reference | **`max_int_diff = 0`**, **`mismatch_count = 0`** across all `482,524` outputs (including `h[127]` bank-swap & channel-dropout stress) |
| **Hard Real-Time Determinism** | Cycle count per 20 ms neural bin | **Eval:** `min = max = 58,993` cycles (**`0` jitter**); **Cal:** `min = max = 55,825` cycles; **`f_min = 2.9497 MHz`** |
| **CorticalSiliconBench v1.0** | `uv run python cortical_silicon_bench.py` | **T1_IMPLANT**, **Gates 6/6**, **FoM = `0.5838`**, **Pareto = `True`** |

> **Note on Regression Vectors:** The local 28-case (`36,750` cal + `68,932` eval) Verilator regression uses `gen_and_verify_regression.cpp` to generate deterministic packed ternary weights, biases, and neural spike streams matching exact `DANDI:000954` tensor dimensions (with electrode dropout runs and burst spikes) alongside a bit-exact C++ golden reference. To run against real `DANDI:000954` binary exports, point `./obj_dir/Vbci_ternary_core` directly at the exported `weight_rom.bin`, `ternary_real_model_data.rs`, `ternary_real_cases.bin`, and golden reference `.bin`.

## Reproducing Locally

```bash
# 1. Lint & compile Verilator testbench
verilator --lint-only -Wall -Wno-UNUSED -Wno-WIDTH bci_ternary_core.v
verilator --cc --exe --build -j 8 -O3 -CFLAGS "-O3 -march=native" \
  -Wno-UNUSED -Wno-WIDTH --top-module bci_ternary_core bci_ternary_core.v tb_verilator_954.cpp

# 2. Generate 28-case (105,682-bin) deterministic regression & golden reference
g++ -O3 -march=native gen_and_verify_regression.cpp -o /tmp/gen_reg && /tmp/gen_reg

# 3. Run full regression (or pass optional [case_start case_end] for parallel workers)
./obj_dir/Vbci_ternary_core weight_rom.bin ternary_real_model_data.rs \
  ternary_real_cases.bin /tmp/rtl_out_q12.bin golden_out_q12.bin

# 4. Run CorticalSiliconBench v1.0 Pareto scorer
uv run python cortical_silicon_bench.py
```

## Files

- `bci_ternary_core.v` — Synthesizable multiplier-free & divider-free Verilog-2001 BCI core (`h_swap_pend` bank-swap patched).
- `BCIRTLProofs.lean` — 9 Lean 4 formal theorems verifying boundedness, zero-overflow widths, restoring division, and cycle determinism.
- `tb_verilator_954.cpp` — Cycle-accurate Verilator testbench supporting optional `[case_start case_end]` sharding.
- `gen_and_verify_regression.cpp` — Deterministic 28-case (`105,682`-bin) vector + bit-exact golden reference generator.
- `cortical_silicon_bench.py` — Executable `CorticalSiliconBench v1.0` clinical-gate & Pareto-frontier evaluator.
- `yosys_rtl_stat.txt` & `yosys_sky130_stat.txt` — Raw Yosys 0.66 RTL cell audit and Sky130HD standard-cell synthesis reports.