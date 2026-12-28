# CorticalSiliconBench v1.0 & Multiplier-Free BCI Ternary RTL

Synthesizable, **multiplier-free and divider-free** Verilog-2001 RTL (`bci_ternary_core.v`), Lean 4 formal RTL proofs (`BCIRTLProofs.lean`), Verilator 5.054 cycle-accurate testbench (`tb_verilator_954.cpp`), real human `DANDI:000954` end-to-end RTL evaluation (`eval_real_dandi954.py`), and the `CorticalSiliconBench v1.0` Pareto evaluation suite (`cortical_silicon_bench.py`) for real-time intracortical BCI decoding (`176` channels, `128`-unit ternary GRU + online Self-Healing Norm, `7` Q12 kinematic outputs).

## Verified Local Hardware Results (`Yosys 0.66` + `OpenROAD 26Q4` + `KLayout` + `Verilator 5.054`)

| Verification Step | Tool / Target | Verified Result |
|---|---|---|
| **RTL Lint** | Verilator `5.054` (`-Wall -Wno-UNUSED -Wno-WIDTH`) | **PASS** (`0` warnings, `0` errors) |
| **Zero-Multiplier / Zero-Divider Audit** | Yosys `0.66` (`yosys_rtl_stat.txt`) | **CONFIRMED:** `0 $mul`, `0 $div`, `0 $mod` (`567` RTL cells: `43 $add`, `17 $sub`, `208 $mux`, `41 $pmux`, `53` FFs) |
| **130 nm Standard-Cell Synthesis** | Yosys `0.66` + `sky130_fd_sc_hd__tt_025C_1v80.lib` (`yosys_sky130_stat.txt`) | **`62,224.68 µm²` (`0.0622 mm²`)** pre-route logic area, **`8,913` cells**, **`694` flip-flops** (`17,371.66 µm²`, `27.92%` sequential) |
| **Sky130HD Place & Route → GDSII** | OpenROAD `26Q4` ORFS (`orfs/6_report.json`) | **`0.2069 mm²`** die (`206,875 µm²`, `48.9%` stdcell util, `13,860` active stdcells, `0` routing DRCs, `0` slew/cap/fanout DRVs, `13 MB` `6_final.gds`) |
| **Foundry Physical DRC Signoff** | KLayout `sky130hd_drc.py` (`orfs/6_drc.log`, `orfs/6_drc_count.rpt`) | **PASS (`0` violations)** across BEOL + OFFGRID-ANGLES (`119.5s`) |
| **Foundry Physical LVS Signoff** | KLayout `klayout_lvs.py` (`orfs/6_lvs.log`) | **PASS (`Congratulations! Netlists match.`)** (`116.2s`) |
| **Post-Route Gate-Level Sim (`6_final.v`)** | Verilator `5.054` on Sky130HD Liberty-lowered `6_final.v` (`orfs/postroute_gate_sim_100bins.log`) | **PASS:** `10` cal + `100` real `DANDI:000954` eval bins (`6,457,550` gate-level cycles, `700` Q12 outputs): **`max_int_diff = 0`**, **`mismatch_count = 0`**, **`0` jitter** (`58,993` / `55,825`) |
| **Post-Route Timing (`6_final.spef`)** | OpenSTA @ `3.0 MHz` (`orfs/sta_vcd_3mhz.rpt`) | **`Fmax = 78.92 MHz`** reg-to-reg (`12.67 ns` min period, **`26.8×`** real-time margin; `42.61 MHz` w/ 20% I/O budget); **Setup slack `+293.87 ns`**, **Hold slack `+0.35 ns`**, **Clock skew `51.2 ps`**, **IR drop `0.076 mV`** |
| **Post-Route VCD Switching Power** | OpenSTA + Verilator `58,993`-cycle VCD @ `3.0 MHz`, `1.80 V` | **`228 µW` (`0.228 mW`)** total logic power (`159 µW` internal + `68.4 µW` switching + **`42.7 nW`** leakage) = **`4.48 µJ / 20 ms bin`** (`300 µW` default-activity bound) |
| **Real Human `DANDI:000954` RTL Eval** | Verilator `5.054` (`eval_real_dandi954.py`, `real_dandi954_rtl_results.json`) | **13 real `sub-HumanPitt` `held-in-minival` sessions (6 days)**: `20,920` eval bins (`20,325` masked) + `1,300` cal warmup = **`146,440` Q12 outputs** over **`1,306,706,060` clock cycles**; **`max_int_diff = 0`**, **`mismatch_count = 0`**, **`0` jitter** (`58,993` eval / `55,825` cal); **Hardware $R^2 = 0.7940$** (vs. `0.7993` float-QAT) |
| **Future-Day (`held-out-calib`) + 20% Dropout** | Verilator `5.054` (`eval_heldout_dandi954.py`, `real_dandi954_heldout_rtl_results.json`) | **14 future sessions (7 days, +6 to +20 days, zero retraining)**: `27,490` live eval bins/cond (`3.40B` cycles total), **`max_int_diff = 0`**, **`0` jitter**; Clean future-day $R^2 = 0.2972$ (all 7 days positive), 20% sudden mid-session dropout $R^2 = 0.1937$ |
| **Synthetic Stress Regression** | Verilator `5.054` (`gen_and_verify_regression.cpp`, 8-way parallel) | **`105,682` total bins** (`36,750` cal + `68,932` eval) = **`482,524` Q12 outputs** across **`6,118,074,226` simulated clock cycles**; **`max_int_diff = 0`**, **`mismatch_count = 0`** |
| **Hard Real-Time Determinism** | Cycle count per 20 ms neural bin | **Eval:** `min = max = 58,993` cycles (**`0` jitter**); **Cal:** `min = max = 55,825` cycles; **`f_min = 2.9497 MHz`** |
| **CorticalSiliconBench v1.0** | `uv run python cortical_silicon_bench.py` | **T1_IMPLANT**, **Gates 6/6**, **FoM = `0.5838`**, **Pareto = `True`** |

> **Real Human `DANDI:000954` Weight & Evaluation Provenance:** `eval_real_dandi954.py` loads all 26 real human intracortical NWB recordings (`13` `held-in-calib` + `13` `held-in-minival` across 6 days: `19250101`–`19250120`) from `examples/recovery/data/`, trains a 1.58-bit Ternary QAT GRU (`176 -> 128 -> 7`, `117,632` weights: `32.9%` `-1`, `32.5%` `0`, `34.6%` `+1`) strictly on `held-in-calib` (`135,991` bins) using the **exact fixed Q15 scales hardcoded in `bci_ternary_core.v` / `6_final.gds`**, and streams all `13` `held-in-minival` raw 176-channel `uint8` spike streams directly through the unmodified `Vbci_ternary_core` RTL. Per-day hardware $R^2$: `19250101: 0.8360`, `19250108: 0.7781`, `19250113: 0.8037`, `19250115: 0.7919`, `19250119: 0.7848`, `19250120: 0.7762` (overall variance-weighted FALCON H1 $R^2 = 0.7940$).

## Reproducing Locally

```bash
# 1. Lint & compile Verilator testbench
verilator --lint-only -Wall -Wno-UNUSED -Wno-WIDTH bci_ternary_core.v
verilator --cc --exe --build -j 8 -O3 -CFLAGS "-O3 -march=native" \
  -Wno-UNUSED -Wno-WIDTH --top-module bci_ternary_core bci_ternary_core.v tb_verilator_954.cpp

# 2. Run end-to-end real human DANDI:000954 (sub-HumanPitt) QAT + Verilator RTL signoff
uv run --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  --with torch --with numpy --with h5py python3 eval_real_dandi954.py

# 3. Generate & run 28-case (105,682-bin) deterministic stress regression
g++ -O3 -march=native gen_and_verify_regression.cpp -o /tmp/gen_reg && /tmp/gen_reg
./obj_dir/Vbci_ternary_core weight_rom.bin ternary_real_model_data.rs \
  ternary_real_cases.bin /tmp/rtl_out_q12.bin golden_out_q12.bin

# 4. Run CorticalSiliconBench v1.0 Pareto scorer
uv run python cortical_silicon_bench.py
```

## Files

- `bci_ternary_core.v` — Synthesizable multiplier-free & divider-free Verilog-2001 BCI core (`h_swap_pend` bank-swap patched).
- `BCIRTLProofs.lean` — 9 Lean 4 formal theorems verifying boundedness, zero-overflow widths, restoring division, and cycle determinism.
- `eval_real_dandi954.py` & `real_dandi954_rtl_results.json` — Real human `DANDI:000954` (`sub-HumanPitt`) 1.58-bit Ternary QAT training, ROM packing, and Verilator RTL hardware $R^2$ verification.
- `tb_verilator_954.cpp` — Cycle-accurate Verilator testbench supporting optional `[case_start case_end]` sharding.
- `gen_and_verify_regression.cpp` — Deterministic 28-case (`105,682`-bin) vector + bit-exact golden reference generator.
- `cortical_silicon_bench.py` — Executable `CorticalSiliconBench v1.0` clinical-gate & Pareto-frontier evaluator.
- `orfs/` — OpenROAD `26Q4` Sky130HD ORFS config, SDC constraints, post-route `6_report.json`, KLayout DRC (`6_drc.log`, `6_drc_count.rpt`) & LVS (`6_lvs.log`) signoff logs, and 3.0 MHz VCD-driven OpenSTA power signoff (`sta_vcd_3mhz.rpt`).
- `yosys_rtl_stat.txt` & `yosys_sky130_stat.txt` — Raw Yosys 0.66 RTL cell audit and Sky130HD standard-cell synthesis reports.
