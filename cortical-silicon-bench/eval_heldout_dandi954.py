#!/usr/bin/env python3
"""
Cross-day future-session generalization (14 real human held-out-calib sessions,
days +6 to +20 after training: 19250126..19250209) AND 20% sudden electrode
dropout stress test on the unmodified Sky130HD-taped-out bci_ternary_core.v RTL.

Uses the EXACT already-trained ternary weights (weight_rom.bin +
ternary_real_model_data.rs) from held-in-calib with ZERO weight retraining.
For each future session:
  - Uses the first 500 bins (10 seconds) ONLY to initialize per-channel
    normalizer statistics (init_mu, init_mad, alive0, was_active0) + 100-bin
    GRU state warmup.
  - Streams all remaining bins (~1,800-2,200 bins/session = 27,490 live eval
    bins) directly through Vbci_ternary_core with live on-chip Self-Healing Norm.
  - Also runs a 20% sudden electrode-dropout stress pass (silencing 20% of
    active channels to 0 spikes from bin 150 onward) to verify on-chip dropout
    gating (zn > 75) and bit-exact RTL parity (max_int_diff == 0).
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts" / "recovery"))
import data as falcon_data  # noqa: E402

C_CH = 176
OUT_D = 7
N_INIT_BINS = 500   # 10 seconds of day-of unsupervised spike stats (no kinematics)
N_CAL_WARMUP = 100
MAD_FLOOR_Q16 = 3932


def score_r2(truth: np.ndarray, pred: np.ndarray) -> float:
    err = np.sum((truth - pred) ** 2, axis=0)
    var = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    varying = var > 0
    return float(1.0 - err[varying].sum() / var[varying].sum())


def calib_normalizer_params(counts: np.ndarray):
    mu_f = counts.mean(axis=0)
    mad_f = np.abs(counts - mu_f).mean(axis=0)
    init_mu = np.round(mu_f * 65536.0).astype(np.int32)
    init_mad = np.maximum(MAD_FLOOR_Q16, np.round(mad_f * 65536.0).astype(np.int32))
    alive0 = (counts.sum(axis=0) > 0).astype(np.uint8)
    was_active0 = ((counts > 0).mean(axis=0) >= 0.05).astype(np.uint8)
    return init_mu, init_mad, alive0, was_active0


def normalize_counts_q12_float(counts, init_mu, init_mad, alive0):
    mu = init_mu.astype(np.float32) / 65536.0
    mad = np.maximum(init_mad.astype(np.float32) / 65536.0, 16.0 / 256.0)
    x = np.clip((counts.astype(np.float32) - mu) / mad, -4.0, 4.0)
    x[:, alive0 == 0] = 0.0
    return x


def run_suite(name: str, sessions, rom_path: Path, rs_path: Path, y_scale: float, work_dir: Path, dropout_frac: float = 0.0):
    cases_path = work_dir / f"{name}_cases.bin"
    eval_slices = []
    rng = np.random.default_rng(1234)

    with cases_path.open("wb") as f:
        f.write(struct.pack("<I", len(sessions)))
        for s in sessions:
            init_counts = s.counts[:N_INIT_BINS]
            ev_counts = s.counts[N_INIT_BINS:].copy()
            ev_targets = s.targets[N_INIT_BINS:]
            ev_mask = s.mask[N_INIT_BINS:]

            init_mu, init_mad, alive0, was_active0 = calib_normalizer_params(init_counts)
            if dropout_frac > 0.0:
                active_idx = np.where(was_active0 > 0)[0]
                n_drop = max(1, int(round(len(active_idx) * dropout_frac)))
                drop_chs = rng.choice(active_idx, size=n_drop, replace=False)
                ev_counts[150:, drop_chs] = 0.0

            x_warm_f = normalize_counts_q12_float(init_counts[-N_CAL_WARMUP:], init_mu, init_mad, alive0)
            x_warm_q12 = np.clip(np.round(x_warm_f * 4096.0), -16384, 16384).astype(np.int16)
            ev_u8 = np.clip(np.round(ev_counts), 0, 255).astype(np.uint8)

            f.write(struct.pack("<II", N_CAL_WARMUP, len(ev_u8)))
            f.write(init_mu.astype("<i4").tobytes())
            f.write(init_mad.astype("<i4").tobytes())
            f.write(alive0.astype(np.uint8).tobytes())
            f.write(was_active0.astype(np.uint8).tobytes())
            f.write(x_warm_q12.astype("<i2").tobytes())
            f.write(ev_u8.tobytes())
            eval_slices.append((s, ev_targets, ev_mask))

    rtl_bin = BENCH_DIR / "obj_dir" / "Vbci_ternary_core"
    t0 = time.time()

    def run_case(ci: int):
        out_p = work_dir / f"{name}_rtl_out_{ci:02d}.bin"
        cmd = [str(rtl_bin), str(rom_path), str(rs_path), str(cases_path), str(out_p), "", str(ci), str(ci + 1)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return ci, res.stdout.strip(), out_p

    with ThreadPoolExecutor(max_workers=8) as ex:
        rtl_results = sorted(ex.map(run_case, range(len(sessions))), key=lambda x: x[0])
    wall = time.time() - t0

    # Bit-exact golden check
    golden_exe = work_dir / "verify_golden"
    golden_bin = work_dir / f"{name}_golden.bin"
    subprocess.run([str(golden_exe), str(rom_path), str(rs_path), str(cases_path), str(golden_bin)], check=True)

    all_rtl = []
    by_day_t, by_day_p = {}, {}
    per_ses = []
    eval_cyc_min, eval_cyc_max = 10**9, 0
    cal_cyc_min, cal_cyc_max = 10**9, 0
    tot_eval_bins, tot_cal_bins = 0, 0

    for ci, stdout, out_p in rtl_results:
        s, ev_targets, ev_mask = eval_slices[ci]
        for tok in stdout.split():
            if tok.startswith("eval_cycles_min="):
                eval_cyc_min = min(eval_cyc_min, int(tok.split("=")[1]))
            elif tok.startswith("eval_cycles_max="):
                eval_cyc_max = max(eval_cyc_max, int(tok.split("=")[1]))
            elif tok.startswith("cal_cycles_min="):
                cal_cyc_min = min(cal_cyc_min, int(tok.split("=")[1]))
            elif tok.startswith("cal_cycles_max="):
                cal_cyc_max = max(cal_cyc_max, int(tok.split("=")[1]))
            elif tok.startswith("eval_bins="):
                tot_eval_bins += int(tok.split("=")[1])
            elif tok.startswith("cal_bins="):
                tot_cal_bins += int(tok.split("=")[1])

        raw_q12 = np.fromfile(out_p, dtype="<i4").reshape(len(ev_targets), OUT_D)
        all_rtl.append(raw_q12)
        pred_phys = (raw_q12.astype(np.float64) / 4096.0) * y_scale
        r2_s = score_r2(ev_targets[ev_mask], pred_phys[ev_mask])
        per_ses.append({
            "session": s.key.split("_ses-")[-1],
            "day": s.day,
            "eval_bins": int(len(ev_targets)),
            "masked_bins": int(ev_mask.sum()),
            "rtl_r2": round(r2_s, 4),
        })
        by_day_t.setdefault(s.day, []).append(ev_targets[ev_mask])
        by_day_p.setdefault(s.day, []).append(pred_phys[ev_mask])

    concat_rtl = np.concatenate(all_rtl, axis=0)
    golden_q12 = np.fromfile(golden_bin, dtype="<i4").reshape(concat_rtl.shape)
    diffs = np.abs(concat_rtl.astype(np.int64) - golden_q12.astype(np.int64))
    max_diff = int(diffs.max())
    mismatches = int((diffs != 0).sum())

    all_t = np.concatenate([t for ts in by_day_t.values() for t in ts], axis=0)
    all_p = np.concatenate([p for ps in by_day_p.values() for p in ps], axis=0)
    r2_overall = score_r2(all_t, all_p)
    r2_by_day = {d: round(score_r2(np.concatenate(by_day_t[d]), np.concatenate(by_day_p[d])), 4) for d in sorted(by_day_t)}
    total_cycles = tot_eval_bins * eval_cyc_max + tot_cal_bins * cal_cyc_max

    return {
        "sessions": len(sessions),
        "cal_warmup_bins": tot_cal_bins,
        "eval_bins": tot_eval_bins,
        "masked_eval_bins": int(len(all_t)),
        "total_q12_outputs": int(concat_rtl.size),
        "simulated_clock_cycles": int(total_cycles),
        "eval_cycles_min": eval_cyc_min,
        "eval_cycles_max": eval_cyc_max,
        "cal_cycles_min": cal_cyc_min,
        "cal_cycles_max": cal_cyc_max,
        "max_int_diff": max_diff,
        "mismatch_count": mismatches,
        "verilator_wall_sec": round(wall, 2),
        "rtl_hardware_r2": round(r2_overall, 4),
        "rtl_by_day_r2": r2_by_day,
        "per_session": per_ses,
    }


def main():
    work_dir = Path("/home/dell/scratch/orfs_bci/real_954")
    rom_path = work_dir / "weight_rom.bin"
    rs_path = work_dir / "ternary_real_model_data.rs"
    prev_res = json.loads((BENCH_DIR / "real_dandi954_rtl_results.json").read_text())
    y_scale = float(prev_res["y_scale"])

    sessions = falcon_data.load_sessions(("held-out-calib",))
    print(f"Loaded {len(sessions)} future-day held-out-calib sessions across {len({s.day for s in sessions})} days.", flush=True)

    print("Running Condition 1: Clean cross-day generalization (days +6 to +20, zero weight retraining)...", flush=True)
    clean_res = run_suite("heldout_clean", sessions, rom_path, rs_path, y_scale, work_dir, dropout_frac=0.0)
    print(f"  CLEAN: R^2={clean_res['rtl_hardware_r2']:.4f}, max_int_diff={clean_res['max_int_diff']}, cycles={clean_res['simulated_clock_cycles']:,}, wall={clean_res['verilator_wall_sec']}s", flush=True)
    print(f"  By day: {clean_res['rtl_by_day_r2']}", flush=True)

    print("Running Condition 2: 20% sudden electrode dropout mid-session (on-chip Self-Healing Norm test)...", flush=True)
    drop_res = run_suite("heldout_drop20", sessions, rom_path, rs_path, y_scale, work_dir, dropout_frac=0.20)
    print(f"  DROP20: R^2={drop_res['rtl_hardware_r2']:.4f}, max_int_diff={drop_res['max_int_diff']}, cycles={drop_res['simulated_clock_cycles']:,}, wall={drop_res['verilator_wall_sec']}s", flush=True)
    print(f"  By day: {drop_res['rtl_by_day_r2']}", flush=True)

    out = {
        "dataset": "DANDI:000954 (FALCON H1 / sub-HumanPitt held-out-calib: 14 future sessions across 7 days, 19250126..19250209)",
        "weight_provenance": "Frozen 1.58-bit ternary weights trained strictly on earlier held-in-calib days (19250101..19250120); ZERO retraining on future days",
        "unsupervised_init_bins_per_session": N_INIT_BINS,
        "cal_warmup_bins_per_session": N_CAL_WARMUP,
        "clean_future_days": clean_res,
        "sudden_20pct_electrode_dropout": drop_res,
    }
    out_path = BENCH_DIR / "real_dandi954_heldout_rtl_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()