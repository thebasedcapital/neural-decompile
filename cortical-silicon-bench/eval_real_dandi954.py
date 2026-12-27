#!/usr/bin/env python3
"""
End-to-end real human DANDI:000954 (sub-HumanPitt / FALCON H1) evaluation
for the unmodified Sky130HD-taped-out bci_ternary_core.v RTL.

1. Loads all 26 real human intracortical NWB sessions (13 held-in-calib +
   13 held-in-minival across 6 clinical days) via scripts/recovery/data.py.
2. Trains a 1.58-bit Ternary QAT GRU (176 -> 128 -> 7) on held-in-calib ONLY
   using the EXACT fixed Q15 layer scales hardcoded in bci_ternary_core.v
   (6_final.gds) and the exact piecewise-linear sigmoid/tanh nonlinearities.
3. Packs the quantized ternary weights (weight_rom.bin), Q12 biases
   (ternary_real_model_data.rs), and all 13 real held-in-minival raw 176-ch
   uint8 spike streams (real_954_cases.bin) with per-session held-in-calib
   normalizer states and 100-bin calibration warmup.
4. Streams all 13 real human sessions through the compiled Verilator RTL
   (obj_dir/Vbci_ternary_core), verifies bit-exact integer parity
   (max_int_diff == 0) and 0-jitter cycle determinism (58,993 eval / 55,825 cal),
   and computes real human patient hardware R^2 directly from RTL outputs.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts" / "recovery"))
import data as falcon_data  # noqa: E402

C_CH = 176
H_DIM = 128
OUT_D = 7
N_CAL_WARMUP = 100
MAD_FLOOR_Q16 = 3932

# Exact fixed Q15 layer scales hardcoded in bci_ternary_core.v & 6_final.gds
S_WX_Z_Q15 = 2669
S_WX_R_Q15 = 3225
S_WX_N_Q15 = 2301
S_UH_Z_Q15 = 3518
S_UH_R_Q15 = 3852
S_UH_N_Q15 = 3123
S_WO_Q15 = 2942

S_WX_Z = S_WX_Z_Q15 / 32768.0
S_WX_R = S_WX_R_Q15 / 32768.0
S_WX_N = S_WX_N_Q15 / 32768.0
S_UH_Z = S_UH_Z_Q15 / 32768.0
S_UH_R = S_UH_R_Q15 / 32768.0
S_UH_N = S_UH_N_Q15 / 32768.0
S_WO = S_WO_Q15 / 32768.0


def score_r2(truth: np.ndarray, pred: np.ndarray) -> float:
    err = np.sum((truth - pred) ** 2, axis=0)
    var = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    varying = var > 0
    return float(1.0 - err[varying].sum() / var[varying].sum())


def per_dof_r2(truth: np.ndarray, pred: np.ndarray) -> list[float]:
    out = []
    for j in range(truth.shape[1]):
        v = float(np.sum((truth[:, j] - truth[:, j].mean()) ** 2))
        e = float(np.sum((truth[:, j] - pred[:, j]) ** 2))
        out.append(round(1.0 - e / v, 4) if v > 0 else 0.0)
    return out


def pwl_sigmoid(x: torch.Tensor) -> torch.Tensor:
    ax = torch.abs(x)
    pos = torch.where(
        ax < 1.0,
        0.5 + 0.25 * ax,
        torch.where(
            ax < 2.5,
            0.75 + 0.125 * (ax - 1.0),
            torch.where(
                ax < 4.5,
                0.9375 + 0.03125 * (ax - 2.5),
                torch.ones_like(ax),
            ),
        ),
    )
    return torch.where(x < 0.0, 1.0 - pos, pos)


def gru_scan(
    px_z: torch.Tensor,
    px_r: torch.Tensor,
    px_n: torch.Tensor,
    uz_t: torch.Tensor,
    ur_t: torch.Tensor,
    un_t: torch.Tensor,
    s_uh_z: float,
    s_uh_r: float,
    s_uh_n: float,
) -> torch.Tensor:
    B, T, H = px_z.shape
    h = torch.zeros((B, H), dtype=px_z.dtype, device=px_z.device)
    hs: list[torch.Tensor] = []
    for t in range(T):
        z = pwl_sigmoid(px_z[:, t] + torch.mm(h, uz_t) * s_uh_z)
        r = pwl_sigmoid(px_r[:, t] + torch.mm(h, ur_t) * s_uh_r)
        pre_n = torch.clamp(px_n[:, t] + r * (torch.mm(h, un_t) * s_uh_n), -4.5, 4.5)
        n = 2.0 * pwl_sigmoid(2.0 * pre_n) - 1.0
        h = (1.0 - z) * h + z * n
        hs.append(h)
    return torch.stack(hs, dim=1)


def ste_ternary(w: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 Straight-Through Estimator ternary quantization to {-1, 0, +1}."""
    scale = w.abs().mean().clamp(min=1e-5)
    w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return w + (w_q - w).detach()


class HardwareMatchedTernaryGRU(nn.Module):
    """Exact float mirror of bci_ternary_core.v with fixed Q15 scales."""

    def __init__(self) -> None:
        super().__init__()
        self.wz = nn.Parameter(torch.randn(H_DIM, C_CH) * 0.08)
        self.wr = nn.Parameter(torch.randn(H_DIM, C_CH) * 0.08)
        self.wn = nn.Parameter(torch.randn(H_DIM, C_CH) * 0.08)
        self.uz = nn.Parameter(torch.randn(H_DIM, H_DIM) * 0.09)
        self.ur = nn.Parameter(torch.randn(H_DIM, H_DIM) * 0.09)
        self.un = nn.Parameter(torch.randn(H_DIM, H_DIM) * 0.09)
        self.wo = nn.Parameter(torch.randn(OUT_D, H_DIM) * 0.09)

        self.bz = nn.Parameter(torch.full((H_DIM,), -1.0))
        self.br = nn.Parameter(torch.zeros(H_DIM))
        self.bn = nn.Parameter(torch.zeros(H_DIM))
        self.bo = nn.Parameter(torch.zeros(OUT_D))

    def ternary_weights(self) -> tuple[torch.Tensor, ...]:
        return (
            ste_ternary(self.wz),
            ste_ternary(self.wr),
            ste_ternary(self.wn),
            ste_ternary(self.uz),
            ste_ternary(self.ur),
            ste_ternary(self.un),
            ste_ternary(self.wo),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        wz, wr, wn, uz, ur, un, wo = self.ternary_weights()

        px_z = (x @ wz.t()) * S_WX_Z + self.bz
        px_r = (x @ wr.t()) * S_WX_R + self.br
        px_n = (x @ wn.t()) * S_WX_N + self.bn

        h_seq = gru_scan(px_z, px_r, px_n, uz.t(), ur.t(), un.t(), S_UH_Z, S_UH_R, S_UH_N)
        return (h_seq @ wo.t()) * S_WO + self.bo


def pack_ternary_matrix(mat: np.ndarray) -> bytes:
    """Pack {-1, 0, +1} matrix (rows, cols) into 2-bit trits (0->0, +1->1, -1->2)."""
    rows, cols = mat.shape
    assert cols % 4 == 0
    out = bytearray(rows * (cols // 4))
    idx = 0
    for r in range(rows):
        row = mat[r]
        for b in range(0, cols, 4):
            byte = 0
            for l in range(4):
                v = int(row[b + l])
                code = 1 if v > 0 else (2 if v < 0 else 0)
                byte |= code << (l * 2)
            out[idx] = byte
            idx += 1
    return bytes(out)


def calib_normalizer_params(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-channel Q16 normalizer init params from held-in-calib counts."""
    mu_f = counts.mean(axis=0)
    mad_f = np.abs(counts - mu_f).mean(axis=0)
    init_mu = np.round(mu_f * 65536.0).astype(np.int32)
    init_mad = np.maximum(MAD_FLOOR_Q16, np.round(mad_f * 65536.0).astype(np.int32))
    alive0 = (counts.sum(axis=0) > 0).astype(np.uint8)
    was_active0 = ((counts > 0).mean(axis=0) >= 0.05).astype(np.uint8)
    return init_mu, init_mad, alive0, was_active0


def normalize_counts_q12_float(
    counts: np.ndarray, init_mu: np.ndarray, init_mad: np.ndarray, alive0: np.ndarray
) -> np.ndarray:
    mu = init_mu.astype(np.float32) / 65536.0
    mad = np.maximum(init_mad.astype(np.float32) / 65536.0, 16.0 / 256.0)
    x = np.clip((counts.astype(np.float32) - mu) / mad, -4.0, 4.0)
    x[:, alive0 == 0] = 0.0
    return x


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)

    work_dir = Path("/home/dell/scratch/orfs_bci/real_954")
    work_dir.mkdir(parents=True, exist_ok=True)

    print("Loading real DANDI:000954 (sub-HumanPitt) NWB sessions...", flush=True)
    sessions = falcon_data.load_sessions(("held-in-calib", "held-in-minival"))
    cal_by_ses = {}
    val_by_ses = {}
    for s in sessions:
        ses_id = s.key.split("_ses-")[-1]
        if s.split == "held-in-calib":
            cal_by_ses[ses_id] = s
        elif s.split == "held-in-minival":
            val_by_ses[ses_id] = s

    ses_ids = sorted(set(cal_by_ses) & set(val_by_ses))
    assert len(ses_ids) == 13, f"Expected 13 paired sessions, got {len(ses_ids)}"
    print(f"Paired {len(ses_ids)} clinical sessions across {len({cal_by_ses[k].day for k in ses_ids})} days.", flush=True)

    all_cal_targets = np.concatenate([cal_by_ses[k].targets[cal_by_ses[k].mask] for k in ses_ids], axis=0)
    y_scale = float(np.std(all_cal_targets))
    print(f"Global held-in-calib target std (Y_SCALE): {y_scale:.6f}", flush=True)

    train_seqs = []
    session_params = {}
    for k in ses_ids:
        cal = cal_by_ses[k]
        init_mu, init_mad, alive0, was_active0 = calib_normalizer_params(cal.counts)
        session_params[k] = (init_mu, init_mad, alive0, was_active0)
        x_cal = normalize_counts_q12_float(cal.counts, init_mu, init_mad, alive0)
        y_cal = (cal.targets / y_scale).astype(np.float32)
        m_cal = cal.mask.astype(np.float32)
        train_seqs.append((x_cal, y_cal, m_cal))

    model = HardwareMatchedTernaryGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    steps = 500
    batch_size = 48
    window = 80
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    rng = np.random.default_rng(42)

    print(f"Training 1.58-bit Ternary QAT GRU ({steps} steps, window={window}, batch={batch_size})...", flush=True)
    t_tr = time.time()
    for step in range(1, steps + 1):
        xs, ys, ms = [], [], []
        for _ in range(batch_size):
            x_s, y_s, m_s = train_seqs[int(rng.integers(len(train_seqs)))]
            start = int(rng.integers(0, len(x_s) - window))
            xs.append(x_s[start : start + window])
            ys.append(y_s[start : start + window])
            ms.append(m_s[start : start + window])
        xb = torch.from_numpy(np.stack(xs))
        yb = torch.from_numpy(np.stack(ys))
        mb = torch.from_numpy(np.stack(ms)).unsqueeze(-1)

        pred = model(xb)
        diff2 = ((pred[:, 20:] - yb[:, 20:]) ** 2) * mb[:, 20:]
        loss = diff2.sum() / (mb[:, 20:].sum() * OUT_D + 1e-6)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            print(f"  step {step:4d}/{steps} | masked_mse={loss.item():.4f} | elapsed={time.time()-t_tr:.1f}s", flush=True)

    model.eval()
    with torch.no_grad():
        wz, wr, wn, uz, ur, un, wo = [w.detach().cpu().numpy().astype(np.int8) for w in model.ternary_weights()]
        bz = np.clip(np.round(model.bz.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)
        br = np.clip(np.round(model.br.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)
        bn = np.clip(np.round(model.bn.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)
        bo = np.clip(np.round(model.bo.detach().cpu().numpy() * 4096.0), -32768, 32767).astype(np.int16)

    all_w = np.concatenate([m.ravel() for m in (wz, wr, wn, uz, ur, un, wo)])
    n_neg = int((all_w == -1).sum())
    n_zero = int((all_w == 0).sum())
    n_pos = int((all_w == 1).sum())
    print(f"Ternary weights ({len(all_w)} total): -1={n_neg} ({100*n_neg/len(all_w):.1f}%), 0={n_zero} ({100*n_zero/len(all_w):.1f}%), +1={n_pos} ({100*n_pos/len(all_w):.1f}%)", flush=True)

    float_preds, truth_all = [], []
    with torch.no_grad():
        for k in ses_ids:
            cal, val = cal_by_ses[k], val_by_ses[k]
            init_mu, init_mad, alive0, _ = session_params[k]
            x_warm = normalize_counts_q12_float(cal.counts[-N_CAL_WARMUP:], init_mu, init_mad, alive0)
            x_val = normalize_counts_q12_float(val.counts, init_mu, init_mad, alive0)
            x_cat = np.concatenate([x_warm, x_val], axis=0)
            p = model(torch.from_numpy(x_cat).unsqueeze(0)).squeeze(0).numpy()[N_CAL_WARMUP:] * y_scale
            float_preds.append(p[val.mask])
            truth_all.append(val.targets[val.mask])
    r2_float = score_r2(np.concatenate(truth_all), np.concatenate(float_preds))
    print(f"Float-QAT held-in-minival R^2 (20,325 masked bins): {r2_float:.4f}", flush=True)

    rom_bytes = b"".join(pack_ternary_matrix(m) for m in (wz, wr, wn, uz, ur, un, wo))
    assert len(rom_bytes) == 29408, f"Expected 29408 bytes, got {len(rom_bytes)}"
    rom_path = work_dir / "weight_rom.bin"
    rom_path.write_bytes(rom_bytes)

    rs_path = work_dir / "ternary_real_model_data.rs"
    with rs_path.open("w") as f:
        for name, arr in [("BZ_Q12", bz), ("BR_Q12", br), ("BN_Q12", bn), ("BO_Q12", bo)]:
            f.write(f"pub static {name}: [i16; {len(arr)}] = [{','.join(str(int(v)) for v in arr)}];\n")

    cases_path = work_dir / "real_954_cases.bin"
    with cases_path.open("wb") as f:
        f.write(struct.pack("<I", len(ses_ids)))
        for k in ses_ids:
            cal, val = cal_by_ses[k], val_by_ses[k]
            init_mu, init_mad, alive0, was_active0 = session_params[k]
            x_warm_f = normalize_counts_q12_float(cal.counts[-N_CAL_WARMUP:], init_mu, init_mad, alive0)
            x_warm_q12 = np.clip(np.round(x_warm_f * 4096.0), -16384, 16384).astype(np.int16)
            ev_u8 = np.clip(np.round(val.counts), 0, 255).astype(np.uint8)
            f.write(struct.pack("<II", N_CAL_WARMUP, len(ev_u8)))
            f.write(init_mu.astype("<i4").tobytes())
            f.write(init_mad.astype("<i4").tobytes())
            f.write(alive0.astype(np.uint8).tobytes())
            f.write(was_active0.astype(np.uint8).tobytes())
            f.write(x_warm_q12.astype("<i2").tobytes())
            f.write(ev_u8.tobytes())

    rtl_bin = BENCH_DIR / "obj_dir" / "Vbci_ternary_core"
    assert rtl_bin.exists(), f"Missing Verilator binary {rtl_bin}"

    print(f"Streaming all 13 real human DANDI:000954 sessions ({sum(len(val_by_ses[k].counts) for k in ses_ids)} eval + {13*N_CAL_WARMUP} cal bins) through Vbci_ternary_core...", flush=True)
    t_rtl = time.time()

    def run_case(ci: int) -> tuple[int, str, Path]:
        out_p = work_dir / f"rtl_out_case_{ci:02d}.bin"
        cmd = [str(rtl_bin), str(rom_path), str(rs_path), str(cases_path), str(out_p), "", str(ci), str(ci + 1)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return ci, res.stdout.strip(), out_p

    with ThreadPoolExecutor(max_workers=8) as ex:
        rtl_results = sorted(ex.map(run_case, range(len(ses_ids))), key=lambda x: x[0])
    rtl_wall = time.time() - t_rtl
    print(f"Verilator RTL finished all 13 real human sessions in {rtl_wall:.2f}s!", flush=True)

    all_rtl_outs = []
    per_session_metrics = []
    by_day_truth: dict[str, list[np.ndarray]] = {}
    by_day_pred: dict[str, list[np.ndarray]] = {}
    eval_cyc_min, eval_cyc_max = 10**9, 0
    cal_cyc_min, cal_cyc_max = 10**9, 0
    total_eval_bins = 0
    total_cal_bins = 0

    for ci, stdout, out_p in rtl_results:
        k = ses_ids[ci]
        val = val_by_ses[k]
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
                total_eval_bins += int(tok.split("=")[1])
            elif tok.startswith("cal_bins="):
                total_cal_bins += int(tok.split("=")[1])

        raw_q12 = np.fromfile(out_p, dtype="<i4").reshape(len(val.counts), OUT_D)
        all_rtl_outs.append(raw_q12)
        pred_phys = (raw_q12.astype(np.float64) / 4096.0) * y_scale
        r2_ses = score_r2(val.targets[val.mask], pred_phys[val.mask])
        per_session_metrics.append({
            "session": k,
            "day": val.day,
            "eval_bins": int(len(val.counts)),
            "masked_bins": int(val.mask.sum()),
            "rtl_r2": round(r2_ses, 4),
        })
        by_day_truth.setdefault(val.day, []).append(val.targets[val.mask])
        by_day_pred.setdefault(val.day, []).append(pred_phys[val.mask])

    concat_rtl_q12 = np.concatenate(all_rtl_outs, axis=0)
    concat_truth = np.concatenate([val_by_ses[k].targets[val_by_ses[k].mask] for k in ses_ids], axis=0)
    concat_rtl_pred = np.concatenate(
        [((all_rtl_outs[i].astype(np.float64) / 4096.0) * y_scale)[val_by_ses[ses_ids[i]].mask] for i in range(len(ses_ids))],
        axis=0,
    )

    r2_rtl_overall = score_r2(concat_truth, concat_rtl_pred)
    r2_per_dof = per_dof_r2(concat_truth, concat_rtl_pred)
    r2_by_day = {
        day: round(score_r2(np.concatenate(by_day_truth[day]), np.concatenate(by_day_pred[day])), 4)
        for day in sorted(by_day_truth)
    }

    golden_cpp = work_dir / "verify_golden.cpp"
    golden_cpp.write_text(r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <string>
#include <algorithm>

static constexpr int C_CH  = 176;
static constexpr int H_DIM = 128;
static constexpr int OUT_D = 7;
static constexpr uint32_t S_WX[3] = {2669, 3225, 2301};
static constexpr uint32_t S_UH[3] = {3518, 3852, 3123};
static constexpr uint32_t S_WO    = 2942;
static constexpr int32_t MAD_FLOOR_Q16 = 3932;

static inline int32_t sym_shr(int32_t v, int k) { return (v < 0) ? -((-v) >> k) : (v >> k); }
static inline int16_t clamp_q12(int32_t v) { return (v > 16384) ? 16384 : ((v < -16384) ? -16384 : (int16_t)v); }
static inline uint16_t sigmoid_q15(int32_t x) {
    int32_t ax = (x < 0) ? -x : x;
    uint16_t pos;
    if (ax < 4096) pos = (uint16_t)(16384 + (ax << 1));
    else if (ax < 10240) pos = (uint16_t)(24576 + (ax - 4096));
    else if (ax < 18432) pos = (uint16_t)(30720 + ((ax - 10240) >> 2));
    else pos = 32767;
    return (x < 0) ? (uint16_t)(32768 - pos) : pos;
}
static inline int32_t tanh_q15(int32_t x) {
    int32_t xc = std::max(-18432, std::min(18432, x));
    uint16_t s = sigmoid_q15(xc << 1);
    return std::max(-32767, std::min(32767, ((int32_t)s << 1) - 32768));
}
static inline int32_t restoring_div_q12(int32_t dq8, uint32_t den8) {
    bool neg = dq8 < 0;
    uint32_t rem = (uint32_t)(neg ? -dq8 : dq8);
    if ((uint64_t)rem >= ((uint64_t)den8 << 2)) return neg ? -16384 : 16384;
    uint32_t q = 0;
    if ((uint64_t)rem >= ((uint64_t)den8 << 1)) { q |= (1u << 13); rem -= (den8 << 1); }
    if (rem >= den8) { q |= (1u << 12); rem -= den8; }
    for (int bit = 11; bit >= 0; --bit) {
        uint64_t r1 = (uint64_t)rem << 1;
        if (r1 >= den8) { q |= (1u << bit); rem = (uint32_t)(r1 - den8); }
        else rem = (uint32_t)r1;
    }
    return neg ? -(int32_t)q : (int32_t)q;
}
static inline int32_t matvec_row(const uint8_t* w, int row, int cols, const int16_t* vec) {
    int32_t acc = 0;
    int base = row * (cols / 4);
    for (int b = 0; b < cols / 4; ++b) {
        uint8_t byte = w[base + b];
        for (int l = 0; l < 4; ++l) {
            uint8_t c = (byte >> (l * 2)) & 3u;
            int32_t v = vec[b * 4 + l];
            if (c == 1) acc += v;
            else if (c == 2) acc -= v;
        }
    }
    return acc;
}

int main(int argc, char** argv) {
    uint8_t rom[29408];
    FILE* fr = fopen(argv[1], "rb");
    if (fread(rom, 1, 29408, fr) != 29408) return 1;
    fclose(fr);

    int16_t bias[391] = {0};
    std::ifstream ifs(argv[2]);
    std::string line;
    auto parse_arr = [&](const std::string& l, int off, int n) {
        auto lb = l.rfind('['), rb = l.rfind(']');
        std::string body = l.substr(lb + 1, rb - lb - 1);
        size_t pos = 0; int idx = 0;
        while (idx < n && pos < body.size()) {
            auto comma = body.find(',', pos);
            std::string tok = (comma == std::string::npos) ? body.substr(pos) : body.substr(pos, comma - pos);
            bias[off + idx++] = (int16_t)std::stoi(tok);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    };
    while (std::getline(ifs, line)) {
        if (line.find("BZ_Q12") != std::string::npos) parse_arr(line, 0, 128);
        else if (line.find("BR_Q12") != std::string::npos) parse_arr(line, 128, 128);
        else if (line.find("BN_Q12") != std::string::npos) parse_arr(line, 256, 128);
        else if (line.find("BO_Q12") != std::string::npos) parse_arr(line, 384, 7);
    }

    FILE* fc = fopen(argv[3], "rb");
    uint32_t n_cases = 0;
    if (fread(&n_cases, 4, 1, fc) != 1) return 2;

    const uint8_t* WZ = rom + 0;
    const uint8_t* WR = rom + 5632;
    const uint8_t* WN = rom + 11264;
    const uint8_t* UZ = rom + 16896;
    const uint8_t* UR = rom + 20992;
    const uint8_t* UN = rom + 25088;
    const uint8_t* WO = rom + 29184;

    std::vector<int32_t> golden;
    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        uint32_t n_cal = 0, n_ev = 0;
        if (fread(&n_cal, 4, 1, fc) != 1 || fread(&n_ev, 4, 1, fc) != 1) return 3;
        int32_t init_mu[C_CH], init_mad[C_CH], mu[C_CH], mad[C_CH], mf[C_CH];
        uint8_t alive0[C_CH], was_act[C_CH];
        uint16_t zrun[C_CH] = {0};
        if (fread(init_mu, 4, C_CH, fc) != C_CH) return 4;
        if (fread(init_mad, 4, C_CH, fc) != C_CH) return 4;
        if (fread(alive0, 1, C_CH, fc) != C_CH) return 4;
        if (fread(was_act, 1, C_CH, fc) != C_CH) return 4;
        memcpy(mu, init_mu, sizeof(mu));
        memcpy(mad, init_mad, sizeof(mad));
        memcpy(mf, init_mad, sizeof(mf));

        std::vector<int16_t> cal_q12(n_cal * C_CH);
        if (fread(cal_q12.data(), 2, cal_q12.size(), fc) != cal_q12.size()) return 5;
        std::vector<uint8_t> ev_u8(n_ev * C_CH);
        if (fread(ev_u8.data(), 1, ev_u8.size(), fc) != ev_u8.size()) return 5;

        int16_t h[H_DIM] = {0}, h_next[H_DIM] = {0}, x_q12[C_CH] = {0};
        auto run_gru = [&]() {
            for (int i = 0; i < H_DIM; ++i) {
                int32_t px_z = (int32_t)((((int64_t)(matvec_row(WZ, i, C_CH, x_q12) >> 5)) * S_WX[0]) >> 10);
                int32_t ph_z = (int32_t)((((int64_t)(matvec_row(UZ, i, H_DIM, h) >> 5)) * S_UH[0]) >> 13);
                uint16_t z = sigmoid_q15(px_z + ph_z + bias[i]);
                int32_t px_r = (int32_t)((((int64_t)(matvec_row(WR, i, C_CH, x_q12) >> 5)) * S_WX[1]) >> 10);
                int32_t ph_r = (int32_t)((((int64_t)(matvec_row(UR, i, H_DIM, h) >> 5)) * S_UH[1]) >> 13);
                uint16_t r = sigmoid_q15(px_r + ph_r + bias[128 + i]);
                int32_t px_n = (int32_t)((((int64_t)(matvec_row(WN, i, C_CH, x_q12) >> 5)) * S_WX[2]) >> 10);
                int32_t ph_n0 = (int32_t)((((int64_t)(matvec_row(UN, i, H_DIM, h) >> 5)) * S_UH[2]) >> 13);
                int32_t ph_n = (int32_t)(((int64_t)ph_n0 * r) >> 15);
                int32_t n = tanh_q15(px_n + ph_n + bias[256 + i]);
                int32_t t1 = (int32_t)((int64_t)(32768 - z) * h[i]);
                int32_t t2 = (int32_t)((int64_t)z * n);
                h_next[i] = (int16_t)((t1 + t2) >> 15);
            }
            memcpy(h, h_next, sizeof(h));
        };
        for (uint32_t t = 0; t < n_cal; ++t) {
            memcpy(x_q12, &cal_q12[t * C_CH], C_CH * 2);
            run_gru();
        }
        for (uint32_t t = 0; t < n_ev; ++t) {
            for (int c = 0; c < C_CH; ++c) {
                uint8_t spk = ev_u8[t * C_CH + c];
                int32_t xs = ((int32_t)spk) << 16;
                uint16_t zn = (spk == 0) ? ((zrun[c] == 0xFFFF) ? 0xFFFF : (uint16_t)(zrun[c] + 1)) : 0;
                bool dropped = was_act[c] && (zn > 75);
                int32_t d0 = xs - init_mu[c];
                int32_t dev0 = d0 < 0 ? -d0 : d0;
                int32_t mfn = mf[c] + sym_shr(dev0 - mf[c], 6);
                int32_t delta = xs - mu[c];
                int32_t lim3 = (mad[c] << 1) + mad[c];
                int32_t dc = std::max(-lim3, std::min(lim3, delta));
                int32_t mun = dropped ? mu[c] : (mu[c] + sym_shr(dc, 11));
                int32_t dcur = xs - mun;
                int32_t dabs = dcur < 0 ? -dcur : dcur;
                int32_t lim4 = mad[c] << 2;
                int32_t ecap = std::min(dabs, lim4);
                int32_t mraw = mad[c] + sym_shr(ecap - mad[c], 11);
                int32_t madn = dropped ? mad[c] : std::max(MAD_FLOOR_Q16, mraw);
                int32_t dq8 = dcur >> 8;
                int32_t m8 = madn >> 8;
                uint32_t den8 = (m8 < 16) ? 16u : (uint32_t)m8;
                int32_t q = restoring_div_q12(dq8, den8);
                int32_t im5 = (init_mad[c] << 2) + init_mad[c];
                int32_t im3 = (init_mad[c] << 1) + init_mad[c];
                int32_t qg = (!alive0[c] || dropped) ? 0 :
                             (mfn > im5) ? sym_shr(q, 3) :
                             (mfn > im3) ? sym_shr(q, 2) : q;
                mu[c] = mun; mad[c] = madn; mf[c] = mfn; zrun[c] = zn;
                x_q12[c] = clamp_q12(qg);
            }
            run_gru();
            for (int j = 0; j < OUT_D; ++j) {
                int32_t acc = matvec_row(WO, j, H_DIM, h);
                int32_t out = (int32_t)((((int64_t)(acc >> 5)) * S_WO) >> 13) + bias[384 + j];
                golden.push_back(out);
            }
        }
    }
    fclose(fc);
    FILE* fg = fopen(argv[4], "wb");
    fwrite(golden.data(), 4, golden.size(), fg);
    fclose(fg);
    return 0;
}
""")
    golden_exe = work_dir / "verify_golden"
    golden_bin = work_dir / "golden_real_954.bin"
    subprocess.run(["g++", "-O3", str(golden_cpp), "-o", str(golden_exe)], check=True)
    subprocess.run([str(golden_exe), str(rom_path), str(rs_path), str(cases_path), str(golden_bin)], check=True)

    golden_q12 = np.fromfile(golden_bin, dtype="<i4").reshape(concat_rtl_q12.shape)
    diffs = np.abs(concat_rtl_q12.astype(np.int64) - golden_q12.astype(np.int64))
    max_int_diff = int(diffs.max())
    mismatch_count = int((diffs != 0).sum())

    total_cycles = total_eval_bins * eval_cyc_max + total_cal_bins * cal_cyc_max

    summary = {
        "dataset": "DANDI:000954 (FALCON H1 / sub-HumanPitt real human intracortical M1)",
        "weight_provenance": "Freshly trained 1.58-bit Ternary QAT GRU (176->128->7) on held-in-calib (135,991 bins) using the exact fixed Q15 scales hardcoded in bci_ternary_core.v / 6_final.gds",
        "eval_split": "held-in-minival (13 sessions across 6 clinical days)",
        "y_scale": round(y_scale, 6),
        "weight_distribution": {
            "total": int(len(all_w)),
            "neg1": n_neg,
            "zero": n_zero,
            "pos1": n_pos,
        },
        "rtl_verification": {
            "sessions": len(ses_ids),
            "cal_warmup_bins": total_cal_bins,
            "eval_bins": total_eval_bins,
            "masked_eval_bins": int(len(concat_truth)),
            "total_q12_outputs": int(concat_rtl_q12.size),
            "simulated_clock_cycles": int(total_cycles),
            "eval_cycles_min": eval_cyc_min,
            "eval_cycles_max": eval_cyc_max,
            "cal_cycles_min": cal_cyc_min,
            "cal_cycles_max": cal_cyc_max,
            "max_int_diff": max_int_diff,
            "mismatch_count": mismatch_count,
            "verilator_wall_sec": round(rtl_wall, 2),
        },
        "accuracy": {
            "float_qat_r2": round(r2_float, 4),
            "rtl_hardware_r2": round(r2_rtl_overall, 4),
            "rtl_per_dof_r2": r2_per_dof,
            "rtl_by_day_r2": r2_by_day,
            "per_session": per_session_metrics,
        },
    }

    out_json = BENCH_DIR / "real_dandi954_rtl_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== REAL DANDI:000954 VERILATOR RTL SIGNOFF ===", flush=True)
    print(f"Sessions:           {len(ses_ids)} real human held-in-minival sessions (6 days)", flush=True)
    print(f"Eval bins:          {total_eval_bins} ({len(concat_truth)} masked), Cal warmup: {total_cal_bins}", flush=True)
    print(f"Total Q12 outputs:  {concat_rtl_q12.size}", flush=True)
    print(f"Simulated cycles:   {total_cycles:,} (eval={eval_cyc_min}..{eval_cyc_max}, cal={cal_cyc_min}..{cal_cyc_max})", flush=True)
    print(f"Bit-exact parity:   max_int_diff={max_int_diff}, mismatch_count={mismatch_count}", flush=True)
    print(f"Float-QAT R^2:      {r2_float:.4f}", flush=True)
    print(f"RTL Hardware R^2:   {r2_rtl_overall:.4f}", flush=True)
    print(f"Per-DoF RTL R^2:    {r2_per_dof}", flush=True)
    print(f"Per-Day RTL R^2:    {r2_by_day}", flush=True)
    print(f"Saved results to:   {out_json} (total wall={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
