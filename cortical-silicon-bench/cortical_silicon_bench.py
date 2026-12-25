#!/usr/bin/env python3
"""CorticalSiliconBench v1.0 — Implantable BCI Algorithm-to-Silicon Benchmark Harness."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

WOLF_2008_HEAT_FLUX_LIMIT_MW_CM2 = 40.0
BIN_PERIOD_MS = 20.0
TIER_SPECS = {
    "T1_IMPLANT": {
        "name": "Cranial Implant Silicon / RTL & Bare-Metal RV32I",
        "max_mem_kib": 64.0,
        "max_power_uw": 50.0,
        "max_fp_ops": 0,
        "max_cycle_jitter": 0,
        "max_wcec_ms": 20.0,
        "max_clk_mhz": 4.0,
        "min_cert_level": "L2",
    },
    "T2_EDGE_MCU": {
        "name": "Wearable / Sub-Galea Edge MCU",
        "max_mem_kib": 1024.0,
        "max_power_uw": 50_000.0,
        "max_fp_ops": None,
        "max_cycle_jitter": 0,
        "max_wcec_ms": 1.0,
        "max_clk_mhz": 240.0,
        "min_cert_level": "L1",
    },
    "T3_CLOUD_REF": {
        "name": "Unconstrained Bedside / Cloud Reference",
        "max_mem_kib": None,
        "max_power_uw": None,
        "max_fp_ops": None,
        "max_cycle_jitter": None,
        "max_wcec_ms": None,
        "max_clk_mhz": None,
        "min_cert_level": "L0",
    },
}

CERT_RANK = {"L0": 0, "L1": 1, "L2": 2}


@dataclass
class CandidateEntry:
    entry_id: str
    display_name: str
    target_tier: str
    dataset_scope: str
    comparable_on_dandi954: bool
    source_ref: str
    mean_vw_r2: Optional[float] = None
    drifted_30s_r2: Optional[float] = None
    drifted_30s_min_r2: Optional[float] = None
    drifted_30s_pearson_r: Optional[float] = None
    pred_var_ratio: Optional[float] = None
    causality_diff: Optional[float] = None
    temporal_shuffle_r2: Optional[float] = None
    mem_kib: Optional[float] = None
    power_uw: Optional[float] = None
    energy_nj_per_bin: Optional[float] = None
    wcec_ms: Optional[float] = None
    cycle_jitter: Optional[int] = None
    fp_ops_per_bin: Optional[int] = None
    l0_breakdown_k: int = 0
    cert_level: str = "L0"
    notes: str = ""
    gate_results: Dict[str, dict] = field(default_factory=dict)
    gates_passed_count: int = 0
    tier_compliant: bool = False
    pareto_4d_optimal: bool = False
    implant_fom: Optional[float] = None


def evaluate_gates(e: CandidateEntry) -> None:
    tier = TIER_SPECS[e.target_tier]
    gates: Dict[str, dict] = {}
    if e.causality_diff is None:
        gates["G1_CAUSALITY"] = {"status": "UNMEASURED", "pass": False}
    else:
        ok = e.causality_diff == 0.0
        gates["G1_CAUSALITY"] = {"status": "PASS" if ok else "FAIL", "pass": ok}

    if e.temporal_shuffle_r2 is None:
        gates["G2_ANTI_LEAKAGE"] = {"status": "UNMEASURED", "pass": False}
    else:
        ok = e.temporal_shuffle_r2 <= 0.04
        gates["G2_ANTI_LEAKAGE"] = {"status": "PASS" if ok else "FAIL", "pass": ok}

    if not e.comparable_on_dandi954 or e.drifted_30s_r2 is None:
        gates["G3_DRIFT_FLOOR"] = {"status": "SCOPED_OUT", "pass": False}
    else:
        r2_ok = e.drifted_30s_r2 > 0.0
        if e.drifted_30s_pearson_r is None:
            ok = r2_ok
            status = "PASS_PARTIAL" if ok else "FAIL"
        else:
            r_ok = e.drifted_30s_pearson_r >= 0.45
            var_ok = (e.pred_var_ratio is None) or (e.pred_var_ratio >= 0.25)
            ok = r2_ok and r_ok and var_ok
            status = "PASS" if ok else "FAIL"
        gates["G3_DRIFT_FLOOR"] = {"status": status, "pass": ok}

    if e.wcec_ms is None:
        gates["G4_WCEC_JITTER"] = {"status": "UNMEASURED", "pass": False}
    else:
        wcec_limit = tier["max_wcec_ms"] if tier["max_wcec_ms"] is not None else BIN_PERIOD_MS
        wcec_ok = e.wcec_ms <= wcec_limit
        jit_req = tier["max_cycle_jitter"]
        jit_ok = (jit_req is None) or (e.cycle_jitter is not None and e.cycle_jitter <= jit_req)
        ok = wcec_ok and jit_ok
        gates["G4_WCEC_JITTER"] = {"status": "PASS" if ok else "FAIL", "pass": ok}

    if e.mem_kib is None and e.power_uw is None:
        gates["G5_THERMAL_MEM"] = {"status": "UNMEASURED", "pass": False}
    else:
        mem_lim, pwr_lim, fp_lim = tier["max_mem_kib"], tier["max_power_uw"], tier["max_fp_ops"]
        mem_ok = (mem_lim is None) or (e.mem_kib is not None and e.mem_kib <= mem_lim)
        pwr_ok = (pwr_lim is None) or (e.power_uw is not None and e.power_uw <= pwr_lim)
        fp_ok = (fp_lim is None) or (e.fp_ops_per_bin is not None and e.fp_ops_per_bin <= fp_lim)
        ok = mem_ok and pwr_ok and fp_ok
        gates["G5_THERMAL_MEM"] = {"status": "PASS" if ok else "FAIL", "pass": ok}

    req_rank = CERT_RANK[tier["min_cert_level"]]
    actual_rank = CERT_RANK.get(e.cert_level, 0)
    ok = actual_rank >= req_rank
    gates["G6_FORMAL_CERT"] = {"status": "PASS" if ok else "FAIL", "pass": ok}

    e.gate_results = gates
    e.gates_passed_count = sum(1 for g in gates.values() if g["pass"])
    e.tier_compliant = e.gates_passed_count == 6


def compute_implant_fom(e: CandidateEntry) -> Optional[float]:
    if not e.comparable_on_dandi954 or e.drifted_30s_r2 is None:
        return None
    if e.energy_nj_per_bin is None or e.mem_kib is None:
        return None
    def clamp(x: float, lo: float = 1e-4, hi: float = 1.0) -> float:
        return max(lo, min(hi, x))
    s_acc = clamp(max(0.0, e.drifted_30s_r2) / 0.50)
    s_eng = clamp((9.0 - math.log10(max(1.0, e.energy_nj_per_bin))) / 9.0)
    s_mem = clamp((7.0 - math.log10(max(1.0, e.mem_kib))) / 7.0)
    s_cert = clamp((CERT_RANK.get(e.cert_level, 0) + min(e.l0_breakdown_k, 5) / 5.0) / 3.0)
    return round(4.0 / (1.0 / s_acc + 1.0 / s_eng + 1.0 / s_mem + 1.0 / s_cert), 4)


def mark_pareto_4d(entries: List[CandidateEntry]) -> None:
    eligible = [
        e for e in entries
        if e.comparable_on_dandi954 and e.drifted_30s_r2 is not None
        and e.energy_nj_per_bin is not None and e.mem_kib is not None
    ]
    def vec(e: CandidateEntry) -> Tuple[float, float, float, float]:
        return (
            e.drifted_30s_r2,
            -math.log10(max(1.0, e.energy_nj_per_bin)),
            -math.log10(max(1.0, e.mem_kib)),
            float(e.l0_breakdown_k),
        )
    for a in eligible:
        va = vec(a)
        a.pareto_4d_optimal = not any(
            a.entry_id != b.entry_id
            and all(bi >= ai for bi, ai in zip(vec(b), va))
            and any(bi > ai for bi, ai in zip(vec(b), va))
            for b in eligible
        )


def build_reference_entries() -> List[CandidateEntry]:
    return [
        CandidateEntry("ternary_q15_rtl_core", "Ternary-Q15 Verilog RTL + SMCV (58,993 cyc @ 3.0 MHz)", "T1_IMPLANT", "HUMAN_DANDI_000954", True, "bci_ternary_core.v + BCIRTLProofs.lean", 0.2501, 0.1497, -0.2702, None, None, 0.0, -0.2415, 34.48, 2.43, 48.52, 19.664, 0, 0, 5, "L2"),
        CandidateEntry("ternary_q15_rv32i_nostd", "Ternary-Q15 Bare-Metal RV32I (#![no_std], 1.486M insns)", "T2_EDGE_MCU", "HUMAN_DANDI_000954", True, "bci_rv32i_nostd.rs", 0.2501, 0.1497, -0.2702, None, None, 0.0, -0.2415, 40.46, 111.5, 2229.5, 0.931, 7444, 0, 5, "L2"),
        CandidateEntry("sh_gru_ar_64", "SH-GRU-AR-64 (Zero-Label Self-Healing Edge Rust)", "T2_EDGE_MCU", "HUMAN_DANDI_000954", True, "sh_gru_ar_real.rs", 0.3817, 0.3508, 0.2013, 0.5922, 0.3844, 0.0, -0.2000, 320.0, 1800.0, 36000.0, 0.45, 0, 65000, 0, "L1"),
        CandidateEntry("multiscale_sh_gru_ar", "MultiScale-SH-GRU (Blind Train-CV 0.4048 / Full 0.4090)", "T2_EDGE_MCU", "HUMAN_DANDI_000954", True, "red_team_irrefutability_audit.json", 0.4090, 0.3760, 0.1816, 0.6142, 0.3890, 0.0, -0.2405, 640.0, 3400.0, 68000.0, 0.82, 0, 130000, 0, "L1"),
        CandidateEntry("falcon_frozen_static", "Static-Calib SynapticGRU-80 (No SH-Norm)", "T2_EDGE_MCU", "HUMAN_DANDI_000954", True, "syn80_static", -0.2602, -1.9942, -8.0933, 0.3314, 0.3326, 0.0, 0.01, 128.0, 450.0, 9000.0, 0.08, 0, 3200, 0, "L0"),
        CandidateEntry("causal_ndt2_cloud", "Multi-GPU Foundation Transformer (Bedside GPU Ref)", "T3_CLOUD_REF", "HUMAN_DANDI_000954", True, "FALCON 75 W GPU envelope", 0.4300, 0.1200, -0.4500, 0.5800, 0.4500, 0.0, 0.02, 4194304.0, 75000000.0, 1500000000.0, 25.0, 85000, 2500000000, 0, "L0"),
    ]


if __name__ == "__main__":
    entries = build_reference_entries()
    for e in entries:
        evaluate_gates(e)
        e.implant_fom = compute_implant_fom(e)
    mark_pareto_4d(entries)
    for e in entries:
        print(f"{e.display_name:<56} | {e.target_tier:<12} | Gates {e.gates_passed_count}/6 | FoM={e.implant_fom} | Pareto={e.pareto_4d_optimal}")