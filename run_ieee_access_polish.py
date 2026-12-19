"""
Polish script for IEEE Access submission:
1. Runs 3 seeds (42, 43, 44) on Tier-2 8x8 urban network across moderate, congested, incident.
2. Computes paired Wilcoxon signed-rank & paired t-test p-values across Exp 1, Exp 2, Exp 3, Exp 4.
3. Saves results/q1_exp4_tier2_multiseed.csv and results/statistical_tests.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.closed_loop_sim import run_closed_loop_sumo

RES = ROOT / "results"


def run_tier2_multiseed() -> pd.DataFrame:
    print("=== Running Tier-2 Grid8x8 (3 seeds x 3 regimes x 4 solvers = 36 runs) ===")
    base = ROOT / "sumo_scenarios" / "grid8x8"
    net_path = str(base / "grid8x8.net.xml")
    meta_path = str(base / "scenario_meta.json")
    rows = []

    regimes = [
        ("moderate", "grid8x8_moderate.sumocfg", False),
        ("congested", "grid8x8_congested.sumocfg", False),
        ("incident", "grid8x8_congested.sumocfg", True),
    ]
    for r_name, cfg_name, is_inc in regimes:
        cfg = str(base / cfg_name)
        for solver in ("static_nn", "nn_2opt", "alns", "neal_qubo"):
            for seed in (42, 43, 44):
                kpi = run_closed_loop_sumo(
                    sumocfg_path=cfg, net_xml_path=net_path, meta_json_path=meta_path,
                    solver_name=solver, n_vehicles=8, max_cluster_size=4,
                    sim_end_s=1800, epoch_interval_s=120, seed=seed, incident=is_inc,
                )
                kpi["regime"] = r_name
                kpi["seed"] = seed
                rows.append(kpi)
        print(f"  Tier-2 regime={r_name} done (12 runs)")

    df = pd.DataFrame(rows)
    out = RES / "q1_exp4_tier2_multiseed.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df)} rows)")
    return df


def compute_stat_tests() -> pd.DataFrame:
    print("\n=== Computing Statistical Significance Tests (Paired t-test & Wilcoxon) ===")
    tests = []

    def add_test(label: str, a: np.ndarray, b: np.ndarray, metric: str, direction: str):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        diff = a - b
        n = len(diff)
        t_stat, t_p = stats.ttest_rel(a, b) if np.std(diff) > 0 else (np.nan, 1.0)
        try:
            w_stat, w_p = stats.wilcoxon(diff, zero_method="wilcox")
        except Exception:
            w_stat, w_p = np.nan, 1.0
        tests.append({
            "comparison": label,
            "metric": metric,
            "n_pairs": n,
            "mean_a": round(float(np.mean(a)), 4),
            "mean_b": round(float(np.mean(b)), 4),
            "mean_diff": round(float(np.mean(diff)), 4),
            "t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else None,
            "ttest_p": round(float(t_p), 5),
            "wilcoxon_p": round(float(w_p), 5),
            "direction": direction,
        })

    # Exp 1: X-QAOA vs XY-QAOA
    d1 = pd.read_csv(RES / "q1_exp1_mixer_ablation.csv")
    d1_3 = d1[d1["n_customers"] == 3]
    for m_xy, m_x, lbl in [
        ("QAOA_XY_Ideal_p1", "QAOA_X_Ideal_p1", "XY vs X QAOA (Ideal p=1, N=3)"),
        ("QAOA_XY_Ideal_p2", "QAOA_X_Ideal_p2", "XY vs X QAOA (Ideal p=2, N=3)"),
        ("QAOA_XY_Noisy_p1", "QAOA_X_Noisy_p1", "XY vs X QAOA (Noisy p=1, N=3)"),
    ]:
        a = d1_3[d1_3["method"] == m_xy].sort_values("seed")["raw_feas_rate"].values
        b = d1_3[d1_3["method"] == m_x].sort_values("seed")["raw_feas_rate"].values
        add_test(lbl, a, b, "raw_feas_rate", "higher_better")

    # Pooled N=3 & N=4 (8 paired instances)
    a_pool = d1[d1["method"] == "QAOA_XY_Ideal_p1"].sort_values(["n_customers", "seed"])["raw_feas_rate"].values
    b_pool = d1[d1["method"] == "QAOA_X_Ideal_p1"].sort_values(["n_customers", "seed"])["raw_feas_rate"].values
    add_test("XY vs X QAOA (Ideal p=1, pooled N=3,4)", a_pool, b_pool, "raw_feas_rate", "higher_better")

    # Exp 2: Hybrid Annealing vs Exact HiGHS MILP runtime at N=8 (64 qubits)
    d2 = pd.read_csv(RES / "q1_exp2_scalability.csv")
    d2_8 = d2[d2["n_customers"] == 8]
    a_rt = d2_8[d2_8["method"] == "Neal_QUBO_Hybrid"].sort_values("seed")["runtime_s"].values * 1000.0
    b_rt = d2_8[d2_8["method"] == "Exact_MILP_HiGHS"].sort_values("seed")["runtime_s"].values * 1000.0
    add_test("HQC-Anneal vs Exact MILP (N=8, 64q)", a_rt, b_rt, "runtime_ms", "lower_better")

    # Exp 3: Tier-1 SUMO Incident disruption: HQC-Anneal vs Static NN
    d3 = pd.read_csv(RES / "q1_exp3_tier1_sumo.csv")
    d3_inc = d3[d3["regime"] == "incident"]
    a_dt = d3_inc[d3_inc["solver"] == "neal_qubo"].sort_values("seed")["avg_delivery_time_s"].values
    b_dt = d3_inc[d3_inc["solver"] == "static_nn"].sort_values("seed")["avg_delivery_time_s"].values
    add_test("Tier-1 Incident: HQC-Anneal vs Static NN", a_dt, b_dt, "avg_delivery_time_s", "lower_better")

    a_en = d3_inc[d3_inc["solver"] == "neal_qubo"].sort_values("seed")["fleet_energy_kwh"].values
    b_en = d3_inc[d3_inc["solver"] == "static_nn"].sort_values("seed")["fleet_energy_kwh"].values
    add_test("Tier-1 Incident: HQC-Anneal vs Static NN", a_en, b_en, "fleet_energy_kwh", "lower_better")

    # Exp 4: Tier-2 SUMO Incident disruption: HQC-Anneal vs Static NN energy (if multiseed exists)
    t2_path = RES / "q1_exp4_tier2_multiseed.csv"
    if t2_path.exists():
        d4 = pd.read_csv(t2_path)
        d4_inc = d4[d4["regime"] == "incident"]
        a4 = d4_inc[d4_inc["solver"] == "neal_qubo"].sort_values("seed")["co2_eq_kg"].values
        b4 = d4_inc[d4_inc["solver"] == "static_nn"].sort_values("seed")["co2_eq_kg"].values
        add_test("Tier-2 Incident: HQC-Anneal vs Static NN", a4, b4, "co2_eq_kg", "lower_better")

    df_tests = pd.DataFrame(tests)
    out_csv = RES / "statistical_tests.csv"
    df_tests.to_csv(out_csv, index=False)
    print(df_tests.to_string(index=False))
    print(f"Saved {out_csv}")
    return df_tests


if __name__ == "__main__":
    run_tier2_multiseed()
    compute_stat_tests()
