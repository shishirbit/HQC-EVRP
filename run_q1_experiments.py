"""
Q1 / IEEE Transactions-Grade Experiment Suite for HQC-EVRP.

Experiments:
  Exp 1 (Mixer, Depth & Noise Ablation):
    - N=3 (9 qubits, 5 seeds): Exact_MILP, NN_2opt, ALNS_lite, Anneal_Neal,
      QAOA_X_Ideal (p=1,2), QAOA_X_Noisy (p=1), QAOA_XY_Ideal (p=1,2), QAOA_XY_Noisy (p=1)
    - N=4 (16 qubits, 3 seeds): Exact_MILP, NN_2opt, ALNS_lite, Anneal_Neal,
      QAOA_X_Ideal (p=1), QAOA_XY_Ideal (p=1)

  Exp 2 (Scalability + Penalty Multiplier Sensitivity):
    - N=3..8 (9..64 qubits, 5 seeds): Exact_MILP (tardiness-aligned), NN_2opt,
      ALNS_lite, Neal_QUBO_Raw, Neal_QUBO_Hybrid
    - Penalty sensitivity at N=5 (25 qubits, 5 seeds): rho in {0.25, 0.5, 1.0, 1.35, 2.0, 3.0}

  Exp 3 (Tier-1 5x5 Closed-Loop SUMO, 3 seeds x 4 regimes incl. Incident Disruption):
    - Regimes: low (40%), moderate (70%), congested (95%), congested+incident
    - Solvers: static_nn, nn_2opt, alns, neal_qubo
    - Full EV re-dispatching -> high/100% service completion

  Exp 4 (Tier-2 8x8 Scaled Urban Arterial District, 40 orders, 8 EVs, 4 chargers):
    - Regimes: moderate, congested, congested+incident
    - Solvers: static_nn, nn_2opt, alns, neal_qubo
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classical_baselines import (
    solve_alns_lite,
    solve_exact_milp_pulp,
    solve_exact_routing,
    solve_nn_2opt,
)
from src.closed_loop_sim import build_road_graph, run_closed_loop_sumo, shortest_path_tt_and_energy
from src.quantum_solvers import solve_qubo_neal, solve_qubo_qaoa
from src.qubo_model import QUBORoutingInstance, build_qubo_matrix

RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def make_sumo_graph_instance(
    G, all_nodes: List[str], n_customers: int, congestion_factor: float = 1.8, seed: int = 42, penalty_scale: float = 1.35
) -> QUBORoutingInstance:
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(all_nodes, size=n_customers + 1, replace=False))
    for u, v, d in G.edges(data=True):
        d["live_tt"] = d["free_tt"] * rng.uniform(1.0, congestion_factor)

    m = len(chosen)
    tt_mat = np.zeros((m, m), dtype=float)
    en_mat = np.zeros((m, m), dtype=float)
    cost_mat = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            tt, en, _ = shortest_path_tt_and_energy(G, chosen[i], chosen[j])
            tt_mat[i, j] = tt
            en_mat[i, j] = en
            cost_mat[i, j] = tt + 0.02 * en

    tw_s = np.concatenate([[0.0], rng.uniform(0.0, 180.0, size=n_customers)])
    tw_e = np.concatenate([[1e6], tw_s[1:] + rng.uniform(220.0, 520.0, size=n_customers)])
    svc = np.concatenate([[0.0], np.full(n_customers, 20.0)])
    return QUBORoutingInstance(
        node_ids=chosen,
        cost_matrix=cost_mat,
        travel_times=tt_mat,
        energies_wh=en_mat,
        tw_starts=tw_s,
        tw_ends=tw_e,
        service_times=svc,
        penalty_scale=penalty_scale,
    )


def run_exp1_mixer_ablation() -> pd.DataFrame:
    print("\n=== Q1 Exp 1: QAOA X-Mixer vs Constraint-Preserving XY-Mixer (N=3, 4) ===")
    net_path = str(ROOT / "sumo_scenarios" / "grid5x5" / "grid5x5.net.xml")
    G, nodes = build_road_graph(net_path)
    all_nodes = sorted(nodes.keys())
    rows: List[Dict[str, object]] = []

    # N=3 (9 qubits, 5 seeds)
    for seed in (101, 102, 103, 104, 105):
        inst = make_sumo_graph_instance(G, all_nodes, 3, seed=seed)
        _, ex = solve_exact_routing(inst)
        opt = ex["total_cost"]

        for name, fn in [
            ("Exact_MILP_HiGHS", lambda: solve_exact_milp_pulp(inst)),
            ("NN_2opt", lambda: solve_nn_2opt(inst)),
            ("ALNS_lite", lambda: solve_alns_lite(inst, n_iters=250, seed=seed)),
            ("Anneal_Neal_QUBO", lambda: solve_qubo_neal(inst, num_reads=200, num_sweeps=400, seed=seed, apply_2opt=False)),
        ]:
            _, ev = fn()
            rows.append({
                "n_customers": 3, "n_qubits": 9, "seed": seed, "method": name,
                "mixer": "none", "p_layers": 0, "noisy": False,
                "cost": ev["total_cost"], "opt_cost": opt,
                "approx_ratio": round(ev["total_cost"] / max(opt, 1e-6), 4),
                "gap_pct": round(100.0 * (ev["total_cost"] - opt) / max(opt, 1e-6), 2),
                "raw_feas_rate": ev.get("raw_feasibility_rate", 1.0),
                "circuit_depth": 0, "two_qubit_gates": 0, "runtime_s": ev["runtime_s"],
            })

        q_configs = [
            ("QAOA_X_Ideal_p1", "x", 1, False, 512, 30),
            ("QAOA_X_Ideal_p2", "x", 2, False, 512, 30),
            ("QAOA_X_Noisy_p1", "x", 1, True, 512, 25),
            ("QAOA_XY_Ideal_p1", "xy", 1, False, 512, 30),
            ("QAOA_XY_Ideal_p2", "xy", 2, False, 512, 30),
            ("QAOA_XY_Noisy_p1", "xy", 1, True, 512, 25),
        ]
        for label, mixer, p, noisy, shots, iters in q_configs:
            _, ev = solve_qubo_qaoa(
                inst, p_layers=p, shots=shots, max_iter=iters, noisy=noisy, seed=seed, apply_2opt=False, mixer_type=mixer
            )
            rows.append({
                "n_customers": 3, "n_qubits": 9, "seed": seed, "method": label,
                "mixer": mixer, "p_layers": p, "noisy": noisy,
                "cost": ev["total_cost"], "opt_cost": opt,
                "approx_ratio": round(ev["total_cost"] / max(opt, 1e-6), 4),
                "gap_pct": round(100.0 * (ev["total_cost"] - opt) / max(opt, 1e-6), 2),
                "raw_feas_rate": ev["raw_feasibility_rate"],
                "circuit_depth": ev["circuit_depth"],
                "two_qubit_gates": ev["two_qubit_gates"],
                "runtime_s": ev["runtime_s"],
            })
        print(f"  N=3 seed={seed} done (XY p=1 feas={rows[-3]['raw_feas_rate']:.3f} vs X p=1 feas={rows[-6]['raw_feas_rate']:.3f})")

    # N=4 (16 qubits, 3 seeds)
    for seed in (201, 202, 203):
        inst = make_sumo_graph_instance(G, all_nodes, 4, seed=seed)
        _, ex = solve_exact_routing(inst)
        opt = ex["total_cost"]
        for name, fn in [
            ("Exact_MILP_HiGHS", lambda: solve_exact_milp_pulp(inst)),
            ("Anneal_Neal_QUBO", lambda: solve_qubo_neal(inst, num_reads=200, num_sweeps=400, seed=seed, apply_2opt=False)),
            ("QAOA_X_Ideal_p1", lambda: solve_qubo_qaoa(inst, p_layers=1, shots=256, max_iter=20, noisy=False, seed=seed, mixer_type="x")),
            ("QAOA_XY_Ideal_p1", lambda: solve_qubo_qaoa(inst, p_layers=1, shots=256, max_iter=20, noisy=False, seed=seed, mixer_type="xy")),
        ]:
            _, ev = fn()
            rows.append({
                "n_customers": 4, "n_qubits": 16, "seed": seed, "method": name,
                "mixer": "xy" if "XY" in name else ("x" if "QAOA_X" in name else "none"),
                "p_layers": 1 if "p1" in name else 0, "noisy": False,
                "cost": ev["total_cost"], "opt_cost": opt,
                "approx_ratio": round(ev["total_cost"] / max(opt, 1e-6), 4),
                "gap_pct": round(100.0 * (ev["total_cost"] - opt) / max(opt, 1e-6), 2),
                "raw_feas_rate": ev.get("raw_feasibility_rate", 1.0),
                "circuit_depth": ev.get("circuit_depth", 0),
                "two_qubit_gates": ev.get("two_qubit_gates", 0),
                "runtime_s": ev["runtime_s"],
            })
        print(f"  N=4 seed={seed} done (XY p=1 feas={rows[-1]['raw_feas_rate']:.3f} vs X p=1 feas={rows[-2]['raw_feas_rate']:.3f})")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "q1_exp1_mixer_ablation.csv", index=False)
    print(f"Saved q1_exp1_mixer_ablation.csv ({len(df)} rows)")
    return df


def run_exp2_scalability_and_penalty() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Q1 Exp 2: Scalability (N=3..8) & Penalty Sensitivity (N=5) ===")
    net_path = str(ROOT / "sumo_scenarios" / "grid5x5" / "grid5x5.net.xml")
    G, nodes = build_road_graph(net_path)
    all_nodes = sorted(nodes.keys())

    rows: List[Dict[str, object]] = []
    for n_cust in (3, 4, 5, 6, 7, 8):
        for seed in (301, 302, 303, 304, 305):
            inst = make_sumo_graph_instance(G, all_nodes, n_cust, seed=seed)
            _, _, diag = build_qubo_matrix(inst)
            _, ex = solve_exact_routing(inst)
            opt = ex["total_cost"]

            _, milp_ev = solve_exact_milp_pulp(inst, time_limit_s=15)
            _, nn_ev = solve_nn_2opt(inst)
            _, alns_ev = solve_alns_lite(inst, n_iters=300, seed=seed)
            _, neal_raw = solve_qubo_neal(inst, num_reads=300, num_sweeps=500, seed=seed, apply_2opt=False)
            _, neal_hyb = solve_qubo_neal(inst, num_reads=300, num_sweeps=500, seed=seed, apply_2opt=True)

            for name, ev, feas in [
                ("Exact_MILP_HiGHS", milp_ev, 1.0),
                ("NN_2opt", nn_ev, 1.0),
                ("ALNS_lite", alns_ev, 1.0),
                ("Neal_QUBO_Raw", neal_raw, neal_raw["raw_feasibility_rate"]),
                ("Neal_QUBO_Hybrid", neal_hyb, neal_hyb["raw_feasibility_rate"]),
            ]:
                rows.append({
                    "n_customers": n_cust, "n_qubits": int(diag["n_qubits"]),
                    "lambda_penalty": float(diag["lambda_penalty"]), "seed": seed,
                    "method": name, "cost": ev["total_cost"], "opt_cost": opt,
                    "gap_pct": round(100.0 * (ev["total_cost"] - opt) / max(opt, 1e-6), 2),
                    "raw_feas_rate": feas, "runtime_s": ev["runtime_s"],
                })
        print(f"  Scalability N={n_cust} ({n_cust*n_cust} qubits) done")

    df_scale = pd.DataFrame(rows)
    df_scale.to_csv(RES / "q1_exp2_scalability.csv", index=False)

    # Penalty sensitivity at N=5 (25 qubits)
    pen_rows: List[Dict[str, object]] = []
    for rho in (0.15, 0.35, 0.60, 1.00, 1.35, 2.00, 3.00):
        for seed in (401, 402, 403, 404, 405):
            inst = make_sumo_graph_instance(G, all_nodes, 5, seed=seed, penalty_scale=rho)
            _, ex = solve_exact_routing(inst)
            opt = ex["total_cost"]
            _, ev_raw = solve_qubo_neal(inst, num_reads=300, num_sweeps=500, seed=seed, apply_2opt=False)
            pen_rows.append({
                "rho": rho, "seed": seed, "n_qubits": 25,
                "raw_feas_rate": ev_raw["raw_feasibility_rate"],
                "gap_pct": round(100.0 * (ev_raw["total_cost"] - opt) / max(opt, 1e-6), 2),
                "lambda_penalty": ev_raw["lambda_penalty"],
            })
    df_pen = pd.DataFrame(pen_rows)
    df_pen.to_csv(RES / "q1_exp2_penalty_sensitivity.csv", index=False)
    print(f"Saved q1_exp2_scalability.csv ({len(df_scale)} rows) & q1_exp2_penalty_sensitivity.csv ({len(df_pen)} rows)")
    return df_scale, df_pen


def run_exp3_tier1_sumo() -> pd.DataFrame:
    print("\n=== Q1 Exp 3: Tier-1 Grid5x5 Closed-Loop SUMO (3 seeds x 4 regimes incl. Incident) ===")
    base = ROOT / "sumo_scenarios" / "grid5x5"
    net_path = str(base / "grid5x5.net.xml")
    meta_path = str(base / "scenario_meta.json")
    rows: List[Dict[str, object]] = []

    regimes = [
        ("low", "grid5x5_low.sumocfg", False),
        ("moderate", "grid5x5_moderate.sumocfg", False),
        ("congested", "grid5x5_congested.sumocfg", False),
        ("incident", "grid5x5_congested.sumocfg", True),
    ]
    for r_name, cfg_name, is_inc in regimes:
        cfg = str(base / cfg_name)
        for solver in ("static_nn", "nn_2opt", "alns", "neal_qubo"):
            for seed in (42, 43, 44):
                kpi = run_closed_loop_sumo(
                    sumocfg_path=cfg, net_xml_path=net_path, meta_json_path=meta_path,
                    solver_name=solver, n_vehicles=5, max_cluster_size=4,
                    sim_end_s=1800, epoch_interval_s=120, seed=seed, incident=is_inc,
                )
                kpi["regime"] = r_name
                kpi["seed"] = seed
                rows.append(kpi)
        print(f"  Tier-1 regime={r_name} complete (12 runs)")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "q1_exp3_tier1_sumo.csv", index=False)
    print(f"Saved q1_exp3_tier1_sumo.csv ({len(df)} rows)")
    return df


def run_exp4_tier2_sumo() -> pd.DataFrame:
    print("\n=== Q1 Exp 4: Tier-2 Grid8x8 Scaled Urban District (40 orders, 8 EVs, 4 chargers) ===")
    base = ROOT / "sumo_scenarios" / "grid8x8"
    net_path = str(base / "grid8x8.net.xml")
    meta_path = str(base / "scenario_meta.json")
    rows: List[Dict[str, object]] = []

    regimes = [
        ("moderate", "grid8x8_moderate.sumocfg", False),
        ("congested", "grid8x8_congested.sumocfg", False),
        ("incident", "grid8x8_congested.sumocfg", True),
    ]
    for r_name, cfg_name, is_inc in regimes:
        cfg = str(base / cfg_name)
        for solver in ("static_nn", "nn_2opt", "alns", "neal_qubo"):
            kpi = run_closed_loop_sumo(
                sumocfg_path=cfg, net_xml_path=net_path, meta_json_path=meta_path,
                solver_name=solver, n_vehicles=8, max_cluster_size=4,
                sim_end_s=1800, epoch_interval_s=120, seed=42, incident=is_inc,
            )
            kpi["regime"] = r_name
            kpi["seed"] = 42
            rows.append(kpi)
        print(f"  Tier-2 regime={r_name} complete (4 runs)")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "q1_exp4_tier2_sumo.csv", index=False)
    print(f"Saved q1_exp4_tier2_sumo.csv ({len(df)} rows)")
    return df


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_exp1_mixer_ablation()
    run_exp2_scalability_and_penalty()
    run_exp3_tier1_sumo()
    run_exp4_tier2_sumo()
    print(f"\nAll Q1 experiments finished in {time.perf_counter() - t0:.1f}s")
