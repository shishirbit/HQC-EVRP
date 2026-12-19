"""
Experiment Runner for IEEE Transactions Paper:
'Congestion-Aware Hybrid Quantum-Classical Rolling-Horizon Optimization
 for Dynamic Electric Urban Freight Routing (HQC-EVRP)'

Runs:
  Exp 1: Exactness, Optimality Gap, Noise & Depth Ablation (N=3, 4; 9 & 16 qubits)
  Exp 2: Scalability Analysis (N=3..7; 9..49 qubits)
  Exp 3: Closed-Loop SUMO Microscopic Traffic Evaluation (Low / Moderate / Congested)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# Ensure project root is importable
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


RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_sumo_graph_instance(
    G,
    all_nodes: List[str],
    n_customers: int,
    congestion_factor: float = 1.6,
    seed: int = 42,
) -> QUBORoutingInstance:
    """Create a realistic SUMO-topology EVRP cluster instance with synthetic peak congestion."""
    rng = np.random.default_rng(seed)
    chosen = list(rng.choice(all_nodes, size=n_customers + 1, replace=False))

    # Perturb edge weights with congestion multipliers
    for u, v, d in G.edges(data=True):
        mult = rng.uniform(1.0, congestion_factor)
        d["live_tt"] = d["free_tt"] * mult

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
    )


def run_exp1_quantum_exactness() -> pd.DataFrame:
    """Exp 1: QAOA (ideal vs noisy, p=1,2) vs Neal Annealing vs Classical Baselines."""
    print("\n=== Experiment 1: Quantum Exactness & Noise Ablation (N=3,4) ===")
    net_path = str(ROOT / "sumo_scenarios" / "grid5x5" / "grid5x5.net.xml")
    G, nodes = build_road_graph(net_path)
    all_nodes = sorted(nodes.keys())

    rows: List[Dict[str, object]] = []
    # Run 3 seeds for N=3 (9 qubits) and 2 seeds for N=4 (16 qubits, QAOA statevector is fast at 9q, moderate at 16q)
    configs = [
        (3, [101, 102, 103], True),   # run noisy + ideal QAOA p=1,2 on 9 qubits
        (4, [201, 202], False),       # run ideal QAOA p=1 on 16 qubits + neal + classical
    ]

    for n_cust, seeds, run_full_qaoa in configs:
        for seed in seeds:
            inst = make_sumo_graph_instance(G, all_nodes, n_customers=n_cust, congestion_factor=1.8, seed=seed)
            _, exact_ev = solve_exact_routing(inst)
            opt_cost = exact_ev["total_cost"]

            # Exact MILP PuLP
            _, milp_ev = solve_exact_milp_pulp(inst)
            rows.append({
                "n_customers": n_cust, "n_qubits": n_cust * n_cust, "seed": seed,
                "method": "Exact_MILP_CBC", "p_layers": 0, "noisy": False,
                "cost": milp_ev["total_cost"], "opt_cost": opt_cost,
                "approx_ratio": round(milp_ev["total_cost"] / max(opt_cost, 1e-6), 4),
                "gap_pct": round(100.0 * (milp_ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                "raw_feas_rate": 1.0, "circuit_depth": 0, "two_qubit_gates": 0,
                "runtime_s": milp_ev["runtime_s"],
            })

            # NN + 2-opt
            _, nn_ev = solve_nn_2opt(inst)
            rows.append({
                "n_customers": n_cust, "n_qubits": n_cust * n_cust, "seed": seed,
                "method": "NN_2opt", "p_layers": 0, "noisy": False,
                "cost": nn_ev["total_cost"], "opt_cost": opt_cost,
                "approx_ratio": round(nn_ev["total_cost"] / max(opt_cost, 1e-6), 4),
                "gap_pct": round(100.0 * (nn_ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                "raw_feas_rate": 1.0, "circuit_depth": 0, "two_qubit_gates": 0,
                "runtime_s": nn_ev["runtime_s"],
            })

            # ALNS-lite
            _, alns_ev = solve_alns_lite(inst, n_iters=250, seed=seed)
            rows.append({
                "n_customers": n_cust, "n_qubits": n_cust * n_cust, "seed": seed,
                "method": "ALNS_lite", "p_layers": 0, "noisy": False,
                "cost": alns_ev["total_cost"], "opt_cost": opt_cost,
                "approx_ratio": round(alns_ev["total_cost"] / max(opt_cost, 1e-6), 4),
                "gap_pct": round(100.0 * (alns_ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                "raw_feas_rate": 1.0, "circuit_depth": 0, "two_qubit_gates": 0,
                "runtime_s": alns_ev["runtime_s"],
            })

            # D-Wave Ocean Neal Simulated Annealing (raw QUBO + repair, no 2-opt to show native quality)
            _, neal_ev = solve_qubo_neal(inst, num_reads=200, num_sweeps=400, seed=seed, apply_2opt=False)
            rows.append({
                "n_customers": n_cust, "n_qubits": n_cust * n_cust, "seed": seed,
                "method": "Anneal_Neal_QUBO", "p_layers": 0, "noisy": False,
                "cost": neal_ev["total_cost"], "opt_cost": opt_cost,
                "approx_ratio": round(neal_ev["total_cost"] / max(opt_cost, 1e-6), 4),
                "gap_pct": round(100.0 * (neal_ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                "raw_feas_rate": neal_ev["raw_feasibility_rate"], "circuit_depth": 0, "two_qubit_gates": 0,
                "runtime_s": neal_ev["runtime_s"],
            })

            if run_full_qaoa:
                for p in (1, 2):
                    for noisy in (False, True):
                        label = f"QAOA_{'Noisy' if noisy else 'Ideal'}_p{p}"
                        _, q_ev = solve_qubo_qaoa(
                            inst, p_layers=p, shots=512, max_iter=35, noisy=noisy, seed=seed, apply_2opt=False
                        )
                        rows.append({
                            "n_customers": n_cust, "n_qubits": n_cust * n_cust, "seed": seed,
                            "method": label, "p_layers": p, "noisy": noisy,
                            "cost": q_ev["total_cost"], "opt_cost": opt_cost,
                            "approx_ratio": round(q_ev["total_cost"] / max(opt_cost, 1e-6), 4),
                            "gap_pct": round(100.0 * (q_ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                            "raw_feas_rate": q_ev["raw_feasibility_rate"],
                            "circuit_depth": q_ev["circuit_depth"],
                            "two_qubit_gates": q_ev["two_qubit_gates"],
                            "runtime_s": q_ev["runtime_s"],
                        })
                        print(f"  [N={n_cust} s={seed}] {label}: gap={rows[-1]['gap_pct']}%, feas={q_ev['raw_feasibility_rate']:.3f}, t={q_ev['runtime_s']:.2f}s")
            else:
                # For N=4 (16 qubits), measure ideal QAOA p=1 circuit metrics & optimization (fewer shots for tractable CPU sim)
                _, q_ev = solve_qubo_qaoa(
                    inst, p_layers=1, shots=256, max_iter=20, noisy=False, seed=seed, apply_2opt=False
                )
                rows.append({
                    "n_customers": n_cust, "n_qubits": n_cust * n_cust, "seed": seed,
                    "method": "QAOA_Ideal_p1", "p_layers": 1, "noisy": False,
                    "cost": q_ev["total_cost"], "opt_cost": opt_cost,
                    "approx_ratio": round(q_ev["total_cost"] / max(opt_cost, 1e-6), 4),
                    "gap_pct": round(100.0 * (q_ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                    "raw_feas_rate": q_ev["raw_feasibility_rate"],
                    "circuit_depth": q_ev["circuit_depth"],
                    "two_qubit_gates": q_ev["two_qubit_gates"],
                    "runtime_s": q_ev["runtime_s"],
                })
                print(f"  [N={n_cust} s={seed}] QAOA_Ideal_p1: gap={rows[-1]['gap_pct']}%, feas={q_ev['raw_feasibility_rate']:.3f}, t={q_ev['runtime_s']:.2f}s")

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "exp1_quantum_exactness.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df)} rows)")
    return df


def run_exp2_scalability() -> pd.DataFrame:
    """Exp 2: Qubit, Penalty, Feasibility & Runtime Scaling across N=3..7 (9..49 qubits)."""
    print("\n=== Experiment 2: Scalability & Encoding Analysis (N=3..7) ===")
    net_path = str(ROOT / "sumo_scenarios" / "grid5x5" / "grid5x5.net.xml")
    G, nodes = build_road_graph(net_path)
    all_nodes = sorted(nodes.keys())

    rows: List[Dict[str, object]] = []
    for n_cust in (3, 4, 5, 6, 7):
        for seed in (301, 302, 303):
            inst = make_sumo_graph_instance(G, all_nodes, n_customers=n_cust, congestion_factor=1.8, seed=seed)
            _, _, diag = build_qubo_matrix(inst)
            _, exact_ev = solve_exact_routing(inst)
            opt_cost = exact_ev["total_cost"]

            _, milp_ev = solve_exact_milp_pulp(inst)
            _, nn_ev = solve_nn_2opt(inst)
            _, alns_ev = solve_alns_lite(inst, n_iters=300, seed=seed)
            _, neal_ev = solve_qubo_neal(inst, num_reads=300, num_sweeps=500, seed=seed, apply_2opt=True)
            _, neal_raw_ev = solve_qubo_neal(inst, num_reads=300, num_sweeps=500, seed=seed, apply_2opt=False)

            for name, ev, feas in [
                ("Exact_MILP_CBC", milp_ev, 1.0),
                ("NN_2opt", nn_ev, 1.0),
                ("ALNS_lite", alns_ev, 1.0),
                ("Neal_QUBO_Raw", neal_raw_ev, neal_raw_ev["raw_feasibility_rate"]),
                ("Neal_QUBO_Hybrid", neal_ev, neal_ev["raw_feasibility_rate"]),
            ]:
                rows.append({
                    "n_customers": n_cust,
                    "n_qubits": int(diag["n_qubits"]),
                    "lambda_penalty": float(diag["lambda_penalty"]),
                    "seed": seed,
                    "method": name,
                    "cost": ev["total_cost"],
                    "opt_cost": opt_cost,
                    "gap_pct": round(100.0 * (ev["total_cost"] - opt_cost) / max(opt_cost, 1e-6), 2),
                    "raw_feas_rate": feas,
                    "runtime_s": ev["runtime_s"],
                })
        print(f"  Completed N={n_cust} ({n_cust*n_cust} qubits)")

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "exp2_scalability.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df)} rows)")
    return df


def run_exp3_closed_loop_sumo() -> pd.DataFrame:
    """Exp 3: Closed-Loop SUMO Microscopic Co-Simulation across Low, Moderate, Congested regimes."""
    print("\n=== Experiment 3: Closed-Loop SUMO Co-Simulation (Grid 5x5) ===")
    base = ROOT / "sumo_scenarios" / "grid5x5"
    net_path = str(base / "grid5x5.net.xml")
    meta_path = str(base / "scenario_meta.json")

    rows: List[Dict[str, object]] = []
    for sat in ("low", "moderate", "congested"):
        cfg_path = str(base / f"grid5x5_{sat}.sumocfg")
        for solver in ("static_nn", "nn_2opt", "alns", "neal_qubo"):
            print(f"  Running SUMO [{sat}] solver={solver} ...")
            kpi = run_closed_loop_sumo(
                sumocfg_path=cfg_path,
                net_xml_path=net_path,
                meta_json_path=meta_path,
                solver_name=solver,
                n_vehicles=5,
                max_cluster_size=4,
                sim_end_s=1500,
                epoch_interval_s=180,
                seed=42,
                use_gui=False,
            )
            kpi["saturation"] = sat
            rows.append(kpi)
            print(
                f"    -> served={kpi['n_orders_served']}/{kpi['n_orders_total']}, "
                f"on_time={kpi['on_time_rate']:.2%}, "
                f"avg_deliv={kpi['avg_delivery_time_s']}s, "
                f"energy={kpi['fleet_energy_kwh']}kWh, "
                f"bg_spd={kpi['bg_avg_speed_mps']}m/s"
            )

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "exp3_sumo_closed_loop.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    t0 = time.perf_counter()
    df1 = run_exp1_quantum_exactness()
    df2 = run_exp2_scalability()
    df3 = run_exp3_closed_loop_sumo()
    print(f"\nAll experiments finished in {time.perf_counter() - t0:.1f}s")
