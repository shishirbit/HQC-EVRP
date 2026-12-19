"""
Generate IEEE Transactions-quality vector PDF and high-DPI PNG figures from results CSVs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

# IEEE Transactions clean visual styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def plot_exp1():
    df = pd.read_csv(RES / "exp1_quantum_exactness.csv")
    df3 = df[df["n_customers"] == 3].copy()

    summary = df3.groupby("method", as_index=False).agg(
        gap_mean=("gap_pct", "mean"),
        gap_std=("gap_pct", "std"),
        feas_mean=("raw_feas_rate", "mean"),
        rt_mean=("runtime_s", "mean"),
    )
    order = [
        "Exact_MILP_CBC", "NN_2opt", "ALNS_lite", "Anneal_Neal_QUBO",
        "QAOA_Ideal_p1", "QAOA_Ideal_p2", "QAOA_Noisy_p1", "QAOA_Noisy_p2",
    ]
    summary["ord"] = summary["method"].apply(lambda x: order.index(x) if x in order else 99)
    summary = summary.sort_values("ord")

    short_labels = {
        "Exact_MILP_CBC": "MILP\n(CBC)",
        "NN_2opt": "NN+\n2-opt",
        "ALNS_lite": "ALNS",
        "Anneal_Neal_QUBO": "Anneal\n(QUBO)",
        "QAOA_Ideal_p1": "QAOA\nIdeal p=1",
        "QAOA_Ideal_p2": "QAOA\nIdeal p=2",
        "QAOA_Noisy_p1": "QAOA\nNoisy p=1",
        "QAOA_Noisy_p2": "QAOA\nNoisy p=2",
    }
    labels = [short_labels.get(m, m) for m in summary["method"]]
    colors = ["#2b4c7e", "#5b8e7d", "#4c956c", "#e07a5f", "#6a4c93", "#8a5a44", "#c1121f", "#9d0208"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.3))

    x = np.arange(len(labels))
    ax1.bar(x, summary["gap_mean"], yerr=summary["gap_std"].fillna(0), capsize=3, color=colors[:len(x)], edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Optimality Gap (%)")
    ax1.set_title("(a) Optimality Gap vs. Exact Optimum (N=3, 9 Qubits)")

    ax2.bar(x, summary["feas_mean"] * 100.0, color=colors[:len(x)], edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("Raw Feasibility Rate (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) Pre-Repair Constraint Feasibility Rate")

    fig.tight_layout()
    fig.savefig(RES / "fig1_quantum_exactness.pdf", bbox_inches="tight")
    fig.savefig(RES / "fig1_quantum_exactness.png", bbox_inches="tight", dpi=250)
    plt.close(fig)
    print("Saved fig1_quantum_exactness.{pdf,png}")


def plot_exp2():
    df = pd.read_csv(RES / "exp2_scalability.csv")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 3.1))

    # (a) Qubit count scaling O(N^2)
    q_df = df.groupby("n_customers", as_index=False)["n_qubits"].first()
    ax1.plot(q_df["n_customers"], q_df["n_qubits"], "o-", color="#2b4c7e", linewidth=1.8, markersize=5)
    ax1.set_xlabel("Cluster Size N (Customers)")
    ax1.set_ylabel("Required Qubits (N²)")
    ax1.set_title("(a) Qubit Scaling")
    for _, row in q_df.iterrows():
        ax1.annotate(f"{int(row['n_qubits'])}", (row["n_customers"], row["n_qubits"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)

    # (b) Optimality Gap vs N
    palette = {
        "Exact_MILP_CBC": ("#2b4c7e", "s", "MILP (CBC)"),
        "NN_2opt": ("#5b8e7d", "^", "NN+2-opt"),
        "ALNS_lite": ("#2a9d8f", "d", "ALNS-lite"),
        "Neal_QUBO_Raw": ("#e76f51", "o", "Anneal (Raw)"),
        "Neal_QUBO_Hybrid": ("#6a4c93", "P", "Anneal (Hybrid)"),
    }
    for m, (col, mk, lbl) in palette.items():
        sub = df[df["method"] == m].groupby("n_customers", as_index=False)["gap_pct"].mean()
        if not sub.empty:
            ax2.plot(sub["n_customers"], sub["gap_pct"], marker=mk, color=col, label=lbl, linewidth=1.5, markersize=5)
    ax2.set_xlabel("Cluster Size N (Customers)")
    ax2.set_ylabel("Mean Optimality Gap (%)")
    ax2.set_title("(b) Solution Quality Scaling")
    ax2.legend(frameon=True, fontsize=7)

    # (c) Solver Runtime vs N (log scale)
    for m, (col, mk, lbl) in palette.items():
        sub = df[df["method"] == m].groupby("n_customers", as_index=False)["runtime_s"].mean()
        if not sub.empty:
            ax3.plot(sub["n_customers"], sub["runtime_s"] * 1000.0, marker=mk, color=col, label=lbl, linewidth=1.5, markersize=5)
    ax3.set_yscale("log")
    ax3.set_xlabel("Cluster Size N (Customers)")
    ax3.set_ylabel("Mean Runtime (ms, log scale)")
    ax3.set_title("(c) Wall-Clock Runtime Scaling")
    ax3.legend(frameon=True, fontsize=7)

    fig.tight_layout()
    fig.savefig(RES / "fig2_scalability.pdf", bbox_inches="tight")
    fig.savefig(RES / "fig2_scalability.png", bbox_inches="tight", dpi=250)
    plt.close(fig)
    print("Saved fig2_scalability.{pdf,png}")


def plot_exp3():
    df = pd.read_csv(RES / "exp3_sumo_closed_loop.csv")
    sats = ["low", "moderate", "congested"]
    solvers = ["static_nn", "nn_2opt", "alns", "neal_qubo"]
    labels = {"static_nn": "Static NN", "nn_2opt": "Dyn NN+2-opt", "alns": "Dyn ALNS", "neal_qubo": "HQC-Anneal"}
    colors = {"static_nn": "#8d99ae", "nn_2opt": "#5b8e7d", "alns": "#2a9d8f", "neal_qubo": "#6a4c93"}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 3.1))
    w = 0.19
    x = np.arange(len(sats))

    for i, s in enumerate(solvers):
        sub = df[df["solver"] == s].set_index("saturation").reindex(sats)
        ax1.bar(x + (i - 1.5) * w, sub["avg_delivery_time_s"], width=w, color=colors[s], edgecolor="black", linewidth=0.4, label=labels[s])
        ax2.bar(x + (i - 1.5) * w, sub["on_time_rate"] * 100.0, width=w, color=colors[s], edgecolor="black", linewidth=0.4, label=labels[s])
        ax3.bar(x + (i - 1.5) * w, sub["fleet_energy_kwh"], width=w, color=colors[s], edgecolor="black", linewidth=0.4, label=labels[s])

    for ax, title, ylabel in [
        (ax1, "(a) Avg. Delivery Time (SUMO)", "Time (s)"),
        (ax2, "(b) On-Time Delivery Rate", "On-Time (%)"),
        (ax3, "(c) EV Fleet Energy Consumption", "Energy (kWh)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(["Low\n(40%)", "Moderate\n(70%)", "Congested\n(95%)"])
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax2.legend(frameon=True, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(RES / "fig3_sumo_closed_loop.pdf", bbox_inches="tight")
    fig.savefig(RES / "fig3_sumo_closed_loop.png", bbox_inches="tight", dpi=250)
    plt.close(fig)
    print("Saved fig3_sumo_closed_loop.{pdf,png}")


if __name__ == "__main__":
    plot_exp1()
    plot_exp2()
    plot_exp3()
