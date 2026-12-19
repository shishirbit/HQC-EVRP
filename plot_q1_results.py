"""
Generate publication-grade IEEE Transactions / SCI Q1 vector PDF and high-DPI PNG figures
from the multi-seed Q1 experiment CSVs.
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

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 220,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def plot_q1_exp1():
    df = pd.read_csv(RES / "q1_exp1_mixer_ablation.csv")
    df3 = df[df["n_customers"] == 3].copy()

    order = [
        "Exact_MILP_HiGHS", "NN_2opt", "ALNS_lite", "Anneal_Neal_QUBO",
        "QAOA_X_Ideal_p1", "QAOA_XY_Ideal_p1",
        "QAOA_X_Ideal_p2", "QAOA_XY_Ideal_p2",
        "QAOA_X_Noisy_p1", "QAOA_XY_Noisy_p1",
    ]
    short = {
        "Exact_MILP_HiGHS": "MILP\n(HiGHS)",
        "NN_2opt": "NN+\n2-opt",
        "ALNS_lite": "ALNS",
        "Anneal_Neal_QUBO": "Anneal\nQUBO",
        "QAOA_X_Ideal_p1": "X-QAOA\nId. p=1",
        "QAOA_XY_Ideal_p1": "XY-QAOA\nId. p=1",
        "QAOA_X_Ideal_p2": "X-QAOA\nId. p=2",
        "QAOA_XY_Ideal_p2": "XY-QAOA\nId. p=2",
        "QAOA_X_Noisy_p1": "X-QAOA\nNsy p=1",
        "QAOA_XY_Noisy_p1": "XY-QAOA\nNsy p=1",
    }
    colors = [
        "#2b4c7e", "#5b8e7d", "#2a9d8f", "#e07a5f",
        "#6a4c93", "#3a86ff", "#8338ec", "#00b4d8", "#c1121f", "#fb8500",
    ]

    summary = df3.groupby("method", as_index=False).agg(
        gap_m=("gap_pct", "mean"), gap_s=("gap_pct", "std"),
        feas_m=("raw_feas_rate", "mean"), feas_s=("raw_feas_rate", "std"),
    )
    summary["ord"] = summary["method"].apply(lambda x: order.index(x) if x in order else 99)
    summary = summary.sort_values("ord")

    x = np.arange(len(summary))
    labels = [short.get(m, m) for m in summary["method"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax1.bar(x, summary["gap_m"], yerr=summary["gap_s"].fillna(0), capsize=2.5,
            color=colors[:len(x)], edgecolor="black", linewidth=0.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.7)
    ax1.set_ylabel("Optimality Gap (%)")
    ax1.set_title("(a) Mean Optimality Gap vs. Exact Optimum (N=3, 5 seeds)")

    ax2.bar(x, summary["feas_m"] * 100.0, yerr=summary["feas_s"].fillna(0) * 100.0, capsize=2.5,
            color=colors[:len(x)], edgecolor="black", linewidth=0.45)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.7)
    ax2.set_ylabel("Raw Feasibility Rate (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("(b) Pre-Repair Feasibility: X-Mixer vs. XY-Mixer")

    fig.tight_layout()
    fig.savefig(RES / "q1_fig1_mixer_ablation.pdf", bbox_inches="tight")
    fig.savefig(RES / "q1_fig1_mixer_ablation.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved q1_fig1_mixer_ablation.{pdf,png}")


def plot_q1_exp2():
    df = pd.read_csv(RES / "q1_exp2_scalability.csv")
    df_pen = pd.read_csv(RES / "q1_exp2_penalty_sensitivity.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.2))

    palette = {
        "Exact_MILP_HiGHS": ("#2b4c7e", "s", "MILP (HiGHS)"),
        "NN_2opt": ("#5b8e7d", "^", "NN+2-opt"),
        "ALNS_lite": ("#2a9d8f", "d", "ALNS-lite"),
        "Neal_QUBO_Raw": ("#e76f51", "o", "Anneal (Raw)"),
        "Neal_QUBO_Hybrid": ("#6a4c93", "P", "Anneal (Hybrid)"),
    }
    for m, (col, mk, lbl) in palette.items():
        sub = df[df["method"] == m].groupby("n_customers", as_index=False).agg(
            g_m=("gap_pct", "mean"), g_s=("gap_pct", "std"),
            t_m=("runtime_s", "mean"),
        )
        if not sub.empty:
            ax1.errorbar(sub["n_customers"], sub["g_m"], yerr=sub["g_s"].fillna(0),
                         marker=mk, color=col, label=lbl, linewidth=1.4, markersize=4.5, capsize=2)
            ax2.plot(sub["n_customers"], sub["t_m"] * 1000.0,
                     marker=mk, color=col, label=lbl, linewidth=1.4, markersize=4.5)

    ax1.set_xlabel("Cluster Size N (Qubits = N²)")
    ax1.set_ylabel("Mean Optimality Gap (%)")
    ax1.set_title("(a) Optimality Gap (N=3..8, 5 seeds)")
    ax1.legend(frameon=True, fontsize=6.7)

    ax2.set_yscale("log")
    ax2.set_xlabel("Cluster Size N (Qubits = N²)")
    ax2.set_ylabel("Runtime (ms, log scale)")
    ax2.set_title("(b) Wall-Clock Solver Runtime")
    ax2.legend(frameon=True, fontsize=6.7)

    # (c) Penalty multiplier sensitivity dual-axis curve at N=5 (25 qubits)
    p_agg = df_pen.groupby("rho", as_index=False).agg(
        feas_m=("raw_feas_rate", "mean"),
        gap_m=("gap_pct", "mean"),
    )
    ax3_r = ax3.twinx()
    l1 = ax3.plot(p_agg["rho"], p_agg["feas_m"] * 100.0, "o-", color="#2b4c7e", linewidth=1.6, label="Raw Feasibility (%)")
    l2 = ax3_r.plot(p_agg["rho"], p_agg["gap_m"], "s--", color="#c1121f", linewidth=1.6, label="Opt. Gap (%)")
    ax3.set_xlabel("Penalty Multiplier ρ")
    ax3.set_ylabel("Raw Feasibility (%)", color="#2b4c7e")
    ax3_r.set_ylabel("Optimality Gap (%)", color="#c1121f")
    ax3.set_title("(c) Penalty Trade-off (N=5, 25 Qubits)")
    ax3.set_ylim(0, 108)
    lines = l1 + l2
    ax3.legend(lines, [l.get_label() for l in lines], frameon=True, fontsize=6.7, loc="center right")

    fig.tight_layout()
    fig.savefig(RES / "q1_fig2_scalability_penalty.pdf", bbox_inches="tight")
    fig.savefig(RES / "q1_fig2_scalability_penalty.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved q1_fig2_scalability_penalty.{pdf,png}")


def plot_q1_exp3():
    df = pd.read_csv(RES / "q1_exp3_tier1_sumo.csv")
    regimes = ["low", "moderate", "congested", "incident"]
    r_labels = ["Low\n(40%)", "Moderate\n(70%)", "Congested\n(95%)", "Congested\n+Incident"]
    solvers = ["static_nn", "nn_2opt", "alns", "neal_qubo"]
    s_labels = {"static_nn": "Static NN", "nn_2opt": "Dyn NN+2opt", "alns": "Dyn ALNS", "neal_qubo": "HQC-Anneal"}
    colors = {"static_nn": "#8d99ae", "nn_2opt": "#5b8e7d", "alns": "#2a9d8f", "neal_qubo": "#6a4c93"}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.2))
    w = 0.19
    x = np.arange(len(regimes))

    for i, s in enumerate(solvers):
        sub = df[df["solver"] == s].groupby("regime").agg(
            dt_m=("avg_delivery_time_s", "mean"), dt_s=("avg_delivery_time_s", "std"),
            ot_m=("on_time_rate", "mean"), ot_s=("on_time_rate", "std"),
            sc_m=("service_completion_rate", "mean"), sc_s=("service_completion_rate", "std"),
        ).reindex(regimes)
        ax1.bar(x + (i - 1.5) * w, sub["dt_m"], yerr=sub["dt_s"].fillna(0), capsize=2,
                width=w, color=colors[s], edgecolor="black", linewidth=0.35, label=s_labels[s])
        ax2.bar(x + (i - 1.5) * w, sub["sc_m"] * 100.0, yerr=sub["sc_s"].fillna(0) * 100.0, capsize=2,
                width=w, color=colors[s], edgecolor="black", linewidth=0.35, label=s_labels[s])
        ax3.bar(x + (i - 1.5) * w, sub["ot_m"] * 100.0, yerr=sub["ot_s"].fillna(0) * 100.0, capsize=2,
                width=w, color=colors[s], edgecolor="black", linewidth=0.35, label=s_labels[s])

    for ax, title, ylabel in [
        (ax1, "(a) Avg. Delivery Time (3 seeds)", "Time (s)"),
        (ax2, "(b) Service Completion Rate", "Completed (%)"),
        (ax3, "(c) On-Time Delivery Rate", "On-Time (%)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax2.set_ylim(0, 115)
    ax3.set_ylim(0, 115)
    ax1.legend(frameon=True, fontsize=6.7, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "q1_fig3_tier1_sumo.pdf", bbox_inches="tight")
    fig.savefig(RES / "q1_fig3_tier1_sumo.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved q1_fig3_tier1_sumo.{pdf,png}")


def plot_q1_exp4():
    ms_path = RES / "q1_exp4_tier2_multiseed.csv"
    df = pd.read_csv(ms_path if ms_path.exists() else (RES / "q1_exp4_tier2_sumo.csv"))
    regimes = ["moderate", "congested", "incident"]
    r_labels = ["Moderate\n(70%)", "Congested\n(95%)", "Congested\n+Incident"]
    solvers = ["static_nn", "nn_2opt", "alns", "neal_qubo"]
    s_labels = {"static_nn": "Static NN", "nn_2opt": "Dyn NN+2opt", "alns": "Dyn ALNS", "neal_qubo": "HQC-Anneal"}
    colors = {"static_nn": "#8d99ae", "nn_2opt": "#5b8e7d", "alns": "#2a9d8f", "neal_qubo": "#6a4c93"}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 3.2))
    w = 0.19
    x = np.arange(len(regimes))

    for i, s in enumerate(solvers):
        sub = df[df["solver"] == s].groupby("regime").agg(
            dt_m=("avg_delivery_time_s", "mean"), dt_s=("avg_delivery_time_s", "std"),
            sc_m=("service_completion_rate", "mean"), sc_s=("service_completion_rate", "std"),
            co_m=("co2_eq_kg", "mean"), co_s=("co2_eq_kg", "std"),
        ).reindex(regimes)
        ax1.bar(x + (i - 1.5) * w, sub["dt_m"], yerr=sub["dt_s"].fillna(0), capsize=2,
                width=w, color=colors[s], edgecolor="black", linewidth=0.35, label=s_labels[s])
        ax2.bar(x + (i - 1.5) * w, sub["sc_m"] * 100.0, yerr=sub["sc_s"].fillna(0) * 100.0, capsize=2,
                width=w, color=colors[s], edgecolor="black", linewidth=0.35, label=s_labels[s])
        ax3.bar(x + (i - 1.5) * w, sub["co_m"], yerr=sub["co_s"].fillna(0), capsize=2,
                width=w, color=colors[s], edgecolor="black", linewidth=0.35, label=s_labels[s])

    for ax, title, ylabel in [
        (ax1, "(a) Tier-2 Avg. Delivery Time (8×8, 3 seeds)", "Time (s)"),
        (ax2, "(b) Tier-2 Completion Rate (40 Orders)", "Completed (%)"),
        (ax3, "(c) Grid-Equiv. EV Emissions", "kg CO₂e"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels, fontsize=7.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax2.set_ylim(0, 114)
    ax1.legend(frameon=True, fontsize=6.7, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "q1_fig4_tier2_sumo.pdf", bbox_inches="tight")
    fig.savefig(RES / "q1_fig4_tier2_sumo.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved q1_fig4_tier2_sumo.{pdf,png}")


if __name__ == "__main__":
    plot_q1_exp1()
    plot_q1_exp2()
    plot_q1_exp3()
    plot_q1_exp4()
