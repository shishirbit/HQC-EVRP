"""
Generate a clean, publication-grade IEEE Access / Transactions System Architecture Diagram
for the Closed-Loop HQC-EVRP Framework (Vector PDF + 300 DPI PNG).
Carefully padded and routed so zero text clips or overlaps any arrow/border.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#111827",
    body_color: str = "#1f2937",
    fontsize_title: float = 8.4,
    fontsize_body: float = 7.0,
    lw: float = 1.2,
    radius: float = 0.012,
    header_bar: str | None = None,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)

    if header_bar is not None:
        hdr_h = min(0.046, h * 0.28)
        hdr = FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h,
            boxstyle=f"round,pad=0.004,rounding_size={radius}",
            facecolor=header_bar,
            edgecolor=edgecolor,
            linewidth=lw,
            zorder=4,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0, y + h - hdr_h / 2.0, title,
            ha="center", va="center", fontsize=fontsize_title, fontweight="bold",
            color="white", zorder=5, family="serif",
        )
        ax.text(
            x + w / 2.0, y + (h - hdr_h) / 2.0, body,
            ha="center", va="center", fontsize=fontsize_body,
            color=body_color, linespacing=1.42, zorder=5, family="serif",
        )
    else:
        ax.text(
            x + w / 2.0, y + h * 0.72, title,
            ha="center", va="center", fontsize=fontsize_title, fontweight="bold",
            color=title_color, zorder=5, family="serif",
        )
        ax.text(
            x + w / 2.0, y + h * 0.34, body,
            ha="center", va="center", fontsize=fontsize_body,
            color=body_color, linespacing=1.38, zorder=5, family="serif",
        )


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    label: str = "",
    color: str = "#1e3a5f",
    lw: float = 1.4,
    label_pos: tuple[float, float] | None = None,
    fontsize: float = 6.8,
    rad: float = 0.0,
    ls: str = "-",
):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=6,
    )
    ax.add_patch(arr)
    if label:
        mx, my = label_pos if label_pos is not None else ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
        ax.text(
            mx, my, label,
            ha="center", va="center", fontsize=fontsize, color=color,
            fontweight="bold", family="serif", zorder=7,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", linewidth=0.4, alpha=0.95),
        )


def generate_architecture():
    fig, ax = plt.subplots(figsize=(12.4, 6.1), dpi=260)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer frame
    bg_outer = FancyBboxPatch(
        (0.012, 0.025), 0.976, 0.915,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0, zorder=0,
    )
    ax.add_patch(bg_outer)

    # Title banner
    ax.text(
        0.50, 0.968,
        "Closed-Loop HQC-EVRP System Architecture (SUMO  ↔  Hybrid Quantum-Classical Optimizer)",
        ha="center", va="center", fontsize=11.6, fontweight="bold", color="#0f172a", family="serif",
    )

    # ── Zone 1: Microscopic Traffic Layer (Left) ────────────────────────────
    z1 = FancyBboxPatch(
        (0.028, 0.305), 0.252, 0.605,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#eff6ff", edgecolor="#1e3a8a", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(z1)
    ax.text(0.154, 0.885, "1. Microscopic Environment (SUMO)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#1e3a8a", family="serif", zorder=2)

    draw_box(
        ax, 0.044, 0.695, 0.220, 0.158,
        "Two-Tier Road Network",
        "Tier-1: 5×5 Grid (300 m links)\nTier-2: 8×8 Grid (350 m links)\nStatic 60 s Signal Cycles",
        facecolor="#ffffff", edgecolor="#1e40af", header_bar="#1e3a8a",
        fontsize_title=8.1, fontsize_body=7.0,
    )
    draw_box(
        ax, 0.044, 0.512, 0.220, 0.155,
        "Traffic & Incidents",
        "Low (40%), Mod. (70%), Cong. (95%)\nCentral Arterial Disruption\n(1.2 m/s crawl, t = 200–950 s)",
        facecolor="#ffffff", edgecolor="#1e40af", header_bar="#2563eb",
        fontsize_title=8.1, fontsize_body=6.9,
    )
    draw_box(
        ax, 0.044, 0.328, 0.220, 0.155,
        "EV Fleet & Fast Chargers",
        "5 EVs (Tier-1) / 8 EVs (Tier-2)\n40 kWh BatteryDevice\n2 / 4 DC Chargers (50 kW)",
        facecolor="#ffffff", edgecolor="#1e40af", header_bar="#0284c7",
        fontsize_title=8.1, fontsize_body=7.0,
    )

    # ── Zone 2: State Extraction & Decomposition (Center-Left) ──────────────
    z2 = FancyBboxPatch(
        (0.328, 0.455), 0.224, 0.455,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#ecfdf5", edgecolor="#065f46", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(z2)
    ax.text(0.440, 0.885, "2. Sensing & Decomposition", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#065f46", family="serif", zorder=2)

    draw_box(
        ax, 0.344, 0.680, 0.192, 0.172,
        "Dynamic Cost Engine",
        "Live travel time τ_ij(t_k)\nCong.-adj. energy ε_ij(t_k)\nCost: w_ij = τ_ij + α·ε_ij",
        facecolor="#ffffff", edgecolor="#047857", header_bar="#065f46",
        fontsize_title=8.0, fontsize_body=6.9,
    )
    draw_box(
        ax, 0.344, 0.478, 0.192, 0.160,
        "Cluster Decomposer",
        "Angular sweep partitioning\nNISQ cap: |C_v| ≤ N_max = 4\nDynamic orders (35%)",
        facecolor="#ffffff", edgecolor="#047857", header_bar="#059669",
        fontsize_title=8.0, fontsize_body=6.9,
    )

    # ── Zone 3: Hybrid Quantum-Classical Optimizer (Right) ──────────────────
    z3 = FancyBboxPatch(
        (0.600, 0.305), 0.372, 0.605,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#f5f3ff", edgecolor="#5b21b6", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(z3)
    ax.text(0.786, 0.885, "3. Hybrid Quantum-Classical Optimizer", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#5b21b6", family="serif", zorder=2)

    draw_box(
        ax, 0.616, 0.702, 0.340, 0.152,
        "Time-Dependent QUBO & Ising Encoder",
        "Compact N²-qubit assignment  x_{i,p} ∈ {0,1}\nPenalty bound:  λ = ρ·N(w_max + u_max)  (Prop. 1)\nIsing map:  x_q = (1 − Z_q)/2  →  normalized H_C",
        facecolor="#ffffff", edgecolor="#6d28d9", header_bar="#5b21b6",
        fontsize_title=8.1, fontsize_body=6.8,
    )

    # Three solver sub-boxes
    draw_box(
        ax, 0.616, 0.495, 0.105, 0.165,
        "Ring-XY QAOA",
        "Qiskit + Aer\nW-state init\np ∈ {1, 2}\nIdeal & Noisy",
        facecolor="#ede9fe", edgecolor="#6d28d9", title_color="#4c1d95",
        fontsize_title=7.4, fontsize_body=6.5,
    )
    draw_box(
        ax, 0.7335, 0.495, 0.105, 0.165,
        "Annealing",
        "D-Wave Ocean\ndimod / neal\n200–300 reads\nN = 3..8 (64q)",
        facecolor="#fef3c7", edgecolor="#b45309", title_color="#92400e",
        fontsize_title=7.4, fontsize_body=6.5,
    )
    draw_box(
        ax, 0.851, 0.495, 0.105, 0.165,
        "Baselines",
        "Exact HiGHS\nMILP (TW)\nALNS-lite &\nNN + 2-opt",
        facecolor="#e0f2fe", edgecolor="#0369a1", title_color="#075985",
        fontsize_title=7.4, fontsize_body=6.5,
    )

    draw_box(
        ax, 0.616, 0.325, 0.340, 0.132,
        "Feasibility Repair & 2-opt Polish",
        "Greedy permutation projection + optional 2-opt\nEnforces valid visit & position uniqueness",
        facecolor="#ffffff", edgecolor="#6d28d9", header_bar="#7c3aed",
        fontsize_title=8.0, fontsize_body=6.9,
    )

    # ── Zone 4 & 5: Actuator & KPI Diagnostics (Middle-Bottom) ──────────────
    draw_box(
        ax, 0.328, 0.130, 0.292, 0.132,
        "4. Route & Charging Actuator",
        "Insert nearest DC charger if SoC < 30%\nAuto EV re-dispatch → 100% Tier-1 served\nApply via traci.vehicle.setRoute()",
        facecolor="#fff7ed", edgecolor="#c2410c", header_bar="#c2410c",
        fontsize_title=8.0, fontsize_body=6.7,
    )
    draw_box(
        ax, 0.674, 0.130, 0.298, 0.132,
        "5. KPI & Quantum Diagnostics",
        "Delivery time, on-time %, CO₂e (kg), kWh\nOpt. gap %, raw feas. %, 2Q gates, runtime\nWilcoxon & paired t-test p-values",
        facecolor="#f1f5f9", edgecolor="#334155", header_bar="#334155",
        fontsize_title=8.0, fontsize_body=6.7,
    )

    # ── Arrows & Non-Overlapping Labels ─────────────────────────────────────
    # SUMO -> Dynamic Cost Engine
    draw_arrow(ax, (0.284, 0.770), (0.340, 0.770), "TraCI\nτ_e(t_k)",
               color="#065f46", label_pos=(0.304, 0.835), fontsize=6.4)
    # EV fleet -> Dynamic Cost Engine (SoC)
    draw_arrow(ax, (0.284, 0.405), (0.340, 0.545), "SoC b_v(t_k)",
               color="#0284c7", label_pos=(0.304, 0.430), fontsize=6.2, rad=-0.06)
    # Cost Engine -> Clusterer
    draw_arrow(ax, (0.440, 0.676), (0.440, 0.642), "", color="#047857")
    # Clusterer -> QUBO Encoder
    draw_arrow(ax, (0.556, 0.558), (0.612, 0.768), "{C_v}, w_ij",
               color="#5b21b6", label_pos=(0.575, 0.680), fontsize=6.4, rad=-0.05)

    # QUBO Encoder -> 3 solvers
    draw_arrow(ax, (0.6685, 0.698), (0.6685, 0.664), "", color="#5b21b6")
    draw_arrow(ax, (0.786, 0.698), (0.786, 0.664), "", color="#b45309")
    draw_arrow(ax, (0.9035, 0.698), (0.9035, 0.664), "", color="#0369a1")

    # 3 solvers -> Repair
    draw_arrow(ax, (0.6685, 0.491), (0.6685, 0.461), "", color="#5b21b6")
    draw_arrow(ax, (0.786, 0.491), (0.786, 0.461), "", color="#b45309")
    draw_arrow(ax, (0.9035, 0.491), (0.9035, 0.461), "", color="#0369a1")

    # Repair -> Actuator
    draw_arrow(ax, (0.670, 0.321), (0.540, 0.266), "Ordered Routes",
               color="#c2410c", label_pos=(0.585, 0.295), fontsize=6.5)
    # Repair -> KPI Diagnostics
    draw_arrow(ax, (0.830, 0.321), (0.830, 0.266), "Solver Logs",
               color="#334155", label_pos=(0.880, 0.289), fontsize=6.4)

    # Actuator -> SUMO (CLOSED LOOP)
    draw_arrow(ax, (0.324, 0.196), (0.195, 0.302), "Closed-Loop Feedback\nsetRoute()  (Δt = 120 s)",
               color="#c2410c", label_pos=(0.240, 0.215), fontsize=6.4, rad=-0.10)

    # Clean orthogonal dashed telemetry line BELOW Actuator (zero overlap!)
    ax.plot([0.110, 0.110, 0.823, 0.823], [0.302, 0.088, 0.088, 0.124],
            color="#475569", linewidth=1.15, linestyle="--", zorder=2)
    ax.annotate("", xy=(0.823, 0.128), xytext=(0.823, 0.112),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.15), zorder=6)
    ax.text(0.470, 0.088, "SUMO Traffic & EV Battery Telemetry (Speed, Wait, Energy)",
            ha="center", va="center", fontsize=6.5, color="#334155", fontweight="bold", family="serif",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=0.6), zorder=7)

    # Bottom Trigger Pill
    ax.text(
        0.50, 0.044,
        "Decision Triggers:  Periodic Epoch (Δt = 120 s)   |   Dynamic Order Release   |   Arterial Incident Detection (t = 200 s)",
        ha="center", va="center", fontsize=7.0, color="#1e293b", family="serif",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#e2e8f0", edgecolor="#94a3b8", linewidth=0.7),
    )

    out_pdf = RES / "q1_fig0_architecture.pdf"
    out_png = RES / "q1_fig0_architecture.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.06, dpi=300)
    plt.close(fig)
    print(f"Saved clean {out_pdf} and {out_png}")


if __name__ == "__main__":
    generate_architecture()
