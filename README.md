# HQC-EVRP: Congestion-Aware Hybrid Quantum-Classical Rolling-Horizon Optimization for Dynamic Electric Urban Freight Routing

This repository contains the reproducible source code, SUMO simulation scenarios, experimental logs, figures, and *IEEE Access* manuscript assets for:

> **Shishir Singh Chauhan** (Member, IEEE) and **Surbhi Syal**, *"Congestion-Aware Hybrid Quantum-Classical Rolling-Horizon Optimization for Dynamic Electric Urban Freight Routing: A Two-Tier SUMO Study,"* submitted to *IEEE Access*.

## Repository Structure

```text
.
├── src/
│   ├── sumo_builder.py          # SUMO network, EV fleet, charger, and dynamic order generators
│   ├── qubo_model.py            # Time-dependent N^2-qubit QUBO/Ising encoder + Prop. 1 penalty bound
│   ├── quantum_solvers.py       # Ring-XY & X-mixer QAOA (Qiskit + Aer noise) and D-Wave Ocean neal
│   ├── classical_baselines.py   # Tardiness-aligned HiGHS MILP, NN+2-opt, ALNS-lite
│   └── closed_loop_sim.py       # Closed-loop TraCI rolling-horizon SUMO co-simulation controller
├── sumo_scenarios/
│   ├── grid5x5/                 # Tier-1 5x5 signalized grid (low, moderate, congested)
│   └── grid8x8/                 # Tier-2 8x8 urban district (moderate, congested)
├── results/                     # Verified CSV logs, statistical tests, and vector PDF/PNG figures
├── paper/
│   ├── ieee_access/             # Official IEEE Access LaTeX source (main_access.tex, PDF, figures)
│   └── HQC_EVRP_IEEE_Access_Overleaf.zip
├── run_q1_experiments.py        # Full multi-seed Exp 1–4 benchmark suite
├── run_ieee_access_polish.py    # Tier-2 3-seed expansion + paired t-test & Wilcoxon tests
├── generate_architecture_fig.py # Vector PDF/PNG system architecture diagram generator
└── plot_q1_results.py           # Publication-grade figure generator
```

## Quick Start

### 1. Prerequisites
- **Python 3.12+**
- **Eclipse SUMO 1.27.1** (with `SUMO_HOME` environment variable set)

### 2. Install Dependencies
```bash
pip install numpy scipy networkx matplotlib pandas qiskit qiskit-aer dimod dwave-neal pulp
```

### 3. Reproduce Experiments & Figures
```bash
python run_q1_experiments.py
python run_ieee_access_polish.py
python generate_architecture_fig.py
python plot_q1_results.py
```

## Citation
If you use this code or dataset in your research, please cite the article above.
