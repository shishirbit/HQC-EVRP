# Research Working Document: Hybrid Quantum-Classical Dynamic Urban Logistics Optimization in Intelligent Transportation Systems

**Target Venues:** *IEEE Transactions on Intelligent Transportation Systems (T-ITS)* / *IEEE Transactions on Intelligent Vehicles (T-IV)* / *Transportation Research Part C*  
**Local Verified Environment:** Python 3.12.10, Eclipse SUMO 1.27.1 (`traci` available)

---

## 1. Identified Literature Gaps (2024–2026)

From surveying recent Quantum VRP, QAOA/QUBO, and SUMO-based ITS literature, three major gaps prevent existing quantum routing studies from meeting **Transactions-level** transportation standards:

1. **Static Graph Assumption vs. Microscopic Traffic Dynamics:**  
   Most QUBO/QAOA vehicle routing papers assume static Euclidean or fixed travel-time matrices. They ignore shockwaves, queue spillbacks, signalized intersection delays, and congestion caused by the logistics fleet itself.
2. **NISQ Qubit Explosion Under Real Logistics Constraints:**  
   Encoding time windows, vehicle capacities, and electric vehicle (EV) state-of-charge (SoC) into naive time-space QUBO matrices scales poorly ($O(K \cdot N^2 \cdot T)$ binary variables), exceeding near-term NISQ hardware/simulator limits and causing severe constraint violations in raw quantum samples.
3. **Lack of Closed-Loop Co-Simulation & Strong Classical Benchmarking:**  
   Very few works couple a quantum/hybrid optimizer with a microscopic traffic simulator (**SUMO**) in a closed rolling-horizon loop and benchmark against strong classical baselines (exact MILP/OR-Tools, ALNS/Tabu Search, and RL) across varying traffic saturation levels.

---

## 2. Proposed Flagship Research Problem

### Problem Title (Working)
**Congestion-Aware Hybrid Quantum-Classical Rolling-Horizon Optimization for Dynamic Electric Urban Freight Routing (HQC-EVRP)**

*(Alternative variants available in Section 6 if you prefer Multi-Modal Truck-Drone or Freight Corridor Signal-Routing Co-Optimization.)*

### Core Idea & Novelty
We design a **two-stage rolling-horizon closed-loop framework** linking **SUMO** (microscopic traffic physics + EV energy model) with a **Hybrid Quantum-Classical Optimizer**:
1. **Cluster-First / Decompose Dynamically (Classical Stage):** At each decision epoch $t_k$, SUMO reports live link travel times, queue delays, new urgent orders, and fleet SoC. A spatial-temporal graph partitioner decomposes the active logistics fleet and pending customers into NISQ-tractable subproblems (e.g., 4–8 nodes per cluster, keeping qubit counts within 12–25 qubits).
2. **QUBO-Based Subproblem Optimization (Quantum Stage):** Each subproblem is mapped to a reduced-variable QUBO/Ising Hamiltonian incorporating **dynamic congestion-weighted travel time**, **soft/hard time-window penalties**, and **EV SoC feasibility** (charging detour decision). Solved via **Constraint-Aware / Warm-Start QAOA** (or Simulated/Quantum Annealing) + a **fast classical feasibility repair operator**.
3. **Closed-Loop Actuation in SUMO:** Updated routes and charging stops are injected back into SUMO via `TraCI`/`libsumo`, directly affecting downstream traffic flow, intersection queues, energy consumption, and emissions.

---

## 3. Mathematical Formulation

### 3.1 Sets & Parameters (Epoch $t_k$)
- $V = \{0\} \cup C \cup F$: Graph nodes, where $0$ is the depot, $C = \{1,\dots,n\}$ are pending customer deliveries, and $F$ are fast-charging stations.
- $K$: Active fleet of homogeneous electric delivery vans with payload capacity $Q$ and battery capacity $B_{\max}$.
- $d_i$: Demand of customer $i \in C$; $[e_i, l_i]$: service time window at $i$; $s_i$: service duration.
- $\tau_{ij}(t_k)$: **Time-dependent shortest-path travel time** from $i$ to $j$ queried dynamically from SUMO's current edge weights at epoch $t_k$.
- $\epsilon_{ij}(t_k)$: Estimated energy consumption along $(i,j)$ accounting for congestion and speed profile.
- $x_{ij}^m \in \{0,1\}$: $1$ if subproblem vehicle/step uses arc $(i,j)$ at route position $m$ (or binary assignment $x_{i,p} \in \{0,1\}$ indicating node $i$ is visited at sequence position $p \in \{1,\dots,P\}$ inside a single-vehicle cluster).

### 3.2 Cluster-Level MILP (Single/Multi-Route Subproblem)
For a cluster assigned to vehicle $v \in K$ with $P$ nodes in the rolling horizon:
$$\min \sum_{p=0}^{P-1} \sum_{i \in V_c} \sum_{j \in V_c, j \neq i} \left( \tau_{ij}(t_k) + \alpha \, \epsilon_{ij}(t_k) \right) x_{i,p} x_{j,p+1} + \beta \sum_{i \in C_c} \max(0, a_i - l_i)$$

Subject to:
1. **Visit uniqueness:** Each customer $i$ visited at most/exactly once: $\sum_{p=1}^{P} x_{i,p} = 1, \forall i \in C_c$.
2. **Position uniqueness:** Each sequence slot $p$ occupied by one node: $\sum_{i \in V_c} x_{i,p} = 1, \forall p \in \{1,\dots,P\}$.
3. **Capacity:** $\sum_{i \in C_c} d_i \le Q$ (enforced during classical clustering + verified in repair).
4. **Time-window & SoC dynamics:** Arrival time $a_j \ge a_i + s_i + \tau_{ij}(t_k)$ and remaining battery $b_j = b_i - \epsilon_{ij}(t_k) \ge B_{\min}$ (replenished when visiting $f \in F$).

### 3.3 QUBO / Ising Transformation
Because $x_{i,p} \in \{0,1\}$ encodes node-position assignment (requiring $P^2$ qubits per cluster, or $(P-1)^2$ with fixed depot start), the unconstrained QUBO Hamiltonian is:

$$H_{\text{QUBO}}(x) = H_{\text{cost}}(x) + \lambda_1 \sum_{i \in C_c} \left(1 - \sum_{p} x_{i,p}\right)^2 + \lambda_2 \sum_{p} \left(1 - \sum_{i} x_{i,p}\right)^2 + \lambda_3 H_{\text{TW/SoC}}(x)$$

Where:
- $H_{\text{cost}}(x) = \sum_{p, i \neq j} w_{ij}(t_k) \, x_{i,p} x_{j,p+1}$ with congestion- & energy-weighted arc cost $w_{ij}(t_k) = \tau_{ij}(t_k) + \alpha \epsilon_{ij}(t_k)$.
- $H_{\text{TW/SoC}}(x)$ penalizes infeasible precedence pairs $(i,j)$ whose earliest arrival violates $l_j$ or whose cumulative energy exceeds remaining SoC without passing a charging node $f \in F$.
- **Penalty Bound Requirement:** To guarantee the global minimum of $H_{\text{QUBO}}$ corresponds to a feasible route, $\lambda_1, \lambda_2 > \max_{(i,j)} w_{ij}(t_k) \cdot P$.

Mapping $x_q = \frac{1 - Z_q}{2}$ yields the Ising Cost Hamiltonian $H_C$ for QAOA:
$$|\psi(\boldsymbol{\gamma}, \boldsymbol{\beta})\rangle = \prod_{l=1}^{p_{\text{layers}}} e^{-i \beta_l H_M} e^{-i \gamma_l H_C} |+\rangle^{\otimes N_q}$$

*(We will also test an **XY-Mixer** / **Warm-Start QAOA** initialization to improve feasible bitstring probability over standard $X$-mixer QAOA.)*

---

## 4. Closed-Loop SUMO Co-Simulation Architecture

```
+-------------------------------------------------------------------+
|                   SUMO Microscopic Simulator                      |
|  - Road network (e.g., Grid / Sioux Falls / OSM City District)    |
|  - Background traffic (40%, 70%, 95% saturation + incidents)      |
|  - Electric Delivery Fleet (BatteryDevice + EmissionsDevice)      |
+---------------------------------+---------------------------------+
                                  |  TraCI / libsumo (every Δt sec)
                                  v
+-------------------------------------------------------------------+
|               State Extractor & Dynamic Cost Engine               |
|  - Read edge travel times, queue lengths, vehicle SoC, new orders |
|  - Compute time-dependent shortest paths τ_ij(t_k) & ε_ij(t_k)    |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|        Stage 1: Classical Spatial-Temporal Cluster Decomposer     |
|  - Partition active orders into NISQ-tractable subproblems        |
|  - Enforce capacity & urgency bounds                              |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|        Stage 2: Quantum / Hybrid Subproblem Optimizer             |
|  - Build QUBO matrix -> Ising Hamiltonian H_C                     |
|  - Solve via QAOA (Qiskit/PennyLane) or Annealing (D-Wave Neal)   |
|  - Post-processing Feasibility Repair (2-opt + TW/SoC check)      |
+---------------------------------+---------------------------------+
                                  |  traci.vehicle.setRoute()
                                  v
                    [Actuate Routes Back into SUMO]
```

---

## 5. Experimental Matrix & Evaluation Plan

### Baselines
1. **Exact Baseline (Small/Medium Clusters):** MILP via `OR-Tools` / `PuLP` (CBC/HiGHS) to measure exact **Optimality Gap (%)**.
2. **Metaheuristic Baselines (Full Scale):** Adaptive Large Neighborhood Search (ALNS) / Genetic Algorithm (GA) / Nearest-Neighbor + 2-opt.
3. **Non-Feedback Control Baseline:** Static Shortest-Path VRP (no live SUMO congestion updates).

### Scenarios
- **Scenario A (Small Validation):** Synthetic 4x4 / 5x5 grid with 6–10 customers (validates QUBO exactness vs. MILP).
- **Scenario B (Medium/Large Realistic):** Sioux Falls or OSM urban district with 25–60 logistics orders, 5–10 EVs, charging stations, and background traffic at **Low (40%)**, **Moderate (70%)**, and **Congested/Incident (95% + lane closure)** demand levels.
- **Scenario C (Quantum Hardware Realism):** Ideal statevector vs. noisy Qiskit Aer simulator (depolarizing + readout noise) across QAOA depths $p \in \{1, 2, 3\}$.

### Key Metrics
- **Logistics & ITS KPIs (SUMO):** Total delivery time, on-time delivery rate (%), total energy consumed (kWh), network-wide average delay & CO$_2$ emissions.
- **Quantum & Algorithmic KPIs:** Approximation ratio, optimality gap (%), raw feasibility rate (%), qubit count, circuit depth, and rolling-horizon wall-clock runtime (ms/s).

---

## 6. Alternative Problem Angles (If Preferred)
1. **Dynamic EV Freight Routing & Charging Scheduling (Above Default)** — Best balance of logistics novelty, EV sustainability, and clean QUBO mapping.
2. **Multi-Modal Truck + Drone Last-Mile Delivery in Congested Cities** — Trucks simulated in SUMO, drones fly point-to-point Euclidean; QUBO optimizes truck-drone rendezvous.
3. **Joint Freight Eco-Routing & Traffic Signal Priority (V2I + Logistics)** — Quantum optimizer coordinates freight dispatch/routes with SUMO signal phases along freight corridors.
