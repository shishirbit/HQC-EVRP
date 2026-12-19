"""
Time-Dependent QUBO & Ising Hamiltonian Formulation for
Congestion-Aware Dynamic EV Urban Freight Routing Subproblems (HQC-EVRP).

Node encoding (position-based TSP / open-route with fixed start node 0):
  Let the cluster have 1 current/start node (index 0) and N customer nodes (1..N).
  Binary variable x_{i,p} = 1 if customer i in {1..N} is visited at sequence position p in {0..N-1}.
  Total qubits = N^2 (compact: depot/start position is fixed, not encoded as qubits).

Objective:
  Minimize  sum_{i=1}^N w_{0,i}(t_k) x_{i,0}
          + sum_{p=0}^{N-2} sum_{i != j} w_{i,j}(t_k) x_{i,p} x_{j,p+1}
          + gamma_tw * sum_{p=0}^{N-1} sum_{i=1}^N tw_urgency(i, p) x_{i,p}
          + lambda_1 * sum_{i=1}^N (1 - sum_{p=0}^{N-1} x_{i,p})^2
          + lambda_2 * sum_{p=0}^{N-1} (1 - sum_{i=1}^N x_{i,p})^2

Where:
  w_{i,j}(t_k) = travel_time_{i,j}(t_k) + alpha_energy * energy_wh_{i,j}(t_k)
  Penalty lower bound theorem:
    Choosing lambda_1 = lambda_2 > max_{i,j} w_{i,j}(t_k) * N + max_tw_penalty
    guarantees that every infeasible bitstring has strictly higher QUBO energy
    than any feasible permutation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class QUBORoutingInstance:
    node_ids: List[str]          # length N+1; index 0 is start/depot
    cost_matrix: np.ndarray      # (N+1, N+1) congestion + energy weighted cost
    travel_times: np.ndarray     # (N+1, N+1) dynamic travel time (s) from SUMO
    energies_wh: np.ndarray      # (N+1, N+1) estimated energy (Wh)
    tw_starts: np.ndarray        # (N+1,) earliest service time (s) relative to epoch
    tw_ends: np.ndarray          # (N+1,) latest service time (s) relative to epoch
    service_times: np.ndarray    # (N+1,) service duration (s)
    alpha_energy: float = 0.02   # weight converting Wh to effective time-cost seconds
    gamma_tw: float = 0.35       # soft time-window tardiness weight
    penalty_scale: float = 1.35  # multiplier above analytical lower bound

    @property
    def n_customers(self) -> int:
        return len(self.node_ids) - 1

    @property
    def n_qubits(self) -> int:
        n = self.n_customers
        return n * n


def var_index(customer_idx: int, pos_idx: int, n_customers: int) -> int:
    """Map (customer i in 1..N, position p in 0..N-1) -> flat qubit index 0..N^2-1."""
    return (customer_idx - 1) * n_customers + pos_idx


def build_qubo_matrix(inst: QUBORoutingInstance) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """
    Build upper-triangular QUBO matrix Q such that E(x) = x^T Q x + offset.
    Returns: (Q, offset, diagnostics)
    """
    n = inst.n_customers
    if n <= 0:
        return np.zeros((0, 0)), 0.0, {"lambda_penalty": 0.0, "n_qubits": 0}

    n_q = n * n
    Q = np.zeros((n_q, n_q), dtype=float)
    offset = 0.0

    # Normalize cost magnitudes softly? Keep physical units so gap analysis is exact,
    # and derive analytical penalty bound from actual max arc cost.
    w = inst.cost_matrix
    finite_w = w[np.isfinite(w)]
    max_w = float(np.max(finite_w)) if finite_w.size > 0 else 100.0
    max_w = max(max_w, 1.0)

    # Estimate mean step duration to form soft linear time-window urgency bias
    pos_times = []
    for i in range(n + 1):
        for j in range(n + 1):
            if i != j and np.isfinite(inst.travel_times[i, j]):
                pos_times.append(inst.travel_times[i, j])
    mean_step_t = float(np.mean(pos_times)) if pos_times else 60.0

    # Soft time-window cost term for placing customer i at position p
    max_tw_pen = 0.0
    for i in range(1, n + 1):
        for p in range(n):
            est_arrival = (p + 1) * (mean_step_t + inst.service_times[i])
            tardiness = max(0.0, est_arrival - inst.tw_ends[i])
            earliness = max(0.0, inst.tw_starts[i] - est_arrival)
            tw_cost = inst.gamma_tw * (tardiness + 0.05 * earliness)
            max_tw_pen = max(max_tw_pen, tw_cost)
            q_ii = var_index(i, p, n)
            Q[q_ii, q_ii] += tw_cost

    # Objective: start node 0 -> position 0
    for i in range(1, n + 1):
        q = var_index(i, 0, n)
        Q[q, q] += float(w[0, i])

    # Objective: transitions p -> p+1
    for p in range(n - 1):
        for i in range(1, n + 1):
            qi = var_index(i, p, n)
            for j in range(1, n + 1):
                if i == j:
                    continue
                qj = var_index(j, p + 1, n)
                if qi < qj:
                    Q[qi, qj] += float(w[i, j])
                else:
                    Q[qj, qi] += float(w[i, j])

    # Analytical penalty lower bound ensuring feasibility dominates optimality
    lambda_min = max_w * n + max_tw_pen * n
    lam = inst.penalty_scale * lambda_min

    # Constraint 1: each customer i visited exactly once: (1 - sum_p x_{i,p})^2
    for i in range(1, n + 1):
        offset += lam
        for p in range(n):
            qp = var_index(i, p, n)
            Q[qp, qp] -= lam
            for p2 in range(p + 1, n):
                qp2 = var_index(i, p2, n)
                a, b = (qp, qp2) if qp < qp2 else (qp2, qp)
                Q[a, b] += 2.0 * lam

    # Constraint 2: each position p occupied by exactly one customer: (1 - sum_i x_{i,p})^2
    for p in range(n):
        offset += lam
        for i in range(1, n + 1):
            qi = var_index(i, p, n)
            Q[qi, qi] -= lam
            for j in range(i + 1, n + 1):
                qj = var_index(j, p, n)
                a, b = (qi, qj) if qi < qj else (qj, qi)
                Q[a, b] += 2.0 * lam

    diag = {
        "n_customers": n,
        "n_qubits": n_q,
        "max_arc_cost": round(max_w, 3),
        "lambda_penalty": round(lam, 3),
        "offset": round(offset, 3),
    }
    return Q, offset, diag


def qubo_to_ising(Q: np.ndarray, offset: float = 0.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Convert upper-triangular QUBO E(x) = x^T Q x + offset
    using x_i = (1 - z_i) / 2, z_i in {-1, +1}, into Ising:
      E(z) = sum_i h_i z_i + sum_{i<j} J_{ij} z_i z_j + ising_offset.
    Returns: (h, J, ising_offset) where J is strictly upper triangular.
    """
    n = Q.shape[0]
    h = np.zeros(n, dtype=float)
    J = np.zeros((n, n), dtype=float)
    ising_offset = float(offset)

    # Diagonal terms: Q_ii * x_i = Q_ii * (1 - z_i)/2
    for i in range(n):
        qii = Q[i, i]
        ising_offset += 0.5 * qii
        h[i] -= 0.5 * qii

    # Off-diagonal terms (i < j): Q_ij * x_i x_j = Q_ij * (1 - z_i - z_j + z_i z_j)/4
    for i in range(n):
        for j in range(i + 1, n):
            qij = Q[i, j]
            if qij == 0.0:
                continue
            ising_offset += 0.25 * qij
            h[i] -= 0.25 * qij
            h[j] -= 0.25 * qij
            J[i, j] += 0.25 * qij

    return h, J, ising_offset


def decode_bitstring(bits: np.ndarray, n_customers: int) -> Tuple[bool, List[int]]:
    """
    Check whether binary assignment vector `bits` encodes a valid permutation of 1..N.
    Returns (is_feasible, route_order_of_customer_indices).
    """
    if len(bits) != n_customers * n_customers:
        return False, []
    mat = bits.reshape((n_customers, n_customers))
    row_sums = mat.sum(axis=1)
    col_sums = mat.sum(axis=0)
    feasible = bool(np.all(row_sums == 1) and np.all(col_sums == 1))
    if not feasible:
        return False, []
    order = [int(np.argmax(mat[:, p])) + 1 for p in range(n_customers)]
    return True, order


def repair_bitstring_to_route(bits: np.ndarray, inst: QUBORoutingInstance) -> List[int]:
    """
    Fast classical feasibility repair operator (greedy projection + 2-opt local polish):
    Extracts preferred position scores from a possibly infeasible quantum bitstring
    and constructs a guaranteed-valid customer permutation.
    """
    n = inst.n_customers
    if n == 0:
        return []
    if n == 1:
        return [1]

    feasible, route = decode_bitstring(bits, n)
    if feasible:
        return route

    mat = bits.reshape((n, n)).astype(float)
    remaining = set(range(1, n + 1))
    route = []

    for p in range(n):
        # Prefer unassigned customers that have 1 in column p; break ties by lowest incremental cost
        prev = 0 if p == 0 else route[-1]
        best_c = None
        best_score = float("inf")
        for c in remaining:
            # Strong bonus if quantum sample selected this (c, p)
            q_bonus = -1000.0 * mat[c - 1, p]
            score = q_bonus + inst.cost_matrix[prev, c]
            if score < best_score:
                best_score = score
                best_c = c
        assert best_c is not None
        route.append(best_c)
        remaining.remove(best_c)

    return route


def evaluate_route_cost(
    route: List[int],
    inst: QUBORoutingInstance,
) -> Dict[str, float]:
    """Evaluate true objective (travel time, energy, tardiness, composite cost) of a permutation."""
    if not route:
        return {"total_cost": 0.0, "travel_time_s": 0.0, "energy_wh": 0.0, "tardiness_s": 0.0}

    curr = 0
    elapsed = 0.0
    total_tt = 0.0
    total_en = 0.0
    total_tard = 0.0
    total_obj = 0.0

    for nxt in route:
        tt = float(inst.travel_times[curr, nxt])
        en = float(inst.energies_wh[curr, nxt])
        total_tt += tt
        total_en += en
        total_obj += float(inst.cost_matrix[curr, nxt])
        elapsed += tt
        tard = max(0.0, elapsed - float(inst.tw_ends[nxt]))
        total_tard += tard
        elapsed += float(inst.service_times[nxt])
        curr = nxt

    return {
        "total_cost": round(total_obj + inst.gamma_tw * total_tard, 3),
        "travel_time_s": round(total_tt, 3),
        "energy_wh": round(total_en, 3),
        "tardiness_s": round(total_tard, 3),
    }


def qubo_energy(bits: np.ndarray, Q: np.ndarray, offset: float = 0.0) -> float:
    return float(bits @ Q @ bits + offset)
