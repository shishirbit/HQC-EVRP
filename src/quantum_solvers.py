"""
Quantum & Quantum-Inspired Solvers for HQC-EVRP QUBO Subproblems.

Implements:
1. Simulated / Quantum Annealing Interface via D-Wave Ocean SDK (`dimod` + `neal`).
2. Gate-Based QAOA via Qiskit + Qiskit Aer:
   - Ideal (noiseless) QAOA simulator (`shots` sampling)
   - Noisy NISQ Aer simulator with 1-qubit / 2-qubit depolarizing & readout error model
   - Configurable depth p in {1, 2, 3}
   - Reports circuit depth, 2-qubit gate count, raw feasibility rate, energy, and runtime.
3. Classical feasibility repair + optional 2-opt post-polish.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import dimod
import neal
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from scipy.optimize import minimize

from src.classical_baselines import two_opt_improve
from src.qubo_model import (
    QUBORoutingInstance,
    build_qubo_matrix,
    decode_bitstring,
    evaluate_route_cost,
    qubo_energy,
    qubo_to_ising,
    repair_bitstring_to_route,
)


def build_nisq_noise_model(
    p_1q: float = 0.001,
    p_2q: float = 0.01,
    p_readout: float = 0.015,
) -> NoiseModel:
    """Build a realistic superconducting NISQ noise model (IBM-like depolarizing + readout error)."""
    noise_model = NoiseModel()
    err_1q = depolarizing_error(p_1q, 1)
    err_2q = depolarizing_error(p_2q, 2)
    ro_err = ReadoutError([[1.0 - p_readout, p_readout], [p_readout, 1.0 - p_readout]])

    noise_model.add_all_qubit_quantum_error(err_1q, ["rx", "rz", "h"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["rzz", "cx"])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def _prepare_w_state_row(qc: QuantumCircuit, qubits: List[int]) -> None:
    """
    Prepare a uniform single-excitation W-state over `qubits`:
      |W_k> = (1/sqrt(k)) * (|100...0> + |010...0> + ... + |000...1>)
    This guarantees Hamming weight = 1 for every customer row (one-hot encoding).
    """
    k = len(qubits)
    if k == 0:
        return
    if k == 1:
        qc.x(qubits[0])
        return
    qc.x(qubits[0])
    for i in range(k - 1):
        rem = k - i
        # Rotate probability 1/rem into qubits[i], rest (rem-1)/rem forward
        theta = 2.0 * np.arccos(1.0 / np.sqrt(rem))
        qc.cry(theta, qubits[i], qubits[i + 1])
        qc.cx(qubits[i + 1], qubits[i])


def _apply_xy_mixer_row(qc: QuantumCircuit, qubits: List[int], beta: float) -> None:
    """
    Ring-XY mixer exp(-i * beta * sum (X_i X_{i+1} + Y_i Y_{i+1}) / 2) on one customer row.
    Preserves the Hamming-weight-1 subspace exactly while mixing positions!
    """
    k = len(qubits)
    if k < 2:
        return
    for i in range(k):
        a = qubits[i]
        b = qubits[(i + 1) % k]
        if a == b:
            continue
        qc.rxx(beta, a, b)
        qc.ryy(beta, a, b)


def build_qaoa_circuit(
    h: np.ndarray,
    J: np.ndarray,
    gammas: np.ndarray,
    betas: np.ndarray,
    scale: float = 1.0,
    mixer_type: str = "x",
    n_customers: Optional[int] = None,
) -> QuantumCircuit:
    """
    Construct QAOA ansatz circuit for Ising Hamiltonian (h, J).
    mixer_type:
      - 'x'  : Standard transverse-field X mixer starting from |+>^n
      - 'xy' : Constraint-preserving Ring-XY mixer initialized in row-wise W-states
               (guarantees every customer is assigned to exactly one position!)
    """
    n_q = len(h)
    p_layers = len(gammas)
    qc = QuantumCircuit(n_q, n_q)

    if mixer_type == "xy":
        n_c = n_customers if n_customers is not None else int(round(np.sqrt(n_q)))
        for row in range(n_c):
            row_qubits = [row * n_c + p for p in range(n_c)]
            _prepare_w_state_row(qc, row_qubits)
    else:
        # Initial uniform superposition |+>^n
        qc.h(range(n_q))

    for l in range(p_layers):
        g = float(gammas[l]) * scale
        b = float(betas[l])

        # Cost unitary exp(-i * gamma * H_C)
        for i in range(n_q):
            hi = float(h[i])
            if abs(hi) > 1e-12:
                qc.rz(2.0 * g * hi, i)

        for i in range(n_q):
            for j in range(i + 1, n_q):
                jij = float(J[i, j])
                if abs(jij) > 1e-12:
                    qc.rzz(2.0 * g * jij, i, j)

        # Mixer unitary
        if mixer_type == "xy":
            n_c = n_customers if n_customers is not None else int(round(np.sqrt(n_q)))
            for row in range(n_c):
                row_qubits = [row * n_c + p for p in range(n_c)]
                _apply_xy_mixer_row(qc, row_qubits, b)
        else:
            for i in range(n_q):
                qc.rx(2.0 * b, i)

    qc.measure(range(n_q), range(n_q))
    return qc


def solve_qubo_neal(
    inst: QUBORoutingInstance,
    num_reads: int = 200,
    num_sweeps: int = 400,
    seed: int = 42,
    apply_2opt: bool = True,
) -> Tuple[List[int], Dict[str, object]]:
    """
    Solve QUBO subproblem using D-Wave Ocean `neal` Simulated Annealing sampler
    (emulating quantum annealing BQM workflow).
    """
    t0 = time.perf_counter()
    n = inst.n_customers
    if n <= 1:
        route = [1] if n == 1 else []
        ev = evaluate_route_cost(route, inst)
        ev.update({"n_qubits": n * n, "raw_feasibility_rate": 1.0, "solver_runtime_s": 0.0, "runtime_s": 0.0})
        return route, ev

    Q, offset, diag = build_qubo_matrix(inst)
    bqm = dimod.BinaryQuadraticModel.from_numpy_matrix(Q, offset=offset)

    t_solve = time.perf_counter()
    sampler = neal.SimulatedAnnealingSampler()
    sampleset = sampler.sample(
        bqm,
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        seed=seed,
    )
    solver_dt = time.perf_counter() - t_solve

    n_feasible = 0
    best_feas_route: Optional[List[int]] = None
    best_feas_energy = float("inf")
    best_raw_bits: Optional[np.ndarray] = None
    best_raw_energy = float("inf")

    for rec in sampleset.data(["sample", "energy", "num_occurrences"]):
        bits = np.array([rec.sample[i] for i in range(Q.shape[0])], dtype=int)
        en = float(rec.energy)
        occ = int(rec.num_occurrences)
        if en < best_raw_energy:
            best_raw_energy = en
            best_raw_bits = bits
        feas, r = decode_bitstring(bits, n)
        if feas:
            n_feasible += occ
            if en < best_feas_energy:
                best_feas_energy = en
                best_feas_route = r

    raw_feas_rate = n_feasible / max(1, num_reads)

    if best_feas_route is not None:
        route = best_feas_route
        repaired = False
    else:
        assert best_raw_bits is not None
        route = repair_bitstring_to_route(best_raw_bits, inst)
        repaired = True

    if apply_2opt and len(route) >= 3:
        route = two_opt_improve(route, inst)

    ev = evaluate_route_cost(route, inst)
    ev.update(
        {
            "n_qubits": int(diag["n_qubits"]),
            "lambda_penalty": float(diag["lambda_penalty"]),
            "raw_feasibility_rate": round(raw_feas_rate, 4),
            "repaired": repaired,
            "best_qubo_energy": round(best_feas_energy if best_feas_route else best_raw_energy, 3),
            "solver_runtime_s": round(solver_dt, 6),
            "runtime_s": round(time.perf_counter() - t0, 6),
        }
    )
    return route, ev


def solve_qubo_qaoa(
    inst: QUBORoutingInstance,
    p_layers: int = 1,
    shots: int = 1024,
    max_iter: int = 40,
    noisy: bool = False,
    noise_model: Optional[NoiseModel] = None,
    seed: int = 42,
    apply_2opt: bool = False,
    mixer_type: str = "x",
) -> Tuple[List[int], Dict[str, object]]:
    """
    Solve QUBO subproblem with Qiskit Gate-Based QAOA (ideal or noisy Aer simulator).
    Supports standard 'x' mixer and constraint-preserving 'xy' Ring-XY mixer.
    """
    t0 = time.perf_counter()
    n = inst.n_customers
    if n <= 1:
        route = [1] if n == 1 else []
        ev = evaluate_route_cost(route, inst)
        ev.update(
            {
                "n_qubits": n * n,
                "p_layers": p_layers,
                "noisy": noisy,
                "mixer_type": mixer_type,
                "circuit_depth": 0,
                "two_qubit_gates": 0,
                "raw_feasibility_rate": 1.0,
                "solver_runtime_s": 0.0,
                "runtime_s": 0.0,
            }
        )
        return route, ev

    Q, offset, diag = build_qubo_matrix(inst)
    h, J, ising_offset = qubo_to_ising(Q, offset)
    n_q = Q.shape[0]

    # Normalize Hamiltonian coefficients for well-conditioned QAOA phase rotations
    max_coeff = max(float(np.max(np.abs(h))), float(np.max(np.abs(J))), 1e-6)
    h_norm = h / max_coeff
    J_norm = J / max_coeff

    if noisy:
        nm = noise_model if noise_model is not None else build_nisq_noise_model()
        backend = AerSimulator(noise_model=nm, seed_simulator=seed)
    else:
        backend = AerSimulator(method="statevector", seed_simulator=seed)

    # Pre-transpile template once to measure gate metrics reliably
    init_gammas = np.linspace(0.3, 0.7, p_layers)
    init_betas = np.linspace(0.6, 0.2, p_layers)
    template_qc = build_qaoa_circuit(h_norm, J_norm, init_gammas, init_betas, mixer_type=mixer_type, n_customers=n)
    t_qc = transpile(template_qc, backend, optimization_level=1, seed_transpiler=seed)
    ops = t_qc.count_ops()
    circuit_depth = int(t_qc.depth())
    two_q_gates = int(ops.get("rzz", 0) + ops.get("cx", 0) + ops.get("rxx", 0) + ops.get("ryy", 0) + ops.get("cry", 0))

    # Cache last counts for final extraction
    best_eval_state = {"expectation": float("inf"), "counts": {}}

    def bitstr_to_vec(bitstr: str) -> np.ndarray:
        # Qiskit returns little-endian string (qubit 0 is rightmost char)
        return np.array([int(c) for c in bitstr[::-1]], dtype=int)

    def expectation_fn(params: np.ndarray) -> float:
        gammas = params[:p_layers]
        betas = params[p_layers:]
        qc = build_qaoa_circuit(h_norm, J_norm, gammas, betas, mixer_type=mixer_type, n_customers=n)
        job = backend.run(qc, shots=shots, seed_simulator=seed)
        counts = job.result().get_counts()
        tot = sum(counts.values())
        exp_val = 0.0
        for bstr, cnt in counts.items():
            x = bitstr_to_vec(bstr)
            exp_val += (cnt / tot) * qubo_energy(x, Q, offset)
        if exp_val < best_eval_state["expectation"]:
            best_eval_state["expectation"] = exp_val
            best_eval_state["counts"] = counts
        return exp_val

    t_solve = time.perf_counter()
    x0 = np.concatenate([init_gammas, init_betas])
    res = minimize(
        expectation_fn,
        x0,
        method="COBYLA",
        options={"maxiter": max_iter, "rhobeg": 0.25},
    )
    solver_dt = time.perf_counter() - t_solve

    # Final sampling with optimized parameters (higher shot count for robust reporting)
    opt_gammas = res.x[:p_layers]
    opt_betas = res.x[p_layers:]
    final_qc = build_qaoa_circuit(h_norm, J_norm, opt_gammas, opt_betas, mixer_type=mixer_type, n_customers=n)
    final_counts = backend.run(final_qc, shots=shots * 2, seed_simulator=seed).result().get_counts()

    total_shots = sum(final_counts.values())
    n_feasible = 0
    best_feas_route: Optional[List[int]] = None
    best_feas_en = float("inf")
    best_raw_bits: Optional[np.ndarray] = None
    best_raw_en = float("inf")

    for bstr, cnt in final_counts.items():
        bits = bitstr_to_vec(bstr)
        en = qubo_energy(bits, Q, offset)
        if en < best_raw_en:
            best_raw_en = en
            best_raw_bits = bits
        feas, r = decode_bitstring(bits, n)
        if feas:
            n_feasible += cnt
            if en < best_feas_en:
                best_feas_en = en
                best_feas_route = r

    raw_feas_rate = n_feasible / max(1, total_shots)
    if best_feas_route is not None:
        route = best_feas_route
        repaired = False
    else:
        assert best_raw_bits is not None
        route = repair_bitstring_to_route(best_raw_bits, inst)
        repaired = True

    if apply_2opt and len(route) >= 3:
        route = two_opt_improve(route, inst)

    ev = evaluate_route_cost(route, inst)
    ev.update(
        {
            "n_qubits": n_q,
            "p_layers": p_layers,
            "noisy": noisy,
            "mixer_type": mixer_type,
            "circuit_depth": circuit_depth,
            "two_qubit_gates": two_q_gates,
            "n_fev": int(res.nfev),
            "raw_feasibility_rate": round(raw_feas_rate, 4),
            "repaired": repaired,
            "best_qubo_energy": round(best_feas_en if best_feas_route else best_raw_en, 3),
            "final_expectation": round(float(res.fun), 3),
            "solver_runtime_s": round(solver_dt, 6),
            "runtime_s": round(time.perf_counter() - t0, 6),
        }
    )
    return route, ev
