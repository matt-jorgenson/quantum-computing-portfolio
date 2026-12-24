#!/usr/bin/env python3
"""Benchmark a simple VQE workflow on Qiskit Aer vs. Amazon Braket LocalSimulator."""
from __future__ import annotations

import argparse
import dataclasses
import time
from typing import Callable, Iterable

import numpy as np
from braket.circuits import Circuit
from braket.devices import LocalSimulator
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

# --- Problem definition (H2 in minimal STO-3G, parity mapping -> 2 qubits) ---
COEFFS = np.array(
    [
        -1.052373245772859,
        0.39793742484318045,
        -0.39793742484318045,
        -0.01128010425623538,
        0.18093119978423156,
    ]
)
PAULIS = ["II", "IZ", "ZI", "ZZ", "XX"]

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA_I = np.eye(2, dtype=complex)
PAULI_MAP = {"I": SIGMA_I, "X": SIGMA_X, "Y": SIGMA_Y, "Z": SIGMA_Z}


def pauli_matrix(label: str) -> np.ndarray:
    mat = PAULI_MAP[label[0]]
    for ch in label[1:]:
        mat = np.kron(mat, PAULI_MAP[ch])
    return mat


H_MATRIX = sum(c * pauli_matrix(p) for c, p in zip(COEFFS, PAULIS))


def expectation_value(state: np.ndarray) -> float:
    state = state / np.linalg.norm(state)
    return float(np.real(np.vdot(state, H_MATRIX @ state)))


# --- Ansatz builders ---
def build_qiskit_circuit(params: Iterable[float]) -> QuantumCircuit:
    theta = list(params)
    qc = QuantumCircuit(2)
    qc.ry(theta[0], 0)
    qc.ry(theta[1], 1)
    qc.cx(0, 1)
    qc.ry(theta[2], 0)
    qc.ry(theta[3], 1)
    qc.barrier()
    return qc


def build_braket_circuit(params: Iterable[float]) -> Circuit:
    theta = list(params)
    circ = Circuit()
    circ.ry(0, theta[0]).ry(1, theta[1])
    circ.cnot(0, 1)
    circ.ry(0, theta[2]).ry(1, theta[3])
    circ.state_vector()
    return circ


# --- Evaluation helpers ---
BRAKET_DEVICE = LocalSimulator()


def evaluate_qiskit(params: np.ndarray) -> float:
    qc = build_qiskit_circuit(params)
    state = Statevector.from_instruction(qc).data
    return expectation_value(np.array(state))


def evaluate_braket(params: np.ndarray) -> float:
    circ = build_braket_circuit(params)
    task = BRAKET_DEVICE.run(circ, shots=0)
    result = task.result()
    state = np.array(result.result_types[0].value)
    return expectation_value(state)


# --- Optimization wrapper ---
@dataclasses.dataclass
class BenchmarkResult:
    framework: str
    final_energy: float
    success: bool
    iterations: int
    runtime_s: float
    evals: int


def run_vqe(
    label: str,
    cost_fn: Callable[[np.ndarray], float],
    initial: np.ndarray,
    method: str,
    maxiter: int,
    tol: float | None,
) -> BenchmarkResult:
    evals = 0

    def objective(theta: np.ndarray) -> float:
        nonlocal evals
        evals += 1
        return cost_fn(theta)

    start = time.perf_counter()
    result = minimize(
        objective,
        initial,
        method=method,
        options={"maxiter": maxiter},
        tol=tol,
    )
    elapsed = time.perf_counter() - start
    return BenchmarkResult(
        framework=label,
        final_energy=float(result.fun),
        success=bool(result.success),
        iterations=result.nit if hasattr(result, "nit") else maxiter,
        runtime_s=elapsed,
        evals=evals,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark a simple VQE instance on Qiskit vs. Braket local simulators",
    )
    parser.add_argument(
        "--method",
        default="COBYLA",
        help="scipy.optimize.minimize method (default: COBYLA)",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=200,
        help="Maximum optimizer iterations",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Optimizer tolerance (optional)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Seed for random initial parameters",
    )
    parser.add_argument(
        "--initial",
        nargs=4,
        type=float,
        help="Explicit initial parameter vector (overrides random)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    initial = (
        np.array(args.initial, dtype=float)
        if args.initial is not None
        else rng.uniform(-np.pi, np.pi, size=4)
    )
    print("Initial parameters:", initial)

    qiskit_result = run_vqe(
        "Qiskit Aer",
        evaluate_qiskit,
        initial,
        args.method,
        args.maxiter,
        args.tol,
    )
    braket_result = run_vqe(
        "Braket LocalSimulator",
        evaluate_braket,
        initial,
        args.method,
        args.maxiter,
        args.tol,
    )

    print("\n=== VQE Benchmark Results ===")
    for res in (qiskit_result, braket_result):
        print(
            f"\n{res.framework}\n"
            f"  success       : {res.success}\n"
            f"  final energy  : {res.final_energy:.8f} Ha\n"
            f"  iterations    : {res.iterations}\n"
            f"  evaluations   : {res.evals}\n"
            f"  runtime (s)   : {res.runtime_s:.4f}"
        )


if __name__ == "__main__":
    main()
