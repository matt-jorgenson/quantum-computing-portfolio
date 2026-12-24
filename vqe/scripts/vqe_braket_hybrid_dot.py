#!/usr/bin/env python3
"""
VQE Hybrid Job script
H2 minimal 2-qubit VQE on Amazon Braket / local simulator.

Key fix:
- Use braket.jobs.save_job_result()
- Do NOT use BRAKET_JOB_RESULTS_DIR
- Braket uses AMZN_BRAKET_JOB_RESULTS_DIR internally
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import minimize

from braket.circuits import Circuit
from braket.devices import LocalSimulator
from braket.jobs import save_job_result


# --- Problem definition: H2, 2-qubit reduced Hamiltonian ---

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

PAULI_MAP = {
    "I": SIGMA_I,
    "X": SIGMA_X,
    "Y": SIGMA_Y,
    "Z": SIGMA_Z,
}


def pauli_matrix(label: str) -> np.ndarray:
    mat = PAULI_MAP[label[0]]
    for ch in label[1:]:
        mat = np.kron(mat, PAULI_MAP[ch])
    return mat


H_MATRIX = sum(c * pauli_matrix(p) for c, p in zip(COEFFS, PAULIS))


def expectation_value(state: np.ndarray) -> float:
    state = state / np.linalg.norm(state)
    return float(np.real(np.vdot(state, H_MATRIX @ state)))


# --- Ansatz ---

def build_braket_circuit(params: Iterable[float]) -> Circuit:
    theta = list(params)

    circ = Circuit()
    circ.ry(0, theta[0])
    circ.ry(1, theta[1])
    circ.cnot(0, 1)
    circ.ry(0, theta[2])
    circ.ry(1, theta[3])

    # LocalSimulator state-vector result type.
    # This is simulator-only, not QPU-compatible.
    circ.state_vector()

    return circ


BRAKET_DEVICE = LocalSimulator()


def evaluate_braket(params: np.ndarray) -> float:
    circ = build_braket_circuit(params)
    task = BRAKET_DEVICE.run(circ, shots=0)
    result = task.result()
    state = np.array(result.result_types[0].value)
    return expectation_value(state)


# --- Optimization ---

@dataclasses.dataclass
class VQEResult:
    framework: str
    final_energy: float
    success: bool
    iterations: int
    runtime_s: float
    evals: int
    optimal_parameters: list[float]


def run_vqe(
    label: str,
    cost_fn: Callable[[np.ndarray], float],
    initial: np.ndarray,
    method: str,
    maxiter: int,
    tol: float | None,
) -> VQEResult:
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

    return VQEResult(
        framework=label,
        final_energy=float(result.fun),
        success=bool(result.success),
        iterations=int(result.nit) if hasattr(result, "nit") else maxiter,
        runtime_s=float(elapsed),
        evals=int(evals),
        optimal_parameters=[float(x) for x in result.x],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run H2 VQE as an Amazon Braket Hybrid Job"
    )

    parser.add_argument("--method", default="COBYLA")
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument(
        "--initial",
        nargs=4,
        type=float,
        help="Explicit initial parameter vector",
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

    result = run_vqe(
        label="Braket LocalSimulator",
        cost_fn=evaluate_braket,
        initial=initial,
        method=args.method,
        maxiter=args.maxiter,
        tol=args.tol,
    )

    print("\n=== VQE Result ===")
    print(f"framework     : {result.framework}")
    print(f"success       : {result.success}")
    print(f"final energy  : {result.final_energy:.12f} Ha")
    print(f"iterations    : {result.iterations}")
    print(f"evaluations   : {result.evals}")
    print(f"runtime (s)   : {result.runtime_s:.4f}")
    print(f"parameters    : {result.optimal_parameters}")

    payload = {
        "framework": result.framework,
        "final_energy": result.final_energy,
        "success": result.success,
        "iterations": result.iterations,
        "evaluations": result.evals,
        "runtime_s": result.runtime_s,
        "optimal_parameters": result.optimal_parameters,
        "method": args.method,
        "maxiter": args.maxiter,
        "tol": args.tol,
        "seed": args.seed,
        "initial_parameters": [float(x) for x in initial],
    }

    # Correct Hybrid Job result output mechanism.
    # This is the key fix.
    save_job_result(payload)

    print("\nSaved job result via braket.jobs.save_job_result().")


if __name__ == "__main__":
    main()
