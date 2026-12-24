"""Compare SciPy optimizers on the 2-qubit H2 VQE instance (Qiskit vs. Braket)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
from braket.circuits import Circuit
from braket.devices import LocalSimulator
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

# Problem constants (H2, STO-3G, parity mapping)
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


def build_qiskit_circuit(params: np.ndarray) -> QuantumCircuit:
    theta = list(params)
    qc = QuantumCircuit(2)
    qc.ry(theta[0], 0)
    qc.ry(theta[1], 1)
    qc.cx(0, 1)
    qc.ry(theta[2], 0)
    qc.ry(theta[3], 1)
    qc.barrier()
    return qc


def build_braket_circuit(params: np.ndarray) -> Circuit:
    theta = list(params)
    circ = Circuit()
    circ.ry(0, theta[0]).ry(1, theta[1])
    circ.cnot(0, 1)
    circ.ry(0, theta[2]).ry(1, theta[3])
    circ.state_vector()
    return circ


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


def run_minimizer(
    label: str,
    evaluator: Callable[[np.ndarray], float],
    initial: np.ndarray,
    method: str,
    maxiter: int,
) -> dict:
    evals = 0

    def objective(theta: np.ndarray) -> float:
        nonlocal evals
        evals += 1
        return evaluator(theta)

    start = time.perf_counter()
    result = minimize(
        objective,
        initial,
        method=method,
        options={"maxiter": maxiter},
    )
    elapsed = time.perf_counter() - start
    return {
        "framework": label,
        "method": method,
        "final_energy": float(result.fun),
        "success": bool(result.success),
        "iterations": int(getattr(result, "nit", maxiter)),
        "evaluations": evals,
        "runtime_seconds": elapsed,
        "message": str(result.message),
    }


def main() -> None:
    rng = np.random.default_rng(1234)
    initial = rng.uniform(-np.pi, np.pi, size=4)
    methods = ["COBYLA", "Nelder-Mead", "Powell", "L-BFGS-B"]
    maxiter = 200

    rows = []
    for method in methods:
        rows.append(
            {
                "method": method,
                "initial_parameters": initial.tolist(),
                "results": {
                    "qiskit": run_minimizer("Qiskit Aer", evaluate_qiskit, initial, method, maxiter),
                    "braket": run_minimizer("Braket LocalSimulator", evaluate_braket, initial, method, maxiter),
                },
            }
        )

    output = Path(__file__).resolve().parents[1] / "results" / "vqe_optimizer_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved comparison to {output}")


if __name__ == "__main__":
    main()
