"""Compare different optimizers for the Nebula Dash QAOA instance."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA, L_BFGS_B, SPSA
from scipy.sparse import SparseEfficiencyWarning

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "qiskit_optimizer_comparison.json"

warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)


def maxcut_hamiltonian(graph: nx.Graph) -> SparsePauliOp:
    n = graph.number_of_nodes()
    labels: list[str] = []
    coeffs: list[float] = []
    constant = 0.0

    for u, v, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        constant += 0.5 * weight
        label = ["I"] * n
        label[n - 1 - u] = "Z"
        label[n - 1 - v] = "Z"
        labels.append("".join(label))
        coeffs.append(-0.5 * weight)

    pauli = SparsePauliOp.from_list(list(zip(labels, coeffs))) if labels else SparsePauliOp.from_list([("I" * n, 0.0)])
    identity = SparsePauliOp.from_list([("I" * n, constant)])
    return pauli + identity


def build_graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        [
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (3, 0, 1.0),
            (0, 2, 0.6),
        ]
    )
    return graph


def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


def summarize_state(graph: nx.Graph, ansatz: QAOAAnsatz, params) -> dict:
    sv = Statevector(ansatz.assign_parameters(params))
    probabilities = sv.probabilities_dict()
    prob_dict = {str(key): float(val) for key, val in probabilities.items()}
    best_bitstring = max(prob_dict, key=prob_dict.get)
    best_prob = prob_dict[best_bitstring]

    def cut_value(bitstring: str) -> float:
        bits = [int(b) for b in bitstring[::-1]]
        value = 0.0
        for u, v, data in graph.edges(data=True):
            weight = float(data.get("weight", 1.0))
            if bits[u] != bits[v]:
                value += weight
        return value

    return {
        "best_bitstring": best_bitstring,
        "best_probability": best_prob,
        "best_cut_value": cut_value(best_bitstring),
        "probabilities": prob_dict,
    }


def main() -> None:
    graph = build_graph()
    operator = -maxcut_hamiltonian(graph)
    sampler = StatevectorSampler()
    ansatz = QAOAAnsatz(operator, reps=2)

    optimizer_configs = [
        ("COBYLA", COBYLA(maxiter=80, tol=1e-3)),
        ("SPSA", SPSA(maxiter=120, blocking=True, learning_rate=0.2, perturbation=0.1)),
        ("L-BFGS-B", L_BFGS_B(maxfun=200)),
    ]

    rows = []
    for name, optimizer in optimizer_configs:
        qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=2)
        start = time.perf_counter()
        result = qaoa.compute_minimum_eigenvalue(operator)
        duration = time.perf_counter() - start
        summary = summarize_state(graph, ansatz, result.optimal_point)
        optimizer_meta = {}
        if hasattr(result, "optimizer_result") and result.optimizer_result is not None:
            optimizer_meta = to_serializable(vars(result.optimizer_result))
        rows.append(
            {
                "optimizer": name,
                "eigenvalue": float(np.real(result.eigenvalue)),
                "estimated_cut": float(-np.real(result.eigenvalue)),
                "optimal_point": [float(x) for x in result.optimal_point],
                "optimizer_metadata": optimizer_meta,
                "runtime_seconds": duration,
                **summary,
            }
        )

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved comparison to {RESULTS}")


if __name__ == "__main__":
    main()
