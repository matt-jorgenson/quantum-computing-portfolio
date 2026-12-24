"""Sample QAOA workflow using Qiskit.

This script builds a 4-node weighted Max-Cut instance, runs QAOA with
COBYLA on Qiskit's statevector sampler, and stores the resulting energy
landscape plus best bitstring into JSON under results/qiskit_results.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import networkx as nx
import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "qiskit_results.json"


def maxcut_hamiltonian(graph: nx.Graph) -> SparsePauliOp:
    """Return the standard Max-Cut cost operator for a weighted graph."""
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

    if labels:
        pauli = SparsePauliOp.from_list(list(zip(labels, coeffs)))
    else:
        pauli = SparsePauliOp.from_list([("I" * n, 0.0)])

    identity = SparsePauliOp.from_list([("I" * n, constant)])
    return pauli + identity


def bitstring_from_index(index: int, n: int) -> str:
    return format(index, f"0{n}b")


def cut_value(graph: nx.Graph, bitstring: str) -> float:
    bits = [int(b) for b in bitstring[::-1]]  # reverse: rightmost char is qubit 0
    value = 0.0
    for u, v, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        if bits[u] != bits[v]:
            value += weight
    return value


def brute_force_optimum(graph: nx.Graph) -> Tuple[str, float]:
    n = graph.number_of_nodes()
    best_string = "0" * n
    best_value = -np.inf
    for idx in range(2**n):
        bitstring = bitstring_from_index(idx, n)
        value = cut_value(graph, bitstring)
        if value > best_value:
            best_value = value
            best_string = bitstring
    return best_string, best_value


def run_qaoa(graph: nx.Graph) -> Dict:
    base_operator = maxcut_hamiltonian(graph)
    operator = -base_operator  # QAOA solves a minimization problem
    sampler = StatevectorSampler()
    optimizer = COBYLA(maxiter=80, tol=1e-3)
    qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=2)
    result = qaoa.compute_minimum_eigenvalue(operator)

    ansatz = QAOAAnsatz(operator, reps=2)
    bound = ansatz.assign_parameters(result.optimal_point)

    # Build a statevector to extract probabilities analytically.
    sv = Statevector(bound)
    probabilities = sv.probabilities_dict()

    n = graph.number_of_nodes()
    prob_dict = {str(key): float(val) for key, val in probabilities.items()}
    best_bitstring = max(prob_dict, key=prob_dict.get)
    best_prob = prob_dict[best_bitstring]
    best_cut = cut_value(graph, best_bitstring)

    classical_bitstring, classical_value = brute_force_optimum(graph)

    return {
        "graph": {
            "nodes": list(graph.nodes()),
            "edges": [
                {"u": u, "v": v, "weight": float(data.get("weight", 1.0))}
                for u, v, data in graph.edges(data=True)
            ],
        },
        "qiskit": {
            "eigenvalue": float(np.real(result.eigenvalue)),
            "estimated_cut_from_eigenvalue": float(-np.real(result.eigenvalue)),
            "optimal_point": [float(x) for x in result.optimal_point],
            "best_bitstring": best_bitstring,
            "best_probability": best_prob,
            "best_cut_value": best_cut,
            "probabilities": prob_dict,
        },
        "classical_optimum": {
            "bitstring": classical_bitstring,
            "cut_value": classical_value,
        },
    }


def build_demo_graph() -> nx.Graph:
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


def main() -> None:
    graph = build_demo_graph()
    payload = run_qaoa(graph)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2))
    print(f"Saved Qiskit results to {RESULTS}")


if __name__ == "__main__":
    main()
