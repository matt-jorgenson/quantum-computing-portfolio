"""Sample QAOA workflow using Amazon Braket's local simulator."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
from braket.circuits import Circuit, result_types
from braket.devices import LocalSimulator
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "braket_results.json"


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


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


def cut_value(graph: nx.Graph, bitstring: str) -> float:
    bits = [int(b) for b in bitstring]
    value = 0.0
    for u, v, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        if bits[u] != bits[v]:
            value += weight
    return value


def precompute_cut_vector(graph: nx.Graph) -> np.ndarray:
    n = graph.number_of_nodes()
    values = np.zeros(2**n)
    for idx in range(2**n):
        bitstring = format(idx, f"0{n}b")
        values[idx] = cut_value(graph, bitstring)
    return values


def cost_layer(graph: nx.Graph, gamma: float) -> Circuit:
    circ = Circuit()
    for u, v, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        circ.zz(u, v, 2 * gamma * weight)
    return circ


def mixer_layer(graph: nx.Graph, beta: float) -> Circuit:
    circ = Circuit()
    for qubit in sorted(graph.nodes()):
        circ.rx(qubit, 2 * beta)
    return circ


def parameterized_qaoa(graph: nx.Graph, params: np.ndarray, reps: int, *, include_measurements: bool = False,
                        include_statevector: bool = False) -> Circuit:
    circ = Circuit()
    for qubit in sorted(graph.nodes()):
        circ.h(qubit)

    gammas = params[:reps]
    betas = params[reps:]

    for layer in range(reps):
        circ += cost_layer(graph, gammas[layer])
        circ += mixer_layer(graph, betas[layer])

    if include_statevector:
        circ.add_result_type(result_types.StateVector())

    if include_measurements:
        circ.measure(sorted(graph.nodes()))

    return circ


def optimize_qaoa(graph: nx.Graph, reps: int = 2) -> Dict:
    device = LocalSimulator()
    cut_vector = precompute_cut_vector(graph)
    n = graph.number_of_nodes()

    def expectation(params: np.ndarray) -> float:
        circuit = parameterized_qaoa(graph, params, reps, include_statevector=True)
        result = device.run(circuit, shots=0).result()
        state_vector = np.array(result.values[0])
        probs = np.abs(state_vector) ** 2
        return -float(np.dot(cut_vector, probs))  # negate to turn maximization into minimization

    initial = np.full(2 * reps, 0.5)
    bounds = [(0.0, 2 * np.pi)] * reps + [(0.0, np.pi)] * reps

    opt_result = minimize(
        expectation,
        x0=initial,
        method="COBYLA",
        options={"maxiter": 60, "rhobeg": 0.5},
    )

    best_params = np.mod(opt_result.x, np.pi * 2)
    best_value = -opt_result.fun

    # Probability distribution from the best parameters (statevector)
    sv_circuit = parameterized_qaoa(graph, best_params, reps, include_statevector=True)
    sv_result = device.run(sv_circuit, shots=0).result()
    state_vector = np.array(sv_result.values[0])
    probabilities = np.abs(state_vector) ** 2

    # Collect measurement statistics
    meas_circuit = parameterized_qaoa(graph, best_params, reps, include_measurements=True)
    meas_result = device.run(meas_circuit, shots=2000).result()
    counts = {k: int(v) for k, v in meas_result.measurement_counts.items()}

    nstates = 2**n
    probability_map = {
        format(idx, f"0{n}b"): float(probabilities[idx]) for idx in range(nstates)
    }
    best_bitstring = max(probability_map, key=probability_map.get)

    return {
        "optimizer": {
            "success": bool(opt_result.success),
            "message": opt_result.message,
            "best_value": best_value,
            "evaluations": opt_result.nfev,
        },
        "best_parameters": best_params.tolist(),
        "probabilities": probability_map,
        "measurement_counts": counts,
        "best_bitstring": best_bitstring,
        "best_cut_value": cut_value(graph, best_bitstring),
    }


def main() -> None:
    graph = build_demo_graph()
    payload = {
        "graph": {
            "nodes": list(graph.nodes()),
            "edges": [
                {"u": u, "v": v, "weight": float(data.get("weight", 1.0))}
                for u, v, data in graph.edges(data=True)
            ],
        },
        "braket": optimize_qaoa(graph, reps=2),
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2, default=_json_default))
    print(f"Saved Braket results to {RESULTS}")


if __name__ == "__main__":
    main()
