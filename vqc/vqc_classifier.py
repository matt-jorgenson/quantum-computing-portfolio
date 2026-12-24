"""Variational quantum classifier demo with optimizer comparison."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_algorithms.optimizers import COBYLA, L_BFGS_B, SPSA

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_PATH = RESULTS_DIR / "training_metrics.json"
PLOT_PATH = RESULTS_DIR / "loss_curves.png"


def generate_spiral_data(n_points_per_class: int = 60, noise: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Return a two-class spiral dataset."""
    rng = np.random.default_rng(42)
    angles = np.linspace(0, 2 * np.pi, n_points_per_class)
    radius = angles

    def sample(offset: float) -> np.ndarray:
        x = (radius * np.cos(angles + offset)) + rng.normal(0, noise, size=angles.shape)
        y = (radius * np.sin(angles + offset)) + rng.normal(0, noise, size=angles.shape)
        return np.stack([x, y], axis=1)

    class0 = sample(0.0)
    class1 = sample(np.pi)

    X = np.vstack([class0, class1])
    y = np.array([0] * len(class0) + [1] * len(class1))

    # Shuffle
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def scale_features(X: np.ndarray) -> np.ndarray:
    """Scale features into [0, 2π] for rotation angles."""
    min_vals = X.min(axis=0)
    max_vals = X.max(axis=0)
    scaled = (X - min_vals) / (max_vals - min_vals + 1e-9)
    return scaled * (2 * np.pi)


def build_classifier_circuit(features: np.ndarray, params: np.ndarray) -> QuantumCircuit:
    """Single-qubit circuit with feature encoding + variational layers."""
    qc = QuantumCircuit(1)
    qc.ry(features[0], 0)
    qc.rz(features[1], 0)

    # Each layer has Ry + Rz parameters.
    for idx in range(0, len(params), 2):
        qc.ry(params[idx], 0)
        if idx + 1 < len(params):
            qc.rz(params[idx + 1], 0)
    return qc


def predict_probability(params: np.ndarray, features: np.ndarray) -> float:
    qc = build_classifier_circuit(features, params)
    state = Statevector.from_instruction(qc)
    probs = state.probabilities_dict()
    return float(probs.get("1", 0.0))


def binary_cross_entropy(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-9
    probs = np.array([predict_probability(params, x) for x in X])
    loss = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
    return float(loss)


def accuracy(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    probs = np.array([predict_probability(params, x) for x in X])
    preds = (probs >= 0.5).astype(int)
    return float((preds == y).mean())


def run_optimizer(
    name: str,
    optimizer,
    num_params: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    initial_point: np.ndarray,
) -> Dict:
    """Train classifier with a given optimizer and collect metrics."""
    history: List[float] = []

    def objective(params: np.ndarray) -> float:
        loss = binary_cross_entropy(params, X_train, y_train)
        history.append(loss)
        return loss

    start = time.perf_counter()
    if hasattr(optimizer, "optimize"):
        solution, final_loss, n_iters = optimizer.optimize(
            num_vars=num_params,
            objective_function=objective,
            initial_point=initial_point.copy(),
        )
    else:
        result = optimizer.minimize(fun=objective, x0=initial_point.copy())
        solution = np.asarray(result.x, dtype=float)
        final_loss = float(result.fun)
        n_iters = getattr(result, "nit", len(history))
    runtime = time.perf_counter() - start

    train_acc = accuracy(solution, X_train, y_train)
    test_acc = accuracy(solution, X_test, y_test)

    n_iters_value = int(n_iters) if n_iters is not None else len(history)

    return {
        "optimizer": name,
        "final_loss": final_loss,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "iterations": n_iters_value,
        "runtime_seconds": runtime,
        "loss_history": history,
    }


def plot_histories(results: List[Dict]) -> None:
    fig, axes = plt.subplots(len(results), 1, figsize=(8, 2.5 * len(results)), sharex=True)
    if len(results) == 1:
        axes = [axes]

    for ax, entry in zip(axes, results):
        ax.plot(entry["loss_history"], label=entry["optimizer"], color="#ff8b94")
        ax.set_ylabel("Loss")
        ax.set_title(entry["optimizer"])
        ax.grid(alpha=0.3, linestyle=":")
    axes[-1].set_xlabel("Iterations")
    fig.suptitle("VQC Training Loss per Optimizer")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOT_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    X_raw, y = generate_spiral_data()
    X = scale_features(X_raw)

    # Train/test split (80/20)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    num_layers = 3
    num_params = num_layers * 2
    rng = np.random.default_rng(7)
    initial_point = rng.uniform(-math.pi, math.pi, size=num_params)

    optimizers = [
        ("COBYLA", COBYLA(maxiter=150, tol=1e-3)),
        ("SPSA", SPSA(maxiter=200, blocking=True, learning_rate=0.15, perturbation=0.1)),
        ("L-BFGS-B", L_BFGS_B(maxfun=200)),
    ]

    results = []
    for name, opt in optimizers:
        print(f"Training with {name}...")
        metrics = run_optimizer(
            name,
            opt,
            num_params,
            X_train,
            y_train,
            X_test,
            y_test,
            initial_point,
        )
        results.append(metrics)

    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_histories(results)
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved loss curves to {PLOT_PATH}")


if __name__ == "__main__":
    main()
