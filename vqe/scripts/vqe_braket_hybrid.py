#!/usr/bin/env python3
"""VQE runner tailored for Amazon Braket Hybrid Jobs.

This script mirrors the original VQE benchmark but is structured so it can be
submitted as a Braket hybrid job script. Key changes:
- Single entry point that optimizes against a Braket device (LocalSimulator by default).
- Device selection via CLI/environment (so the same artifact works locally or in hybrid jobs).
- Metric logging through `braket.jobs.metrics` so the Braket console captures
  optimization progress.

Example local run:
    python vqe_braket_hybrid.py --method COBYLA --maxiter 150

Example hybrid job submission (using the default hybrid container):
    aws braket hybrid-job create \
        --script vqe_braket_hybrid.py \
        --entry-point vqe_braket_hybrid.py \
        --job-name vqe-hybrid-demo \
        --instance-config "instanceType=ml.m5.large" \
        --device-config "device=local-simulator" \
        --storage-config "s3Bucket=<S3_BUCKET>,s3Prefix=<S3_PREFIX>"

(Adjust the CLI flags to match your account’s device/s3 settings.)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from braket.circuits import Circuit
from braket.devices import LocalSimulator
from braket.aws import AwsDevice
from braket.jobs import metrics as braket_metrics
from braket.jobs import save_job_result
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


# --- Ansatz builder ---
def build_braket_circuit(params: Iterable[float]) -> Circuit:
    theta = list(params)
    circ = Circuit()
    circ.ry(0, theta[0]).ry(1, theta[1])
    circ.cnot(0, 1)
    circ.ry(0, theta[2]).ry(1, theta[3])
    circ.state_vector()
    return circ


# --- Metric helper ---
def log_metric(name: str, value: float, step: int) -> None:
    """Log a metric inside Hybrid Jobs (silently ignore outside)."""
    try:
        braket_metrics.log_metric(metric_name=name, value=value, step=step)
    except Exception:
        # Outside hybrid jobs this module still exists but endpoints aren’t active.
        pass


@dataclass
class OptimizationResult:
    final_energy: float
    success: bool
    iterations: int
    evaluations: int
    runtime_seconds: float
    method: str


def evaluate(params: np.ndarray, device) -> float:
    circ = build_braket_circuit(params)
    task = device.run(circ, shots=0)
    result = task.result()
    state = np.array(result.result_types[0].value)
    return expectation_value(state)


def run_vqe(
    device,
    method: str,
    maxiter: int,
    tol: float | None,
    initial: np.ndarray,
) -> OptimizationResult:
    evals = 0

    def objective(theta: np.ndarray) -> float:
        nonlocal evals
        evals += 1
        energy = evaluate(theta, device)
        log_metric("energy", energy, step=evals)
        return energy

    start = time.perf_counter()
    result = minimize(
        objective,
        initial,
        method=method,
        options={"maxiter": maxiter},
        tol=tol,
    )
    elapsed = time.perf_counter() - start

    iterations = int(result.nit) if hasattr(result, "nit") and result.nit is not None else maxiter
    success = bool(result.success)
    energy = float(result.fun)

    return OptimizationResult(
        final_energy=energy,
        success=success,
        iterations=iterations,
        evaluations=evals,
        runtime_seconds=elapsed,
        method=method,
    )


def make_device(device_choice: str, device_arn: str | None):
    if device_choice == "aws":
        if not device_arn:
            raise ValueError("--device-arn is required when --device aws")
        return AwsDevice(device_arn)
    return LocalSimulator()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VQE on a Braket device (hybrid-job ready)")
    parser.add_argument("--method", default="COBYLA", help="scipy optimizer (default: COBYLA)")
    parser.add_argument("--maxiter", type=int, default=200, help="Maximum optimizer iterations")
    parser.add_argument("--tol", type=float, default=None, help="Optimizer tolerance")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for initial params")
    parser.add_argument("--initial", nargs=4, type=float, help="Explicit initial parameters")
    parser.add_argument(
        "--device",
        choices=["local", "aws"],
        default=os.environ.get("BRAKET_DEVICE_SCOPE", "local"),
        help="Use local simulator or AwsDevice",
    )
    parser.add_argument("--device-arn", help="Target AwsDevice ARN (required when --device aws)")
    parser.add_argument(
        "--results-path",
        default="results/vqe_hybrid_results.json",
        help="Where to store the final JSON summary",
    )
    return parser.parse_args()


def ensure_results_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    initial = (
        np.array(args.initial, dtype=float)
        if args.initial is not None
        else rng.uniform(-np.pi, np.pi, size=4)
    )

    device = make_device(args.device, args.device_arn)
    result = run_vqe(device, args.method, args.maxiter, args.tol, initial)

    # Log final metrics for Hybrid Job dashboards.
    log_metric("final_energy", result.final_energy, step=result.evaluations)

    output = {
        "initial_parameters": initial.tolist(),
        "optimizer": args.method,
        "result": asdict(result),
    }
    output_path = Path(args.results_path)
    ensure_results_dir(output_path)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    save_job_result(output)

    print("=== Hybrid VQE Result ===")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
