"""Bell and GHZ state experiments with Qiskit and Braket.

This script:
- Builds Bell (2-qubit) and GHZ (3-qubit) circuits
- Runs them on ideal simulators
- Applies a simple depolarizing noise model and runs noisy simulations
- Prints outcome distributions
- Logs metrics to CSV/JSONL for later analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# Braket imports
from braket.aws import AwsDevice
from braket.circuits import Circuit
from braket.devices import LocalSimulator


# ------------------------
# Metrics logging
# ------------------------

LOG_DIR = Path("metrics")
LOG_DIR.mkdir(exist_ok=True)

CSV_PATH = LOG_DIR / "runs.csv"
JSONL_PATH = LOG_DIR / "runs.jsonl"

CSV_FIELDS = [
    "timestamp",
    "run_id",
    "provider",  # "qiskit" or "braket"
    "backend",  # e.g. "aer_simulator" or "local_simulator"
    "task_id",
    "experiment",  # "bell" or "ghz"
    "variant",  # "ideal" or "noisy"
    "shots",
    "noise_p",
    "bitstring_counts",  # JSON string in CSV
]


def log_run(metrics: dict) -> None:
    """Append one run's metrics to CSV and JSONL."""
    metrics = dict(metrics)  # shallow copy
    metrics.setdefault("timestamp", datetime.utcnow().isoformat())
    metrics.setdefault(
        "run_id",
        f"{metrics['timestamp']}_{metrics.get('provider','')}_{metrics.get('experiment','')}_{metrics.get('variant','')}",
    )

    # Prepare CSV row (JSON-encode any non-scalar fields like dicts/lists)
    row = {}
    for field in CSV_FIELDS:
        value = metrics.get(field)
        if isinstance(value, (dict, list)):
            row[field] = json.dumps(value)
        else:
            row[field] = value

    # CSV append
    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    # JSONL append (raw metrics dict)
    with JSONL_PATH.open("a") as f:
        json.dump(metrics, f)
        f.write("\n")


# ------------------------
# Helper functions
# ------------------------


def counts_from_prob_dict(prob_dict: dict[str, float], shots: int) -> dict[str, int]:
    """Convert a probability dictionary into pseudo-counts for comparison.

    Braket's local simulator can return probabilities directly. To compare
    against Qiskit's count dicts, we can convert probabilities * shots.
    """
    return {bitstring: int(p * shots) for bitstring, p in prob_dict.items()}


# ------------------------
# Qiskit: circuits + noise
# ------------------------


def qiskit_bell_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def qiskit_ghz_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure_all()
    return qc


def qiskit_depolarizing_noise_model(p: float) -> NoiseModel:
    """Simple single- and two-qubit depolarizing noise model."""
    noise_model = NoiseModel()

    # 1-qubit depolarizing error
    error_1q = depolarizing_error(p, 1)
    # 2-qubit depolarizing error
    error_2q = depolarizing_error(p, 2)

    # Apply to all qubits and CX/H gates as an example
    for gate in ["h", "x", "y", "z"]:
        noise_model.add_all_qubit_quantum_error(error_1q, gate)
    for gate in ["cx"]:
        noise_model.add_all_qubit_quantum_error(error_2q, gate)

    return noise_model


# ------------------------
# Braket: circuits
# ------------------------


def braket_bell_circuit() -> Circuit:
    return Circuit().h(0).cnot(0, 1)


def braket_ghz_circuit() -> Circuit:
    return Circuit().h(0).cnot(0, 1).cnot(1, 2)


# ------------------------
# Experiment runners
# ------------------------


def run_qiskit_experiments(shots: int = 1000, noise_p: float = 0.02) -> None:
    print("=== Qiskit Experiments ===")
    simulator_ideal = AerSimulator()
    noise_model = qiskit_depolarizing_noise_model(noise_p)
    simulator_noisy = AerSimulator(noise_model=noise_model)

    backend_name = "aer_simulator"

    # Bell
    bell = qiskit_bell_circuit()
    print("\n-- Bell state --")
    print("Ideal:")
    result_ideal = simulator_ideal.run(bell, shots=shots).result()
    counts_ideal = result_ideal.get_counts()
    print(counts_ideal)

    log_run(
        {
            "provider": "qiskit",
            "backend": backend_name,
            "experiment": "bell",
            "variant": "ideal",
            "shots": shots,
            "noise_p": 0.0,
            "bitstring_counts": counts_ideal,
        }
    )

    print(f"Noisy (p = {noise_p} ):")
    result_noisy = simulator_noisy.run(bell, shots=shots).result()
    counts_noisy = result_noisy.get_counts()
    print(counts_noisy)

    log_run(
        {
            "provider": "qiskit",
            "backend": backend_name,
            "experiment": "bell",
            "variant": "noisy",
            "shots": shots,
            "noise_p": noise_p,
            "bitstring_counts": counts_noisy,
        }
    )

    # GHZ
    ghz = qiskit_ghz_circuit()
    print("\n-- GHZ state --")
    print("Ideal:")
    result_ideal = simulator_ideal.run(ghz, shots=shots).result()
    counts_ideal = result_ideal.get_counts()
    print(counts_ideal)

    log_run(
        {
            "provider": "qiskit",
            "backend": backend_name,
            "experiment": "ghz",
            "variant": "ideal",
            "shots": shots,
            "noise_p": 0.0,
            "bitstring_counts": counts_ideal,
        }
    )

    print(f"Noisy (p = {noise_p} ):")
    result_noisy = simulator_noisy.run(ghz, shots=shots).result()
    counts_noisy = result_noisy.get_counts()
    print(counts_noisy)

    log_run(
        {
            "provider": "qiskit",
            "backend": backend_name,
            "experiment": "ghz",
            "variant": "noisy",
            "shots": shots,
            "noise_p": noise_p,
            "bitstring_counts": counts_noisy,
        }
    )


def run_braket_experiments(
    shots: int = 1000,
    noise_p: float = 0.02,
    device_arn: str | None = None,
    braket_profile: str | None = None,
    s3_bucket: str | None = None,
    s3_prefix: str | None = None,
) -> None:
    """Run Bell and GHZ circuits on Braket.

    Defaults to the local simulator. If ``device_arn`` is provided, submits
    tasks to the specified managed QPU via AwsDevice.
    """

    print("\n=== Braket Experiments ===")
    is_remote = device_arn is not None

    if is_remote:
        if braket_profile and "AWS_PROFILE" not in os.environ:
            os.environ["AWS_PROFILE"] = braket_profile
        if not (s3_bucket and s3_prefix):
            raise ValueError("Hardware runs require both --braket-s3-bucket and --braket-s3-prefix")
        device = AwsDevice(device_arn)  # type: ignore[arg-type]
        backend_name = device_arn
        s3_destination = (s3_bucket, s3_prefix.rstrip("/"))
        print(
            f"Submitting hardware tasks to {device_arn} with S3 folder s3://{s3_bucket}/{s3_prefix.rstrip('/') }"
        )
    else:
        device = LocalSimulator()
        backend_name = "local_simulator"
        s3_destination = None

    run_kwargs = {"shots": shots}
    if s3_destination:
        run_kwargs["s3_destination_folder"] = s3_destination

    def task_id_for(task) -> str | None:
        identifier = getattr(task, "id", None)
        return identifier() if callable(identifier) else identifier

    # Bell
    bell = braket_bell_circuit()
    print("\n-- Bell state --")
    print("Ideal:")
    task = device.run(bell, **run_kwargs)
    result = task.result()
    current_task_id = task_id_for(task)
    if is_remote:
        counts_ideal = dict(result.measurement_counts)
    else:
        probs = result.measurement_probabilities
        counts_ideal = counts_from_prob_dict(probs, shots)
    print(counts_ideal)

    log_run(
        {
            "provider": "braket",
            "backend": backend_name,
            "task_id": current_task_id,
            "experiment": "bell",
            "variant": "ideal",
            "shots": shots,
            "noise_p": 0.0,
            "bitstring_counts": counts_ideal,
        }
    )

    if not is_remote:
        print(f"Pseudo-noisy (depolarized mix, p = {noise_p} ):")
        dim = 2 ** 2  # 2 qubits
        uniform = 1.0 / dim
        probs = result.measurement_probabilities
        noisy_probs = {k: (1 - noise_p) * v + noise_p * uniform for k, v in probs.items()}
        counts_noisy = counts_from_prob_dict(noisy_probs, shots)
        print(counts_noisy)

        log_run(
            {
                "provider": "braket",
                "backend": backend_name,
                "experiment": "bell",
                "variant": "noisy",
                "shots": shots,
                "noise_p": noise_p,
                "bitstring_counts": counts_noisy,
            }
        )
    else:
        print("Skipping pseudo-noisy mix; hardware shots already include real noise.")

    # GHZ
    ghz = braket_ghz_circuit()
    print("\n-- GHZ state --")
    print("Ideal:")
    task = device.run(ghz, **run_kwargs)
    result = task.result()
    current_task_id = task_id_for(task)
    if is_remote:
        counts_ideal = dict(result.measurement_counts)
    else:
        probs = result.measurement_probabilities
        counts_ideal = counts_from_prob_dict(probs, shots)
    print(counts_ideal)

    log_run(
        {
            "provider": "braket",
            "backend": backend_name,
            "task_id": current_task_id,
            "experiment": "ghz",
            "variant": "ideal",
            "shots": shots,
            "noise_p": 0.0,
            "bitstring_counts": counts_ideal,
        }
    )

    if not is_remote:
        print(f"Pseudo-noisy (depolarized mix, p = {noise_p} ):")
        dim = 2 ** 3  # 3 qubits
        uniform = 1.0 / dim
        probs = result.measurement_probabilities
        noisy_probs = {k: (1 - noise_p) * v + noise_p * uniform for k, v in probs.items()}
        counts_noisy = counts_from_prob_dict(noisy_probs, shots)
        print(counts_noisy)

        log_run(
            {
                "provider": "braket",
                "backend": backend_name,
                "experiment": "ghz",
                "variant": "noisy",
                "shots": shots,
                "noise_p": noise_p,
                "bitstring_counts": counts_noisy,
            }
        )
    else:
        print("Skipping pseudo-noisy mix; hardware shots already include real noise.")


# ------------------------
# Main
# ------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Bell/GHZ experiments across providers")
    parser.add_argument("--shots", type=int, default=2000, help="Number of shots per circuit run")
    parser.add_argument(
        "--noise",
        type=float,
        nargs="+",
        default=[0.05],
        help="One or more depolarizing noise probabilities to sweep",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["qiskit", "braket"],
        default=["qiskit", "braket"],
        help="Which provider pipelines to execute",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="How many times to repeat the full sweep (useful for statistics)",
    )
    parser.add_argument(
        "--braket-device-arn",
        help="Optional AwsDevice ARN (e.g., ionq Forte) to submit real hardware shots",
    )
    parser.add_argument(
        "--braket-s3-bucket",
        help="S3 bucket that Braket should use for hardware task data",
    )
    parser.add_argument(
        "--braket-s3-prefix",
        default="portfolio-runs/bell-ghz",
        help="S3 prefix/folder for hardware tasks (default: portfolio-runs/bell-ghz)",
    )
    parser.add_argument(
        "--braket-profile",
        default=None,
        help="Optional AWS CLI profile for Braket hardware calls",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    noise_values = args.noise if isinstance(args.noise, list) else [args.noise]

    print(
        "Starting Bell/GHZ experiments with shots={shots}, providers={providers}, noise sweep={noise}, repeats={repeats}".format(
            shots=args.shots,
            providers=",".join(args.providers),
            noise=", ".join(str(n) for n in noise_values),
            repeats=args.repeats,
        )
    )

    for repeat_idx in range(1, args.repeats + 1):
        print(f"\n=== Repeat {repeat_idx}/{args.repeats} ===")
        for noise_p in noise_values:
            print(f"\n>>> Running noise_p={noise_p}")
            if "qiskit" in args.providers:
                run_qiskit_experiments(shots=args.shots, noise_p=noise_p)
            if "braket" in args.providers:
                run_braket_experiments(
                    shots=args.shots,
                    noise_p=noise_p,
                    device_arn=args.braket_device_arn,
                    braket_profile=args.braket_profile,
                    s3_bucket=args.braket_s3_bucket,
                    s3_prefix=args.braket_s3_prefix,
                )


if __name__ == "__main__":
    main()
