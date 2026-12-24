# QAOA Max-Cut Comparison

This project solves the same four-node weighted Max-Cut instance through two QAOA
implementations:

- Qiskit `QAOA` with `StatevectorSampler` and COBYLA.
- A manual Amazon Braket circuit/COBYLA loop using `LocalSimulator`.

It also compares multiple classical optimizers and plots the resulting probability
distributions.

## Files

- `qaoa_qiskit.py` - Qiskit implementation and brute-force optimum check.
- `qaoa_braket.py` - Braket local-simulator implementation with analytic and sampled results.
- `compare_optimizers.py` - Qiskit optimizer comparison.
- `scripts/plot_probabilities.py` - creates the optimizer probability plot.
- `analysis.md` - interpretation of the captured runs.
- `results/` - JSON outputs and the generated PNG plot.

## Requirements

- Python 3.12.10 tested; Python 3.11 or newer is recommended.
- No AWS credentials or IAM permissions are required for these scripts.
- The Braket default simulator is a local package despite using the Braket SDK API.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

From this directory:

```powershell
python qaoa_qiskit.py
python qaoa_braket.py
python compare_optimizers.py
python scripts/plot_probabilities.py
```

The scripts currently use source-defined graph, optimizer, depth, shot, and seed
settings rather than command-line flags. They write into `results/`.

## Local simulator options

- Qiskit uses `StatevectorSampler`, which provides ideal statevector-backed sampling.
- Braket uses `LocalSimulator`; analytic probabilities use `shots=0`, while the final
  distribution is also sampled with a finite shot count.
- To add noise, use Qiskit Aer or a Braket noise model and update the objective so both
  implementations are compared under equivalent assumptions.

## Managed Braket option

This portfolio version intentionally remains local. A managed-device extension would
replace `LocalSimulator()` with `AwsDevice(<BRAKET_DEVICE_ARN>)` and would require:

- `<AWS_PROFILE>` or another standard AWS credential source.
- `<BRAKET_DEVICE_ARN>` for an accessible simulator or QPU.
- `<S3_BUCKET>` and `<S3_PREFIX>` if required by the selected execution path.
- IAM permission to create and inspect Braket quantum tasks and access the chosen S3 prefix.

