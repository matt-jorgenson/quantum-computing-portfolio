# Variational Quantum Classifier

This project trains a small variational quantum classifier on a deterministic
two-class spiral dataset. A single-qubit feature map and variational circuit are
optimized with COBYLA, SPSA, and L-BFGS-B, then compared using loss, accuracy,
iteration count, and runtime.

## Files

- `vqc_classifier.py` - data generation, circuit construction, training, evaluation, and plotting.
- `results/training_metrics.json` - captured optimizer metrics and loss histories.
- `results/loss_curves.png` - comparison plot generated from the captured run.
- `requirements.txt` - package versions used for this portfolio copy.

## Requirements

- Python 3.12.10 tested; Python 3.11 or newer is recommended.
- No AWS account, credentials, IAM permissions, or external quantum service is required.
- Qiskit statevector simulation runs entirely on the local machine.

Create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Run

From this directory:

```powershell
python vqc_classifier.py
```

The script has no command-line flags. Experiment settings such as dataset size,
noise, layer count, and optimizer budgets are currently defined in the source.
Running it overwrites the two files under `results/`.

## Local simulator

`Statevector.from_instruction()` evaluates the circuit exactly, without sampling
shots or modeling device noise. This is useful for studying optimization behavior,
but it is not a hardware-performance benchmark. A shot-based or noisy extension
could use Qiskit Aer, which is not required by the current script.

## Placeholders

None. This project is fully local and contains no cloud identifiers.

