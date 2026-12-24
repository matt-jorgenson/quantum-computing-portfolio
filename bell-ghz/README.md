# Bell and GHZ Experiments

This project builds Bell-state and three-qubit GHZ circuits in both Qiskit and
Amazon Braket. It compares ideal runs with depolarizing-noise sweeps, records
shot counts, summarizes correlated-state percentages, and can optionally submit
the Braket circuits to managed hardware.

## Files

- `bell_ghz_experiment.py` - experiment runner for Qiskit Aer, Braket LocalSimulator, and optional `AwsDevice` execution.
- `analyze_runs.py` - aggregates `metrics/runs.csv` and writes summaries and plots.
- `metrics/` - representative local run records.
- `analysis/` - generated summary, highlights, and comparison plots.

## Requirements

- Python 3.12.10 tested; Python 3.11 or newer is recommended.
- Local runs need no AWS account or credentials.
- Managed Braket runs require standard AWS credentials, S3 access, Braket task permissions, and a device available in the selected region.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run locally

Run both providers with one noise value:

```powershell
python bell_ghz_experiment.py --shots 2000 --noise 0.05
```

Run a noise sweep with repeated trials:

```powershell
python bell_ghz_experiment.py --providers qiskit braket --shots 2000 --noise 0 0.02 0.05 0.1 --repeats 5
python analyze_runs.py
```

Run only one local provider:

```powershell
python bell_ghz_experiment.py --providers qiskit --shots 1000 --noise 0.02
python bell_ghz_experiment.py --providers braket --shots 1000 --noise 0.02
```

## Local simulator options

- Qiskit Aer uses `AerSimulator()` for ideal runs and a `NoiseModel` with
  depolarizing errors for noisy runs.
- Braket uses `LocalSimulator()`. Its noisy comparison mixes the ideal output
  distribution with a uniform distribution, so the Qiskit and Braket noise
  implementations are useful comparisons but are not identical physical models.
- Both paths use finite shots and append records to `metrics/runs.csv` and
  `metrics/runs.jsonl`.

## Run on Amazon Braket hardware

Populate the following placeholders:

- `<AWS_PROFILE>` - optional local AWS CLI profile; omit the flag to use the normal AWS credential chain.
- `<AWS_REGION>` - region for the device, credentials, and S3 bucket.
- `<BRAKET_DEVICE_ARN>` - target QPU ARN from the Braket device page.
- `<S3_BUCKET>` - bucket Braket may use for task data.
- `<S3_PREFIX>` - folder prefix, for example `portfolio-runs/bell-ghz`.

Then run:

```powershell
$env:AWS_REGION = "<AWS_REGION>"
python bell_ghz_experiment.py `
  --providers braket `
  --shots 100 `
  --noise 0 `
  --braket-profile "<AWS_PROFILE>" `
  --braket-device-arn "<BRAKET_DEVICE_ARN>" `
  --braket-s3-bucket "<S3_BUCKET>" `
  --braket-s3-prefix "<S3_PREFIX>"
```

Start with a small shot count, verify device availability and pricing, and expect
queue time. The IAM principal needs permission to inspect the device, create/get
Braket quantum tasks, and read/write the selected S3 location.

## Web console workflow

Use the Amazon Braket console to select a device and inspect its ARN, region,
availability, and pricing. This experiment is a local Python script rather than a
Braket notebook, so hardware submission still occurs from the command line. After
submission, use the console's quantum task view and CloudWatch links to monitor the
task; raw task data is written beneath the selected S3 bucket/prefix.

## Security note

Do not commit AWS credentials, populated account IDs, private bucket names, or
unreviewed hardware result metadata. The included portfolio files contain only
local simulator records and generic placeholders.
