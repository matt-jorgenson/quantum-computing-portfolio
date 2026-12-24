# Variational Quantum Eigensolver Benchmark

This project estimates the ground-state energy of molecular hydrogen using a
two-qubit reduced Hamiltonian and a shared variational ansatz. It compares local
Qiskit and Amazon Braket evaluation paths, tests several SciPy optimizers, and
includes scripts/configuration templates for an Amazon Braket Hybrid Job.

## Files

- `scripts/vqe_qiskit_vs_braket.py` - local framework comparison.
- `scripts/compare_optimizers.py` - optimizer sweep using the same VQE problem.
- `scripts/vqe_braket_hybrid.py` - Hybrid Job-ready runner with local or compatible `AwsDevice` selection.
- `scripts/vqe_braket_hybrid_dot.py` - alternate Hybrid Job runner using `save_job_result()`.
- `results/` - representative local benchmark results.
- `cloud/` - sanitized IAM and Braket job configuration templates.

## Requirements

- Python 3.12.10 tested locally; Python 3.11 or newer is recommended.
- The original local artifact referenced an older Python 3.9 container. Current
  Braket Hybrid Job decorator documentation uses Python 3.12 by default. Verify the
  selected base image or provide a custom image whose packages match `requirements.txt`.
- AWS CLI is needed only for command-line cloud submission.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run locally

From this directory:

```powershell
python scripts/vqe_qiskit_vs_braket.py --method COBYLA --maxiter 200 --seed 1234
python scripts/compare_optimizers.py
python scripts/vqe_braket_hybrid.py --device local --method COBYLA --maxiter 200
python scripts/vqe_braket_hybrid_dot.py --method COBYLA --maxiter 200
```

Useful local flags for the benchmark and Hybrid Job scripts include `--method`,
`--maxiter`, `--tol`, `--seed`, and `--initial a b c d`. The primary hybrid script
also accepts `--results-path`.

## Local simulator behavior

- The Qiskit path uses `Statevector` for exact local expectation values.
- The Braket path uses `LocalSimulator` with `shots=0` and a state-vector result type.
- Neither local path requires AWS credentials or creates billable Braket tasks.

The current AWS evaluation path also requests a state vector with `shots=0`.
That is suitable only for a managed simulator that supports this result type; it
is not QPU-ready. Running this VQE on a QPU requires changing the objective to
estimate Hamiltonian terms from finite-shot expectation measurements.

## Cloud placeholders

Populate these only in private copies of the templates:

- `<AWS_ACCOUNT_ID>` - twelve-digit AWS account ID.
- `<AWS_REGION>` - region containing the selected Braket device and S3 bucket.
- `<AWS_PROFILE>` - optional local AWS CLI profile name.
- `<BRAKET_DEVICE_ARN>` - Hybrid Job device value or a compatible managed simulator ARN.
- `<BRAKET_EXECUTION_ROLE_ARN>` - IAM role assumed by the Hybrid Job.
- `<S3_BUCKET>` - bucket used for source, checkpoints, and outputs.
- `<S3_PREFIX>` - project-specific folder prefix such as `portfolio/vqe`.
- `<BRAKET_CONTAINER_IMAGE_URI>` - current Braket base image or a compatible custom image.
- `<JOB_NAME>` - unique Hybrid Job name.

The included IAM policy is an example starting point, not a universal least-privilege
policy. Scope actions and resources to the selected device, bucket, logs, and runtime
requirements before production use.

## Submit with the AWS CLI

1. Copy the files under `cloud/` and replace every angle-bracket placeholder.
2. Package the entry script:

   ```powershell
   tar -czf vqe_job.tar.gz -C scripts vqe_braket_hybrid.py
   aws s3 cp vqe_job.tar.gz s3://<S3_BUCKET>/<S3_PREFIX>/source/vqe_job.tar.gz --profile <AWS_PROFILE>
   ```

3. Submit the Hybrid Job with the sanitized JSON files:

   ```powershell
   aws braket create-job `
     --job-name <JOB_NAME> `
     --role-arn <BRAKET_EXECUTION_ROLE_ARN> `
     --algorithm-specification file://cloud/algorithm.template.json `
     --checkpoint-config file://cloud/checkpoint.template.json `
     --device-config file://cloud/device.template.json `
     --hyper-parameters file://cloud/hyperparameters.template.json `
     --instance-config file://cloud/instance.template.json `
     --output-data-config file://cloud/output.template.json `
     --stopping-condition maxRuntimeInSeconds=3600 `
     --profile <AWS_PROFILE> `
     --region <AWS_REGION>
   ```

4. Check status and retrieve output through the Braket console, `aws braket get-job`,
   CloudWatch logs, and the configured S3 output prefix.

## Submit through the Braket web console

Create a Hybrid Job in the Amazon Braket console and provide the same logical values:
source archive and entry point, execution role, device, instance type, hyperparameters,
checkpoint destination, output destination, and maximum runtime. The field names can
change as the console evolves; the files under `cloud/` document the underlying values.
Review estimated QPU and compute costs before submission.

With the included hyperparameters, the Python runner defaults to its local simulator
inside the managed Hybrid Job container. Do not select a QPU without first replacing
the state-vector objective with a finite-shot hardware-compatible implementation.
