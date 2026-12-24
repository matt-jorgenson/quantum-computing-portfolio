# Quantum Computing Portfolio

This directory packages four small quantum-computing projects as independent,
reviewable examples:

- `vqc/` - variational quantum classification with optimizer comparison.
- `qaoa/` - weighted Max-Cut solved with Qiskit and Amazon Braket simulators.
- `vqe/` - H2 ground-state VQE benchmarks plus an Amazon Braket Hybrid Job path.
- `bell-ghz/` - Bell-state and GHZ experiments across ideal, noisy, local, and optional QPU execution.

Each project contains its own README and pinned `requirements.txt`. The versions
were captured from the environment used to produce the included result artifacts:

- Python 3.12.10
- Qiskit 2.3.1
- Qiskit Aer 0.17.2
- Qiskit Algorithms 0.4.0
- Amazon Braket SDK 1.114.0
- Amazon Braket Default Simulator 1.34.1

## Security and placeholders

No AWS account IDs, IAM identity names, credential paths, personal S3 bucket
names, access keys, or task IDs are required by the local examples. Cloud
templates use placeholders including `<AWS_ACCOUNT_ID>`, `<AWS_REGION>`,
`<AWS_PROFILE>`, `<BRAKET_DEVICE_ARN>`, `<BRAKET_EXECUTION_ROLE_ARN>`,
`<S3_BUCKET>`, and `<S3_PREFIX>`.

Never commit populated credential files or private keys. Review generated cloud
results before publishing because provider metadata can include account-specific
resource identifiers.

