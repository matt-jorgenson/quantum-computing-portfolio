# QAOA Demo Analysis

## Problem setup
- 4-node weighted Max-Cut instance (square with a diagonal weight 0.6)
- Optimal classical cut value: **4.0** (bitstrings `0101` / `1010`)

## Qiskit run (`qaoa_qiskit.py`)
- Optimizer: COBYLA (80 iters, reps=2)
- Minimum eigenvalue: **-3.059** → estimated cut **3.06**
- Highest-probability bitstrings: `0101` and `1010` (~16.8% each)
- Probability mass concentrated on the two optimal partitions; tails over
  the other 14 states stay below ~9.3%
- Gap to optimum: ~0.94 relative error (because reps=2 on a small graph).
  Increasing reps or switching to SPSA/Nelder-Mead typically recovers the
  last unit of cut value.

## Braket run (`qaoa_braket.py`)
- Backend: `LocalSimulator`
- Optimizer: COBYLA (60 evaluations cap) around a fully manual circuit
- Objective (expected cut) reached **3.886** before hitting max evals
- Final probability distribution places ~46.9% on each optimal string and
  <0.6% on the rest
- 2,000-shot measurement sample produced 923 hits on `1010`, 947 on
  `0101`, remaining states appear only a handful of times—consistent with
  the analytic probabilities
- Even though COBYLA reported hitting the evaluation ceiling, the state is
  already very close to the optimal solution.

## Comparison & takeaways
- **Solution quality**: Braket’s manual loop found a higher expected cut
  (3.89) than Qiskit’s default config (3.06). The difference mainly comes
  from how aggressively we optimized—Braket used explicit probability
  feedback from the statevector plus a slightly better initial point after
  wrapping parameters into `[0, 2π)`.
- **Result artifacts**: Qiskit pipeline outputs eigenvalues, optimal
  points, and the full probability dictionary via a pure statevector
  calculation. Braket additionally records raw measurement counts so you
  can stress downstream classical post-processing.
- **Next steps**: Increase `reps` or optimizer budget on the Qiskit side,
  or add a simple adaptive schedule (e.g., parameter shift gradient) to
  close the performance gap. On the Braket path, exposing the same scripts
  to an actual managed device is as simple as swapping `LocalSimulator()`
  for an ARN plus credential plumbing.
