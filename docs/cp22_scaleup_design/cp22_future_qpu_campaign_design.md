# CP-22 Requirements for a Future Multi-Instance IBM Quantum Campaign

> [!WARNING]
> **Historical Reference Only**: All `CP-10` / `CP-10.3` hardware numbers (`ibm_fez v1.3.37`, `2026-12-19T15:26:11Z`, job `dcjahae3bgfs73doqkgg`, layout `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]`) are cited strictly as historical reference. Calibrations drift daily and older allocations expire; **CP-22 performs zero IBM Runtime queries, zero live calibration checks, and reserves zero QPU seconds**.

---

## 1. Scientific Scope of a Future Multi-Instance Hardware Campaign (`[Proposed new design]`)

The completed `CP-10` pilot tested one instance (`B->D`, `9` circuits, `18,432` shots, `8` QPU seconds) using individually optimized `CP-07` angles. Any future multi-instance QPU campaign addressing `CP-21` Limitation 3 must remain strictly scoped to hardware-viable regime slices pre-validated on local noise simulation (`[Proposed new design]`):
1. **Local Simulation First (`Mandatory Gate`)**: Every scale $M$, depth $p$, circuit layout strategy, frozen policy, and error-mitigation setting must first pass end-to-end `AerSimulator` density-matrix/trajectory preflight and noiseless equivalence validation (`tol <= 1e-10`) locally before requesting QPU authorization.
2. **Viable QPU Sub-Matrix (`M = 5` Multi-Instance First, Exploratory `M = 8` If CZ-Feasible)**:
   - Prior `CP-10` experience showed `domain_wall_p2` (`337` CZ, depth `719`) already fell to `P(Feas) = 0.3223` on `ibm_fez` (`vs` `0.5731` Aer), while `one_hot_p2` (`284` CZ, depth `601`) fell to `0.3418` (`vs` `0.5019` Aer).
   - At $M \ge 12$, `22`–`32` heavy-hex qubits with unconstrained `CCRX` and `StatePreparation` decompositions would exceed coherent depth budgets completely (`[Not currently supported by the implementation]` on NISQ hardware without structured prep/routing).
   - Therefore, the primary hardware campaign targets **`M = 5` multi-instance validation** across **10 independent held-out sequence groups (`1` canonical realization/group = `10` instances)** spanning both **Standard (`5` groups)** and **Stiff (`5` groups)** held-out dynamics at $p \in \{1, 2\}$ (or $p \in \{0, 2\}$ (`1` baseline + `1` parameterized depth) to save QPU budget), plus an **exploratory single-group `M = 8` feasibility check (`6`–`16` qubits)** only if transpiled 2Q depth stays `< 500`! (`[Open decision requiring approval]`).

---

## 2. Backend, Layout, Calibration & Drift Protocol (`[Proposed new design]`)

1. **Fresh Backend Verification & Non-Retired Check**: At submission preflight, query live operational heavy-hex `BackendV2` (`ibm_fez` or current non-retired Heron processor; reject retired devices such as `ibm_marrakesh`). Never assume historical `ibm_fez v1.3.37` calibration properties remain valid.
2. **Connected Subgraph Layout Selection (`CP-10.3` Deterministic Heuristic)**: Select deterministic connected qubit chains/subgraphs of sizes `[6, 8, 10]` (or `[6, 14, 16]` for $M=8$) minimizing composite worst-edge CZ error + worst-qubit readout error subject to median $T_1, T_2$, using **zero** QAOA test outcomes in layout selection.
3. **Pre/Post Calibration Bracketing**: Record calibration snapshot timestamp *before* submission and re-snapshot *after* job completion to flag mid-campaign recalibration drift; if job batching spans multiple days, interleave encoding circuits inside the **same** `SamplerV2` job PUB batch (`one_hot`, `domain_wall`, `binary_grover` interleaved per instance) so temporal drift affects architectures symmetrically (`[Proposed new design]`).

---

## 3. Error Mitigation, Shot Budget & Separate Authorization Gate

- **Paired Unmitigated vs. DD + Twirling Arm (`[Open decision requiring approval]`)**: Preserve a clean unmitigated baseline (`DD=False, gate_twirling=False, measurement_twirling=False`, matching `CP-10`) alongside an explicitly labeled **Error-Mitigated Arm** (`XY4` / `XpXm` Dynamical Decoupling + gate/measurement Pauli twirling) in the same interleaved batch to measure how coherent noise & crosstalk observed in `CP-11` (`domain_wall` excess gap) respond to active suppression.
- **Job & Time Budget Estimate (Anchored to `CP-10`: `18,432` shots -> `8` QPU seconds)**:
  - `10` instances $\times$ `3` encodings $\times$ `2` depths (`p in {0, 2}` or `{1, 2}`) = `60` unmitigated circuits (or `120` with DD+twirling arm) at `2,048` shots/circuit (`122,880`–`245,760` total shots) $\implies$ estimated **`~55`–`110` QPU seconds** across `2`–`4` SamplerV2 jobs (assuming `~2,300` shots/QPU-sec throughput observed in `CP-10`, subject to current IBM Runtime queue/compile overhead and active account allocation verification).
- **Mandatory Authorization Gate**: Any future physical QPU execution **must** receive a dedicated preflight checkpoint (`CP-XX.pre`) freezing compiled QPY hashes, calibration snapshot hash, verified allocation balance, and `submitted: false` manifest, followed by **explicit user authorization** prior to `SamplerV2.run()`.
