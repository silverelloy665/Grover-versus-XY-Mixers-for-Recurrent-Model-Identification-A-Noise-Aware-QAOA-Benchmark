# CP-15 — Plan A Level A Statevector Optimization and Shared-Policy Selection

## 1. Execution Scope & Strict Non-Execution Boundaries

Checkpoint 15 executed **Plan A Level A** noiseless `Statevector` COBYLA optimization and **H6** shared-policy selection exclusively on the **15 pre-registered Plan A training instances** (`D->B`, `E->D`, `A->A`, `D->E`, `E->A`, `3` realizations each; starting `HEAD = a8eb86ebc24d63374a6a8e79d06b9795cbcaa3c1`):

- `statevector_optimization_executed = true`
- `h6_candidate_scoring_executed = true`
- `aer_benchmark_executed = false`
- `ibm_runtime_accessed = false`
- `qpu_execution_performed = false`
- `held_out_instances_used = false` (`A->E`, `B->B`, `A->D`, `D->D`, `B->C` strictly excluded)
- `quantum_advantage_claimed = false`

## 2. Best-Restart Training Performance Summary (90 Problems, 360 Restarts)

All `90` optimization problems (`15 × 3 × 2`) completed `4` COBYLA restarts each (`360` restarts total, `23,834` actual COBYLA objective evaluations vs. `72,000` maximum permitted budget; zero restarts exceeded `200` evaluations; `0` Python warnings). These are finite-restart local COBYLA outcomes, not guaranteed global optima.

| Encoding | Depth `p` | Problems | Mean Best $\widetilde{C}$ | Median Best $\widetilde{C}$ | Mean Best $P^\star$ | Mean $P_{\mathrm{feas}}$ | Converged Restarts | `eval_limit` Hits | Actual COBYLA Evals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | `1` | `15` | `0.292060` | `0.366927` | `0.042933` | `1.000000` | `60 / 60` | `0` | `1,116` |
| `one_hot` | `2` | `15` | `0.142341` | `0.212643` | `0.078740` | `1.000000` | `44 / 60` | `16` | `7,810` |
| `domain_wall` | `1` | `15` | `0.292060` | `0.366927` | `0.042933` | `1.000000` | `60 / 60` | `0` | `1,099` |
| `domain_wall` | `2` | `15` | `0.142341` | `0.212643` | `0.078741` | `1.000000` | `46 / 60` | `14` | `7,685` |
| `binary_grover` | `1` | `15` | `0.300001` | `0.366927` | `0.038352` | `1.000000` | `60 / 60` | `0` | `1,233` |
| `binary_grover` | `2` | `15` | `0.085735` | `0.079054` | `0.107883` | `1.000000` | `53 / 60` | `7` | `4,891` |

## 3. H6 Shared-Policy Selection Results (1,440 Candidate Evaluations)

All `6` encoding-depth pairs evaluated `16` training-derived candidates (`15` instance optima + `1` group-balanced centroid) across all `15` training instances (`1,440` total evaluations, zero held-out contamination):

| Encoding | `p` | Selected Candidate | Type | $\mathcal{J}_{\mathrm{train}}$ | Group-Weighted $P^\star$ | Selected Normalized $(\tilde{\boldsymbol{\gamma}}, \tilde{\boldsymbol{\beta}})$ |
|---|---:|---|---|---:|---:|---|
| `one_hot` | `1` | `one_hot_p1_cand_01_cp13_A_A_r0` | instance | `0.333452` | `0.040000` | $\tilde{\gamma}=[6.283135]$, $\tilde{\beta}=[1.28\times 10^{-20}]$ |
| `one_hot` | `2` | `one_hot_p2_cand_00_centroid` | centroid | `0.227484` | `0.040250` | $\tilde{\gamma}=[4.988383, 2.218792]$, $\tilde{\beta}=[4.218623, 6.108652]$ |
| `domain_wall` | `1` | `domain_wall_p1_cand_01_cp13_A_A_r0` | instance | `0.333452` | `0.040000` | $\tilde{\gamma}=[5.783185]$, $\tilde{\beta}=[0.000000]$ |
| `domain_wall` | `2` | `domain_wall_p2_cand_00_centroid` | centroid | `0.227485` | `0.040250` | $\tilde{\gamma}=[4.988381, 2.218770]$, $\tilde{\beta}=[4.218630, 6.108656]$ |
| `binary_grover` | `1` | `binary_grover_p1_cand_01_cp13_A_A_r0` | instance | `0.333452` | `0.040000` | $\tilde{\gamma}=[5.783185]$, $\tilde{\beta}=[3.34\times 10^{-18}]$ |
| `binary_grover` | `2` | `binary_grover_p2_cand_05_cp13_D_B_r1` | instance | `0.135887` | `0.098102` | $\tilde{\gamma}=[2.401554, 0.000000]$, $\tilde{\beta}=[5.785348, 4.218443]$ |

Notice that at $p = 1$, all three encodings selected `cp13_A_A_r0` whose $\tilde{\beta}_1 \approx 0$ leaves the uniform superposition unchanged ($P^\star = 0.040000 = 1/25$, $\mathcal{J}_{\mathrm{train}} = 0.333452$), because no single-layer candidate improved the group-weighted training objective across all five heterogeneous training sequences. At $p = 2$, `one_hot` and `domain_wall` selected their group-balanced centroids ($\mathcal{J}_{\mathrm{train}} \approx 0.227484$), while `binary_grover` achieved $\mathcal{J}_{\mathrm{train}} = 0.135887$ ($P^\star = 0.098102$).

## 4. Measured vs. Heuristic Runtime Ledger

- **Measured runtime (`is_measured_runtime = true`, `workers = 8`)**: COBYLA optimization = `94.197 s`; H6 candidate scoring = `9.990 s`; total CP-15 wall time = **`104.574 s`** (`~1.74 min`).
- **Heuristic protocol estimate (`is_measured_runtime = false`, `12 ms/eval` serial)**: COBYLA `72,000` max = `14.40 min`; H6 `1,440` evals = `17.28 s`; aggregate = `14.688 min`.

## 5. Artifacts & Reproducibility

Saved in [`results/cp15_plan_a_level_a/`](../results/cp15_plan_a_level_a/) with verified SHA-256 checksums in [`cp15_artifact_checksums.json`](../results/cp15_plan_a_level_a/cp15_artifact_checksums.json).

```powershell
$env:PYTHONPATH = "src"
python experiments/cp15_plan_a_level_a.py
python -m pytest tests/test_cp15_plan_a_level_a.py -v
```
