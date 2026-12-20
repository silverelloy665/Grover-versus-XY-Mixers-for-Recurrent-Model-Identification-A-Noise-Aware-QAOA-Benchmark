# CP-17: Plan B Level A Multi-Instance Ideal Optimization and Shared-Policy Selection

## 1. Objective and Strict Training-Only Scope

CP-17 executes **Level A (noiseless exact `Statevector` COBYLA optimization and H6 shared-policy selection)** across the full **Plan B training partition** (`15` sequence groups × `3` realizations = `45` training instances), strictly excluding all `10` held-out sequence groups (`30` held-out instances) from optimization, candidate scoring, and selection (`held_out_instances_used = 0`).

- **COBYLA optimization**: `45` training instances × `3` encodings × `2` depths (`p = 1, 2`) = `270` problems × `8` restarts = `2,160` restarts (max `250` evals/restart; configured budget `540,000`, actual `172,885` COBYLA evals + `4,320` pre/post validation evals).
- **H6 candidate scoring**: `46` candidates (`45` instance optima + `1` group-balanced Euclidean centroid) × `45` training instances × `6` `(encoding, p)` pairs = `12,420` ideal `Statevector` evaluations.
- **`p = 0` training reference**: `45` instances × `3` encodings = `135` parameter-free baseline evaluations (`J_train = 0.296289`, `P* = 0.040000`).
- **Strict exclusions**: `0` Aer runs, `0` IBM Runtime calls, `0` QPU jobs, `0` held-out objective arrays accessed.

## 2. Dataset Provenance & Split Verification

- **CP-13 dataset / manifest**: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748` / `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
- **Training groups (`15`, `45` instances)**: `A->A`, `A->B`, `A->C`, `B->D`, `B->E`, `C->A`, `C->C`, `D->A`, `D->B`, `D->C`, `D->E`, `E->A`, `E->C`, `E->D`, `E->E`
- **Excluded held-out groups (`10`, `30` instances)**: `A->D`, `A->E`, `B->A`, `B->B`, `B->C`, `C->B`, `C->D`, `C->E`, `D->D`, `E->B`
- **CP-13 failure-group note**: Although classical failure groups `D->E` and `E->D` belong to the training partition, their presence in training does not establish quantum recovery or generalization to those groups.

## 3. Primary COBYLA Optimization Summary (Configured vs. Actual)

Parameter domain is box-bounded normalized $(\tilde{\gamma}, \tilde{\beta}) \in [0, 2\pi]^{2p}$ (`rhobeg = 0.5`, `tol = 1e-4`, `trotter_steps = 1`, `B->D r0` seed `= 42`, otherwise `42 + 100 * instance_index`). Because circuit phases $\gamma = \tilde{\gamma}/R_C$ and $\beta = \tilde{\beta}/\Delta_{\mathrm{total}}$ carry non-integer instance-dependent denominators, the box parameters are non-$2\pi$-periodic and the pre-registered group-balanced Euclidean centroid (`compute_group_balanced_centroid`) is unambiguously well-defined.

| Encoding | Depth | Problems | Restarts | Max Budget | Actual COBYLA Evals | Evals Capped (250) | Group-Wtd Indiv. $\widetilde{C}$ | Group-Wtd Indiv. $P^*$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_hot` | `1` | 45 | 360 | 90,000 | 9,509 | 0 | 0.217361 | 0.037944 |
| `one_hot` | `2` | 45 | 360 | 90,000 | 50,919 | 42 | 0.106874 | 0.102667 |
| `domain_wall` | `1` | 45 | 360 | 90,000 | 9,704 | 0 | 0.217361 | 0.037944 |
| `domain_wall` | `2` | 45 | 360 | 90,000 | 51,000 | 40 | 0.106874 | 0.102665 |
| `binary_grover` | `1` | 45 | 360 | 90,000 | 9,092 | 0 | 0.219217 | 0.035567 |
| `binary_grover` | `2` | 45 | 360 | 90,000 | 42,661 | 93 | 0.073102 | 0.095272 |

- **Total wall time (`8` workers)**: `725.07 s` (`opt = 676.65 s`, `H6 scoring = 43.01 s`, `p=0 ref = 4.44 s`).

## 4. Six Frozen Plan B Shared Policies (`H6` Selection, `held_out_instances_used = 0`)

| Policy Key | Winning Candidate | Type | Selected Normalized Params $(\tilde{\gamma}, \tilde{\beta})$ | $J_{\mathrm{train}}$ | $P^*_{\mathrm{train}}$ | Margin vs. Runner-Up |
|---|---|---|---:|---:|---:|---:|
| `one_hot_p1` | `one_hot_p1_cand_01_cp13_A_A_r0` | instance | `[6.283135307179586, 1.2793056948401168e-20]` | `0.296289` | `0.040000` | `0.0` (9 tied) |
| `one_hot_p2` | `one_hot_p2_cand_00_centroid` | centroid | `[4.014649999514992, 1.6786347676922087, 4.754658525140152, 6.091023821274478]` | `0.188939` | `0.052525` | `0.004677` |
| `domain_wall_p1` | `domain_wall_p1_cand_01_cp13_A_A_r0` | instance | `[5.783185307179586, 0.0]` | `0.296289` | `0.040000` | `0.0` (9 tied) |
| `domain_wall_p2` | `domain_wall_p2_cand_00_centroid` | centroid | `[4.014693347474712, 1.6787026937721279, 4.754665725880586, 6.091021079861226]` | `0.188939` | `0.052525` | `0.004677` |
| `binary_grover_p1` | `binary_grover_p1_cand_01_cp13_A_A_r0` | instance | `[5.783185307179586, 3.3443599229673008e-18]` | `0.296289` | `0.040000` | `0.0` (24 tied) |
| `binary_grover_p2` | `binary_grover_p2_cand_07_cp13_A_C_r0` | instance | `[1.3503883193854387, 0.0, 4.634759958772582, 5.542886206601758]` | `0.119110` | `0.067752` | `0.004055` |

## 5. Saved Outputs (`results/cp17_plan_b_level_a/`)

All `19` tracked files (JSON + CSV + SHA-256 manifest) reside under [`results/cp17_plan_b_level_a/`](../results/cp17_plan_b_level_a/). No CP-15, CP-16A, CP-16B, or CP-16B.1 file was modified.
