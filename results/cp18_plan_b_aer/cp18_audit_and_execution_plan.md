# CP-18 — Plan B Level B: Frozen-Policy Multi-Instance Aer Noise Evaluation Plan

## 1. Pre-Execution Provenance Verification (All Passed)

- **Repository Root**: `C:/Users/Aarush/Desktop/A QAOA Benchmark on IBM Quantum Hardware/Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark`
- **Branch & Starting HEAD**: `main` at `8e50943230c171ca1fd7f8dae438131c8b08f8d2` (`audit: verify research workbook and circuit atlas artifacts`), clean working tree.
- **Verified Upstream Ancestors**: CP-15 (`35d051aea52c7827ad08762d51483e5e8fcd3ba1`), CP-16A (`0ae0a1615f15c8012f88ab8a787584972a3e65d6`), CP-16B (`1ffc07a523d9775c2bfe4324458b459442944b1b`), CP-16B.1 (`cbd68742a62f8aa11edf81b126bf70e9e8ed6aad`), CP-17 (`fa1448d32f77d4b62f8b9e60423d4bda8322478e`), CP-17.1 (`930c30ca4428f6d7a175e907fd2d98976ac4bb9d`), CP-17.2 (`8e50943230c171ca1fd7f8dae438131c8b08f8d2`).
- **Verified Dataset & Snapshot Digests**:
  - `data/multi_instance_cp13/dataset_arrays.npz`: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`
  - `data/multi_instance_cp13/manifest.json`: `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
  - `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json` (raw): `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e`
  - Canonical snapshot digest: `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`
  - Reconstructed `AerSimulator` noise-model digest: `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`
  - `results/cp17_plan_b_level_a/cp17_selected_shared_policies.json`: `9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605`

## 2. Pre-Registered Plan B Level B Configuration (CP-14.2)

- **Dataset Partition**: All `75` CP-13 instances across `25` sequence groups (`3` noise realizations per group): `45` training instances (`15` groups including `D->E` and `E->D`) and `30` held-out instances (`10` groups), zero-shot evaluation only.
- **Frozen Policies**: Exact 6 CP-17 shared policies (`one_hot`, `domain_wall`, `binary_grover` x `p = 1, 2`; `held_out_instances_used = 0`), plus parameter-free uniform `p = 0` baseline.
- **Unique Circuits**: `75 x 3 x 3 = 675` circuits (`405` train, `270` held-out; `225` per depth). The `180` secondary Plan B held-out oracle circuits are strictly excluded.
- **Transpilation & Physical Layout**: `optimization_level = 1`, `seed_transpiler = 42`, `trotter_steps = 1`, authoritative CP-10.3 subgraph prefix `[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]` (`10Q` one-hot, `8Q` domain-wall, `6Q` binary Grover-style rank-one projector mixer).
- **Aer Noise Simulation Schedule**: `AerSimulator(method="density_matrix", enable_truncation=True)`, `10` deterministic seeds `2000..2009`, `2,048` shots per run -> **`6,750` Aer runs**, **`13,824,000` total shots** (`20,480` pooled shots/circuit).
- **Prohibitions & Controls**: `0` COBYLA evals, `0` held-out oracle runs, `0` IBM Runtime / QPU calls, `KMP_DUPLICATE_LIB_OK` absent, `--capture=sys` preserved.
