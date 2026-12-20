# CP-16B: Plan A Held-Out Zero-Shot Evaluation and Statistical Inference

## 1. Objective and Strict Zero-Shot Boundary

CP-16B performs the pre-registered offline statistical evaluation of the six frozen CP-15 shared policies under the CP-16A frozen `ibm_fez` (`density_matrix`) noise benchmark on the five excluded Plan A held-out sequence groups (`15` held-out instances × `3` encodings × `3` depths `p in {0, 1, 2}` = `135` held-out circuits; `5` Aer seeds `2000..2004` × `2,048` shots/seed = `1,382,400` held-out shots).

- **Zero-shot definition**: All `p = 1` and `p = 2` policies were frozen strictly from CP-15 (`held_out_instances_used = 0`) and applied without adaptation, reselection, or tuning on held-out instances. The `p = 0` circuit is the parameter-free uniform feasible baseline within each encoding.
- **Strictly offline**: `0` optimizer evaluations, `0` new Aer simulations, `0` IBM Runtime calls, and `0` QPU jobs.

## 2. Verified Provenance & Held-Out Dataset

- **CP-15 Selected Policies** (`fc8811fcb8bb5f9a4477d74312e8d953a2494469e6af9a03b1a22fd661cc73cd`):
  - `one_hot p=1`: `one_hot_p1_cand_01_cp13_A_A_r0`
  - `one_hot p=2`: `one_hot_p2_cand_00_centroid`
  - `domain_wall p=1`: `domain_wall_p1_cand_01_cp13_A_A_r0`
  - `domain_wall p=2`: `domain_wall_p2_cand_00_centroid`
  - `binary_grover p=1`: `binary_grover_p1_cand_01_cp13_A_A_r0`
  - `binary_grover p=2`: `binary_grover_p2_cand_05_cp13_D_B_r1`
- **CP-13 Dataset / Manifest**: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748` / `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
- **CP-16A Frozen Noise Model / Snapshot**: `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a` (`da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e`)
- **Held-out groups (`5` groups × `3` noise realizations = `15` instances)**:
  - `A->E`: `cp13_A_E_r0`, `cp13_A_E_r1`, `cp13_A_E_r2`
  - `B->B`: `cp13_B_B_r0`, `cp13_B_B_r1`, `cp13_B_B_r2`
  - `A->D`: `cp13_A_D_r0`, `cp13_A_D_r1`, `cp13_A_D_r2`
  - `D->D`: `cp13_D_D_r0`, `cp13_D_D_r1`, `cp13_D_D_r2`
  - `B->C`: `cp13_B_C_r0`, `cp13_B_C_r1`, `cp13_B_C_r2`
- **Raw-count metric reconstruction verification**: Maximum discrepancy between raw-count recomputed metrics (`P_feas`, `P_invalid`, `P*`, runner-up probability, $E[C\mid\mathcal{F}]$, feasible contribution $C_{\mathrm{feasible\ contribution}} = \hat{P}_{\mathrm{feas}}E[C\mid\mathcal{F}]$) and CP-16A saved artifacts across all `1,350` per-seed runs and `270` pooled circuits is **`6.821e-13`**. Invalid bitstrings receive no synthetic penalty and remain separately tracked via $P_{\mathrm{invalid}} = 1 - P_{\mathrm{feas}}$.

## 3. Primary Statistical Analysis — H2 (Sequence-Group Level, $n = 5$, $df = 4$)

All three realizations within each held-out sequence group are averaged first to form $n = 5$ independent paired observations per encoding and depth. Group-cluster bootstrap uses `B = 2,000` replicates with fixed seed `2026142` resampling complete 3-realization groups. Holm–Bonferroni correction spans all 6 comparisons.

| Comparison (A − B) | Mean $\Delta P_{\mathrm{feas}}$ | 95% Student-$t$ CI ($df=4$) | 95% Cluster Boot CI | $t$ | $p_{\mathrm{unadj}}$ | $p_{\mathrm{Holm}}$ | Wins/Ties/Losses | Holm $< 0.05$ |
|---|---:|---|---|---:|---:|---:|---:|:---:|
| `p=1` `one_hot - domain_wall` | `-0.1878` | `[-0.1882, -0.1874]` | `[-0.1880, -0.1876]` | `-1284.99` | `2.201e-12` | `1.320e-11` | `0 / 0 / 5` | **True** |
| `p=1` `one_hot - binary_grover` | `-0.2846` | `[-0.2885, -0.2807]` | `[-0.2869, -0.2822]` | `-204.17` | `3.452e-09` | `1.381e-08` | `0 / 0 / 5` | **True** |
| `p=1` `domain_wall - binary_grover` | `-0.0968` | `[-0.1008, -0.0928]` | `[-0.0993, -0.0943]` | `-66.44` | `3.074e-07` | `9.221e-07` | `0 / 0 / 5` | **True** |
| `p=2` `one_hot - domain_wall` | `-0.0870` | `[-0.1039, -0.0701]` | `[-0.0979, -0.0768]` | `-14.26` | `1.405e-04` | `1.405e-04` | `0 / 0 / 5` | **True** |
| `p=2` `one_hot - binary_grover` | `-0.3704` | `[-0.3746, -0.3662]` | `[-0.3730, -0.3678]` | `-245.35` | `1.656e-09` | `8.278e-09` | `0 / 0 / 5` | **True** |
| `p=2` `domain_wall - binary_grover` | `-0.2834` | `[-0.2963, -0.2706]` | `[-0.2910, -0.2752]` | `-61.17` | `4.278e-07` | `9.221e-07` | `0 / 0 / 5` | **True** |

Every held-out sequence group followed the strict feasibility ordering `binary_grover > domain_wall > one_hot` at both depths (`5/5` unanimous direction in all 6 contrasts; all $p_{\mathrm{Holm}} \leq 1.405 \times 10^{-4}$).

## 4. Secondary Kendall's $W$ Concordance

- **$p = 1$**: $W = 1.0000$, tie correction sum $= 0.0$, 95% cluster bootstrap CI `[1.0, 1.0]`, mean ranks: `binary_grover = 1.0`, `domain_wall = 2.0`, `one_hot = 3.0`.
- **$p = 2$**: $W = 1.0000$, tie correction sum $= 0.0$, 95% cluster bootstrap CI `[1.0, 1.0]`, mean ranks: `binary_grover = 1.0`, `domain_wall = 2.0`, `one_hot = 3.0`.
- **Interpretation boundary**: Kendall's $W = 1.0$ measures exact agreement among the `5` held-out raters on the ordering of the three encodings; it is a descriptive concordance statistic and does not replace the paired inference above or prove universal encoding superiority.

## 5. Secondary Held-Out Depth Transfer (`p = 1, 2` vs `p = 0`) & Train-vs-Held-Out Comparison (Exploratory / Descriptive)

> **CP-16B.1 Audit Reclassification Notice**: As documented in [`docs/cp16b_1_statistical_audit.md`](cp16b_1_statistical_audit.md), only the six H2 pairwise feasibility contrasts (`df = 4`, Holm-adjusted) are confirmatory primary tests authorized in CP-14.2. The exploratory `p = 1, 2` vs `p = 0` paired summaries below (including H6 `P*` / objective `df = 4` contrasts without a pre-registered Holm multiplicity family, and un-authorized `P_feas` / `P_invalid` / runner-up / feasible-contribution p-values in the historical `cp16b_secondary_comparisons.json`) must be interpreted as **descriptive/exploratory only**, never as confirmatory significance claims.

Group-level (`n = 5`, `df = 4`, exploratory unadjusted paired $t$) differences relative to each encoding's own parameter-free $p = 0$ baseline:

| Encoding | Comparison | $\Delta P_{\mathrm{feas}}$ | $\Delta P^*$ (`95% CI`, $p$) | $\Delta E[C\mid\mathcal{F}]$ | $\Delta \widetilde{C}_{\mathrm{cond}}$ (`95% CI`, $p$) | $\Delta C_{\mathrm{feas\ contrib}}$ |
|---|---|---:|---|---:|---|---:|
| `one_hot` | `p1 - p0` | `-0.0966` | `-0.0041` (`[-0.0048, -0.0034]`, `0.0001`) | `+2.9429` | `+0.0013` (`[-0.0001, +0.0027]`, `0.0626`) | `-29.3853` |
| `one_hot` | `p2 - p0` | `-0.2029` | `-0.0181` (`[-0.0294, -0.0068]`, `0.0113`) | `+48.6679` | `-0.0189` (`[-0.1118, +0.0741]`, `0.6032`) | `-41.7408` |
| `domain_wall` | `p1 - p0` | `-0.0786` | `-0.0025` (`[-0.0049, -0.0000]`, `0.0484`) | `-0.8611` | `+0.0017` (`[-0.0039, +0.0074]`, `0.4441`) | `-26.2825` |
| `domain_wall` | `p2 - p0` | `-0.2857` | `-0.0221` (`[-0.0356, -0.0086]`, `0.0104`) | `+34.0485` | `-0.0179` (`[-0.0868, +0.0511]`, `0.5116`) | `-68.9147` |
| `binary_grover` | `p1 - p0` | `-0.0847` | `-0.0049` (`[-0.0096, -0.0002]`, `0.0453`) | `-12.0118` | `-0.0043` (`[-0.0118, +0.0032]`, `0.1858`) | `-38.3979` |
| `binary_grover` | `p2 - p0` | `-0.1052` | `+0.0204` (`[-0.0085, +0.0493]`, `0.1211`) | `-36.3728` | `-0.0963` (`[-0.2153, +0.0227]`, `0.0879`) | `-66.4500` |

### Key Analytical Observations & Limitations

1. **Zero-shot feasibility advantage vs. solution quality (H2 vs. H3/H6)**: `binary_grover` preserves statistically higher held-out feasibility at both $p = 1$ (`0.8881`) and $p = 2$ (`0.8676`) than `domain_wall` (`0.7913`, `0.5842`) and `one_hot` (`0.6035`, `0.4972`), consistent with its smaller transpiled width/CZ/SWAP footprint. At $p = 2$, `binary_grover` is also the only encoding to show a consistent numerical gain in $\widetilde{C}_{\mathrm{conditional}}$ across all 5 held-out groups (`-0.0963` overall; `0.2980 -> 0.2017`) and higher $P^*$ (`0.0403 -> 0.0607`), though at $n = 5$ ($df = 4$) both $P^*$ (`p = 0.1211`) and $\widetilde{C}_{\mathrm{conditional}}$ (`p = 0.0879`) have 95% CIs spanning zero and remain statistically inconclusive.
2. **Scale mixing between raw and normalized cost**: On `one_hot p=2` and `domain_wall p=2`, normalized cost slightly improved on small-scale groups (`B->B`, `D->D`) but degraded on high-scale groups (`A->E`, `A->D`), producing positive mean raw $\Delta E[C\mid\mathcal{F}]$ (`+48.67`, `+34.05`) despite slightly negative mean $\Delta\widetilde{C}_{\mathrm{cond}}$ (`-0.0189`, `-0.0179`) — underscoring why unscaled raw averages across heterogeneous instances must always be paired with CP-07 instance-normalized metrics.
3. **Critical CP-13 Classical Recovery Limitation (CP-16B.1 Clarified)**:
   1. Both known CP-13 classical recovery-failure groups (`D->E` and `E->D`, 6/75 total failures) were included in the Plan A **training** partition (`['D->B', 'E->D', 'A->A', 'D->E', 'E->A']`).
   2. Neither `D->E` nor `E->D` was included in the Plan A **held-out** evaluation partition (`['A->E', 'B->B', 'A->D', 'D->D', 'B->C']`).
   3. The held-out results therefore do not independently test zero-shot parameter transfer to those two groups.
   4. Their presence in training does not establish successful quantum recovery on them (under frozen noise at `p=2`, observed training `P*` on `D->E` is `0.0026` for `one_hot`, `0.0024` for `domain_wall`, and `0.0912` for `binary_grover`).
   5. No claim regarding generalization to `D->E` or `E->D` may be made from CP-16B held-out results (effective independent held-out sample size is $n = 5$ groups, not $15$ independent sequences, and no universal encoding superiority or quantum advantage is claimed).

## 6. Saved Artifacts (`results/cp16b_plan_a_held_out_inference/`)

All machine-readable JSON/CSV reports and checksums (`18` tracked files) are stored in [`results/cp16b_plan_a_held_out_inference/`](../results/cp16b_plan_a_held_out_inference/).
