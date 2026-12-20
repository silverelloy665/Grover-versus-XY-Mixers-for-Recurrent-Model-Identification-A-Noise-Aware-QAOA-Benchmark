# CP-16B.1: Independent Statistical Verification and Scientific Claims Audit

## 1. Executive Verdict

**VERIFIED WITH REPORTING CORRECTIONS** — All numerical and statistical quantities in CP-16B agree with an independent from-scratch offline verification against immutable CP-13, CP-15, CP-16A, and historical CP-16B artifacts to floating-point machine precision (`<= 1.48e-12`). Two reporting/scientific-framing corrections are enacted in CP-16B.1 without overwriting any historical CP-16B result artifact:

1. **Audit A (CP-13 recovery-failure framing)**: Explicit 5-point clarification confirming that both classical failure groups (`D->E` and `E->D`) sit inside Plan A **training** (not held-out), AND that their inclusion in training **does not establish successful quantum recovery on them** (`D->E` noisy `p=2` $P^*$ is `0.0026` `one_hot`, `0.0024` `domain_wall`, `0.0912` `binary_grover`).
2. **Audit E (Secondary $p$-value authorization)**: Explicitly reclassifying all `42` secondary depth-vs-`p=0` $p$-values in historical `cp16b_secondary_comparisons.json` (`0` confirmatory authorized: `24` non-H6 metrics without any CP-14.2 authorization and `18` H6 `P*` / raw $E[C\mid\mathcal{F}]$ / normalized $\widetilde{C}_{\mathrm{cond}}$ tests lacking a pre-registered Holm multiplicity family) as **exploratory/descriptive only**, preserving point estimates and 95% intervals while removing confirmatory significance framing.

## 2. Independent Verification Discrepancy Summary (Audits B, C, D, F, G)

| Audited Component | Verification Method | Max Abs. Diff vs. CP-16B | Outcome |
|---|---|---:|:---:|
| Raw-count metric reconstruction (`135` held-out circuits) | Independent bitstring decoding & CP-02 cost lookup (`cp16a_pooled_circuit_results.json`) | `1.137e-13` | **PASS** |
| Primary **H2** paired $t$-tests & 95% CIs (`6` contrasts, $df=4$) | Independent sum/SD/$t$-CI + cross-check vs `scipy.stats.ttest_rel` | `1.478e-12` | **PASS** |
| **Holm–Bonferroni** 6-comparison step-down adjustment | Independent rank/multiplier/monotone clamp across all `6` comparisons | `7.860e-19` | **PASS** |
| Group-cluster bootstrap (`B=2,000`, `seed=2026142`) | Independent `SeedSequence(2026142)` group-index resampling + percentile CI | `5.551e-17` | **PASS** |
| **Kendall's $W$** (`p=1` & `p=2`, 5 raters × 3 objects) | Independent average midrank + tie correction (`W=1.0` both depths) | `0.0` | **PASS** |

## 3. Scale-Heterogeneity Anomaly Verification (Audit G)

Across the five held-out groups (`n=5`), instance feasible objective span $R_C = C_{\max} - C_{\min}$ spans over two orders of magnitude:

| Held-Out Group | Mean $R_C$ | `one_hot p2-p0` ($\Delta E_{\mathrm{raw}}$ / $\Delta \widetilde{C}_{\mathrm{cond}}$) | `domain_wall p2-p0` ($\Delta E_{\mathrm{raw}}$ / $\Delta \widetilde{C}_{\mathrm{cond}}$) | `binary_grover p2-p0` ($\Delta E_{\mathrm{raw}}$ / $\Delta \widetilde{C}_{\mathrm{cond}}$) |
|---|---:|---:|---:|---:|
| `A->D` | `3188.45` | `+120.43` / `+0.0378` | `+84.57` / `+0.0265` | `-75.25` / `-0.0236` |
| `A->E` | `3190.32` | `+117.95` / `+0.0370` | `+84.97` / `+0.0266` | `-76.46` / `-0.0240` |
| `B->C` | `444.78` | `+10.74` / `+0.0242` | `+5.87` / `+0.0132` | `-17.33` / `-0.0390` |
| `B->B` | `51.15` | `-3.27` / `-0.0639` | `-3.44` / `-0.0673` | `-8.31` / `-0.1624` |
| `D->D` | `19.44` | `-2.51` / `-0.1293` | `-1.72` / `-0.0884` | `-4.52` / `-0.2325` |

Because `A->D` and `A->E` carry $\sim 164\times$ larger objective span than `D->D`, raw objective averaging weights their `p=2` degradation heavily (`+48.67` for `one_hot`, `+34.05` for `domain_wall`), whereas CP-07 equal-weight normalized averaging yields `-0.0189` and `-0.0179` respectively. The CP-07 normalization formula is verified consistently applied across all 135 circuits.

## 4. Saved Outputs (`results/cp16b_1_statistical_audit/`)

All audit outputs (`17` files + `cp16b_1_artifact_checksums.json`) are saved without modifying any historical artifact in `results/cp16b_plan_a_held_out_inference/`, `results/cp16a_plan_a_level_b/`, `results/cp15_plan_a_level_a/`, or `data/multi_instance_cp13/`.
