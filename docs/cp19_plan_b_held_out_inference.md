# CP-19 — Plan B Held-Out Statistical Inference and Independent Reproducibility Audit

## 1. Research Question and Strict Scope
CP-19 conducts the preregistered strictly offline inferential evaluation for the **Plan B held-out Aer noise evaluation** across the **10 held-out switching-Duffing sequence groups** (`30` held-out instances, `270` compiled circuits, `2,700` Aer runs, `5,529,600` held-out shots) using only frozen **CP-18 / CP-18.1** artifacts.

The primary confirmatory research question (**H2**) asks:
> *Under the frozen CP-10.3 `ibm_fez` calibration-derived `AerSimulator(method="density_matrix", enable_truncation=True)` noise model at depths $p \in \{1, 2\}$, does held-out sequence-group-level feasibility probability differ consistently between the three constraint-preserving encodings (`one_hot` XY mixer, `domain_wall` path mixer, and `binary_grover` rank-one Grover-style projector mixer)?*

Strict scope guardrails:
- Zero IBM Runtime / QPU calls (`0`), zero live calibration retrievals (`0`), zero Aer simulations (`0`), zero COBYLA / Statevector optimizations (`0`).
- Frozen **CP-17** shared policies (`0` held-out leakage), **CP-13** dataset/split, and **CP-18** / **CP-18.1** raw measurement records remain completely untouched.
- Open workbook lock file (`reports/~$Grover_vs_XY_Mixers_Complete_Research_Results.xlsx`) is untouched.

---

## 2. Dataset Provenance and Frozen Input Hashes
- **Starting Git HEAD on `main`**: `418da539b8d8cfa533469889a091e776ef36998c` (`CP-18.1`, ancestors `e92c86b` `CP-18` and `df5a4e2` `CP-14.2` verified).
- **Verified SHA-256 Digests**:
  - `data/multi_instance_cp13/manifest.json`: `f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670`
  - `data/multi_instance_cp13/dataset_arrays.npz`: `1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748`
  - `results/cp17_plan_b_level_a/cp17_selected_shared_policies.json`: `9b2b7ae370db317760215af846fbfdcc62f59348086043b622a33eb652015605`
  - `results/cp17_plan_b_level_a/cp17_execution_manifest.json`: `26a4632ddca83e6a3e27bf72ff8f812a4acf2bb3cc57c124babc642bbb8d5253`
  - `configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json`: raw `da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e`, canonical `8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511`
  - Frozen `ibm_fez` noise model: `b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a`
  - `results/cp18_plan_b_aer/cp18_compiled_circuits_675.qpy`: `aaf9e1ec8f1fa40eda8b996e0779e90f7c8b01813e6194c94c68078a5388e699`
  - All `CP-18` (`24/24`) and `CP-18.1` (`19/19`) checksum manifests verified untouched (`cp18_1_validation_report.json["all_checks_passed"] = True`).

---

## 3. Preregistered Protocol Reconstruction (Audit of CP-14 / CP-14.2 / CP-16B.1)

| Item | Preregistered Protocol Specification |
|---|---|
| **Primary hypothesis** | **H2**: Held-out sequence-group-level feasibility probability differs between encodings under frozen CP-10.3 Aer noise at $p \in \{1, 2\}$. |
| **Primary metric** | Instance pooled-count $P_{\mathrm{feas},e,g,r,p} = N_{\mathrm{feasible}} / 20{,}480$ across seeds `2000..2009`, averaged equally across $3$ realizations/group: $\bar{P}_{\mathrm{feas},e,g,p}$. |
| **Inferential unit** | `true_two_window_sequence_group` ($3$ nested realizations averaged within each group before inference). |
| **Sample size** | **`10`** held-out sequence groups (`A->D, A->E, B->A, B->B, B->C, C->B, C->D, C->E, D->D, E->B`), `df = 9`. |
| **Statistical test** | Depth-specific two-sided paired Student's $t$-test (`ttest_rel`, $df = 9$); $p=1$ and $p=2$ never pooled. |
| **Test direction** | Two-sided (`alpha = 0.05` familywise after Holm adjustment). |
| **Effect estimate** | Mean paired group difference $\bar{d}_{a,b,p} = \frac{1}{10}\sum_{g=1}^{10}(\bar{P}_{\mathrm{feas},a,g,p} - \bar{P}_{\mathrm{feas},b,g,p})$ (`one_hot - domain_wall`, `one_hot - binary_grover`, `domain_wall - binary_grover`). |
| **Confidence interval** | 95% paired Student-$t$ CI ($df=9$) **and** 95% group-cluster percentile bootstrap CI. |
| **Bootstrap** | `B = 2,000` resamples of whole sequence groups (retaining all `3` realizations/group intact), 2.5th/97.5th percentiles, RNG `numpy.random.SeedSequence(2026142)`. |
| **Multiplicity** | Single **Holm–Bonferroni** step-down correction across all **6 primary H2 tests** (`3` pairs $\times$ `2` depths). |
| **Secondary analysis** | Tie-corrected **Kendall's $W$** (`objects = 3 encodings`, `raters = 10 groups`, higher $P_{\mathrm{feas}} \rightarrow$ rank `1`, `tie_tol = 1e-12`) at $p=1$ and $p=2$ with `B = 2,000` `SeedSequence(2026142)` bootstrap 95% CI. Descriptive concordance only. |
| **Exploratory analyses** | All `p=0` comparisons (`p=1 vs p=0`, `p=2 vs p=0`, `p=2 vs p=1`), $P^*$, $E[C\mid\mathcal{F}]$, $\widetilde{C}_{\mathrm{cond}}$, unconditional feasible-sum objective, TVD, H3/H4/H5 diagnostics remain strictly exploratory/descriptive (zero confirmatory $p$-values per CP-16B.1). |

---

## 4. Sequence-Group Inferential Unit & Estimator Reconstruction
The three noise realizations per sequence group share the exact noiseless switching-Duffing trajectory and frozen policy (`D->E`, `E->D` absent from held-out), while the `10` Aer seeds (`2000..2009`) capture repeated simulator draws of identical transpiled circuits. Treating `30` instances (`df = 29`) or `300` instance-seeds (`df = 299`) as independent units constitutes pseudoreplication (`t = -49.19` at `df = 29` vs valid `t = -27.41` at `df = 9` for `one_hot - domain_wall` at $p=2$).

CP-19 reconstructed all `270` held-out instance metrics (`20,480` pooled shots/circuit) directly from `cp18_per_seed_raw_counts_6750.json` and aggregated into `90` group-level rows (`10` groups $\times$ `3` encodings $\times$ `3` depths), matching CP-18 outputs identically (raw count reconstruction max diff `<= 4.55e-13`; group CSV max diff `<= 1.11e-16`).

---

## 5. Held-Out Group-Level Descriptive Statistics (`n = 10` Groups)

| Encoding | Depth $p$ | Mean CZ | Mean Depth | Mean $P(\mathrm{Feas}) \pm \mathrm{SD}$ | Mean $P^*$ | Mean Cond. $P(\mathrm{opt}\mid\mathcal{F})$ | Mean Cond. Cost | Mean $\widetilde{C}_{\mathrm{cond}}$ | Full TVD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-hot XY | 0 | 130 | 343 | `0.697607` $\pm$ `0.000000` | `0.027788` | `0.039833` | `296.99` | `0.272987` | `0.302393` |
| One-hot XY | 1 | 197 | 443 | `0.601724` $\pm$ `0.000024` | `0.023872` | `0.039673` | `298.06` | `0.273416` | `0.398276` |
| One-hot XY | 2 | 284 | 601 | `0.499979` $\pm$ `0.003064` | `0.012236` | `0.024399` | `177.72` | `0.190363` | `0.502929` |
| Domain-wall | 0 | 55 | 161 | `0.866943` $\pm$ `0.000000` | `0.034966` | `0.040332` | `301.83` | `0.276267` | `0.133057` |
| Domain-wall | 1 | 120 | 236 | `0.785640` $\pm$ `0.000171` | `0.032021` | `0.040758` | `298.98` | `0.275146` | `0.214360` |
| Domain-wall | 2 | 337 | 719 | `0.584564` $\pm$ `0.008871` | `0.016976` | `0.029017` | `176.48` | `0.191710` | `0.439013` |
| Binary Grover-style | 0 | 10 | 23 | `0.971191` $\pm$ `0.000000` | `0.038872` | `0.040025` | `304.32` | `0.278840` | `0.036514` |
| Binary Grover-style | 1 | 108 | 182 | `0.890876` $\pm$ `0.002781` | `0.035527` | `0.039879` | `298.29` | `0.275128` | `0.109124` |
| Binary Grover-style | 2 | 140 | 270 | `0.873237` $\pm$ `0.002030` | `0.050951` | `0.058350` | `104.51` | `0.131005` | `0.156505` |

![Held-Out Feasibility by Sequence Group](file:///C:/Users/Aarush/Desktop/A%20QAOA%20Benchmark%20on%20IBM%20Quantum%20Hardware/Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark/results/cp19_plan_b_held_out_inference/figures/cp19_held_out_feasibility_by_group.png)

---

## 6. Six Primary Confirmatory H2 Results & Holm–Bonferroni Table (`df = 9`, `B = 2,000`)

All six preregistered comparisons yield uniform **`0 / 0 / 10` (wins / ties / strict losses)** across all `10` held-out sequence groups (`binary_grover > domain_wall > one_hot` in every single group) and remain statistically significant after Holm–Bonferroni correction across the complete 6-test family (`familywise alpha = 0.05`):

| Comparison ($a - b$) | Depth | $\bar{d}$ | SD | $t$ ($df=9$) | Raw $p$ | Holm Rank / Mult | Holm $p$ | 95% Student-$t$ CI | 95% Cluster Bootstrap CI | Sig. |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `one_hot - domain_wall` | 1 | `-0.183916` | `0.000173` | `-3370.45` | `9.072e-29` | `1 / x6` | `5.443e-28` | `[-0.184039, -0.183793]` | `[-0.184009, -0.183809]` | Yes |
| `one_hot - binary_grover` | 1 | `-0.289152` | `0.002804` | `-326.11` | `1.220e-19` | `3 / x4` | `4.881e-19` | `[-0.291158, -0.287146]` | `[-0.290588, -0.287363]` | Yes |
| `domain_wall - binary_grover` | 1 | `-0.105236` | `0.002785` | `-119.48` | `1.023e-15` | `4 / x3` | `3.070e-15` | `[-0.107228, -0.103244]` | `[-0.106669, -0.103480]` | Yes |
| `one_hot - domain_wall` | 2 | `-0.084585` | `0.009757` | `-27.41` | `5.548e-10` | `6 / x1` | `5.548e-10` | `[-0.091565, -0.077605]` | `[-0.090101, -0.078798]` | Yes |
| `one_hot - binary_grover` | 2 | `-0.373258` | `0.003031` | `-389.48` | `2.468e-20` | `2 / x5` | `1.234e-19` | `[-0.375426, -0.371091]` | `[-0.375186, -0.371561]` | Yes |
| `domain_wall - binary_grover` | 2 | `-0.288674` | `0.009961` | `-91.64` | `1.112e-14` | `5 / x2` | `2.224e-14` | `[-0.295799, -0.281548]` | `[-0.294882, -0.283082]` | Yes |

![H2 Six Pairwise Contrasts Forest Plot](file:///C:/Users/Aarush/Desktop/A%20QAOA%20Benchmark%20on%20IBM%20Quantum%20Hardware/Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark/results/cp19_plan_b_held_out_inference/figures/cp19_h2_paired_differences_forest.png)

---

## 7. Secondary Kendall's $W$ Results (Descriptive Only)
- **$p = 1$** (`10` raters $\times$ `3` encodings): **$W = 1.000000$**, 95% cluster-bootstrap CI **`[1.000000, 1.000000]`**, `tie_correction_sum = 0.0`, mean ranks (`binary_grover = 1.0`, `domain_wall = 2.0`, `one_hot = 3.0`).
- **$p = 2$** (`10` raters $\times$ `3` encodings): **$W = 1.000000$**, 95% cluster-bootstrap CI **`[1.000000, 1.000000]`**, `tie_correction_sum = 0.0`, mean ranks (`binary_grover = 1.0`, `domain_wall = 2.0`, `one_hot = 3.0`).
- Interpretation: Unanimous rank concordance among the `10` held-out groups for this frozen setup (`cp10_3` noise + `cp17` policies). Does not replace **H2** or establish universal encoding superiority across unseen hardware, noise regimes, or depths.

---

## 8. Exploratory and Descriptive Disclaimers (`p=0`, H3, H4, H5)
Per CP-16B.1, zero exploratory comparisons report $p$-values or enter Holm confirmation:
- **Depth $p=2$ vs $p=0$ (point estimates & 95% bootstrap CIs, exploratory)**:
  - Feasibility loss: `one_hot -0.197629 [-0.199408, -0.195801]`, `domain_wall -0.282380 [-0.287816, -0.277326]`, `binary_grover -0.097954 [-0.099077, -0.096653]`.
  - Normalized conditional optimality gap $\Delta\widetilde{C}_{\mathrm{cond}}$ improvement (`p2 - p0`): `one_hot -0.082624 [-0.095154, -0.067847]`, `domain_wall -0.084557 [-0.099609, -0.066097]`, `binary_grover -0.147835 [-0.155889, -0.136962]`.
  - Optimum probability $\Delta P^*$ (`p2 - p0`): `binary_grover +0.012078 [+0.007998, +0.016903]` improves above uniform superposition despite noise, whereas `one_hot -0.015552 [-0.021890, -0.008873]` and `domain_wall -0.017990 [-0.024950, -0.010965]` decline below $0.04$ (note CP-17's centroid policies for `one_hot` and `domain_wall` $p=2$ had lower ideal $P^* = 0.022544$ on held-out while lowering $\widetilde{C}_{\mathrm{cond}}$).
- **H3 & H4 Decoupling & Resource Association**: Across the `9` held-out strata, mean CZ count correlates strongly negatively with mean feasibility ($r = -0.8869$, observational only). Higher feasibility does not guarantee better objective quality (e.g. `binary_grover p=1` has $P_{\mathrm{feas}} = 0.890876$ vs `domain_wall p=2` $0.584564$, yet $\widetilde{C}_{\mathrm{cond}}$ is `0.275128` vs `0.191710`).

![Feasibility vs Quality Decoupling](file:///C:/Users/Aarush/Desktop/A%20QAOA%20Benchmark%20on%20IBM%20Quantum%20Hardware/Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark/results/cp19_plan_b_held_out_inference/figures/cp19_feasibility_vs_quality_decoupling.png)

---

## 9. Independent Reproducibility Check & Limitations
From `cp19_independent_reproducibility_audit.json` (independent decoder, manual `ttest_rel` via `student_t.sf`, manual Holm, independent `SeedSequence(2026142)` bootstrap, manual midrank Kendall's $W$):
- Max group-level feasibility difference (`90` rows): **`1.110e-16`**
- Max **H2** difference across $t$, $p_{\mathrm{raw}}$, $p_{\mathrm{holm}}$, and Student-$t$/bootstrap 95% CIs (`6` contrasts): **`4.547e-13`** (`0` CSV mismatches: `5.551e-17`)
- Max **Kendall's $W$** difference (`p=1, 2`): **`0.0`**

### Key Limitations & Claims Prohibited
1. **Conditional held-out split**: `D->E` and `E->D` remain strictly in training; held-out findings are conditional on the `10` realized test groups.
2. **Nested Plan A vs Plan B**: Plan B's `10` held-out groups contain Plan A's `5` held-out groups (`A->E`, `B->B`, `B->C`, `C->B`, `D->D`); they are nested evaluations, not two independent test sets.
3. **Aer vs Physical QPU**: Results derive from frozen `ibm_fez` (`CP-10.3`) `density_matrix` noise simulation; no Plan B hardware runs were executed in CP-19.
4. **No quantum advantage / universal superiority claims**: Findings apply specifically to these two-window 5-model Duffing instances, frozen CP-17 policies, and transpiler settings (`opt=1, seed=42`).
