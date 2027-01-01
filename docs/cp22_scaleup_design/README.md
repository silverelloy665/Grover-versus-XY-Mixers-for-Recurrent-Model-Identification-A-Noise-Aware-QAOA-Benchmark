# CP-22 Scale-Up & Out-of-Distribution Generalization Preregistration (`docs/cp22_scaleup_design/`)

Authoritative **preregistration, experimental design, mathematical diagnostic, statistical power, resource-scaling, and feasibility-audit** bundle for extending *"A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers for Recurrent Model Identification"* (`CP-00` through `CP-21.1`).

> [!IMPORTANT]
> **Strictly Non-Experimental Preregistration Checkpoint (`CP-22`)**: Zero new datasets generated, zero ODE campaign integrations, zero Statevector/Aer simulations, zero COBYLA optimizations, zero QPY circuit compilations, and zero IBM Quantum Runtime/QPU calls were executed in `CP-22`. All completed `CP-00`–`CP-21.1` historical files remain immutable.

## Design-Decision Classification Convention

Every nontrivial protocol choice across all CP-22 documents is tagged explicitly with one of four preregistration statuses:
- **`[Verified existing design]`** — Directly observed and verified in `CP-00`–`CP-21.1` source code or frozen results.
- **`[Proposed new design]`** — New CP-22 scientific design specification pending execution authorization.
- **`[Open decision requiring approval]`** — Engineering/experimental choice with explicit alternatives requiring user authorization before CP-23.
- **`[Not currently supported by the implementation]`** — Verified code limitation or hard memory/compilation barrier requiring source extension before execution.

## Package Index (`13` Required Deliverables)

1. **[`cp22_research_questions.md`](cp22_research_questions.md)**: Track A (`M in {5, 8, 12, 16}`, `L = 2`) candidate-space scaling questions and Track B out-of-distribution stiff-regime generalization questions.
2. **[`cp22_candidate_library_design.md`](cp22_candidate_library_design.md)**: Exact nested candidate libraries $\mathcal{M}_5 \subset \mathcal{M}_8 \subset \mathcal{M}_{12} \subset \mathcal{M}_{16}$ (`A`–`P`), coercive potential & Euclidean spacing checks, benchmark difficulty criteria, ground-truth specification, and arbitrary-$(L,M)$ Bellman DP reference.
3. **[`cp22_stiff_regime_definition.md`](cp22_stiff_regime_definition.md)**: Exact first-order Duffing Jacobian analysis explaining dissipative vs. oscillatory stiffness, why naive eigenvalue ratios fail for underdamped oscillators, pre-registered Sub-Regimes S1/S2, explicit vs. implicit (`DOP853` vs `Radau`) integration validation, and `WF-orig` vs `WF-refined` weak-form sensitivity variants.
4. **[`cp22_dataset_and_split_preregistration.md`](cp22_dataset_and_split_preregistration.md)**: Independent sequence-group units, disjoint standard-regime training / standard held-out / stiff held-out splits (`n = 30` held-out groups per `(M, regime)` cell, `3` realizations/group), deterministic `SeedSequence` schedule, and strict isolation from `CP-13`.
5. **[`cp22_statistical_analysis_plan.md`](cp22_statistical_analysis_plan.md)**: Confirmatory hypotheses `H-Scale` (`F1`, `32` genuine constrained feasibility contrasts; `F2`, `48` normalized cost quality contrasts), depth sufficiency ($p \in \{1, 2\}$ vs exploratory $p=3$), multiplicity control (`Holm-Bonferroni`), and exploratory endpoints.
6. **[`cp22_power_and_sample_size_analysis.md`](cp22_power_and_sample_size_analysis.md)**: Exact paired noncentral-$t$ quadrature power analysis anchored to `CP-16B.1` / `CP-19` group SDs across observed, moderately reduced, and substantially reduced effect-size scenarios.
7. **[`cp22_resource_scaling_protocol.md`](cp22_resource_scaling_protocol.md)**: Exact analytical qubit, gate, state-preparation, mixer, cost-layer, Aer simulation memory (`density_matrix` wall at $Q \ge 16$), and classical DP resource accounting plus multi-dimensional crossover criteria.
8. **[`cp22_future_qpu_campaign_design.md`](cp22_future_qpu_campaign_design.md)**: Multi-instance IBM hardware campaign requirements anchored to historical `CP-10` / `CP-10.3` lessons (`ibm_fez` snapshot `2026-12-19T15:26:11Z` treated strictly as historical reference, never assumed current).
9. **[`cp22_literature_and_design_justification.md`](cp22_literature_and_design_justification.md)**: Literature grounding across QAOA scaling, Choi et al. (*Quantum Sci. Technol.* 2026), Xie et al. (*Phys. Rev. A* 2025), Dicke/$W$-state & Shende-Bullock-Markov synthesis, Hairer & Wanner stiff ODEs, Weak SINDy, and grouped inference.
10. **[`cp22_risk_and_feasibility_assessment.md`](cp22_risk_and_feasibility_assessment.md)**: Code-verified 11-row component feasibility matrix exposing exact blockers (`build_binary_cost_layer` hardcoded $M=5$, generic $O(2^M)$ `StatePreparation`, $M \in \{8, 16\}$ zero-invalid-state degeneracy in binary feasibility, and $Q \ge 16$ `density_matrix` RAM explosion).
11. **[`cp22_preregistration_manifest.json`](cp22_preregistration_manifest.json)**: Machine-readable canonical preregistration specification.
12. **[`cp22_provenance_report.json`](cp22_provenance_report.json)**: Starting Git `HEAD`, ancestor verification, and exact SHA-256 checksums of all inspected source modules and historical artifacts.
