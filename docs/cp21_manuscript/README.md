# CP-21 Manuscript Package (`docs/cp21_manuscript/`)

Authoritative peer-review-ready manuscript bundle generated strictly offline from frozen CP-00 through CP-20 artifacts (`0` Aer/Statevector/COBYLA/QPU runs).

## Contents

- **[`cp21_full_manuscript.md`](cp21_full_manuscript.md)**: Authoritative 21-section academic manuscript (*"A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers for Recurrent Model Identification"*).
- **[`cp21_full_manuscript.docx`](cp21_full_manuscript.docx)**: Formatted Microsoft Word manuscript rendered directly from `cp21_full_manuscript.md` via `python-docx`. *(No PDF rendered; no reliable TeX/PDF engine assumed without adding dependencies.)*
- **[`cp21_supplementary_material.md`](cp21_supplementary_material.md)**: Complete mathematical derivations, controlled-vs-varying design table, frozen policy parameters and Section S3b physical-angle/degenerate-layer audit, CP-13 split/failure tables, per-group metrics, all `30` Plan A and `60` Plan B raw group-level paired differences, compiled gate metrics, `CP-12.1` ablations, `CP-10` hardware details, and SHA-256 provenance index.
- **[`cp21_policy_activity_table.json`](cp21_policy_activity_table.json)**: Programmatic per-policy audit (`12` Plan A & Plan B policies) reporting exact `R_C`-normalized physical angles, abstract layer gate counts, and effective unitary cost depth (`p_eff`).
- **[`cp21_independent_reviewer_assessment.md`](cp21_independent_reviewer_assessment.md)**: Independent skeptical reviewer-style evaluation covering novelty, mathematical rigor, experimental controls, statistics, reproducibility, hardware boundaries, and venue readiness.
- **[`cp21_novelty_and_literature_review.md`](cp21_novelty_and_literature_review.md)**: Scholarly synthesis across QAOA, one-hot XY, domain-wall, rank-one Grover-style projector mixers, Weak SINDy, Duffing identification, and heavy-hex hardware noise.
- **[`cp21_references.bib`](cp21_references.bib)** & **[`cp21_reference_verification.json`](cp21_reference_verification.json)**: `27` verified bibliographic entries with DOI/arXiv/ISBN audit metadata (including **Xie et al., *Phys. Rev. A* 111, 012401 (2025)** and **Choi, Lee, & Ryu, *Quantum Sci. Technol.* 11(4), 0450e4 (2026)**).
- **[`cp21_claim_to_evidence_matrix.json`](cp21_claim_to_evidence_matrix.json)**: Machine-readable audit mapping every manuscript claim to its exact source artifact, checkpoint, evidence category, qualification, and verification status.
- **[`cp21_group_paired_differences.json`](cp21_group_paired_differences.json)**: Exact raw per-group paired differences (`30` Plan A, `60` Plan B) extracted from frozen `CP-16B` and `CP-19` artifacts.
- **[`cp21_manuscript_audit.json`](cp21_manuscript_audit.json)**: Offline automated completeness, reference, claim, and AST-purity verification report.
- **`figures/`**: `fig2_encoding_mixer_architectures.png`, `fig3_nested_plan_a_plan_b_design.png`, `fig7_circuit_complexity_and_noise_ablation.png` (complementing verified reused figures in `results/cp19_plan_b_held_out_inference/figures/` and `results/cp20_scientific_synthesis/figures/`).
