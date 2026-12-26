# CP-17.2 — Independent Workbook and Circuit Atlas Audit Plan

## 1. Provenance Verification Summary (Checked Pre-Audit)

- **Repository Root**: `C:/Users/Aarush/Desktop/A QAOA Benchmark on IBM Quantum Hardware/Grover-versus-XY-Mixers-for-Recurrent-Model-Identification-A-Noise-Aware-QAOA-Benchmark`
- **Branch**: `main`
- **Starting HEAD**: `930c30ca4428f6d7a175e907fd2d98976ac4bb9d` (`docs: add comprehensive research workbook and circuit diagram atlas`)
- **CP-17 Parent Verified Ancestor**: `fa1448d32f77d4b62f8b9e60423d4bda8322478e`
- **Verified Immutable Deliverable Digests**:
  - `Circuit_Diagram_Atlas.pdf`: `42f62d74587c338c6dedea32302022bf71b1254c976da903a59c23993d75cf7c` (MATCH)
  - `Research_Results_and_Circuit_Atlas.zip`: `0225100bf75b82312bfdb2307fa24dc3b7e6eedc075b44ece0ebeb282933b0cd` (MATCH)
  - `CP17_1_Provenance_Report.json`: `e2b4c9265d8242c19994d2e516589279f3bbd89e8df64b4fce600351e619d649` (MATCH)
  - `CP17_1_Artifact_Inventory.json`: `0d5b3706853892865da2b36e267b5dabd3526b38a79a0e4e455b4eb2157462a7` (MATCH)
  - `CP17_1_Diagram_Manifest.json`: `ad848f21bb70a97251a55312289d9f88f8c685d896ebab41b1a4583410283360` (MATCH)
  - `CP17_1_Workbook_Validation.json`: `7c6e53d99155501161132f28327bf175ac004824c0a737da7806da81cef607db` (MATCH)
- **Initial Provenance Finding**: `Grover_vs_XY_Mixers_Complete_Research_Results.xlsx` on disk AND inside `Research_Results_and_Circuit_Atlas.zip` share SHA-256 `ca395deb9621f073b18ebba8a204a8438128c471466e2fa31eab42a5c638a312`, which agrees with `CP17_1_Workbook_Validation.json`; the CP-17.1 completion message cited an earlier intermediate workbook hash (`0e3f9c23431d7b0ca23587f770853b3f404d592eac1365bb139cc534dac05d3d`) superseded prior to commit `930c30c`.

## 2. Independent Audit Scope & Stages

1. **Audit A — Excel Workbook Structure & Source Reconciliation**: Independently inspect all 20 sheets and reconcile values against CP-01..CP-17 JSON, NPZ, and QPY sources.
2. **Audit B — Numerical Precision & Formula Integrity**: Inspect exact decimal recoverability for all 12 CP-15/CP-17 policies, high-precision metrics, and formula references.
3. **Audit C — Dashboard, Layout & Chart Audit**: Check readability, print setup, wrapped cells, column clipping, non-comparative separation (Plan A vs Plan B; Ideal vs Aer vs QPU), and chart data ranges.
4. **Audit D & E — Full 44-Diagram Visual Contact-Sheet & QPY Parity Audit**: Render category contact sheets across all 44 PNG diagrams, inspect gate/qubit/layer ordering, and verify 1-to-1 instruction equivalence with CP-10.3 `cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy`.
5. **Audit F & G — PDF Structural Integrity & Temp-Dir ZIP Portability**: Verify all 44x3 format files, PDF page completeness, and full portability of `Research_Results_and_Circuit_Atlas.zip` extracted to an isolated temp directory.
6. **Audit H & Corrections**: Verify CP-13/13.1, CP-16B.1, CP-17 (`175` capped restarts, `4,320` validation evals, `135` p=0 evals, two-stage `[0,2pi]^{2p}` Euclidean centroid convention), binary projector terminology, and produce `reports/cp17_2_verified/` revised deliverables if any genuine defects are found without touching original CP-17.1 artifacts.
