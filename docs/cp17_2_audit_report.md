# CP-17.2 — Independent Workbook and Circuit Atlas Quality Audit

## Audit Summary

Checkpoint **CP-17.2** performed an independent forensic, precision, visual contact-sheet, QPY gate-level parity, PDF integrity, and temporary-directory ZIP portability audit of all **CP-17.1** deliverables without executing any new QAOA optimizations, Aer simulations, IBM Runtime calls, or QPU jobs.

Original CP-17.1 deliverables under `reports/` are preserved untouched. All genuine defects discovered during the audit were corrected in a dedicated verified package under `reports/cp17_2_verified/`:

- **Revised Workbook**: `reports/cp17_2_verified/Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx`
- **Revised Circuit Atlas PDF**: `reports/cp17_2_verified/Circuit_Diagram_Atlas_verified.pdf`
- **Revised Portable Archive**: `reports/cp17_2_verified/Research_Results_and_Circuit_Atlas_verified.zip`

---

## Genuine Defects Identified and Resolved

1. **DIAG-DEFECT-01 (Substantive Visual Bug — Empty Circuits `MIX-03` & `MIX-04`)**: Visual inspection of `contact_sheet_mixers.png` revealed that `MIX-03` and `MIX-04` rendered as 0-depth blank frames because CP-17 `domain_wall p=1` converged to `beta_1 = 0.0`, skipping all conditional-RX transitions in `build_domain_wall_mixer()`. In `Circuit_Diagram_Atlas_verified.pdf`, `MIX-01..06` use the non-zero CP-17 `p=2` layer-1 mixer angles (`beta_1 = 4.754659 / 4.754666 / 4.634760`), while `QAOA-02/05/08/09` preserve exact converged policy angles with explicit identity-layer annotations.
2. **DIAG-DEFECT-02 (Binary Projector Terminology)**: Updated `PREP-05/06`, `COST-05/06`, `MIX-05/06`, `QAOA-07..09`, and `HW-07..09` labels consistently to *Binary Grover-Style Rank-1 Projector (`binary_grover`)*.
3. **DIAG-DEFECT-03 (Deep Hardware Circuit Folding)**: Adjusted line folding (`fold=76` for hardware depth `> 250`, `fold=52` for `PREP-02`) for improved aspect ratio and readability.
4. **WB-CONTENT-01 & WB-CONTENT-02 (Missing Tables & Columns)**: Added `TblCalibrationSnapshots` on `Calibration & Aer Noise`, expanded `Resource Ledger` with dedicated columns for `4,320` CP-17 validation evals, `135` p=0 evals, and `175` capped restarts (`720` / `37` for CP-15), and added `TblPlanBCentroids` plus `[0, 2pi]^{2p}` Euclidean centroid periodic-angle caveats.
5. **WB-PRECISION-01 (Canonical Full-Decimal Precision & Formulas)**: Added dedicated scalar float columns alongside exact canonical decimal text columns on `Selected Shared Policies`, computed exact `B->D` anchor circuit angles for all 6 CP-15 Plan A policies via the CP-14 denormalization rule, and added `=SUM(...)` / `=AVERAGE(...)` summary formulas outside Excel tables with explicit `openpyxl` calculation-limitation disclosure.
6. **WB-VISUAL-01 (Print Setup & Text Wrapping)**: Configured Landscape fit-to-1-page-wide print layout (`print_area`, `fitToWidth=1`) and wrapped long text cells with dynamic row heights across all 20 sheets.
7. **PROV-DOC-01 (Provenance Reconciliation)**: Documented that on-disk `Grover_vs_XY_Mixers_Complete_Research_Results.xlsx`, its copy inside the CP-17.1 ZIP, and `CP17_1_Workbook_Validation.json` agree on `ca395deb...`, while the earlier CP-17.1 prose summary had cited a superseded intermediate hash (`0e3f9c23...`).

---

## Reproducible Audit Command

```powershell
$env:PYTHONPATH = "src"
python experiments/cp17_2_audit_and_verify.py
```
