# CP-17.1 — Comprehensive Research Results Workbook and Quantum Circuit Diagram Atlas

## Overview

Checkpoint **CP-17.1** consolidates all verified results, provenance records, statistical audits, optimization traces, and quantum circuit implementations across **CP-00 through CP-17** into two publication-ready offline deliverables under `reports/`:

1. **Master Research Workbook**: `reports/Grover_vs_XY_Mixers_Complete_Research_Results.xlsx` (20 worksheets, native Excel tables, embedded charts, and inline PNG circuit thumbnails).
2. **Quantum Circuit Diagram Atlas**: `reports/Circuit_Diagram_Atlas.pdf` plus 44 individual figures in SVG, PNG, and PDF formats under `reports/circuit_diagrams/`.

Strictly no new QAOA/COBYLA optimizations, Aer noise simulations, IBM Quantum Runtime calls, calibration retrievals, or QPU job submissions are performed by this checkpoint.

---

## Key Deliverables & Companion Manifests

| Deliverable | Path | Description |
|---|---|---|
| Excel Workbook | `reports/Grover_vs_XY_Mixers_Complete_Research_Results.xlsx` | 20 sheets spanning CP-00..CP-17, charts, 13,860 H6 scores, 2,520 restarts, gallery & SHA-256 catalog |
| Combined Vector PDF | `reports/Circuit_Diagram_Atlas.pdf` | Cover page, master index, and all 44 architectural, logical, hardware QPY, and diagnostic circuits |
| Diagram Assets | `reports/circuit_diagrams/<category>/{svg,png,pdf}/` | 44 x 3 = 132 individual vector and raster circuit files |
| Portable Bundle | `reports/Research_Results_and_Circuit_Atlas.zip` | Self-contained archive preserving relative links between workbook, PDF, manifests, and diagrams |
| Provenance Report | `reports/CP17_1_Provenance_Report.json` | Git ancestry verification (`cf21ccd`..`fa1448d`) and pinned SHA-256 verification |
| Artifact Inventory | `reports/CP17_1_Artifact_Inventory.json` | Complete SHA-256 inventory of all source, experiment, test, doc, config, data, and result files |
| Diagram Manifest | `reports/CP17_1_Diagram_Manifest.json` | Exact gate counts, circuit depths, and SHA-256 digests for all 44 diagrams |
| Workbook Validation | `reports/CP17_1_Workbook_Validation.json` | Automated structural validation summary for the 20-sheet workbook |

---

## Methodological & Audit Consistency Incorporated

All tables, notes, and interpretations enforce the finalized audit decisions from earlier checkpoints:

- **CP-11.2**: Unpooled score p-values and Newcombe–Wilson 95% confidence intervals are labeled by method (`binary_grover_p0` ΔP(Feas) = +0.0073 with 95% CI `[-0.0002, +0.0133]` is not claimed significant).
- **CP-12.1 & CP-12.2**: Only CP-12.1 depolarizing-held reruns represent isolated thermal relaxation ablations (`no_thermal_relaxation`, `gate_only`, `thermal_only`); pooled shot intervals and 5-seed paired t-intervals are tracked separately.
- **CP-13.1**: Held-out 30/30 (100%) classical sequence recovery reflects the fact that failure groups `D->E` and `E->D` happened to be placed in the training partition (`39/45 = 86.7%`).
- **CP-16B.1**: All 42 secondary `vs p=0` p-values remain tagged strictly **Exploratory / Descriptive**; only the 6 primary group-level H2 comparisons (`n = 5` sequence groups, `df = 4`) carry confirmatory Holm family correction.
- **CP-05 / CP-07 & CP-05.1**: Binary encoding uses a rank-one Grover-style projector mixer (not amplitude-amplification Grover search), and unrouted logical gate counts are kept strictly separate from heavy-hex `ibm_fez` routed CZ counts.
- **CP-17**: Records 175 COBYLA restarts hitting the `maxfev = 4,000` evaluation cap explicitly as budget-bounded optima.

---

## Reproducible Command

```powershell
$env:PYTHONPATH = "src"
python experiments/cp17_1_workbook_and_atlas.py
```
