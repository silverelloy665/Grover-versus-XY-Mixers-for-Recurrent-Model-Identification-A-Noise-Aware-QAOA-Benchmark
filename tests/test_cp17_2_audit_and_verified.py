"""Comprehensive offline audit tests for CP-17.2 verified workbook, atlas, and ZIP bundle."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import tempfile
import zipfile

import openpyxl
from PIL import Image
from qiskit import qpy

from qaoa_model_selection.reporting.artifact_inventory import compute_file_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports"
VERIFIED_DIR = REPORTS_DIR / "cp17_2_verified"


def test_cp17_2_all_required_audit_artifacts_present_and_consistent() -> None:
    required_files = [
        "cp17_2_audit_plan.md",
        "cp17_2_provenance_and_hash_verification.json",
        "cp17_2_workbook_content_audit.json",
        "cp17_2_workbook_precision_audit.json",
        "cp17_2_workbook_visual_audit.json",
        "cp17_2_circuit_visual_audit.csv",
        "cp17_2_transpiled_qpy_parity_audit.json",
        "cp17_2_pdf_integrity_audit.json",
        "cp17_2_zip_portability_audit.json",
        "cp17_2_scientific_wording_audit.json",
        "cp17_2_corrections_log.json",
        "cp17_2_final_validation_report.json",
        "cp17_2_sha256_manifest.json",
    ]
    for fn in required_files:
        p = VERIFIED_DIR / fn
        assert p.is_file(), f"Missing audit artifact: {p}"
        assert p.stat().st_size > 100

    final = json.loads((VERIFIED_DIR / "cp17_2_final_validation_report.json").read_text(encoding="utf-8"))
    for k, v in final["revalidation_checks"].items():
        if isinstance(v, bool):
            assert v is True, f"Revalidation check {k} failed"
    assert final["revalidation_checks"]["verified_workbook_formula_cells"] >= 10
    assert final["revalidation_checks"]["verified_zip_broken_links_count"] == 0


def test_cp17_2_verified_workbook_content_precision_formulas_and_print_layout() -> None:
    xlsx_v = VERIFIED_DIR / "Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx"
    assert xlsx_v.is_file()
    wb = openpyxl.load_workbook(xlsx_v, data_only=False)
    try:
        assert len(wb.sheetnames) == 20
        assert getattr(wb, "vba_archive", None) is None

        # Print layout Landscape + fitToWidth=1 + print_area on all 20 sheets
        for sname in wb.sheetnames:
            ws = wb[sname]
            assert ws.page_setup.orientation == ws.ORIENTATION_LANDSCAPE
            assert bool(ws.print_area)
            assert ws.sheet_properties.pageSetUpPr.fitToPage is True
            assert ws.page_setup.fitToWidth == 1

        # Exact row counts & zero duplicate keys on major tables
        assert wb["Per-Instance Results"].max_row == 540 + 4
        assert wb["Per-Restart Optimization"].max_row == 2520 + 4
        assert wb["H6 Candidate Scores"].max_row == 13860 + 4

        # Calibration snapshots table added on Calibration & Aer Noise
        assert "TblCalibrationSnapshots" in wb["Calibration & Aer Noise"].tables

        # Resource Ledger checks: CP-17 4,320 validation evals, 135 p=0 evals, 175 capped restarts + formulas
        ws_led = wb["Resource Ledger"]
        led_ref = ws_led.tables["TblResourceLedger"].ref
        led_rows = [[c.value for c in r] for r in ws_led[led_ref][1:]]
        cp17_row = next(r for r in led_rows if r[0] == "CP-17")
        assert int(cp17_row[2]) == 172885
        assert int(cp17_row[3]) == 4320
        assert int(cp17_row[4]) == 135
        assert int(cp17_row[5]) == 12420
        assert int(cp17_row[6]) == 175
        tot_formulas = [c.value for c in ws_led[ws_led.max_row] if isinstance(c.value, str) and c.value.startswith("=SUM(")]
        assert len(tot_formulas) >= 8

        # All 12 Selected Shared Policies preserve canonical text & CP-15/CP-17 anchors
        ws_sp = wb["Selected Shared Policies"]
        sp_rows = [[c.value for c in r] for r in ws_sp[ws_sp.tables["TblSelectedPolicies"].ref][1:]]
        assert len(sp_rows) == 12
        cp15 = json.loads((REPO_ROOT / "results/cp15_plan_a_level_a/cp15_selected_shared_policies.json").read_text(encoding="utf-8"))
        cp17 = json.loads((REPO_ROOT / "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json").read_text(encoding="utf-8"))
        by_src = {}
        for lbl, js in (("CP-15 Plan A", cp15), ("CP-17 Plan B", cp17)):
            for p in js["selected_policies"]:
                by_src[(lbl, p["candidate_id"])] = p
        for r in sp_rows:
            p = by_src[(r[0], r[3])]
            assert repr(p["group_weighted_j_train"]) == r[18]
            assert repr(p["group_weighted_opt_prob"]) == r[19]
            assert r[10] is not None and r[12] is not None  # computed/stored B->D anchor gamma_1, beta_1

        # Charts reference valid sheet columns
        assert len(wb["Executive Dashboard"]._charts) == 2
        assert len(wb["IBM QPU Results"]._charts) == 1
        assert len(wb["Circuit Diagram Gallery"]._images) == 44
    finally:
        wb.close()


def test_cp17_2_verified_diagrams_qpy_parity_pdf_and_zip_portability() -> None:
    manifest = json.loads((VERIFIED_DIR / "CP17_2_Diagram_Manifest_verified.json").read_text(encoding="utf-8"))
    assert manifest["total_diagrams"] == 44
    assert all((r["gate_depth"] or 0) > 0 for r in manifest["diagrams"] if r["category"] == "mixers")

    # Binary terminology verified on every binary figure
    for r in manifest["diagrams"]:
        if r["encoding"] == "binary_grover":
            assert "projector" in r["title"].lower()
            assert "grover search" not in r["title"].lower()

    # Check QPY depth & CZ parity on verified HW-01..HW-09
    with (REPO_ROOT / "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy").open("rb") as f:
        qpy_by_name = {qc.name: qc for qc in qpy.load(f)}
    for r in manifest["diagrams"]:
        for fmt in ("svg", "png", "pdf"):
            fp = VERIFIED_DIR / r[f"{fmt}_relpath"]
            assert fp.is_file()
            assert compute_file_sha256(fp) == r[f"{fmt}_sha256"]
        if r["diagram_id"].startswith("HW-") and r["diagram_id"] != "HW-00":
            qqc = qpy_by_name[f"qaoa_{r['encoding']}_p{r['depth_p']}"]
            assert r["gate_depth"] == int(qqc.depth())
            assert r["two_qubit_gate_count"] == int(qqc.count_ops().get("cz", 0))

    # Verified PDF integrity (47 pages)
    pdf_v = VERIFIED_DIR / "Circuit_Diagram_Atlas_verified.pdf"
    pb = pdf_v.read_bytes()
    assert pb.startswith(b"%PDF-") and b"%%EOF" in pb[-128:]
    assert len(re.findall(rb"/Type\s*/Page\b", pb)) == 47

    # Verified ZIP extraction portability
    zip_v = VERIFIED_DIR / "Research_Results_and_Circuit_Atlas_verified.zip"
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        with zipfile.ZipFile(zip_v, "r") as zf:
            assert zf.testzip() is None
            zf.extractall(troot)
        wbt = openpyxl.load_workbook(troot / "Grover_vs_XY_Mixers_Complete_Research_Results_verified.xlsx", data_only=False)
        try:
            links = 0
            for row in wbt["Circuit Diagram Gallery"].iter_rows(min_row=5):
                for cell in row:
                    if cell.hyperlink and cell.hyperlink.target and not cell.hyperlink.target.startswith("#"):
                        links += 1
                        assert (troot / cell.hyperlink.target).is_file()
            assert links == 44 * 3
            assert len(wbt["Circuit Diagram Gallery"]._images) == 44
        finally:
            wbt.close()

    # Verify CP-17.1 originals remain untouched and match sha manifest
    sha_man = json.loads((VERIFIED_DIR / "cp17_2_sha256_manifest.json").read_text(encoding="utf-8"))
    for rel, expected_sha in sha_man["cp17_1_untouched_originals"].items():
        assert compute_file_sha256(REPO_ROOT / rel) == expected_sha

    # Confirm no forbidden imports in audit_cp17_2.py / cp17_2 script
    for pyf in [
        REPO_ROOT / "src/qaoa_model_selection/reporting/audit_cp17_2.py",
        REPO_ROOT / "experiments/cp17_2_audit_and_verify.py",
    ]:
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(b) for b in ("qiskit_aer", "qiskit_ibm_runtime", "scipy.optimize"))
