"""Tests for CP-17.1 comprehensive research workbook, circuit diagram atlas, and provenance."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import zipfile

import openpyxl
from qiskit import qpy

from qaoa_model_selection.reporting.artifact_inventory import (
    EXPECTED_CHECKPOINT_COMMITS,
    PINNED_UPSTREAM_SHA256,
    compute_file_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports"


def test_cp17_1_provenance_and_inventory_verified() -> None:
    prov = json.loads((REPORTS_DIR / "CP17_1_Provenance_Report.json").read_text(encoding="utf-8"))
    inv = json.loads((REPORTS_DIR / "CP17_1_Artifact_Inventory.json").read_text(encoding="utf-8"))

    assert prov["branch"] == "main"
    assert prov["all_checkpoint_ancestors_verified"] is True
    assert prov["all_pinned_hashes_verified"] is True
    assert prov["pyproject_capture_sys_present"] is True
    assert prov["kmp_duplicate_lib_ok_absent"] is True
    assert len(prov["checkpoint_commits"]) == len(EXPECTED_CHECKPOINT_COMMITS)
    assert len(prov["pinned_artifact_hashes"]) == len(PINNED_UPSTREAM_SHA256)

    for key, val in prov["execution_guardrails"].items():
        assert val is False, f"Guardrail {key} unexpectedly True"

    assert inv["total_files_inventoried"] > 50
    for item in inv["files"]:
        assert len(item["sha256"]) == 64


def test_cp17_1_diagram_atlas_files_hashes_and_qpy_fidelity() -> None:
    manifest = json.loads((REPORTS_DIR / "CP17_1_Diagram_Manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_diagrams"] == 44
    assert manifest["counts_by_category"] == {
        "architecture": 3,
        "state_preparation": 6,
        "cost_layers": 6,
        "mixers": 6,
        "qaoa_full_circuits": 9,
        "transpiled_hardware": 10,
        "diagnostics": 4,
    }

    atlas_pdf = REPORTS_DIR / manifest["atlas_pdf_relpath"]
    assert atlas_pdf.is_file()
    assert atlas_pdf.stat().st_size > 50_000
    assert compute_file_sha256(atlas_pdf) == manifest["atlas_pdf_sha256"]

    with (REPO_ROOT / "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy").open("rb") as f:
        qpy_by_name = {qc.name: qc for qc in qpy.load(f)}

    for rec in manifest["diagrams"]:
        for fmt in ("svg", "png", "pdf"):
            fpath = REPORTS_DIR / rec[f"{fmt}_relpath"]
            assert fpath.is_file(), f"Missing diagram file: {fpath}"
            assert fpath.stat().st_size > 500
            assert compute_file_sha256(fpath) == rec[f"{fmt}_sha256"]

        if rec["diagram_id"].startswith("HW-") and rec["diagram_id"] != "HW-00":
            qpy_qc = qpy_by_name[f"qaoa_{rec['encoding']}_p{rec['depth_p']}"]
            assert rec["gate_depth"] == int(qpy_qc.depth())
            assert rec["two_qubit_gate_count"] == int(qpy_qc.count_ops().get("cz", 0))


def test_cp17_1_workbook_structure_charts_images_and_counts() -> None:
    val = json.loads((REPORTS_DIR / "CP17_1_Workbook_Validation.json").read_text(encoding="utf-8"))
    assert val["all_validations_passed"] is True
    assert val["sheet_count"] == 20
    assert val["vba_macros_present"] is False
    assert val["total_charts_embedded"] >= 3
    assert val["gallery_thumbnails_embedded"] == 44

    xlsx_path = REPO_ROOT / val["workbook_relpath"]
    assert xlsx_path.is_file()
    assert compute_file_sha256(xlsx_path) == val["workbook_sha256"]

    wb = openpyxl.load_workbook(xlsx_path, read_only=False, data_only=False)
    try:
        expected_sheets = [
            "Read Me & Guide",
            "Executive Dashboard",
            "Checkpoint Index",
            "Classical Reference",
            "Dataset & Multi-Instance",
            "Encoding & Circuit Resources",
            "Ideal QAOA Results",
            "Calibration & Aer Noise",
            "IBM QPU Results",
            "Statistical Results & Audits",
            "Plan A Results",
            "Plan B Results",
            "Per-Instance Results",
            "Per-Restart Optimization",
            "H6 Candidate Scores",
            "Selected Shared Policies",
            "Resource Ledger",
            "Limitations & Claims",
            "Circuit Diagram Gallery",
            "Circuit Catalog",
        ]
        assert wb.sheetnames == expected_sheets
        assert getattr(wb, "vba_archive", None) is None

        # Verify exact complete row coverage of large multi-instance tables (banner 1-2, blank 3, header 4)
        assert len(wb["Dataset & Multi-Instance"].tables["TblCP13Instances75"].ref) > 0
        assert wb["Per-Instance Results"].max_row == 540 + 4
        assert wb["Per-Restart Optimization"].max_row == 2520 + 4
        assert wb["H6 Candidate Scores"].max_row == 13860 + 4
        assert wb["Selected Shared Policies"].max_row == 12 + 4
        assert len(wb["Executive Dashboard"]._charts) == 2
        assert len(wb["IBM QPU Results"]._charts) == 1
        assert len(wb["Circuit Diagram Gallery"]._images) == 44

        # Cross-check QPU P(Feas) value parity with CP-10 hardware results JSON
        cp10 = json.loads((REPO_ROOT / "results/cp10_qpu_hardware_results.json").read_text(encoding="utf-8"))
        cp10_oh_p0 = next(c for c in cp10["circuits"] if c["circuit_id"] == "one_hot_p0")
        ws_qpu = wb["IBM QPU Results"]
        # Row 5 is first data row in TblIBM_QPU_CP10_11, col 8 is Physical QPU P(Feas)
        assert ws_qpu.cell(row=5, column=1).value == "one_hot_p0"
        assert abs(float(ws_qpu.cell(row=5, column=8).value) - float(cp10_oh_p0["metrics"]["feasible_probability"])) < 1e-12
    finally:
        wb.close()


def test_cp17_1_zip_bundle_and_no_forbidden_imports() -> None:
    zip_path = REPORTS_DIR / "Research_Results_and_Circuit_Atlas.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert "Grover_vs_XY_Mixers_Complete_Research_Results.xlsx" in names
        assert "Circuit_Diagram_Atlas.pdf" in names
        for fn in (
            "CP17_1_Provenance_Report.json",
            "CP17_1_Artifact_Inventory.json",
            "CP17_1_Diagram_Manifest.json",
            "CP17_1_Workbook_Validation.json",
        ):
            assert fn in names
        assert sum(1 for n in names if n.startswith("circuit_diagrams/")) == 44 * 3

    # Verify reporting modules never import Aer, Runtime, or SciPy optimize.
    reporting_dir = REPO_ROOT / "src/qaoa_model_selection/reporting"
    forbidden = {"qiskit_aer", "qiskit_ibm_runtime", "scipy.optimize"}
    for py_file in list(reporting_dir.glob("*.py")) + [REPO_ROOT / "experiments/cp17_1_workbook_and_atlas.py"]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"Forbidden import {node.module} in {py_file}"
