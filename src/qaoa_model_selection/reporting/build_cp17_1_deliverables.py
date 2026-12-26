"""Orchestrator for CP-17.1 deliverables, validation manifests, and ZIP bundle."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import zipfile

from qaoa_model_selection.reporting.artifact_inventory import (
    build_artifact_inventory,
    compute_file_sha256,
    verify_provenance,
)
from qaoa_model_selection.reporting.circuit_atlas import generate_circuit_diagram_atlas
from qaoa_model_selection.reporting.workbook_builder import build_research_workbook


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return compute_file_sha256(path)


def build_all_cp17_1_deliverables(repo_root: Path) -> dict[str, Any]:
    """Generate the complete CP-17.1 provenance, atlas, workbook, and ZIP bundle."""
    repo_root = repo_root.resolve()
    reports_dir = repo_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify git history & pinned upstream hashes + inventory repository files.
    provenance_report = verify_provenance(repo_root)
    inventory_report = build_artifact_inventory(repo_root)
    prov_sha = _write_json(reports_dir / "CP17_1_Provenance_Report.json", provenance_report)
    inv_sha = _write_json(reports_dir / "CP17_1_Artifact_Inventory.json", inventory_report)

    # 2. Generate complete 44-diagram SVG/PNG/PDF atlas and combined vector PDF.
    diagram_manifest = generate_circuit_diagram_atlas(repo_root, reports_root=reports_dir)
    diag_sha = _write_json(reports_dir / "CP17_1_Diagram_Manifest.json", diagram_manifest)

    # 3. Build 20-worksheet research Excel workbook with embedded PNG gallery thumbnails & charts.
    workbook_validation = build_research_workbook(
        repo_root=repo_root,
        provenance_report=provenance_report,
        artifact_inventory=inventory_report,
        diagram_manifest=diagram_manifest,
        output_path=reports_dir / "Grover_vs_XY_Mixers_Complete_Research_Results.xlsx",
    )
    wb_val_sha = _write_json(reports_dir / "CP17_1_Workbook_Validation.json", workbook_validation)

    # 4. Package all deliverables cleanly into a self-contained ZIP archive (preserving relative links).
    zip_path = reports_dir / "Research_Results_and_Circuit_Atlas.zip"
    package_files: list[Path] = [
        reports_dir / "Grover_vs_XY_Mixers_Complete_Research_Results.xlsx",
        reports_dir / "Circuit_Diagram_Atlas.pdf",
        reports_dir / "CP17_1_Provenance_Report.json",
        reports_dir / "CP17_1_Artifact_Inventory.json",
        reports_dir / "CP17_1_Diagram_Manifest.json",
        reports_dir / "CP17_1_Workbook_Validation.json",
    ]
    for p in sorted((reports_dir / "circuit_diagrams").rglob("*")):
        if p.is_file():
            package_files.append(p)

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in package_files:
            zf.write(fpath, arcname=fpath.relative_to(reports_dir).as_posix())

    return {
        "schema_version": "1.0.0",
        "checkpoint": "CP-17.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_verified": (
            provenance_report["all_checkpoint_ancestors_verified"]
            and provenance_report["all_pinned_hashes_verified"]
            and provenance_report["pyproject_capture_sys_present"]
            and provenance_report["kmp_duplicate_lib_ok_absent"]
        ),
        "workbook_validation_passed": workbook_validation["all_validations_passed"],
        "total_diagrams": diagram_manifest["total_diagrams"],
        "counts_by_category": diagram_manifest["counts_by_category"],
        "deliverables": {
            "workbook": {
                "relpath": "reports/Grover_vs_XY_Mixers_Complete_Research_Results.xlsx",
                "sha256": workbook_validation["workbook_sha256"],
                "size_bytes": workbook_validation["workbook_size_bytes"],
            },
            "atlas_pdf": {
                "relpath": "reports/Circuit_Diagram_Atlas.pdf",
                "sha256": diagram_manifest["atlas_pdf_sha256"],
            },
            "zip_archive": {
                "relpath": "reports/Research_Results_and_Circuit_Atlas.zip",
                "sha256": compute_file_sha256(zip_path),
                "size_bytes": zip_path.stat().st_size,
                "num_archived_files": len(package_files),
            },
            "manifests_sha256": {
                "CP17_1_Provenance_Report.json": prov_sha,
                "CP17_1_Artifact_Inventory.json": inv_sha,
                "CP17_1_Diagram_Manifest.json": diag_sha,
                "CP17_1_Workbook_Validation.json": wb_val_sha,
            },
        },
    }
