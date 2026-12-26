"""CP-17.1 reproducible reporting, provenance, circuit atlas, and workbook package."""

from __future__ import annotations

from qaoa_model_selection.reporting.artifact_inventory import (
    EXPECTED_CHECKPOINT_COMMITS,
    PINNED_UPSTREAM_SHA256,
    build_artifact_inventory,
    compute_file_sha256,
    verify_provenance,
)
from qaoa_model_selection.reporting.audit_cp17_2 import (
    execute_cp17_2_audit_and_verify,
)
from qaoa_model_selection.reporting.build_cp17_1_deliverables import (
    build_all_cp17_1_deliverables,
)
from qaoa_model_selection.reporting.circuit_atlas import generate_circuit_diagram_atlas
from qaoa_model_selection.reporting.workbook_builder import build_research_workbook

__all__ = [
    "EXPECTED_CHECKPOINT_COMMITS",
    "PINNED_UPSTREAM_SHA256",
    "build_all_cp17_1_deliverables",
    "build_artifact_inventory",
    "build_research_workbook",
    "compute_file_sha256",
    "execute_cp17_2_audit_and_verify",
    "generate_circuit_diagram_atlas",
    "verify_provenance",
]
