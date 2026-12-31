"""Offline consistency tests for CP-21 manuscript, references, paired diffs, and claims."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from qaoa_model_selection.simulation.cp21_manuscript_tools import (
    CP21_DIR_REL,
    audit_cp21_manuscript_deliverables,
    extract_group_paired_differences,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CP21_DIR = REPO_ROOT / CP21_DIR_REL


def test_cp21_all_deliverables_and_audit_pass() -> None:
    """Verify every required CP-21 deliverable, reference, claim, and figure passes audit."""
    audit = audit_cp21_manuscript_deliverables(REPO_ROOT)
    assert audit["all_passed"] is True
    assert all(audit["files_present"].values())
    assert audit["claims_summary"]["missing_evidence_sources"] == []
    assert audit["claims_summary"]["unresolved_unsupported_claims"] == []
    assert audit["references_summary"]["verified_count"] == 27
    assert audit["references_summary"]["unverified_count"] == 0
    assert audit["references_summary"]["all_verified_in_bib"] is True
    assert audit["references_summary"]["no_unverified_in_bib"] is True
    assert audit["paired_differences_counts"] == {"plan_a_rows": 30, "plan_b_rows": 60}
    assert audit["offline_ast_purity"] is True


def test_cp21_paired_group_differences_match_frozen_json() -> None:
    """Verify Plan A (5 groups) and Plan B (10 groups) paired differences match CP-16B.1 and CP-19."""
    extracted = extract_group_paired_differences(REPO_ROOT)
    saved = json.loads((CP21_DIR / "cp21_group_paired_differences.json").read_text(encoding="utf-8"))
    assert extracted == saved

    cp16b = json.loads(
        (REPO_ROOT / "results/cp16b_plan_a_held_out_inference/cp16b_h2_primary_comparisons.json").read_text(
            encoding="utf-8"
        )
    )["comparisons"]
    cp19 = json.loads(
        (REPO_ROOT / "results/cp19_plan_b_held_out_inference/cp19_h2_primary_comparisons.json").read_text(
            encoding="utf-8"
        )
    )["comparisons"]

    for comp in cp16b:
        sub = [r for r in saved["plan_a_paired_diffs"] if r["comparison_id"] == comp["comparison_id"]]
        assert len(sub) == 5
        mean_val = sum(r["paired_diff"] for r in sub) / 5.0
        assert abs(mean_val - comp["mean_paired_group_diff"]) < 1e-13

    for comp in cp19:
        sub = [r for r in saved["plan_b_paired_diffs"] if r["comparison_id"] == comp["comparison_id"]]
        assert len(sub) == 10
        mean_val = sum(r["paired_diff"] for r in sub) / 10.0
        assert abs(mean_val - comp["mean_paired_group_diff"]) < 1e-13


def test_cp21_manuscript_terminology_and_no_pooling_guards() -> None:
    """Verify exact terminology boundaries inside the main manuscript and independent review."""
    ms_text = (CP21_DIR / "cp21_full_manuscript.md").read_text(encoding="utf-8")
    rev_text = (CP21_DIR / "cp21_independent_reviewer_assessment.md").read_text(encoding="utf-8")

    # Title must use recommended noise-aware feasible-subspace framing
    assert ms_text.splitlines()[0].startswith("# A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers")
    # Distinct from Grover search and never claims quantum advantage or 15 independent held-out groups
    assert "rank-one Grover-style projector mixer" in ms_text
    assert "never pooled" in ms_text.lower()
    assert "dcjahae3bgfs73doqkgg" in ms_text
    assert "A->D" in ms_text or "39/45" in ms_text
    assert "## 12. Plan A Results" in ms_text
    assert "## 13. Plan B Results" in ms_text
    assert "## 17. Limitations and Threats to Validity" in ms_text
    assert "Major Concerns" in rev_text
    assert "Minor Concerns" in rev_text


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/qaoa_model_selection/simulation/cp21_manuscript_tools.py",
        "experiments/cp21_generate_manuscript_artifacts.py",
    ],
)
def test_cp21_ast_strictly_offline(rel_path: str) -> None:
    """Ensure CP-21 tools and script never import or invoke Aer, COBYLA, or IBM Runtime."""
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"qiskit_aer", "qiskit_ibm_runtime"}
                assert not alias.name.startswith("scipy.optimize")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"qiskit_aer", "qiskit_ibm_runtime"}
            assert not node.module.startswith("scipy.optimize")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in {"SamplerV2", "AerSimulator", "minimize"}
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"SamplerV2", "AerSimulator", "minimize"}
