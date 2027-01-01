"""Offline validation tests for CP-22 preregistration artifacts and provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

from qaoa_model_selection.dynamics.candidate_models import default_candidate_library
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CP22_DIR = REPO_ROOT / "docs" / "cp22_scaleup_design"

EXPECTED_FILES: tuple[str, ...] = (
    "README.md",
    "cp22_research_questions.md",
    "cp22_candidate_library_design.md",
    "cp22_stiff_regime_definition.md",
    "cp22_dataset_and_split_preregistration.md",
    "cp22_statistical_analysis_plan.md",
    "cp22_power_and_sample_size_analysis.md",
    "cp22_resource_scaling_protocol.md",
    "cp22_future_qpu_campaign_design.md",
    "cp22_literature_and_design_justification.md",
    "cp22_risk_and_feasibility_assessment.md",
    "cp22_preregistration_manifest.json",
    "cp22_provenance_report.json",
)

ALLOWED_DECISION_STATUSES = {
    "Verified existing design",
    "Proposed new design",
    "Open decision requiring approval",
    "Not currently supported by the implementation",
}


def test_cp22_all_required_deliverables_exist() -> None:
    """Ensure every required CP-22 preregistration file exists and is non-empty."""
    for rel in EXPECTED_FILES:
        path = CP22_DIR / rel
        assert path.is_file(), f"Missing CP-22 deliverable: {path}"
        assert path.stat().st_size > 100, f"Empty CP-22 deliverable: {path}"


def test_cp22_preregistration_manifest_structure_and_decisions() -> None:
    """Validate CP-22 manifest JSON schema, execution bans, and design-decision tags."""
    manifest = json.loads((CP22_DIR / "cp22_preregistration_manifest.json").read_text(encoding="utf-8"))
    assert manifest["checkpoint"] == "CP-22"
    assert manifest["status"] == "PREREGISTERED_NOT_EXECUTED"
    assert all(v is False for v in manifest["design_only_prohibitions"].values())

    decisions = manifest["design_decisions_registry"]
    assert len(decisions) >= 10
    for item in decisions:
        assert item["status"] in ALLOWED_DECISION_STATUSES


def test_cp22_candidate_library_nesting_coercivity_and_qubits() -> None:
    """Verify M in {5, 8, 12, 16} nesting, spacing, and live encoding qubit counts."""
    manifest = json.loads((CP22_DIR / "cp22_preregistration_manifest.json").read_text(encoding="utf-8"))
    track_a = manifest["tracks"]["track_a"]
    assert track_a["proposed_candidate_counts"] == [5, 8, 12, 16]
    assert track_a["window_count"] == 2

    lib_entries = track_a["nested_candidate_library"]
    assert len(lib_entries) == 16
    assert [e["index"] for e in lib_entries] == list(range(16))

    # First 5 entries must match default_candidate_library identically
    default_models = default_candidate_library().models
    for idx, base_model in enumerate(default_models):
        cand = lib_entries[idx]
        assert cand["label"] == base_model.label
        assert cand["alpha"] == base_model.alpha
        assert cand["beta"] == base_model.beta
        assert cand["identifier"] == base_model.identifier
        assert cand["tier"] == 5

    # All candidates must satisfy global quartic coercivity (beta > 0) and spacing >= 1.10
    assert all(e["beta"] > 0.0 for e in lib_entries)
    for i in range(len(lib_entries)):
        for j in range(i + 1, len(lib_entries)):
            d = math.hypot(
                lib_entries[i]["alpha"] - lib_entries[j]["alpha"],
                lib_entries[i]["beta"] - lib_entries[j]["beta"],
            )
            assert d >= 1.10

    # Verify qubit-count formulas against actual encoding implementations (without circuits)
    for m_val in track_a["proposed_candidate_counts"]:
        labels = [e["label"] for e in lib_entries[:m_val]]
        oh = OneHotEncoding(labels)
        dw = DomainWallEncoding(labels)
        bg = BinaryGroverEncoding(labels)
        recorded = track_a["qubit_counts_by_M"][str(m_val)]
        assert oh.total_qubits(2) == recorded["one_hot"] == 2 * m_val
        assert dw.total_qubits(2) == recorded["domain_wall"] == 2 * (m_val - 1)
        assert bg.total_qubits(2) == recorded["binary_grover"] == 2 * math.ceil(math.log2(m_val))
        assert len(bg.invalid_codewords()) == recorded["binary_invalid_per_window"]
        assert track_a["assignment_counts"][f"M{m_val}"] == m_val**2


def test_cp22_splits_endpoints_and_multiplicity_families() -> None:
    """Validate group-split bounds, inferential unit, and primary vs exploratory separation."""
    manifest = json.loads((CP22_DIR / "cp22_preregistration_manifest.json").read_text(encoding="utf-8"))
    split_cfg = manifest["dataset_and_split_rules"]
    assert split_cfg["independent_inferential_unit"] == "true_two_window_sequence_group"
    assert split_cfg["cp13_untouched_invariant"] is True

    for m_str, spec in split_cfg["splits_by_M"].items():
        m_val = int(m_str)
        assert spec["total_sequences"] == m_val**2
        if spec["sequence_disjoint_std_vs_stiff"]:
            assert (
                spec["train_groups"] + spec["standard_test_groups"] + spec["stiff_test_groups"]
                <= spec["total_sequences"]
            )
        else:
            assert spec["train_groups"] + spec["standard_test_groups"] <= spec["total_sequences"]
            assert spec["train_groups"] + spec["stiff_test_groups"] <= spec["total_sequences"]

    stats_plan = manifest["statistical_analysis_plan"]
    f1 = stats_plan["primary_family_F1"]
    f2 = stats_plan["co_primary_family_F2"]
    assert f1["family_size"] == 32
    assert f2["family_size"] == 48
    assert f1["multiplicity_method"] == "Holm-Bonferroni"
    assert f2["multiplicity_method"] == "Holm-Bonferroni"
    assert f1["family_alpha"] + f2["family_alpha"] == 0.05
    assert "p3_depth_extension" in stats_plan["exploratory_endpoints"]
    assert "p0_parameter_free_baselines" in stats_plan["exploratory_endpoints"]
    assert stats_plan["primary_confirmatory_depths"] == [1, 2]
    assert 3 in stats_plan["exploratory_depths"]


def test_cp22_provenance_hashes_match_repository_files() -> None:
    """Confirm all inspected source files and historical artifacts remain byte-identical."""
    prov = json.loads((CP22_DIR / "cp22_provenance_report.json").read_text(encoding="utf-8"))
    assert prov["repository"]["all_expected_ancestors_present"] is True
    assert all(v == 0 for k, v in prov["execution_boundaries"].items() if k != "cp22_mode")

    for section in ("inspected_source_files_sha256", "historical_artifacts_sha256"):
        for rel_path, expected_sha in prov[section].items():
            file_path = REPO_ROOT / rel_path
            assert file_path.is_file(), f"Missing provenance target: {rel_path}"
            actual_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"Checksum drift on {rel_path}"


def test_cp22_test_module_ast_strictly_non_experimental() -> None:
    """Ensure this CP-22 test module never imports Aer, Runtime, or COBYLA."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=__file__)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"qiskit_aer", "qiskit_ibm_runtime"}
                assert not alias.name.startswith("scipy.optimize")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"qiskit_aer", "qiskit_ibm_runtime"}
            assert not node.module.startswith("scipy.optimize")
