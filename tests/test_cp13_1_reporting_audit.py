"""Offline tests for CP-13.1 recovery-statistic clarification and split-composition audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from qaoa_model_selection.dynamics import (
    CP13_ARRAYS_REL,
    CP13_AUDIT_RESULTS_REL,
    CP13_MANIFEST_REL,
    EXPECTED_CP13_ARRAYS_SHA256,
    EXPECTED_CP13_MANIFEST_SHA256,
    compute_cp13_clarified_recovery_metrics,
    default_candidate_library,
    run_cp13_1_reporting_audit,
)
from qaoa_model_selection.dynamics.multi_instance import PROTECTED_HISTORICAL_RELS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_grouped_whole_sequence_vs_marginal_window_metrics_hand_verifiable() -> None:
    # Hand-verifiable 4-instance test across models ("X", "Y"):
    # r0: true=(X, Y), pred=(X, X) -> seq wrong, W0 right (X), W1 wrong (Y)
    # r1: true=(X, X), pred=(X, X) -> seq right, W0 right (X), W1 right (X)
    # r2: true=(Y, X), pred=(Y, X) -> seq right, W0 right (Y), W1 right (X)
    # r3: true=(Y, Y), pred=(X, Y) -> seq wrong, W0 wrong (Y), W1 right (Y)
    recs = [
        {"instance_id": "i0", "split": "train", "true_labels": ["X", "Y"], "predicted_labels": ["X", "X"]},
        {"instance_id": "i1", "split": "train", "true_labels": ["X", "X"], "predicted_labels": ["X", "X"]},
        {"instance_id": "i2", "split": "test", "true_labels": ["Y", "X"], "predicted_labels": ["Y", "X"]},
        {"instance_id": "i3", "split": "test", "true_labels": ["Y", "Y"], "predicted_labels": ["X", "Y"]},
    ]
    out = compute_cp13_clarified_recovery_metrics(recs, ("X", "Y"))

    assert out["overall_exact_sequence_recovery"]["correct"] == 2
    assert out["overall_exact_sequence_recovery"]["total"] == 4
    assert out["train_exact_sequence_recovery"]["correct"] == 1
    assert out["held_out_exact_sequence_recovery"]["correct"] == 1

    # Whole-sequence grouped by true W0: X -> 1/2 (i1), Y -> 1/2 (i2)
    assert out["whole_sequence_recovery_grouped_by_true_first_window"]["X"]["correct"] == 1
    assert out["whole_sequence_recovery_grouped_by_true_first_window"]["Y"]["correct"] == 1
    # Whole-sequence grouped by true W1: X -> 2/2 (i1, i2), Y -> 0/2 (i0, i3)
    assert out["whole_sequence_recovery_grouped_by_true_second_window"]["X"]["correct"] == 2
    assert out["whole_sequence_recovery_grouped_by_true_second_window"]["Y"]["correct"] == 0

    # Marginal W0 accuracy: 3/4 overall; X -> 2/2 (i0, i1), Y -> 1/2 (i2 only)
    assert out["marginal_first_window_accuracy"]["overall"]["correct"] == 3
    assert out["marginal_first_window_accuracy"]["per_true_model"]["X"]["correct"] == 2
    assert out["marginal_first_window_accuracy"]["per_true_model"]["Y"]["correct"] == 1

    # Marginal W1 accuracy: 3/4 overall; X -> 2/2 (i1, i2), Y -> 1/2 (i3 got W1 right despite wrong W0!)
    assert out["marginal_second_window_accuracy"]["overall"]["correct"] == 3
    assert out["marginal_second_window_accuracy"]["per_true_model"]["X"]["correct"] == 2
    assert out["marginal_second_window_accuracy"]["per_true_model"]["Y"]["correct"] == 1


def test_cp13_1_saved_data_clarified_recovery_split_audit_and_docs_match() -> None:
    arrays_path = REPO_ROOT / CP13_ARRAYS_REL
    manifest_path = REPO_ROOT / CP13_MANIFEST_REL
    audit_path = REPO_ROOT / CP13_AUDIT_RESULTS_REL
    docs_path = REPO_ROOT / "docs/cp13_multi_instance_dataset.md"

    existing_protected = [rel for rel in PROTECTED_HISTORICAL_RELS if (REPO_ROOT / rel).exists()]
    before_prot = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in existing_protected}
    assert hashlib.sha256(arrays_path.read_bytes()).hexdigest() == EXPECTED_CP13_ARRAYS_SHA256
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == EXPECTED_CP13_MANIFEST_SHA256

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = default_candidate_library().labels
    derived = compute_cp13_clarified_recovery_metrics(manifest["instances"], labels)

    # Execute read-only audit and compare against saved audit JSON & directly derived values
    audited = run_cp13_1_reporting_audit(repo_root=REPO_ROOT, update_audit_json=False)
    saved_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audited["recovery_statistics_clarified"] == derived
    assert saved_audit["recovery_statistics_clarified"] == derived

    # Verify W0 vs W1 distinction explicitly from derived instance records
    w0_marg = derived["marginal_first_window_accuracy"]
    w1_marg = derived["marginal_second_window_accuracy"]
    assert w0_marg["overall"]["correct"] == len(manifest["instances"])  # all 75 have correct W0
    assert all(w0_marg["per_true_model"][m]["correct"] == w0_marg["per_true_model"][m]["total"] for m in labels)
    # Non-recovered instances match derived failure list and sit exclusively in training split
    spl = saved_audit["held_out_split_difficulty_audit"]
    fail_groups = {"->".join(r["true_labels"]) for r in derived["non_recovered_instance_breakdown"]}
    assert fail_groups == {"D->E", "E->D"}
    assert set(spl["failure_groups"]) == fail_groups
    assert all(g in spl["train_groups"] for g in fail_groups)
    assert all(g not in spl["held_out_groups"] for g in fail_groups)
    assert spl["all_failure_groups_in_train"] is True
    assert spl["no_failure_group_in_held_out"] is True
    assert w1_marg["overall"]["correct"] == derived["overall_exact_sequence_recovery"]["correct"]

    # Check Markdown agreement and explicit held-out limitation text
    md_text = docs_path.read_text(encoding="utf-8")
    assert "Whole-sequence recovery grouped by true first-window model" in md_text
    assert "Overall first-window marginal accuracy" in md_text
    assert f"{w0_marg['overall']['correct']}/{w0_marg['overall']['total']}" in md_text
    assert f"{w1_marg['overall']['correct']}/{w1_marg['overall']['total']}" in md_text
    assert "difficulty-balanced or universal generalization" in md_text
    assert "separately pre-registered future dataset split" in md_text

    # Re-verify immutability of CP-13 data, manifest, and all CP-01/02/09..12.2 historical files
    assert hashlib.sha256(arrays_path.read_bytes()).hexdigest() == EXPECTED_CP13_ARRAYS_SHA256
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == EXPECTED_CP13_MANIFEST_SHA256
    after_prot = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in existing_protected}
    assert after_prot == before_prot
