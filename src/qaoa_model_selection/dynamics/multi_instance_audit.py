"""CP-13.1 recovery-statistic clarification and split-composition audit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from qaoa_model_selection.dynamics.candidate_models import default_candidate_library
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
    CP13_AUDIT_RESULTS_REL,
    CP13_MANIFEST_REL,
    PROTECTED_HISTORICAL_RELS,
)
from qaoa_model_selection.optimisation import solve_dynamic_programming, solve_exhaustive

EXPECTED_CP13_ARRAYS_SHA256 = "1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748"
EXPECTED_CP13_MANIFEST_SHA256 = "f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rate_entry(k: int, n: int) -> dict[str, Any]:
    return {
        "correct": int(k),
        "total": int(n),
        "rate": float(k) / float(n) if n > 0 else 0.0,
    }


def compute_cp13_clarified_recovery_metrics(
    records: Sequence[Mapping[str, Any]],
    candidate_labels: Sequence[str],
) -> dict[str, Any]:
    """Derive exact-sequence, grouped-sequence, and marginal window metrics from raw labels.

    Each record must expose ``true_labels``, ``predicted_labels`` (or ``dp_optimal_labels``),
    and ``split``. Never substitutes whole-sequence rates for marginal per-window accuracies.
    """
    if not records:
        raise ValueError("records must be non-empty.")

    def _pred(r: Mapping[str, Any]) -> tuple[str, str]:
        p = r.get("predicted_labels") if "predicted_labels" in r else r.get("dp_optimal_labels")
        if p is None or len(p) != 2:
            raise ValueError(f"Record missing 2-element predicted labels: {r!r}")
        return (str(p[0]), str(p[1]))

    def _true(r: Mapping[str, Any]) -> tuple[str, str]:
        t = r["true_labels"]
        if len(t) != 2:
            raise ValueError(f"Record missing 2-element true_labels: {r!r}")
        return (str(t[0]), str(t[1]))

    total_n = len(records)
    exact_all = sum(1 for r in records if _pred(r) == _true(r))
    train_recs = [r for r in records if r["split"] == "train"]
    test_recs = [r for r in records if r["split"] == "test"]
    exact_train = sum(1 for r in train_recs if _pred(r) == _true(r))
    exact_test = sum(1 for r in test_recs if _pred(r) == _true(r))

    whole_seq_by_true_w0 = {
        lbl: _rate_entry(
            sum(1 for r in records if _true(r)[0] == lbl and _pred(r) == _true(r)),
            sum(1 for r in records if _true(r)[0] == lbl),
        )
        for lbl in candidate_labels
    }
    whole_seq_by_true_w1 = {
        lbl: _rate_entry(
            sum(1 for r in records if _true(r)[1] == lbl and _pred(r) == _true(r)),
            sum(1 for r in records if _true(r)[1] == lbl),
        )
        for lbl in candidate_labels
    }

    w0_marginal_all = sum(1 for r in records if _pred(r)[0] == _true(r)[0])
    w1_marginal_all = sum(1 for r in records if _pred(r)[1] == _true(r)[1])

    w0_marginal_by_model = {
        lbl: _rate_entry(
            sum(1 for r in records if _true(r)[0] == lbl and _pred(r)[0] == lbl),
            sum(1 for r in records if _true(r)[0] == lbl),
        )
        for lbl in candidate_labels
    }
    w1_marginal_by_model = {
        lbl: _rate_entry(
            sum(1 for r in records if _true(r)[1] == lbl and _pred(r)[1] == lbl),
            sum(1 for r in records if _true(r)[1] == lbl),
        )
        for lbl in candidate_labels
    }

    non_recovered = [
        {
            "instance_id": r.get("instance_id"),
            "split": r["split"],
            "true_labels": list(_true(r)),
            "predicted_labels": list(_pred(r)),
            "w0_correct": _pred(r)[0] == _true(r)[0],
            "w1_correct": _pred(r)[1] == _true(r)[1],
        }
        for r in records
        if _pred(r) != _true(r)
    ]

    return {
        "overall_exact_sequence_recovery": _rate_entry(exact_all, total_n),
        "train_exact_sequence_recovery": _rate_entry(exact_train, len(train_recs)),
        "held_out_exact_sequence_recovery": _rate_entry(exact_test, len(test_recs)),
        "whole_sequence_recovery_grouped_by_true_first_window": whole_seq_by_true_w0,
        "whole_sequence_recovery_grouped_by_true_second_window": whole_seq_by_true_w1,
        "marginal_first_window_accuracy": {
            "overall": _rate_entry(w0_marginal_all, total_n),
            "per_true_model": w0_marginal_by_model,
        },
        "marginal_second_window_accuracy": {
            "overall": _rate_entry(w1_marginal_all, total_n),
            "per_true_model": w1_marginal_by_model,
        },
        "non_recovered_instance_breakdown": non_recovered,
    }


def run_cp13_1_reporting_audit(
    *,
    repo_root: Path | None = None,
    update_audit_json: bool = True,
) -> dict[str, Any]:
    """Audit saved CP-13 data & predictions without modifying dataset arrays or manifest."""
    root = repo_root or Path(__file__).resolve().parents[3]
    manifest_path = root / CP13_MANIFEST_REL
    arrays_path = root / CP13_ARRAYS_REL
    audit_path = root / CP13_AUDIT_RESULTS_REL

    arrays_sha = _file_sha256(arrays_path)
    manifest_sha = _file_sha256(manifest_path)
    if arrays_sha != EXPECTED_CP13_ARRAYS_SHA256:
        raise RuntimeError(f"CP-13 arrays SHA mismatch: {arrays_sha} != {EXPECTED_CP13_ARRAYS_SHA256}")
    if manifest_sha != EXPECTED_CP13_MANIFEST_SHA256:
        raise RuntimeError(f"CP-13 manifest SHA mismatch: {manifest_sha} != {EXPECTED_CP13_MANIFEST_SHA256}")

    existing_protected = [rel for rel in PROTECTED_HISTORICAL_RELS if (root / rel).exists()]
    hashes_before = {rel: _file_sha256(root / rel) for rel in existing_protected}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = default_candidate_library().labels
    instances = manifest["instances"]
    gamma_s = float(manifest["switching_penalty"])

    # Independently verify predictions directly from dataset_arrays.npz raw_costs
    with np.load(arrays_path) as data:
        raw_costs = data["raw_costs"]
        if raw_costs.shape != (len(instances), 2, len(labels)):
            raise RuntimeError(f"Unexpected raw_costs shape {raw_costs.shape}")
        for idx, inst in enumerate(instances):
            dp_res = solve_dynamic_programming(raw_costs[idx], switching_penalty=gamma_s, candidate_labels=labels)
            ex_res = solve_exhaustive(raw_costs[idx], switching_penalty=gamma_s, candidate_labels=labels)
            if dp_res.best_labels != tuple(inst["dp_optimal_labels"]) or ex_res.best_labels != tuple(inst["exhaustive_optimal_labels"]):
                raise RuntimeError(f"Saved solver label mismatch on {inst['instance_id']}")

    clarified = compute_cp13_clarified_recovery_metrics(instances, labels)

    train_groups = ["->".join(s) for s in manifest["split_config"]["train_sequences"]]
    test_groups = ["->".join(s) for s in manifest["split_config"]["test_sequences"]]
    failure_groups = sorted({"->".join(r["true_labels"]) for r in clarified["non_recovered_instance_breakdown"]})

    split_difficulty_audit = {
        "train_groups": train_groups,
        "held_out_groups": test_groups,
        "failure_groups": failure_groups,
        "all_failure_groups_in_train": all(g in train_groups for g in failure_groups),
        "no_failure_group_in_held_out": all(g not in test_groups for g in failure_groups),
        "disjoint_group_split_verified": set(train_groups).isdisjoint(set(test_groups)),
        "full_candidate_coverage_both_splits": all(
            bool(manifest["split_config"]["leakage_checks"][k])
            for k in (
                "train_w0_full_coverage",
                "train_w1_full_coverage",
                "test_w0_full_coverage",
                "test_w1_full_coverage",
            )
        ),
        "interpretation_qualification": (
            "The held-out split achieved 30/30 exact sequence recovery. However, the two true-sequence "
            "groups associated with the six observed identification failures (D->E and E->D) were assigned "
            "to training. Consequently, this result describes performance on the particular ten held-out "
            "groups and should not be interpreted as difficulty-balanced or universal generalization. The "
            "original grouped split is retained unchanged; a difficulty-stratified evaluation would require "
            "a separately pre-registered future dataset split."
        ),
    }

    existing_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    updated_audit = dict(existing_audit)
    updated_audit["cp13_1_audit_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    updated_audit["recovery_statistics_clarified"] = clarified
    updated_audit["held_out_split_difficulty_audit"] = split_difficulty_audit

    if update_audit_json:
        audit_path.write_text(json.dumps(updated_audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Confirm arrays, manifest, and all protected historical files remained bit-for-bit untouched
    assert _file_sha256(arrays_path) == EXPECTED_CP13_ARRAYS_SHA256
    assert _file_sha256(manifest_path) == EXPECTED_CP13_MANIFEST_SHA256
    hashes_after = {rel: _file_sha256(root / rel) for rel in existing_protected}
    assert hashes_after == hashes_before

    return updated_audit
