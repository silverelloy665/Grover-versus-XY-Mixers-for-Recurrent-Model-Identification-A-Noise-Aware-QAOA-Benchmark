"""Offline tests for CP-13 multi-instance switching Duffing benchmark dataset."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from qaoa_model_selection.dynamics import (
    CP13_ARRAYS_REL,
    CP13_CANONICAL_SEED,
    CP13_MANIFEST_REL,
    assign_grouped_train_test_split,
    default_candidate_library,
    deterministic_instance_seed,
    generate_switching_duffing_benchmark,
)
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_AUDIT_RESULTS_REL,
    PROTECTED_HISTORICAL_RELS,
    generate_and_audit_cp13_dataset,
)
from qaoa_model_selection.optimisation import (
    solve_dynamic_programming,
    solve_exhaustive,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deterministic_seed_rule_and_grouped_split_hand_verifiable() -> None:
    labels = ("A", "B", "C", "D", "E")
    seqs = list(itertools.product(labels, labels))
    assert len(seqs) == 25

    seeds = [deterministic_instance_seed(i, seq, r) for i, seq in enumerate(seqs) for r in range(3)]
    assert len(seeds) == 75
    assert len(set(seeds)) == 75
    bd_idx = seqs.index(("B", "D"))
    assert deterministic_instance_seed(bd_idx, ("B", "D"), 0) == 42
    assert deterministic_instance_seed(bd_idx, ("B", "D"), 1) == 13081
    assert deterministic_instance_seed(0, ("A", "A"), 0) == 13000

    # Small hand-verifiable 4-sequence 2x2 grouped split (2 models: X, Y -> 4 pairs)
    small_labels = ("X", "Y")
    small_seqs = [("X", "X"), ("X", "Y"), ("Y", "X"), ("Y", "Y")]
    small_split = assign_grouped_train_test_split(
        small_seqs,
        small_labels,
        train_group_count=2,
        anchor_train_sequence=("X", "Y"),
        split_seed=7,
    )
    tr = {tuple(s) for s in small_split["train_sequences"]}
    te = {tuple(s) for s in small_split["test_sequences"]}
    assert tr.isdisjoint(te)
    assert ("X", "Y") in tr
    assert {s[0] for s in tr} == {"X", "Y"} and {s[1] for s in tr} == {"X", "Y"}
    assert {s[0] for s in te} == {"X", "Y"} and {s[1] for s in te} == {"X", "Y"}


def test_saved_cp13_dataset_manifest_splits_and_hashes() -> None:
    manifest_path = REPO_ROOT / CP13_MANIFEST_REL
    arrays_path = REPO_ROOT / CP13_ARRAYS_REL
    audit_path = REPO_ROOT / CP13_AUDIT_RESULTS_REL
    assert manifest_path.exists() and arrays_path.exists() and audit_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # Counts & structural checks
    assert manifest["num_true_sequences"] == 25
    assert manifest["realizations_per_sequence"] == 3
    assert manifest["total_instances"] == 75
    instances = manifest["instances"]
    assert len(instances) == 75

    assert len({inst["instance_id"] for inst in instances}) == 75
    assert len({inst["seed"] for inst in instances}) == 75
    seqs_present = {tuple(inst["true_labels"]) for inst in instances}
    assert len(seqs_present) == 25
    for seq in seqs_present:
        grp = [inst for inst in instances if tuple(inst["true_labels"]) == seq]
        assert len(grp) == 3
        assert len({inst["split"] for inst in grp}) == 1  # zero group leakage

    # Split counts and full window representation
    train_insts = [inst for inst in instances if inst["split"] == "train"]
    test_insts = [inst for inst in instances if inst["split"] == "test"]
    assert len(train_insts) == 45 and len(test_insts) == 30
    train_seqs = {tuple(inst["true_labels"]) for inst in train_insts}
    test_seqs = {tuple(inst["true_labels"]) for inst in test_insts}
    assert train_seqs.isdisjoint(test_seqs)
    assert len(train_seqs) == 15 and len(test_seqs) == 10
    expected_labels = {"A", "B", "C", "D", "E"}
    assert {s[0] for s in train_seqs} == expected_labels
    assert {s[1] for s in train_seqs} == expected_labels
    assert {s[0] for s in test_seqs} == expected_labels
    assert {s[1] for s in test_seqs} == expected_labels
    assert ("B", "D") in train_seqs

    # Manifest file hashes and completeness
    assert manifest["storage"]["arrays_sha256"] == hashlib.sha256(arrays_path.read_bytes()).hexdigest()
    assert audit["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert audit["arrays_sha256"] == manifest["storage"]["arrays_sha256"]

    # Array integrity & DP vs exhaustive cross-check across all 75 loaded matrices
    labels = default_candidate_library().labels
    with np.load(arrays_path) as data:
        t = data["t"]
        x_clean = data["x_clean_by_sequence"]
        x_obs = data["x_observed"]
        raw_costs = data["raw_costs"]
        assert t.shape == (2001,)
        assert x_clean.shape == (25, 2001)
        assert x_obs.shape == (75, 2001)
        assert raw_costs.shape == (75, 2, 5)
        assert np.all(np.isfinite(raw_costs)) and np.all(raw_costs >= 0.0)

        for idx, inst in enumerate(instances):
            d_mat = raw_costs[idx]
            ex = solve_exhaustive(d_mat, switching_penalty=0.05, candidate_labels=labels)
            dp = solve_dynamic_programming(d_mat, switching_penalty=0.05, candidate_labels=labels)
            assert dp.best_assignment == ex.best_assignment
            assert tuple(inst["dp_optimal_labels"]) == dp.best_labels
            assert tuple(inst["exhaustive_optimal_labels"]) == ex.best_labels
            assert math.isclose(dp.min_cost, ex.min_cost, abs_tol=1e-12)
            assert math.isclose(inst["optimal_cost"], ex.min_cost, abs_tol=1e-12)
            assert math.isclose(inst["runner_up_cost"], ex.runner_up_cost, abs_tol=1e-12)
            assert math.isclose(inst["optimality_gap"], ex.runner_up_cost - ex.min_cost, abs_tol=1e-12)
            assert hashlib.sha256(np.ascontiguousarray(x_obs[idx]).tobytes()).hexdigest() == inst["x_observed_sha256"]
            assert hashlib.sha256(np.ascontiguousarray(d_mat).tobytes()).hexdigest() == inst["raw_costs_sha256"]


def test_cp13_reproducible_regeneration_and_cp01_cp02_preservation() -> None:
    existing_protected = [rel for rel in PROTECTED_HISTORICAL_RELS if (REPO_ROOT / rel).exists()]
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in existing_protected}

    # Regenerate in memory (save_artifacts=False) and compare to saved manifest hashes byte-for-byte
    saved_manifest = json.loads((REPO_ROOT / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    regen = generate_and_audit_cp13_dataset(repo_root=REPO_ROOT, save_artifacts=False)
    regen_instances = regen["manifest"]["instances"]

    assert len(regen_instances) == 75
    for saved_inst, regen_inst in zip(saved_manifest["instances"], regen_instances):
        assert saved_inst["instance_id"] == regen_inst["instance_id"]
        assert saved_inst["seed"] == regen_inst["seed"]
        assert saved_inst["x_observed_sha256"] == regen_inst["x_observed_sha256"]
        assert saved_inst["raw_costs_sha256"] == regen_inst["raw_costs_sha256"]
        assert math.isclose(saved_inst["optimal_cost"], regen_inst["optimal_cost"], abs_tol=1e-12)

    # Verify exact preservation of CP-01 B->D seed-42 & CP-02 classical optimum
    cp01_ref = generate_switching_duffing_benchmark()
    cp01_ex = solve_exhaustive(cp01_ref.cost_result.raw_costs, switching_penalty=0.05, candidate_labels=cp01_ref.cost_result.candidate_labels)
    cp01_dp = solve_dynamic_programming(cp01_ref.cost_result.raw_costs, switching_penalty=0.05, candidate_labels=cp01_ref.cost_result.candidate_labels)
    bd0 = next(x for x in regen_instances if x["is_cp01_reference"])
    assert bd0["true_labels"] == ["B", "D"]
    assert bd0["seed"] == CP13_CANONICAL_SEED == 42
    assert bd0["split"] == "train"
    assert bd0["true_sequence_recovered"] is True
    assert tuple(bd0["dp_optimal_labels"]) == cp01_dp.best_labels == ("B", "D")
    assert math.isclose(bd0["optimal_cost"], cp01_ex.min_cost, abs_tol=1e-12)
    assert math.isclose(bd0["optimality_gap"], cp01_ex.optimality_gap, abs_tol=1e-12)
    assert bd0["raw_costs_sha256"] == hashlib.sha256(np.ascontiguousarray(cp01_ref.cost_result.raw_costs).tobytes()).hexdigest()

    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in existing_protected}
    assert before == after
