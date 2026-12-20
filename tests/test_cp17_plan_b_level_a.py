"""Tests for CP-17: Plan B Level A Statevector optimization and H6 shared-policy selection."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from qaoa_model_selection.optimisation.qaoa_optimizer import (
    COBYLAOptimizerConfig,
    generate_matched_initial_points,
    normalized_to_circuit_angles,
)
from qaoa_model_selection.simulation.cp14_protocol import (
    CP14_PROTECTED_RELS,
    CP14_PROTOCOL_JSON_REL,
    compute_group_balanced_centroid,
    select_shared_training_policy,
)
from qaoa_model_selection.simulation.cp15_plan_a_level_a import _problem_seed
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP15_POLICIES_REL,
    CP16A_RESULTS_DIR_REL,
    EXPECTED_CP15_POLICIES_SHA256,
)
from qaoa_model_selection.simulation.cp16b_1_audit import CP16B_1_RESULTS_DIR_REL
from qaoa_model_selection.simulation.cp16b_held_out_inference import CP16B_RESULTS_DIR_REL
from qaoa_model_selection.simulation.cp17_plan_b_level_a import (
    CP17_ENCODINGS,
    CP17_EXPECTED_CANDIDATES_PER_PAIR,
    CP17_EXPECTED_H6_SCORING_EVALS,
    CP17_EXPECTED_P0_TRAIN_EVALS,
    CP17_EXPECTED_PROBLEMS,
    CP17_EXPECTED_RESTARTS,
    CP17_MAX_EVALUATIONS_PER_RESTART,
    CP17_NUM_RESTARTS,
    CP17_OPT_DEPTHS,
    CP17_RESULTS_DIR_REL,
    load_and_verify_plan_b_training_data,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CP17_MODULE_PATH = (
    REPO_ROOT / "src" / "qaoa_model_selection" / "simulation" / "cp17_plan_b_level_a.py"
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cp17_plan_b_split_and_strict_held_out_cost_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    data = load_and_verify_plan_b_training_data(REPO_ROOT)
    assert len(data["train_groups"]) == 15
    assert len(data["held_out_groups"]) == 10
    assert not (set(data["train_groups"]) & set(data["held_out_groups"]))
    assert len(data["training_instances"]) == 45
    assert len(data["held_out_metadata_only"]) == 30

    # Verify exact 3 realizations per training and held-out group
    tr_counts: dict[str, int] = {}
    for inst in data["training_instances"]:
        assert inst["split"] == "train"
        tr_counts[inst["sequence_group"]] = tr_counts.get(inst["sequence_group"], 0) + 1
    assert len(tr_counts) == 15 and all(v == 3 for v in tr_counts.values())

    te_counts: dict[str, int] = {}
    for meta in data["held_out_metadata_only"]:
        assert meta["split"] == "test"
        assert "raw_cost_matrix" not in meta
        te_counts[meta["sequence_group"]] = te_counts.get(meta["sequence_group"], 0) + 1
    assert len(te_counts) == 10 and all(v == 3 for v in te_counts.values())

    # Active isolation guard: wrap raw_costs array to fail if ANY held-out index is sliced
    held_out_indices = {int(m["instance_index"]) for m in data["held_out_metadata_only"]}
    real_npz = np.load(REPO_ROOT / "data" / "multi_instance_cp13" / "dataset_arrays.npz")
    real_raw_costs = np.asarray(real_npz["raw_costs"], dtype=np.float64)

    class _GuardedRawCosts:
        def __getitem__(self, idx: int) -> np.ndarray:
            if int(idx) in held_out_indices:
                raise AssertionError(f"Isolation breach: accessed held-out raw_costs[{idx}]!")
            return real_raw_costs[idx]

    orig_np_load = np.load

    def _guarded_np_load(path: Path, *args, **kwargs):
        if Path(path).name == "dataset_arrays.npz":
            return {"raw_costs": _GuardedRawCosts()}
        return orig_np_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", _guarded_np_load)
    guarded_data = load_and_verify_plan_b_training_data(REPO_ROOT)
    assert len(guarded_data["training_instances"]) == 45

    # Also verify select_shared_training_policy rejects held-out instance IDs
    with pytest.raises(ValueError, match="Leakage guard violation"):
        select_shared_training_policy(
            [
                {
                    "instance_id": data["held_out_instance_ids_excluded"][0],
                    "instance_index": 999,
                    "group_name": "A->D",
                    "split": "train",
                    "best_normalized_params": (1.0, 2.0),
                }
            ],
            lambda p, iid: (0.1, 0.5),
            allowed_train_ids=frozenset(data["train_instance_ids"]),
        )


def test_cp17_seeds_centroid_and_equal_group_weighting() -> None:
    data = load_and_verify_plan_b_training_data(REPO_ROOT)
    bd = next(r for r in data["training_instances"] if r["instance_id"] == "cp13_B_D_r0")
    assert _problem_seed(bd["instance_index"], "cp13_B_D_r0") == 42
    other = next(r for r in data["training_instances"] if r["instance_id"] != "cp13_B_D_r0")
    assert _problem_seed(other["instance_index"], other["instance_id"]) == 42 + 100 * other["instance_index"]

    # Matched starts across encodings use identical SeedSequence for given (problem_seed, depth_p)
    cfg = COBYLAOptimizerConfig(
        num_restarts=CP17_NUM_RESTARTS,
        max_evaluations=CP17_MAX_EVALUATIONS_PER_RESTART,
        rhobeg=0.5,
        tol=1e-4,
        seed=42,
        lower_bound=0.0,
        upper_bound=2.0 * math.pi,
        trotter_steps=1,
    )
    pts1 = generate_matched_initial_points(2, cfg)
    pts2 = generate_matched_initial_points(2, cfg)
    assert len(pts1) == 8
    assert np.allclose(pts1, pts2)

    # Box-domain group-balanced Euclidean centroid: equal group weight regardless of group vector count
    centroid = compute_group_balanced_centroid(
        {
            "G1": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            "G2": [[6.0, 3.0], [6.0, 3.0], [6.0, 3.0]],
        }
    )
    assert centroid == (3.0, 2.0)
    g_c, b_c = normalized_to_circuit_angles([3.0], [2.0], cost_range=10.0, mixer_total_width=2.0)
    assert math.isclose(g_c[0], 0.3, abs_tol=1e-12)
    assert math.isclose(b_c[0], 1.0, abs_tol=1e-12)


def test_cp17_module_contains_no_aer_runtime_or_held_out_eval_calls() -> None:
    src = CP17_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {
        *(a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names),
        *(n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module),
    }
    for mod in mods:
        assert "qiskit_aer" not in mod
        assert "qiskit_ibm_runtime" not in mod
    assert "AerSimulator" not in src
    assert "SamplerV2" not in src


def test_cp17_saved_artifacts_complete_verified_and_historical_intact() -> None:
    out_dir = REPO_ROOT / CP17_RESULTS_DIR_REL
    checksums_path = out_dir / "cp17_artifact_checksums.json"
    assert checksums_path.is_file(), "CP-17 artifacts missing; run experiments/cp17_plan_b_level_a.py."

    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    for rel, exp_sha in checksums["sha256"].items():
        fpath = REPO_ROOT / rel
        assert fpath.is_file()
        assert _file_sha256(fpath) == exp_sha
        if fpath.suffix == ".json":
            json.loads(fpath.read_text(encoding="utf-8"))

    manifest = json.loads((out_dir / "cp17_execution_manifest.json").read_text(encoding="utf-8"))
    excl = json.loads((out_dir / "cp17_held_out_exclusion_report.json").read_text(encoding="utf-8"))
    restarts = json.loads((out_dir / "cp17_per_restart_results.json").read_text(encoding="utf-8"))
    best = json.loads((out_dir / "cp17_per_instance_best_results.json").read_text(encoding="utf-8"))
    eval_ledger = json.loads((out_dir / "cp17_evaluation_count_ledger.json").read_text(encoding="utf-8"))
    pool = json.loads((out_dir / "cp17_h6_candidate_pool.json").read_text(encoding="utf-8"))
    scoring = json.loads((out_dir / "cp17_h6_candidate_scoring.json").read_text(encoding="utf-8"))
    policies = json.loads((out_dir / "cp17_selected_shared_policies.json").read_text(encoding="utf-8"))
    p0_ref = json.loads((out_dir / "cp17_p0_training_reference.json").read_text(encoding="utf-8"))
    ledger = json.loads((out_dir / "cp17_resource_ledger.json").read_text(encoding="utf-8"))
    val = json.loads((out_dir / "cp17_validation_report.json").read_text(encoding="utf-8"))

    flags = manifest["execution_flags"]
    assert flags["held_out_instances_used"] == 0
    assert flags["held_out_oracle_executed"] is False
    assert flags["aer_simulation_executed"] is False
    assert flags["ibm_runtime_accessed"] is False
    assert flags["qpu_job_submitted"] is False
    assert flags["quantum_advantage_claimed"] is False

    assert excl["held_out_objective_arrays_loaded"] is False
    assert excl["held_out_instances_used"] == 0
    assert len(excl["held_out_instance_ids_excluded"]) == 30
    assert len(excl["held_out_groups_excluded"]) == 10

    assert restarts["num_restarts"] == CP17_EXPECTED_RESTARTS
    assert best["num_problems"] == CP17_EXPECTED_PROBLEMS
    assert eval_ledger["configured_max_primary_cobyla_evals"] == 540_000
    assert all(
        1 <= int(r["actual_objective_evaluations"]) <= CP17_MAX_EVALUATIONS_PER_RESTART
        for r in restarts["restarts"]
    )
    assert len(pool["pairs"]) == 6
    assert all(len(v["candidates"]) == CP17_EXPECTED_CANDIDATES_PER_PAIR for v in pool["pairs"].values())
    assert scoring["total_candidate_instance_evaluations"] == CP17_EXPECTED_H6_SCORING_EVALS
    assert len(scoring["instance_evaluations"]) == CP17_EXPECTED_H6_SCORING_EVALS
    assert policies["held_out_instances_used"] == 0
    assert len(policies["selected_policies"]) == 6
    assert {
        (p["encoding_name"], int(p["depth_p"])) for p in policies["selected_policies"]
    } == {(e, d) for e in CP17_ENCODINGS for d in CP17_OPT_DEPTHS}
    for p in policies["selected_policies"]:
        assert p["held_out_instances_used"] == 0
        assert len(p["per_group_training_scores"]) == 15

    assert p0_ref["num_evaluations"] == CP17_EXPECTED_P0_TRAIN_EVALS
    assert p0_ref["held_out_instances_used"] == 0
    assert ledger["aer_simulation_runs"] == 0
    assert ledger["ibm_runtime_calls"] == 0
    assert ledger["qpu_jobs_submitted"] == 0
    assert val["all_passed"] is True
    assert all(val["checks"].values())

    # Confirm all CP-15, CP-16A, CP-16B, CP-16B.1, and 22 CP-14 historical hashes untouched
    assert _file_sha256(REPO_ROOT / CP15_POLICIES_REL) == EXPECTED_CP15_POLICIES_SHA256
    for rel_dir, fname in (
        (CP16A_RESULTS_DIR_REL, "cp16a_artifact_checksums.json"),
        (CP16B_RESULTS_DIR_REL, "cp16b_artifact_checksums.json"),
        (CP16B_1_RESULTS_DIR_REL, "cp16b_1_artifact_checksums.json"),
    ):
        cs = json.loads((REPO_ROOT / rel_dir / fname).read_text(encoding="utf-8"))
        for rel, exp in cs["sha256"].items():
            assert _file_sha256(REPO_ROOT / rel) == exp
    proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    for rel in CP14_PROTECTED_RELS:
        assert _file_sha256(REPO_ROOT / rel) == proto["protected_artifact_hashes"][rel]
