"""Tests for CP-16A: Plan A Level B Aer noise evaluation under frozen IBM calibration."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from qaoa_model_selection.simulation.cp14_protocol import CP14_PROTECTED_RELS, CP14_PROTOCOL_JSON_REL
from qaoa_model_selection.simulation.cp16a_plan_a_level_b import (
    CP15_MANIFEST_REL,
    CP15_POLICIES_REL,
    CP16A_AER_SEEDS,
    CP16A_AUTHORITATIVE_LAYOUT,
    CP16A_ENCODINGS,
    CP16A_EVAL_DEPTHS,
    CP16A_RESULTS_DIR_REL,
    CP16A_SHOTS_PER_SEED,
    CP16A_SNAPSHOT_REL,
    CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION,
    EXPECTED_CP10_3_NOISE_MODEL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256,
    EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256,
    EXPECTED_CP15_MANIFEST_SHA256,
    EXPECTED_CP15_POLICIES_SHA256,
    _build_and_compile_circuit_entry,
    _evaluate_cp16a_counts_metrics,
    _init_aer_worker,
    _pool_counts,
    _run_circuit_seeds_worker,
    load_and_verify_cp16a_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def cp16a_inputs():
    return load_and_verify_cp16a_inputs(REPO_ROOT)


def test_cp16a_inputs_verified_offline_and_partitioned(cp16a_inputs) -> None:
    inputs = cp16a_inputs
    assert inputs["noise_model_sha256"] == EXPECTED_CP10_3_NOISE_MODEL_SHA256
    assert isinstance(inputs["noise_bundle"].inspection, dict)
    assert inputs["snapshot_file_sha256"] == EXPECTED_CP10_3_SNAPSHOT_FILE_SHA256
    assert inputs["snapshot_canonical_sha256"] == EXPECTED_CP10_3_SNAPSHOT_CANONICAL_SHA256
    assert inputs["cp15_checksums"][CP15_POLICIES_REL] == EXPECTED_CP15_POLICIES_SHA256
    assert inputs["cp15_checksums"][CP15_MANIFEST_REL] == EXPECTED_CP15_MANIFEST_SHA256

    instances = inputs["plan_a_instances"]
    assert len(instances) == 30
    train_insts = [i for i in instances if i["split"] == "train"]
    test_insts = [i for i in instances if i["split"] == "test"]
    assert len(train_insts) == 15
    assert len(test_insts) == 15
    assert len({i["instance_id"] for i in instances}) == 30
    assert len(inputs["train_groups"]) == 5
    assert len(inputs["test_groups"]) == 5
    assert not (set(inputs["train_groups"]) & set(inputs["test_groups"]))
    assert set(inputs["policies_by_key"].keys()) == {
        (enc, p) for enc in CP16A_ENCODINGS for p in (1, 2)
    }


def test_cp16a_circuit_build_denormalization_and_layout(cp16a_inputs) -> None:
    inputs = cp16a_inputs
    inst = inputs["plan_a_instances"][0]
    backend = inputs["frozen_backend"]
    snapshot = inputs["snapshot"]

    # p=0 must be parameter-free and reject non-None policy
    with pytest.raises(ValueError, match="parameter-free"):
        _build_and_compile_circuit_entry(
            inst=inst,
            encoding_name="binary_grover",
            depth_p=0,
            policy=inputs["policies_by_key"][("binary_grover", 1)],
            frozen_backend=backend,
            snapshot=snapshot,
        )

    meta_p0, ctx_p0, qpy_p0 = _build_and_compile_circuit_entry(
        inst=inst,
        encoding_name="binary_grover",
        depth_p=0,
        policy=None,
        frozen_backend=backend,
        snapshot=snapshot,
    )
    assert meta_p0["circuit_gammas"] == []
    assert meta_p0["circuit_betas"] == []
    assert meta_p0["physical_layout"] == list(CP16A_AUTHORITATIVE_LAYOUT[:6])
    assert meta_p0["noiseless_equivalence_passed"] is True
    assert meta_p0["calibration_missing_count"] == 0
    assert math.isclose(meta_p0["ideal_feasible_probability"], 1.0, abs_tol=1e-10)
    assert len(qpy_p0) > 0

    # p=2 must preserve normalized policy parameters and denormalize by R_C and Delta_total
    pol_p2 = inputs["policies_by_key"][("domain_wall", 2)]
    meta_p2, _, _ = _build_and_compile_circuit_entry(
        inst=inst,
        encoding_name="domain_wall",
        depth_p=2,
        policy=pol_p2,
        frozen_backend=backend,
        snapshot=snapshot,
    )
    assert meta_p2["physical_layout"] == list(CP16A_AUTHORITATIVE_LAYOUT[:8])
    assert meta_p2["policy_candidate_id"] == pol_p2["candidate_id"]
    for g_norm, g_circ in zip(
        meta_p2["normalized_gammas"], meta_p2["circuit_gammas"], strict=True
    ):
        assert math.isclose(g_circ, g_norm / meta_p2["cost_range_r_c"], rel_tol=1e-12, abs_tol=1e-15)
    for b_norm, b_circ in zip(
        meta_p2["normalized_betas"], meta_p2["circuit_betas"], strict=True
    ):
        assert math.isclose(
            b_circ,
            b_norm / meta_p2["mixer_spectral_width_delta_total"],
            rel_tol=1e-12,
            abs_tol=1e-15,
        )

    # Confirm worker Aer execution reproduces deterministically for fixed seed
    _init_aer_worker(str(REPO_ROOT / CP16A_SNAPSHOT_REL))
    res1 = _run_circuit_seeds_worker(
        {
            "circuit_id": meta_p0["circuit_id"],
            "compiled_circuit_sha256": meta_p0["compiled_circuit_sha256"],
            "compiled_qpy_bytes": qpy_p0,
            "seeds": (2000,),
            "shots_per_seed": 128,
        }
    )
    res2 = _run_circuit_seeds_worker(
        {
            "circuit_id": meta_p0["circuit_id"],
            "compiled_circuit_sha256": meta_p0["compiled_circuit_sha256"],
            "compiled_qpy_bytes": qpy_p0,
            "seeds": (2000,),
            "shots_per_seed": 128,
        }
    )
    assert res1["per_seed_counts"][0]["raw_counts"] == res2["per_seed_counts"][0]["raw_counts"]
    assert sum(res1["per_seed_counts"][0]["raw_counts"].values()) == 128


def test_cp16a_unconditional_vs_conditional_objective_edge_cases(cp16a_inputs) -> None:
    inputs = cp16a_inputs
    inst = inputs["plan_a_instances"][0]
    _, ctx, _ = _build_and_compile_circuit_entry(
        inst=inst,
        encoding_name="binary_grover",
        depth_p=0,
        policy=None,
        frozen_backend=inputs["frozen_backend"],
        snapshot=inputs["snapshot"],
    )
    # 111|111 is invalid in binary_grover (3-bit codewords for 5 models: 000..100 valid)
    all_invalid = {"111111": 100}
    m_inv = _evaluate_cp16a_counts_metrics(
        counts=all_invalid,
        encoding=ctx["encoding"],
        raw_matrix=ctx["raw_matrix"],
        gamma_s=ctx["gamma_s"],
        ideal_feasible_dist=ctx["ideal_feasible_dist"],
        optimal_labels=ctx["optimal_labels"],
        runner_up_labels=ctx["runner_up_labels"],
        classical_min_cost=ctx["classical_min_cost"],
        cost_range=ctx["cost_range"],
    )
    assert m_inv["feasible_probability"] == 0.0
    assert m_inv["invalid_probability"] == 1.0
    assert m_inv["conditional_expected_cost"] is None
    assert m_inv["unconditional_feasible_sum_objective"] == 0.0
    assert m_inv["unconditional_objective_convention"] == CP16A_UNCONDITIONAL_OBJECTIVE_CONVENTION

    # Mixed feasible + invalid: unconditional = P_feas * E[C | F]
    mixed = {"000000": 60, "111111": 40}
    m_mix = _evaluate_cp16a_counts_metrics(
        counts=mixed,
        encoding=ctx["encoding"],
        raw_matrix=ctx["raw_matrix"],
        gamma_s=ctx["gamma_s"],
        ideal_feasible_dist=ctx["ideal_feasible_dist"],
        optimal_labels=ctx["optimal_labels"],
        runner_up_labels=ctx["runner_up_labels"],
        classical_min_cost=ctx["classical_min_cost"],
        cost_range=ctx["cost_range"],
    )
    assert math.isclose(m_mix["feasible_probability"], 0.6, abs_tol=1e-12)
    assert math.isclose(m_mix["invalid_probability"], 0.4, abs_tol=1e-12)
    assert m_mix["conditional_expected_cost"] is not None
    assert math.isclose(
        m_mix["unconditional_feasible_sum_objective"],
        0.6 * float(m_mix["conditional_expected_cost"]),
        rel_tol=1e-12,
        abs_tol=1e-15,
    )


def test_cp16a_saved_artifacts_complete_and_consistent() -> None:
    out_dir = REPO_ROOT / CP16A_RESULTS_DIR_REL
    checksums_path = out_dir / "cp16a_artifact_checksums.json"
    assert checksums_path.is_file(), "CP-16A saved artifacts missing; run cp16a_plan_a_level_b.py."

    checksums_doc = json.loads(checksums_path.read_text(encoding="utf-8"))
    for rel, expected_sha in checksums_doc["sha256"].items():
        fpath = REPO_ROOT / rel
        assert fpath.is_file()
        assert _file_sha256(fpath) == expected_sha
        # Ensure strict JSON without NaN/Infinity
        json.loads(fpath.read_text(encoding="utf-8"))

    manifest = json.loads((out_dir / "cp16a_execution_manifest.json").read_text(encoding="utf-8"))
    circuits_doc = json.loads((out_dir / "cp16a_circuit_policy_table.json").read_text(encoding="utf-8"))
    per_seed_doc = json.loads((out_dir / "cp16a_per_seed_runs.json").read_text(encoding="utf-8"))
    pooled_doc = json.loads((out_dir / "cp16a_pooled_circuit_results.json").read_text(encoding="utf-8"))
    summary_doc = json.loads(
        (out_dir / "cp16a_summary_by_split_encoding_depth.json").read_text(encoding="utf-8")
    )
    ledger = json.loads((out_dir / "cp16a_resource_ledger.json").read_text(encoding="utf-8"))
    val_rep = json.loads((out_dir / "cp16a_validation_report.json").read_text(encoding="utf-8"))

    # Execution guardrails
    flags = manifest["execution_flags"]
    assert flags["parameter_optimization_executed"] is False
    assert flags["held_out_policy_tuning_executed"] is False
    assert flags["held_out_hypothesis_tests_executed"] is False
    assert flags["plan_b_executed"] is False
    assert flags["ibm_runtime_accessed"] is False
    assert flags["live_calibration_retrieved"] is False
    assert flags["qpu_job_submitted"] is False

    # Resource ledger checks
    assert ledger["unique_circuit_configurations"] == 270
    assert ledger["unique_circuit_configurations_train"] == 135
    assert ledger["unique_circuit_configurations_held_out"] == 135
    assert ledger["aer_seeds"] == list(CP16A_AER_SEEDS)
    assert ledger["shots_per_aer_run"] == CP16A_SHOTS_PER_SEED
    assert ledger["total_aer_simulation_runs"] == 1350
    assert ledger["total_measurement_shots"] == 2_764_800
    assert ledger["optimizer_objective_evaluations_executed"] == 0
    assert ledger["qpu_jobs_submitted"] == 0
    assert val_rep["all_passed"] is True
    assert all(val_rep["checks"].values())

    # Provenance hashes
    iv = manifest["input_verification"]
    assert iv["cp10_noise_model_sha256"] == EXPECTED_CP10_3_NOISE_MODEL_SHA256
    assert iv["cp15_policies_sha256"] == EXPECTED_CP15_POLICIES_SHA256
    assert iv["cp15_manifest_sha256"] == EXPECTED_CP15_MANIFEST_SHA256

    # Check 270 circuits & 1,350 runs & exact pooling
    assert circuits_doc["num_circuits"] == 270
    assert len(circuits_doc["circuits"]) == 270
    assert per_seed_doc["num_runs"] == 1350
    assert len(per_seed_doc["runs"]) == 1350
    assert pooled_doc["num_circuits"] == 270
    assert len(pooled_doc["circuits"]) == 270
    assert len(summary_doc["strata_by_split_encoding_depth"]) == 18

    runs_by_cid: dict[str, list[dict]] = {}
    for run in per_seed_doc["runs"]:
        cid = run["circuit_id"]
        runs_by_cid.setdefault(cid, []).append(run)
        assert run["shots"] == CP16A_SHOTS_PER_SEED
        assert sum(run["raw_counts"].values()) == CP16A_SHOTS_PER_SEED
        m = run["metrics"]
        assert math.isclose(m["feasible_probability"] + m["invalid_probability"], 1.0, abs_tol=1e-12)
        assert m["tvd_full_vs_ideal_statevector"] + 1e-12 >= m["invalid_probability"]
        if m["conditional_expected_cost"] is not None:
            assert math.isclose(
                m["unconditional_feasible_sum_objective"],
                m["feasible_probability"] * m["conditional_expected_cost"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )

    for prec in pooled_doc["circuits"]:
        cid = prec["circuit_id"]
        seed_runs = runs_by_cid[cid]
        assert [r["aer_seed"] for r in seed_runs] == list(CP16A_AER_SEEDS)
        assert prec["pooled_raw_counts"] == _pool_counts([r["raw_counts"] for r in seed_runs])
        pm = prec["pooled_metrics"]
        assert pm["total_shots"] == CP16A_SHOTS_PER_SEED * len(CP16A_AER_SEEDS)
        assert math.isclose(pm["feasible_probability"] + pm["invalid_probability"], 1.0, abs_tol=1e-12)
        assert pm["tvd_full_vs_ideal_statevector"] + 1e-12 >= pm["invalid_probability"]
        if pm["conditional_expected_cost"] is not None:
            assert math.isclose(
                pm["unconditional_feasible_sum_objective"],
                pm["feasible_probability"] * pm["conditional_expected_cost"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        expected_layout = list(CP16A_AUTHORITATIVE_LAYOUT[: prec["num_logical_qubits"]])
        assert prec["physical_layout"] == expected_layout
        assert prec["noiseless_equivalence_passed"] is True
        assert prec["calibration_missing_count"] == 0

    # Protected historical artifact hashes remain intact
    proto = json.loads((REPO_ROOT / CP14_PROTOCOL_JSON_REL).read_text(encoding="utf-8"))
    for rel in CP14_PROTECTED_RELS:
        assert _file_sha256(REPO_ROOT / rel) == proto["protected_artifact_hashes"][rel]
