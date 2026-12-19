"""Offline unit and integration tests for CP-11 matched-calibration validation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation.hardware_pilot import _binomial_wilson_95
from qaoa_model_selection.simulation.matched_validation import (
    EXPECTED_CIRCUIT_ORDER,
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_JOB_ID,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_MANIFEST_SHA256,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_QPY_SHA256,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
    EXPECTED_CP10_SNAPSHOT_SHA256,
    bootstrap_qpu_distribution_uncertainty,
    build_transpiled_artifact_from_qpy,
    compute_conditional_feasible_tvd,
    compute_full_bitstring_tvd,
    compute_partitioned_tvd,
    exact_full_bitstring_ideal_distribution,
    extract_clbit_to_physical_qubit,
    load_and_verify_cp10_artifacts,
    summarize_snapshot_calibration_gaps,
)
from qaoa_model_selection.simulation.noise_model import (
    audit_transpiled_gate_calibration,
    extract_calibration_snapshot,
    reconstruct_frozen_backend_and_noise_model,
    select_connected_prefix_subgraph,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    _aggregate_metric,
    compile_qaoa_circuit_for_backend,
    decode_bitstring_to_labels,
    evaluate_counts_metrics,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cp10_immutable_artifact_hashes_qpy_ordering_and_decoding() -> None:
    artifacts = load_and_verify_cp10_artifacts(repo_root=REPO_ROOT)
    assert artifacts.job_receipt["job_id"] == EXPECTED_CP10_JOB_ID
    assert artifacts.hardware_results["job_metadata"]["final_job_status"] == "DONE"
    assert artifacts.qpy_file_sha256 == EXPECTED_CP10_QPY_SHA256
    assert tuple(rec["circuit_id"] for rec in artifacts.manifest["circuits"]) == EXPECTED_CIRCUIT_ORDER
    assert len(artifacts.compiled_circuits) == 9

    # Verify measurement clbit mappings on each QPY circuit match manifest and decode cleanly.
    enc_map = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }
    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05

    for rec, qc in zip(artifacts.manifest["circuits"], artifacts.compiled_circuits):
        enc = enc_map[rec["encoding_name"]]
        mapping = extract_clbit_to_physical_qubit(qc)
        assert mapping == {int(k): int(v) for k, v in rec["clbit_to_physical_qubit"].items()}

        # Verify ideal statevector equivalence directly on the QPY circuit (no re-transpile).
        snap = json.loads((REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL).read_text(encoding="utf-8"))
        qpy_art = build_transpiled_artifact_from_qpy(qc, rec, snap)
        logical_art = build_qaoa_circuit(
            enc,
            raw_costs,
            gamma_s,
            rec["parameters"]["circuit_gammas"],
            rec["parameters"]["circuit_betas"],
            trotter_steps=1,
        )
        sv_ref = evaluate_qaoa_statevector(logical_art)
        eq = validate_compiled_circuit_equivalence(qpy_art, enc, sv_ref, num_windows=2, atol=1e-10)
        assert eq["passed"] is True

        bs_dist = exact_full_bitstring_ideal_distribution(qpy_art, enc, num_windows=2)
        assert math.isclose(sum(bs_dist.values()), 1.0, abs_tol=1e-10)
        for bs in bs_dist:
            decoded = decode_bitstring_to_labels(bs, enc, num_windows=2)
            assert decoded is not None


def test_cp10_artifact_tamper_detection_raises(tmp_path: Path) -> None:
    # Copy required files to tmp_path and tamper with manifest hash & job receipt.
    for rel in (
        EXPECTED_CP10_MANIFEST_REL,
        EXPECTED_CP10_QPY_REL,
        EXPECTED_CP10_HW_RESULTS_REL,
        EXPECTED_CP10_RECEIPT_REL,
    ):
        src = REPO_ROOT / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())

    receipt_p = tmp_path / EXPECTED_CP10_RECEIPT_REL
    bad_receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
    bad_receipt["job_id"] = "tampered_job_id"
    receipt_p.write_text(json.dumps(bad_receipt), encoding="utf-8")

    with pytest.raises(ValueError, match="Receipt job_id"):
        load_and_verify_cp10_artifacts(repo_root=tmp_path)

    # Restore receipt and reverse QPY circuit order.
    receipt_p.write_bytes((REPO_ROOT / EXPECTED_CP10_RECEIPT_REL).read_bytes())
    qpy_p = tmp_path / EXPECTED_CP10_QPY_REL
    with qpy_p.open("rb") as f:
        circs = list(qpy.load(f))
    with qpy_p.open("wb") as f:
        qpy.dump(list(reversed(circs)), f)

    with pytest.raises(ValueError, match="QPY SHA-256"):
        load_and_verify_cp10_artifacts(repo_root=tmp_path)


def test_dec19_noise_model_hash_and_calibration_coverage_audit() -> None:
    _, bundle, snapshot, noise_sha = reconstruct_frozen_backend_and_noise_model(
        REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL,
        manifest_path=None,
        simulation_method="density_matrix",
    )
    assert snapshot["snapshot_sha256"] == EXPECTED_CP10_SNAPSHOT_SHA256
    assert noise_sha == EXPECTED_CP10_NOISE_MODEL_SHA256
    assert bundle.inspection["is_ideal"] is False
    assert bundle.inspection["has_thermal_relaxation"] is True

    gaps = summarize_snapshot_calibration_gaps(snapshot)
    assert gaps["num_qubits"] == 156
    assert gaps["qubit_missing_field_counts"]["t2_seconds"] == 1
    assert gaps["total_gate_error_missing"] == 780
    assert gaps["total_gate_duration_missing"] == 156

    with (REPO_ROOT / EXPECTED_CP10_QPY_REL).open("rb") as f:
        circs = qpy.load(f)
    for qc in circs:
        audit = audit_transpiled_gate_calibration(qc, snapshot)
        assert audit["all_used_instructions_covered"] is True
        assert audit["uncalibrated_instructions"] == []
        assert audit["qubits_missing_relaxation_or_readout"] == []


def test_missing_calibration_fields_on_active_circuit_raise_clear_error() -> None:
    snap = json.loads((REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL).read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ROOT / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    with (REPO_ROOT / EXPECTED_CP10_QPY_REL).open("rb") as f:
        qc_bin0 = qpy.load(f)[6]  # binary_grover_p0 uses physical qubits 140..145

    bad_snap = copy.deepcopy(snap)
    bad_snap["qubits"][140]["t2_seconds"] = None
    with pytest.raises(RuntimeError, match="uncalibrated operations or qubits"):
        build_transpiled_artifact_from_qpy(qc_bin0, manifest["circuits"][6], bad_snap)


def test_three_way_tvd_invalid_accounting_conditional_cost_wilson_and_bootstrap() -> None:
    enc = BinaryGroverEncoding()
    # In binary encoding: A=000, B=001, C=010, D=011, E=100; invalid: 101, 110, 111.
    # For 2 windows (W2|W1): (B,D) -> '011001', (B,E) -> '100001'; invalid e.g. '101000', '110000'.
    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05
    ex_ref = solve_exhaustive(
        raw_costs, switching_penalty=gamma_s, candidate_labels=ds.cost_result.candidate_labels
    )
    assert ex_ref.best_labels == ("B", "D")
    assert ex_ref.second_best_labels == ("B", "E")

    ideal_feasible = {seq: 0.0 for seq in [("A", "A")]}
    all_seqs = [(a, b) for a in enc.candidate_labels for b in enc.candidate_labels]
    ideal_feasible = {seq: 0.0 for seq in all_seqs}
    ideal_feasible[("B", "D")] = 0.5
    ideal_feasible[("B", "E")] = 0.5
    ideal_bs = {"011001": 0.5, "100001": 0.5}

    counts_a = {"011001": 40, "100001": 30, "101000": 30}  # 100 shots, 30% invalid
    counts_b = {"011001": 40, "100001": 30, "110000": 30}  # same invalid mass, DIFFERENT invalid bitstring!

    probs_a = {k: v / 100.0 for k, v in counts_a.items()}
    probs_b = {k: v / 100.0 for k, v in counts_b.items()}

    # Full-bitstring TVD distinguishes counts_a vs counts_b (0.30), while partitioned TVD sees 0.0.
    assert math.isclose(compute_full_bitstring_tvd(probs_a, probs_b), 0.30, abs_tol=1e-12)
    m_a = evaluate_counts_metrics(
        counts_a,
        enc,
        raw_costs,
        gamma_s,
        ideal_feasible,
        ("B", "D"),
        ("B", "E"),
        ex_ref.min_cost,
    )
    m_b = evaluate_counts_metrics(
        counts_b,
        enc,
        raw_costs,
        gamma_s,
        ideal_feasible,
        ("B", "D"),
        ("B", "E"),
        ex_ref.min_cost,
    )
    assert math.isclose(m_a["feasible_probability"], 0.70, abs_tol=1e-12)
    assert math.isclose(m_a["invalid_probability"], 0.30, abs_tol=1e-12)
    assert math.isclose(
        compute_partitioned_tvd(
            m_a["empirical_unconditional_probabilities"],
            m_a["invalid_probability"],
            m_b["empirical_unconditional_probabilities"],
            m_b["invalid_probability"],
        ),
        0.0,
        abs_tol=1e-12,
    )
    # Conditional expected cost: (40/70)*C(B,D) + (30/70)*C(B,E)
    expected_cond_cost = (40.0 * ex_ref.min_cost + 30.0 * ex_ref.runner_up_cost) / 70.0
    assert math.isclose(m_a["conditional_expected_cost"], expected_cond_cost, abs_tol=1e-12)
    assert math.isclose(
        compute_conditional_feasible_tvd(
            m_a["empirical_conditional_probabilities"], m_b["empirical_conditional_probabilities"]
        ),
        0.0,
        abs_tol=1e-12,
    )

    lo, hi, se = _binomial_wilson_95(0.70, 100)
    assert 0.0 <= lo < 0.70 < hi <= 1.0
    assert math.isclose(se, math.sqrt(0.70 * 0.30 / 100.0), abs_tol=1e-12)

    ideal_str = {"|".join(k): v for k, v in ideal_feasible.items()}
    boot1 = bootstrap_qpu_distribution_uncertainty(
        hw_counts=counts_a,
        ideal_bitstring_probs=ideal_bs,
        ideal_feasible_dist_str=ideal_str,
        aer_pooled_bitstring_probs=probs_b,
        aer_pooled_cond_probs=m_b["empirical_conditional_probabilities"],
        encoding=enc,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        classical_min_cost=ex_ref.min_cost,
        optimal_key="B|D",
        runner_up_key="B|E",
        n_resamples=200,
        seed=12345,
    )
    boot2 = bootstrap_qpu_distribution_uncertainty(
        hw_counts=counts_a,
        ideal_bitstring_probs=ideal_bs,
        ideal_feasible_dist_str=ideal_str,
        aer_pooled_bitstring_probs=probs_b,
        aer_pooled_cond_probs=m_b["empirical_conditional_probabilities"],
        encoding=enc,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        classical_min_cost=ex_ref.min_cost,
        optimal_key="B|D",
        runner_up_key="B|E",
        n_resamples=200,
        seed=12345,
    )
    assert boot1 == boot2
    assert boot1["tvd_full_bitstring_aer_vs_qpu"]["bootstrap_se"] >= 0.0


def test_deterministic_matched_aer_simulation_and_hardware_immutability() -> None:
    # Deterministic repetition reproducibility check using the real Dec-19 frozen simulator on binary_grover_p0.
    _, bundle, snap, noise_sha = reconstruct_frozen_backend_and_noise_model(
        REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL,
        simulation_method="density_matrix",
    )
    assert noise_sha == EXPECTED_CP10_NOISE_MODEL_SHA256

    hw_before = hashlib.sha256((REPO_ROOT / EXPECTED_CP10_HW_RESULTS_REL).read_bytes()).hexdigest()
    rec_before = hashlib.sha256((REPO_ROOT / EXPECTED_CP10_RECEIPT_REL).read_bytes()).hexdigest()

    with (REPO_ROOT / EXPECTED_CP10_QPY_REL).open("rb") as f:
        qc_bin0 = qpy.load(f)[6]

    sim = bundle.simulator
    r1 = sim.run(qc_bin0, shots=256, seed_simulator=2000).result()
    r2 = sim.run(qc_bin0, shots=256, seed_simulator=2000).result()
    assert r1.get_counts() == r2.get_counts()
    md = r1.results[0].metadata
    assert bool(md["remapped_qubits"]) is True
    assert int(md["num_qubits"]) == 6

    agg = _aggregate_metric([0.8, 0.85, 0.82])
    assert agg["n_valid"] == 3
    assert math.isclose(agg["mean"], (0.8 + 0.85 + 0.82) / 3.0, abs_tol=1e-12)
    assert agg["ci95_low"] < agg["mean"] < agg["ci95_high"]

    hw_after = hashlib.sha256((REPO_ROOT / EXPECTED_CP10_HW_RESULTS_REL).read_bytes()).hexdigest()
    rec_after = hashlib.sha256((REPO_ROOT / EXPECTED_CP10_RECEIPT_REL).read_bytes()).hexdigest()
    assert hw_before == hw_after
    assert rec_before == rec_after
