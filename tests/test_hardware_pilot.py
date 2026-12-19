"""Offline unit tests for CP-10 QPU preflight, approval gating, and hardware analysis."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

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
from qaoa_model_selection.simulation.hardware_pilot import (
    DEFAULT_PILOT_SHOTS,
    PREFERRED_PHYSICAL_SUBGRAPH_10Q,
    analyze_hardware_results,
    audit_candidate_layouts_from_snapshot,
    build_sampler_v2_options,
    compare_calibration_snapshots,
    compute_circuit_sha256,
    compute_preflight_manifest_sha256,
    estimate_circuit_duration_seconds,
    evaluate_10q_layout_calibration,
    load_and_verify_cp07_parameters,
    select_or_validate_physical_subgraph,
    validate_execution_approval,
)
from qaoa_model_selection.simulation.noise_model import (
    extract_calibration_snapshot,
    load_calibration_snapshot,
    select_connected_prefix_subgraph,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    compile_qaoa_circuit_for_backend,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_manifest_and_circuits() -> tuple[dict, list[QuantumCircuit]]:
    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05
    ex_ref = solve_exhaustive(
        raw_costs, switching_penalty=gamma_s, candidate_labels=ds.cost_result.candidate_labels
    )
    param_map, _ = load_and_verify_cp07_parameters(repo_root=REPO_ROOT)

    edges = [[i, i + 1] for i in range(11)] + [[i + 1, i] for i in range(11)]
    backend = GenericBackendV2(
        num_qubits=12,
        coupling_map=CouplingMap(edges),
        basis_gates=["cz", "id", "rz", "sx", "x"],
        seed=42,
    )
    snap = extract_calibration_snapshot(backend)
    prefix = select_connected_prefix_subgraph(
        snap, max_qubits=10, start_qubit=0, require_calibrated_qubits=False
    )

    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    circuits: list[QuantumCircuit] = []
    records: list[dict] = []
    for enc in encodings:
        for p_depth in (0, 1, 2):
            p_rec = param_map[(enc.name, p_depth)]
            art = build_qaoa_circuit(
                enc, raw_costs, gamma_s, p_rec["circuit_gammas"], p_rec["circuit_betas"]
            )
            sv_ref = evaluate_qaoa_statevector(art)
            comp = compile_qaoa_circuit_for_backend(
                art, backend=backend, physical_qubits_prefix=prefix, snapshot=snap
            )
            eq = validate_compiled_circuit_equivalence(comp, enc, sv_ref, num_windows=2)
            c_hash = compute_circuit_sha256(comp.compiled_circuit)
            circuits.append(comp.compiled_circuit)
            records.append(
                {
                    "pub_index": len(records),
                    "circuit_id": f"{enc.name}_p{p_depth}",
                    "encoding_name": enc.name,
                    "depth_p": p_depth,
                    "parameters": p_rec,
                    "noiseless_equivalence_gate": eq,
                    "compiled_circuit_sha256": c_hash,
                }
            )

    manifest = {
        "schema_version": "1.0.0",
        "backend": {"backend_name": "ibm_fez", "backend_version": "1.3.37"},
        "calibration_snapshot": {
            "snapshot_file": "configs/backend_snapshots/fake.json",
            "snapshot_sha256": snap["snapshot_sha256"],
            "retrieval_timestamp_utc": snap["retrieval_timestamp_utc"],
            "calibration_last_update_utc": snap["calibration_last_update_utc"],
        },
        "physical_layout": {"ordered_10q_prefix": list(prefix)},
        "problem": {
            "true_regime_labels": list(ds.true_regime_labels),
            "candidate_labels": list(ds.cost_result.candidate_labels),
            "switching_penalty": gamma_s,
            "raw_cost_matrix": raw_costs.tolist(),
            "classical_optimum_labels": list(ex_ref.best_labels),
            "classical_min_cost": float(ex_ref.min_cost),
            "classical_runner_up_labels": list(ex_ref.second_best_labels),
            "classical_runner_up_cost": float(ex_ref.runner_up_cost),
            "classical_optimality_gap": float(ex_ref.optimality_gap),
        },
        "submission_plan": {
            "shots_per_circuit": DEFAULT_PILOT_SHOTS,
            "num_circuits": 9,
            "total_shots": 9 * DEFAULT_PILOT_SHOTS,
            "sampler_options": build_sampler_v2_options(DEFAULT_PILOT_SHOTS),
        },
        "circuits": records,
    }
    manifest["manifest_sha256"] = compute_preflight_manifest_sha256(manifest)
    return manifest, circuits


def test_preflight_manifest_hash_and_qpy_circuit_identity(tmp_path: Path) -> None:
    manifest, circuits = _make_fake_manifest_and_circuits()
    assert len(circuits) == 9
    assert manifest["manifest_sha256"] == compute_preflight_manifest_sha256(manifest)

    qpy_file = tmp_path / "circuits.qpy"
    with qpy_file.open("wb") as f:
        qpy.dump(circuits, f)
    with qpy_file.open("rb") as f:
        reloaded = qpy.load(f)

    for qc_orig, qc_load, rec in zip(circuits, reloaded, manifest["circuits"]):
        assert compute_circuit_sha256(qc_orig) == rec["compiled_circuit_sha256"]
        assert compute_circuit_sha256(qc_load) == rec["compiled_circuit_sha256"]


def test_execution_approval_gate_enforces_strict_checks() -> None:
    manifest, circuits = _make_fake_manifest_and_circuits()
    valid_hash = manifest["manifest_sha256"]

    # Passes when everything matches explicitly.
    validate_execution_approval(
        manifest,
        circuits,
        approved=True,
        approved_manifest_hash=valid_hash,
        expected_shots=DEFAULT_PILOT_SHOTS,
        expected_backend_name="ibm_fez",
    )

    # Reject missing approval.
    with pytest.raises(PermissionError, match="Explicit QPU submission approval"):
        validate_execution_approval(
            manifest, circuits, approved=False, approved_manifest_hash=valid_hash
        )

    # Reject mismatched hash.
    with pytest.raises(PermissionError, match="Manifest hash mismatch"):
        validate_execution_approval(
            manifest, circuits, approved=True, approved_manifest_hash="0" * 64
        )

    # Reject tampered shot count.
    with pytest.raises(ValueError, match="Shot count mismatch"):
        validate_execution_approval(
            manifest,
            circuits,
            approved=True,
            approved_manifest_hash=valid_hash,
            expected_shots=4096,
        )

    # Reject different backend.
    with pytest.raises(ValueError, match="Backend mismatch"):
        validate_execution_approval(
            manifest,
            circuits,
            approved=True,
            approved_manifest_hash=valid_hash,
            expected_backend_name="ibm_torino",
        )

    # Reject modified circuit after preflight.
    tampered_circuits = list(circuits)
    mod_qc = tampered_circuits[0].copy()
    mod_qc.x(0)
    tampered_circuits[0] = mod_qc
    with pytest.raises(ValueError, match="modified after preflight"):
        validate_execution_approval(
            manifest,
            tampered_circuits,
            approved=True,
            approved_manifest_hash=valid_hash,
        )

    # Reject already-submitted manifest.
    already_submitted = copy.deepcopy(manifest)
    already_submitted["submission_plan"]["submitted"] = True
    already_submitted["manifest_sha256"] = compute_preflight_manifest_sha256(already_submitted)
    with pytest.raises(ValueError, match="already been submitted"):
        validate_execution_approval(
            already_submitted,
            circuits,
            approved=True,
            approved_manifest_hash=already_submitted["manifest_sha256"],
        )

    # Reject unvalidated circuit.
    failed_manifest = copy.deepcopy(manifest)
    failed_manifest["circuits"][0]["noiseless_equivalence_gate"]["passed"] = False
    failed_manifest["manifest_sha256"] = compute_preflight_manifest_sha256(failed_manifest)
    with pytest.raises(ValueError, match="failed noiseless equivalence gate"):
        validate_execution_approval(
            failed_manifest,
            circuits,
            approved=True,
            approved_manifest_hash=failed_manifest["manifest_sha256"],
        )


def test_layout_validation_fallback_and_duration_estimation() -> None:
    snap_path = REPO_ROOT / "configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json"
    if not snap_path.exists():
        pytest.skip("CP-08 snapshot not found.")
    cp08 = load_calibration_snapshot(snap_path, verify_hash=True)

    # Unmodified CP-08 snapshot should retain CP-09's 10Q prefix.
    retained, reason = select_or_validate_physical_subgraph(cp08)
    assert retained == PREFERRED_PHYSICAL_SUBGRAPH_10Q
    assert reason == "retained_cp09_connected_prefix"

    # Degrade qubit 3 (in the prefix): should trigger deterministic reselection.
    degraded = copy.deepcopy(cp08)
    degraded["qubits"][3]["readout_error"] = 0.45
    reselected, reason2 = select_or_validate_physical_subgraph(degraded)
    assert reason2.startswith("reselected")
    assert len(reselected) == 10 and len(set(reselected)) == 10
    assert 3 not in reselected

    comp = compare_calibration_snapshots(cp08, degraded)
    assert comp["device_wide_medians"]["cp08_t1_seconds"] is not None

    qc = QuantumCircuit(2, 2)
    qc.sx(0)
    qc.cz(0, 1)
    qc.rz(0.5, 0)
    qc.measure([0, 1], [0, 1])
    est_dur = estimate_circuit_duration_seconds(qc, cp08)
    assert est_dur is not None and est_dur > 0.0


def test_offline_hardware_results_analysis_and_serialization(tmp_path: Path) -> None:
    manifest, _ = _make_fake_manifest_and_circuits()
    counts_by_id: dict[str, dict[str, int]] = {}
    # Synthesize deterministic 2048-shot counts matching encoding widths.
    for rec in manifest["circuits"]:
        cid = rec["circuit_id"]
        enc_name = rec["encoding_name"]
        if enc_name == "one_hot":
            # w0=B (01000, bits 0..4), w1=D (00010, bits 5..9) => "0001001000"
            # w0=B (01000), w1=E (00001) => "0000101000"
            counts_by_id[cid] = {"0001001000": 1024, "0000101000": 512, "1111111111": 512}
        elif enc_name == "domain_wall":
            # w0=B (1000), w1=D (1110) => "11101000"
            # w0=B (1000), w1=E (1111) => "11111000"
            counts_by_id[cid] = {"11101000": 1024, "11111000": 512, "01010101": 512}
        else:
            # w0=B (001), w1=D (011) => "011001"
            # w0=B (001), w1=E (100) => "100001"
            counts_by_id[cid] = {"011001": 1024, "100001": 512, "111111": 512}

    job_meta = {
        "job_id": "offline-test-job",
        "backend_name": "ibm_fez",
        "shots_per_circuit": 2048,
        "num_pubs": 9,
        "total_shots": 18432,
        "final_job_status": "DONE",
        "qpu_usage_metrics": {},
    }
    analysis = analyze_hardware_results(
        manifest, counts_by_id, job_metadata=job_meta, repo_root=REPO_ROOT
    )
    out_file = tmp_path / "hw_analysis.json"
    out_file.write_text(json.dumps(analysis, indent=2, allow_nan=False), encoding="utf-8")
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(reloaded["circuits"]) == 9

    c_min = float(manifest["problem"]["classical_min_cost"])
    c_run = float(manifest["problem"]["classical_runner_up_cost"])
    expected_cond_cost = (2.0 / 3.0) * c_min + (1.0 / 3.0) * c_run

    for rec in reloaded["circuits"]:
        m = rec["metrics"]
        assert m["total_shots"] == 2048
        assert math.isclose(m["feasible_probability"], 0.75)
        assert math.isclose(m["invalid_probability"], 0.25)
        assert math.isclose(m["optimal_probability"], 0.5)
        assert math.isclose(m["runner_up_probability"], 0.25)
        assert math.isclose(m["conditional_expected_cost"], expected_cond_cost, rel_tol=1e-12)
        assert rec["comparison_vs_cp09_frozen_aer"] is not None


def test_cli_approve_flag_defaults_false() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    from experiments.cp10_qpu_hardware_pilot import build_arg_parser

    parser = build_arg_parser()
    ns = parser.parse_args(["execute", "--manifest-hash", "abc123"])
    assert ns.approve is False


def test_offline_layout_calibration_audit_finds_cleaner_subgraph() -> None:
    snap_path = (
        REPO_ROOT / "configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json"
    )
    if not snap_path.exists():
        pytest.skip("CP-10.2 snapshot not found.")
    snap = load_calibration_snapshot(snap_path, verify_hash=True)
    audit = audit_candidate_layouts_from_snapshot(snap, top_k=5)
    existing = audit["existing_layout"]
    best = audit["best_candidate"]

    assert existing["missing_calibration_values"] == 0
    assert best["missing_calibration_values"] == 0
    assert best["composite_error_score"] < existing["composite_error_score"]
    assert best["full_10"]["max_readout_error"] < existing["full_10"]["max_readout_error"]
    assert best["full_10"]["max_cz_error"] < existing["full_10"]["max_cz_error"]
    ev_check = evaluate_10q_layout_calibration(snap, best["layout"], label="check")
    assert math.isclose(ev_check["composite_error_score"], best["composite_error_score"])
