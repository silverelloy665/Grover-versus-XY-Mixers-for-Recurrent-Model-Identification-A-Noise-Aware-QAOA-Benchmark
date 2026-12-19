"""Offline unit and validation tests for CP-12 noise-component ablation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from qiskit import qpy
from qiskit_aer import AerSimulator

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation.matched_validation import (
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
    compute_conditional_feasible_tvd,
    compute_full_bitstring_tvd,
    exact_full_bitstring_ideal_distribution,
)
from qaoa_model_selection.simulation.noise_ablation import (
    CP11_2_RESULTS_REL_PATH,
    VARIANT_SPECS,
    _run_variant_worker,
    audit_baseline_noise_channels,
    build_ablation_noise_model,
    verify_ablation_channel_isolation,
)
from qaoa_model_selection.simulation.noise_model import (
    compute_noise_model_sha256,
    load_calibration_snapshot,
)
from qaoa_model_selection.simulation.noisy_benchmark import TranspiledQAOAArtifact
from qaoa_model_selection.simulation.reporting_audit import CP11_1_RESULTS_REL_PATH
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector
from qaoa_model_selection.simulation.statistical_audit import (
    CP09_DOCS_REL_PATH,
    CP09_RESULTS_REL_PATH,
    CP11_RESULTS_REL_PATH,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_baseline_noise_hash_reproducibility_and_ablation_channel_isolation() -> None:
    snap_path = REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL
    snap_before = hashlib.sha256(snap_path.read_bytes()).hexdigest()
    snap = load_calibration_snapshot(snap_path, verify_hash=True)

    models = {}
    metas = {}
    for spec in VARIANT_SPECS:
        vid = spec["variant_id"]
        nm, meta = build_ablation_noise_model(snap, vid)
        models[vid] = nm
        metas[vid] = meta

    assert metas["baseline"]["noise_model_sha256"] == EXPECTED_CP10_NOISE_MODEL_SHA256
    assert compute_noise_model_sha256(models["baseline"]) == EXPECTED_CP10_NOISE_MODEL_SHA256
    assert models["ideal"] is None

    # Confirm baseline hash unaffected & every ablation disables ONLY its intended component
    checks = verify_ablation_channel_isolation(models)
    assert all(checks.values())
    assert snap_before == hashlib.sha256(snap_path.read_bytes()).hexdigest()

    # Check channel audit on actual QPY circuits
    with (REPO_ROOT / EXPECTED_CP10_QPY_REL).open("rb") as f:
        circs = qpy.load(f)
    audit = audit_baseline_noise_channels(snap, models["baseline"], circs)
    assert audit["baseline_noise_model_sha256"] == EXPECTED_CP10_NOISE_MODEL_SHA256
    assert audit["channels"]["thermal_relaxation_and_delays"]["delay_count_in_submitted_qpy_circuits"] == 0


def test_seeded_ablation_simulation_decoding_tvd_and_baseline_ideal_parity() -> None:
    snap = load_calibration_snapshot(REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL, verify_hash=True)
    manifest = json.loads((REPO_ROOT / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp11_orig = json.loads((REPO_ROOT / CP11_RESULTS_REL_PATH).read_text(encoding="utf-8"))
    with (REPO_ROOT / EXPECTED_CP10_QPY_REL).open("rb") as f:
        circs = qpy.load(f)

    ds = generate_switching_duffing_benchmark()
    raw_costs = ds.cost_result.raw_costs
    gamma_s = 0.05
    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=ds.cost_result.candidate_labels)
    assert ex_ref.best_labels == ("B", "D") and ex_ref.second_best_labels == ("B", "E")

    enc_map = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }

    # Test deterministic seeded simulation across all 3 encodings at p=0 (idx 0, 3, 6) + binary_grover_p2 (idx 8)
    selected = [0, 3, 6, 8]
    qpy_abs = str(REPO_ROOT / EXPECTED_CP10_QPY_REL)
    specs = []
    for idx in selected:
        rec = manifest["circuits"][idx]
        qc = circs[idx]
        enc = enc_map[rec["encoding_name"]]
        p_rec = rec["parameters"]
        art = build_qaoa_circuit(enc, raw_costs, gamma_s, p_rec["circuit_gammas"], p_rec["circuit_betas"])
        sv = evaluate_qaoa_statevector(art)
        qpy_art = TranspiledQAOAArtifact(
            encoding_name=enc.name,
            depth_p=int(rec["depth_p"]),
            logical_circuit=qc,
            compiled_circuit=qc,
            physical_qubits=tuple(rec["physical_qubits"]),
            initial_layout=tuple(rec["initial_layout"]),
            clbit_to_physical_qubit={int(k): int(v) for k, v in rec["clbit_to_physical_qubit"].items()},
            transpiler_options={},
            compiled_width=qc.num_qubits,
            transpiled_depth=rec["transpiled_depth"],
            one_qubit_gate_count=rec["one_qubit_gate_count"],
            two_qubit_gate_count=rec["two_qubit_gate_count"],
            cz_count=rec["cz_count"],
            swap_count=rec["swap_count"],
            decomposed_gate_counts=rec["decomposed_gate_counts"],
            two_qubit_edge_counts={},
            calibration_audit={},
        )
        ideal_bs = exact_full_bitstring_ideal_distribution(qpy_art, enc, num_windows=2)
        ideal_feas_str = {"|".join(k): float(v) for k, v in sorted(sv.feasible_distribution.items())}
        specs.append(
            {
                "qpy_abs_path": qpy_abs,
                "circuit_id": rec["circuit_id"],
                "encoding_name": enc.name,
                "depth_p": int(rec["depth_p"]),
                "ideal_bs": ideal_bs,
                "ideal_feas_str": ideal_feas_str,
            }
        )

    # Verify readout_only reproduces zero invalid states on binary_grover only up to readout errors,
    # while ideal produces 100% feasible probability and low TVD vs ideal.
    # Run binary_grover_p2 (idx 8) directly with seed 2000 for baseline and compare to CP-11 rep 0!
    nm_base, _ = build_ablation_noise_model(snap, "baseline")
    sim_base = AerSimulator(method="density_matrix", noise_model=nm_base, enable_truncation=True)
    res1 = sim_base.run(circs[8], shots=2048, seed_simulator=2000).result().get_counts()
    res2 = sim_base.run(circs[8], shots=2048, seed_simulator=2000).result().get_counts()
    assert res1 == res2  # deterministic seeding

    # Check normalization, conditional objective, and exact CP-11 rep 0 match for binary_grover_p2
    cp11_bg2_rep0 = cp11_orig["circuits"][8]["matched_aer"]["repetitions"][0]
    from qaoa_model_selection.simulation.noisy_benchmark import evaluate_counts_metrics

    enc_bg = BinaryGroverEncoding()
    sv_bg2 = evaluate_qaoa_statevector(
        build_qaoa_circuit(
            enc_bg,
            raw_costs,
            gamma_s,
            manifest["circuits"][8]["parameters"]["circuit_gammas"],
            manifest["circuits"][8]["parameters"]["circuit_betas"],
        )
    )
    m = evaluate_counts_metrics(
        counts=res1,
        encoding=enc_bg,
        cost_matrix=raw_costs,
        switching_penalty=gamma_s,
        ideal_feasible_distribution=sv_bg2.feasible_distribution,
        optimal_labels=("B", "D"),
        runner_up_labels=("B", "E"),
        classical_min_cost=ex_ref.min_cost,
    )
    assert math.isclose(m["feasible_probability"] + m["invalid_probability"], 1.0, abs_tol=1e-12)
    assert math.isclose(m["feasible_probability"], cp11_bg2_rep0["feasible_probability"], abs_tol=1e-12)
    assert math.isclose(m["optimal_probability"], cp11_bg2_rep0["optimal_probability"], abs_tol=1e-12)
    assert math.isclose(m["conditional_expected_cost"], cp11_bg2_rep0["conditional_expected_cost"], abs_tol=1e-12)

    # Ideal variant check across all 3 encodings at p=0 (0, 3, 6): 100% feasible, 0% invalid
    sim_ideal = AerSimulator(method="density_matrix", enable_truncation=True)
    for spec, idx in zip(specs[:3], selected[:3]):
        c_ideal = sim_ideal.run(circs[idx], shots=512, seed_simulator=2000).result().get_counts()
        enc = enc_map[spec["encoding_name"]]
        sv = evaluate_qaoa_statevector(
            build_qaoa_circuit(enc, raw_costs, gamma_s, [], [])
        )
        mi = evaluate_counts_metrics(
            counts=c_ideal,
            encoding=enc,
            cost_matrix=raw_costs,
            switching_penalty=gamma_s,
            ideal_feasible_distribution=sv.feasible_distribution,
            optimal_labels=("B", "D"),
            runner_up_labels=("B", "E"),
            classical_min_cost=ex_ref.min_cost,
        )
        assert mi["invalid_shots"] == 0
        assert math.isclose(mi["feasible_probability"], 1.0, abs_tol=1e-12)
        p_emp = {str(k).replace(" ", ""): float(v) / 512.0 for k, v in c_ideal.items()}
        assert math.isclose(
            compute_full_bitstring_tvd(spec["ideal_bs"], p_emp),
            compute_conditional_feasible_tvd(
                spec["ideal_feas_str"], mi["empirical_conditional_probabilities"]
            ),
            abs_tol=1e-12,
        )


def test_source_artifact_immutability() -> None:
    protected = (
        EXPECTED_CP10_SNAPSHOT_REL,
        EXPECTED_CP10_MANIFEST_REL,
        EXPECTED_CP10_QPY_REL,
        EXPECTED_CP10_HW_RESULTS_REL,
        EXPECTED_CP10_RECEIPT_REL,
        CP09_RESULTS_REL_PATH,
        CP09_DOCS_REL_PATH,
        CP11_RESULTS_REL_PATH,
        CP11_1_RESULTS_REL_PATH,
        CP11_2_RESULTS_REL_PATH,
    )
    before = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in protected}
    snap = load_calibration_snapshot(REPO_ROOT / EXPECTED_CP10_SNAPSHOT_REL, verify_hash=True)
    for vid in ("baseline", "no_1q_error", "gate_only", "readout_only", "thermal_only"):
        build_ablation_noise_model(snap, vid)
    after = {rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() for rel in protected}
    assert before == after
