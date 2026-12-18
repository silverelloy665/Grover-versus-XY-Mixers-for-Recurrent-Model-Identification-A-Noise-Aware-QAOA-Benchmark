"""CP-09 noisy finite-shot QAOA benchmark using the frozen CP-08 IBM calibration."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
from qiskit_aer import AerSimulator

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    optimize_qaoa_parameters,
    solve_exhaustive,
)
from qaoa_model_selection.simulation.noise_model import (
    reconstruct_frozen_backend_and_noise_model,
    select_connected_prefix_subgraph,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    DEFAULT_SEED_SCHEDULE,
    compile_qaoa_circuit_for_backend,
    compute_ideal_vs_noisy_paired_comparison,
    run_finite_shot_repetitions,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

SNAPSHOT_REL_PATH = "configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json"
MANIFEST_REL_PATH = "configs/backend_snapshots/ibm_fez_noise_manifest_20261218T061346Z.json"
EXPECTED_SNAPSHOT_SHA256 = "e7396ed44fa11547bc3ed06cb4c621409daf2af4ac2d228a3f6b6599055c394d"
EXPECTED_MANIFEST_SHA256 = "e21934224ce11111e1aff09b5bf43b47c9437aa87541240c977e1983f160ec9f"

SHOTS_PER_RUN = 8192
SEED_SCHEDULE: tuple[int, ...] = DEFAULT_SEED_SCHEDULE
TRANSPILER_OPT_LEVEL = 1
TRANSPILER_SEED = 42


def _collect_software_versions() -> dict[str, str]:
    packages = (
        "qiskit",
        "qiskit-aer",
        "qiskit-ibm-runtime",
        "numpy",
        "scipy",
        "matplotlib",
        "pytest",
    )
    versions = {"python": platform.python_version()}
    for pkg in packages:
        versions[pkg] = importlib_metadata.version(pkg)
    return versions


def run_cp09_benchmark(
    *,
    repo_root: Path | None = None,
    shots: int = SHOTS_PER_RUN,
    seed_schedule: tuple[int, ...] = SEED_SCHEDULE,
) -> dict[str, Any]:
    """Execute the full CP-09 offline calibration-derived noisy QAOA benchmark."""
    root = repo_root or Path(__file__).resolve().parents[1]
    snapshot_path = root / SNAPSHOT_REL_PATH
    manifest_path = root / MANIFEST_REL_PATH

    # 1. Verify frozen hashes and reconstruct offline BackendV2 + Aer noise model.
    frozen_backend, bundle, snapshot, noise_model_sha256 = (
        reconstruct_frozen_backend_and_noise_model(
            snapshot_path,
            manifest_path=manifest_path,
            simulation_method="density_matrix",
        )
    )
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if snapshot["snapshot_sha256"] != EXPECTED_SNAPSHOT_SHA256:
        raise RuntimeError(
            f"Frozen snapshot SHA-256 mismatch: {snapshot['snapshot_sha256']} != {EXPECTED_SNAPSHOT_SHA256}"
        )
    if manifest_data["manifest_sha256"] != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(
            f"Frozen manifest SHA-256 mismatch: {manifest_data['manifest_sha256']} != {EXPECTED_MANIFEST_SHA256}"
        )

    # 2. Regenerate CP-01 problem & CP-02 exact classical reference.
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05

    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=labels)
    assert ex_ref.best_labels is not None and ex_ref.second_best_labels is not None
    optimal_labels = ex_ref.best_labels
    runner_up_labels = ex_ref.second_best_labels
    norm_info = compute_cost_normalization(raw_costs, switching_penalty=gamma_s)

    # 3. Reproduce CP-07 ideal COBYLA parameters deterministically (no noise-aware retuning).
    cp07_cfg = COBYLAOptimizerConfig(
        num_restarts=8,
        max_evaluations=250,
        rhobeg=0.5,
        tol=1e-4,
        seed=42,
        trotter_steps=1,
    )
    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())

    reproduced_parameters: dict[str, dict[int, dict[str, Any]]] = {}
    for enc in encodings:
        reproduced_parameters[enc.name] = {}
        # p=0 unoptimized uniform baseline
        art0 = build_qaoa_circuit(enc, raw_costs, gamma_s, [], [])
        sv0 = evaluate_qaoa_statevector(art0)
        reproduced_parameters[enc.name][0] = {
            "source": "unoptimized_uniform_initial_state",
            "best_restart_index": None,
            "normalized_gammas": [],
            "normalized_betas": [],
            "circuit_gammas": [],
            "circuit_betas": [],
            "ideal_expected_cost": float(sv0.expected_objective),
            "ideal_optimal_probability": float(sv0.optimal_assignment_probability),
            "ideal_statevector_result": sv0,
            "qaoa_artifact": art0,
        }
        for p_depth in (1, 2):
            summary = optimize_qaoa_parameters(
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                depth_p=p_depth,
                config=cp07_cfg,
            )
            best_restart = summary.restarts[summary.best_restart_index]
            art_best = build_qaoa_circuit(
                enc,
                raw_costs,
                gamma_s,
                best_restart.final_circuit_gammas,
                best_restart.final_circuit_betas,
                trotter_steps=cp07_cfg.trotter_steps,
            )
            sv_best = evaluate_qaoa_statevector(art_best)
            reproduced_parameters[enc.name][p_depth] = {
                "source": "reproduced_cp07_cobyla_seed42",
                "best_restart_index": int(summary.best_restart_index),
                "normalized_gammas": list(best_restart.final_normalized_gammas),
                "normalized_betas": list(best_restart.final_normalized_betas),
                "circuit_gammas": list(best_restart.final_circuit_gammas),
                "circuit_betas": list(best_restart.final_circuit_betas),
                "ideal_expected_cost": float(sv_best.expected_objective),
                "ideal_optimal_probability": float(sv_best.optimal_assignment_probability),
                "ideal_statevector_result": sv_best,
                "qaoa_artifact": art_best,
            }

    # Optional cross-check if CP-07 JSON exists locally.
    cp07_json_path = root / "results/cp07_ideal_optimization.json"
    cp07_cross_check: dict[str, Any] = {"cp07_local_json_present": cp07_json_path.exists()}
    if cp07_json_path.exists():
        cp07_saved = json.loads(cp07_json_path.read_text(encoding="utf-8"))
        max_angle_diff = 0.0
        for s_saved in cp07_saved["optimization_summaries"]:
            rec = reproduced_parameters[s_saved["encoding_name"]][s_saved["depth_p"]]
            r_saved = s_saved["restarts"][s_saved["best_restart_index"]]
            d_g = np.max(np.abs(np.array(rec["circuit_gammas"]) - np.array(r_saved["final_circuit_gammas"])))
            d_b = np.max(np.abs(np.array(rec["circuit_betas"]) - np.array(r_saved["final_circuit_betas"])))
            max_angle_diff = max(max_angle_diff, float(d_g), float(d_b))
        cp07_cross_check["verified_against_cp07_json"] = max_angle_diff < 1e-12
        cp07_cross_check["max_circuit_angle_diff"] = max_angle_diff

    # 4. Select deterministic 10-qubit connected-prefix physical subgraph from frozen topology.
    physical_subgraph_10q = select_connected_prefix_subgraph(
        snapshot, max_qubits=10, start_qubit=0, require_calibrated_qubits=True
    )
    physical_mappings = {
        enc.name: list(physical_subgraph_10q[: enc.qubits_per_window * 2])
        for enc in encodings
    }

    # 5. Compile once per (encoding, p) and run mandatory compiled-circuit correctness gate.
    ideal_finite_sim = AerSimulator(method="density_matrix")
    noisy_finite_sim = bundle.simulator

    benchmark_entries: list[dict[str, Any]] = []
    indexed_results: dict[tuple[str, int], dict[str, Any]] = {}

    for enc in encodings:
        for p_depth in (0, 1, 2):
            rec = reproduced_parameters[enc.name][p_depth]
            sv_ref = rec["ideal_statevector_result"]
            art = rec["qaoa_artifact"]

            compiled = compile_qaoa_circuit_for_backend(
                art,
                backend=frozen_backend,
                physical_qubits_prefix=physical_subgraph_10q,
                snapshot=snapshot,
                optimization_level=TRANSPILER_OPT_LEVEL,
                seed_transpiler=TRANSPILER_SEED,
            )
            gate_verification = validate_compiled_circuit_equivalence(
                compiled, encoding=enc, ideal_sv_result=sv_ref, num_windows=2, atol=1e-10
            )

            ideal_shot_run = run_finite_shot_repetitions(
                compiled,
                ideal_finite_sim,
                condition="ideal_finite_shot",
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                ideal_sv_result=sv_ref,
                optimal_labels=optimal_labels,
                runner_up_labels=runner_up_labels,
                shots=shots,
                seed_schedule=seed_schedule,
            )
            noisy_shot_run = run_finite_shot_repetitions(
                compiled,
                noisy_finite_sim,
                condition="noisy_frozen_ibm_fez",
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                ideal_sv_result=sv_ref,
                optimal_labels=optimal_labels,
                runner_up_labels=runner_up_labels,
                shots=shots,
                seed_schedule=seed_schedule,
            )
            paired = compute_ideal_vs_noisy_paired_comparison(ideal_shot_run, noisy_shot_run)

            entry = {
                "encoding_name": enc.name,
                "depth_p": p_depth,
                "parameters": {
                    "source": rec["source"],
                    "best_restart_index": rec["best_restart_index"],
                    "normalized_gammas": rec["normalized_gammas"],
                    "normalized_betas": rec["normalized_betas"],
                    "circuit_gammas": rec["circuit_gammas"],
                    "circuit_betas": rec["circuit_betas"],
                },
                "exact_ideal_statevector": {
                    "expected_cost": float(sv_ref.expected_objective),
                    "optimality_gap": float(sv_ref.expected_objective_gap),
                    "optimal_probability": float(sv_ref.optimal_assignment_probability),
                    "runner_up_probability": float(sv_ref.feasible_distribution[runner_up_labels]),
                    "feasible_probability": float(sv_ref.feasible_probability),
                    "invalid_probability": float(sv_ref.invalid_probability),
                },
                "transpiled_resources": compiled.summary_dict(),
                "compiled_circuit_validation_gate": gate_verification,
                "ideal_finite_shot": ideal_shot_run,
                "noisy_finite_shot": noisy_shot_run,
                "paired_ideal_vs_noisy": paired,
            }
            benchmark_entries.append(entry)
            indexed_results[(enc.name, p_depth)] = entry

    # 6. Structured statistical comparisons (p=1, p=2, OH vs DW, Binary vs OH/DW).
    comparisons: list[dict[str, Any]] = []
    for p_depth in (0, 1, 2):
        for enc_a, enc_b in (
            ("one_hot", "domain_wall"),
            ("binary_grover", "one_hot"),
            ("binary_grover", "domain_wall"),
        ):
            a_no = indexed_results[(enc_a, p_depth)]["noisy_finite_shot"]["aggregates"]
            b_no = indexed_results[(enc_b, p_depth)]["noisy_finite_shot"]["aggregates"]
            a_id = indexed_results[(enc_a, p_depth)]["ideal_finite_shot"]["aggregates"]
            b_id = indexed_results[(enc_b, p_depth)]["ideal_finite_shot"]["aggregates"]

            cost_diff_noisy = a_no["conditional_expected_cost"]["mean"] - b_no["conditional_expected_cost"]["mean"]
            cost_se_diff = float(np.hypot(
                a_no["conditional_expected_cost"]["sem"],
                b_no["conditional_expected_cost"]["sem"],
            ))
            opt_diff_noisy = a_no["optimal_probability"]["mean"] - b_no["optimal_probability"]["mean"]
            opt_se_diff = float(np.hypot(
                a_no["optimal_probability"]["sem"],
                b_no["optimal_probability"]["sem"],
            ))
            feas_diff_noisy = a_no["feasible_probability"]["mean"] - b_no["feasible_probability"]["mean"]

            comparisons.append(
                {
                    "comparison": f"{enc_a}_vs_{enc_b}",
                    "depth_p": p_depth,
                    "ideal_cond_cost_diff": float(
                        a_id["conditional_expected_cost"]["mean"]
                        - b_id["conditional_expected_cost"]["mean"]
                    ),
                    "noisy_cond_cost_diff": float(cost_diff_noisy),
                    "noisy_cond_cost_diff_se": cost_se_diff,
                    "noisy_optimal_prob_diff": float(opt_diff_noisy),
                    "noisy_optimal_prob_diff_se": opt_se_diff,
                    "noisy_feasible_prob_diff": float(feas_diff_noisy),
                }
            )

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": _collect_software_versions(),
        "frozen_calibration": {
            "snapshot_file": SNAPSHOT_REL_PATH,
            "snapshot_sha256": snapshot["snapshot_sha256"],
            "manifest_file": MANIFEST_REL_PATH,
            "manifest_sha256": manifest_data["manifest_sha256"],
            "retrieval_timestamp_utc": snapshot["retrieval_timestamp_utc"],
            "calibration_last_update_utc": snapshot["calibration_last_update_utc"],
            "reconstructed_noise_model_sha256": noise_model_sha256,
            "reconstruction_method": bundle.construction_method,
            "noise_model_inspection": bundle.inspection,
        },
        "problem": {
            "true_regimes": list(dataset.true_regime_labels),
            "candidate_labels": list(labels),
            "switching_penalty": gamma_s,
            "raw_cost_matrix": raw_costs.tolist(),
            "classical_optimum_labels": list(optimal_labels),
            "classical_min_cost": float(ex_ref.min_cost),
            "classical_runner_up_labels": list(runner_up_labels),
            "classical_runner_up_cost": float(ex_ref.runner_up_cost),
            "classical_optimality_gap": float(ex_ref.optimality_gap),
            "cost_normalization": {
                "c_min": float(norm_info.c_min),
                "c_max": float(norm_info.c_max),
                "cost_range": float(norm_info.cost_range),
            },
        },
        "cp07_parameter_source": {
            "optimizer": "COBYLA",
            "num_restarts": cp07_cfg.num_restarts,
            "max_evaluations": cp07_cfg.max_evaluations,
            "rhobeg": cp07_cfg.rhobeg,
            "tol": cp07_cfg.tol,
            "seed": cp07_cfg.seed,
            "trotter_steps": cp07_cfg.trotter_steps,
            "cross_check": cp07_cross_check,
        },
        "physical_subgraph": {
            "selection_algorithm": (
                "Deterministic BFS from qubit 0 over calibrated qubits "
                "(t1, t2, readout_error finite) with ascending neighbor tie-breaking; "
                "all prefixes connected."
            ),
            "ordered_10q_prefix": list(physical_subgraph_10q),
            "encoding_initial_layouts": physical_mappings,
        },
        "transpiler_settings": {
            "optimization_level": TRANSPILER_OPT_LEVEL,
            "seed_transpiler": TRANSPILER_SEED,
            "basis_gates": list(snapshot["native_basis_gates"]),
        },
        "simulation_config": {
            "shots_per_repetition": int(shots),
            "num_repetitions": len(seed_schedule),
            "seed_schedule": list(seed_schedule),
            "simulation_method": "density_matrix",
        },
        "benchmarks": benchmark_entries,
        "paired_encoding_comparisons": comparisons,
    }

    out_path = root / "results/cp09_noisy_qaoa.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    payload = run_cp09_benchmark()
    fc = payload["frozen_calibration"]
    prob = payload["problem"]
    print("=== CP-09 Noisy Finite-Shot QAOA Benchmark (Frozen ibm_fez Calibration) ===")
    print(f"Snapshot:       {fc['snapshot_file']} (sha256={fc['snapshot_sha256'][:16]}...)")
    print(f"Noise model:    sha256={fc['reconstructed_noise_model_sha256'][:16]}... ({fc['reconstruction_method']})")
    print(f"Classical C*:   {tuple(prob['classical_optimum_labels'])} -> {prob['classical_min_cost']:.6f} | Runner-up: {tuple(prob['classical_runner_up_labels'])} -> {prob['classical_runner_up_cost']:.6f}")
    print(f"10Q Subgraph:   {payload['physical_subgraph']['ordered_10q_prefix']}")
    print(f"Simulation:     {payload['simulation_config']['shots_per_repetition']} shots x {payload['simulation_config']['num_repetitions']} seeds ({payload['simulation_config']['seed_schedule']})")
    print("")
    print("--- Compiled Circuit Resources & Equivalence Gate ---")
    for e in payload["benchmarks"]:
        r = e["transpiled_resources"]
        g = e["compiled_circuit_validation_gate"]
        md = e["noisy_finite_shot"]["aer_execution_metadata"]
        print(
            f"{e['encoding_name']:13s} p={e['depth_p']} | width={r['compiled_width']} active={md['active_simulated_qubits']} "
            f"| depth={r['transpiled_depth']:4d} | 1Q={r['one_qubit_gate_count']:4d} 2Q(CZ)={r['cz_count']:3d} SWAPs={r['swap_count']:2d} "
            f"| gate_diff={g['max_feasible_probability_diff']:.2e}"
        )
    print("")
    print("--- Ideal Finite-Shot vs. Noisy Finite-Shot Summary (Mean +/- 95% CI) ---")
    for e in payload["benchmarks"]:
        sv = e["exact_ideal_statevector"]
        id_a = e["ideal_finite_shot"]["aggregates"]
        no_a = e["noisy_finite_shot"]["aggregates"]
        pair = e["paired_ideal_vs_noisy"]
        print(
            f"{e['encoding_name']:13s} p={e['depth_p']} | "
            f"SV <C>={sv['expected_cost']:6.3f} P*={sv['optimal_probability']:.4f} | "
            f"IdealShots <C>={id_a['conditional_expected_cost']['mean']:6.3f}+/-{id_a['conditional_expected_cost']['ci95_halfwidth']:.3f} P*={id_a['optimal_probability']['mean']:.4f} | "
            f"Noisy <C|F>={no_a['conditional_expected_cost']['mean']:6.3f}+/-{no_a['conditional_expected_cost']['ci95_halfwidth']:.3f} "
            f"P(Feas)={no_a['feasible_probability']['mean']:.4f} P(Inv)={no_a['invalid_probability']['mean']:.4f} "
            f"P*={no_a['optimal_probability']['mean']:.4f} TVD(id,no)={pair['tvd_pooled_noisy_vs_ideal_finite_shot']:.4f}"
        )
    print("")
    print("Saved machine-readable results to results/cp09_noisy_qaoa.json")


if __name__ == "__main__":
    main()
