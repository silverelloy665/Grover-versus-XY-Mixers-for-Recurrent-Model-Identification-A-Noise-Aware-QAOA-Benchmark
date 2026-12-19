"""CP-14 multi-instance QAOA benchmark experimental protocol specification and audit.

Design-only checkpoint: defines hypotheses, evaluation hierarchy (Levels A/B/C),
train/test parameter-transfer rules, optimization settings, metrics, statistical
analysis plan, and Plan A / Plan B budgets referencing CP-01..CP-13.1 artifacts.
Performs zero QAOA optimization, zero Aer simulation, zero IBM Runtime access, and
zero QPU submissions.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics.candidate_models import default_candidate_library
from qaoa_model_selection.dynamics.multi_instance import (
    CP13_ARRAYS_REL,
    CP13_AUDIT_RESULTS_REL,
    CP13_CANONICAL_SEED,
    CP13_DEFAULT_NOISE_STD,
    CP13_DEFAULT_SWITCHING_PENALTY,
    CP13_MANIFEST_REL,
    CP13_SPLIT_SEED,
    PROTECTED_HISTORICAL_RELS,
)
from qaoa_model_selection.dynamics.multi_instance_audit import (
    EXPECTED_CP13_ARRAYS_SHA256,
    EXPECTED_CP13_MANIFEST_SHA256,
)
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    COBYLAOptimizerConfig,
    compute_cost_normalization,
    mixer_spectral_width,
    normalize_expected_cost,
    normalized_to_circuit_angles,
    optimize_qaoa_parameters,
)
from qaoa_model_selection.simulation.matched_validation import (
    CP11_SEED_SCHEDULE,
    CP11_SHOTS_PER_REP,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_QPY_SHA256,
    EXPECTED_CP10_SNAPSHOT_REL,
    EXPECTED_CP10_SNAPSHOT_SHA256,
)

CP14_SCHEMA_VERSION = "1.0.0"
CP14_AUDIT_REVISION = "CP-14.1"
CP14_PROTOCOL_JSON_REL = "results/cp14_experimental_protocol.json"
CP14_PROTOCOL_DOCS_REL = "docs/cp14_experimental_protocol.md"
CP09_RESULTS_REL = "results/cp09_noisy_qaoa.json"
CP14_PROTECTED_RELS: tuple[str, ...] = PROTECTED_HISTORICAL_RELS + (
    CP13_ARRAYS_REL,
    CP13_MANIFEST_REL,
    CP13_AUDIT_RESULTS_REL,
    "docs/cp13_multi_instance_dataset.md",
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_plan_resource_budget(
    *,
    plan_id: str,
    num_train_instances: int,
    num_test_instances: int,
    num_train_groups: int,
    num_test_groups: int,
    num_encodings: int,
    opt_depths: tuple[int, ...],
    eval_depths: tuple[int, ...],
    restarts: int,
    max_evals_per_restart: int,
    include_secondary_per_instance_test_opt: bool,
    aer_seeds: int,
    aer_shots_per_seed: int,
    assumed_ms_per_statevector_eval: float,
    assumed_sec_per_aer_circuit_run: float,
    qpu_candidate_circuits_min: int,
    qpu_candidate_circuits_max: int,
    qpu_shots_per_circuit: int,
) -> dict[str, Any]:
    """Compute strictly unit-separated resource arithmetic for an experimental plan."""
    total_instances = int(num_train_instances + num_test_instances)
    n_opt_depths = len(opt_depths)
    n_eval_depths = len(eval_depths)

    # 1. Optimizer objective evaluations (Statevector COBYLA)
    train_opt_problems = num_train_instances * num_encodings * n_opt_depths
    train_opt_restarts = train_opt_problems * restarts
    train_max_optimizer_evals = train_opt_restarts * max_evals_per_restart

    sec_test_opt_problems = (
        (num_test_instances * num_encodings * n_opt_depths)
        if include_secondary_per_instance_test_opt
        else 0
    )
    sec_test_opt_restarts = sec_test_opt_problems * restarts
    sec_test_max_optimizer_evals = sec_test_opt_restarts * max_evals_per_restart
    combined_max_optimizer_evals = train_max_optimizer_evals + sec_test_max_optimizer_evals

    # 2. Unique circuit configurations (explicitly includes p=0, p=1, p=2 in eval_depths)
    frozen_policy_eval_circuits_total = total_instances * num_encodings * n_eval_depths
    frozen_policy_eval_circuits_train = num_train_instances * num_encodings * n_eval_depths
    frozen_policy_eval_circuits_test = num_test_instances * num_encodings * n_eval_depths
    frozen_policy_eval_circuits_per_depth = total_instances * num_encodings
    secondary_oracle_eval_circuits_test = sec_test_opt_problems

    # 3. Aer simulation runs & 4. Shots (primary frozen-policy evaluation over eval_depths)
    level_b_unique_circuits = frozen_policy_eval_circuits_total
    level_b_aer_runs = level_b_unique_circuits * aer_seeds
    level_b_total_shots = level_b_aer_runs * aer_shots_per_seed

    # 5. Heuristic serial runtime estimates (NOT measured runtime; kept strictly by stage)
    est_level_a_primary_opt_minutes = (
        train_max_optimizer_evals * assumed_ms_per_statevector_eval
    ) / (1000.0 * 60.0)
    est_level_a_secondary_opt_minutes = (
        sec_test_max_optimizer_evals * assumed_ms_per_statevector_eval
    ) / (1000.0 * 60.0)
    est_level_a_frozen_eval_minutes = (
        frozen_policy_eval_circuits_total * assumed_ms_per_statevector_eval
    ) / (1000.0 * 60.0)
    est_level_b_serial_hours = (level_b_aer_runs * assumed_sec_per_aer_circuit_run) / 3600.0

    return {
        "plan_id": plan_id,
        "instances": {
            "total": total_instances,
            "train": int(num_train_instances),
            "test": int(num_test_instances),
            "train_sequence_groups": int(num_train_groups),
            "test_sequence_groups": int(num_test_groups),
        },
        "design": {
            "num_encodings": int(num_encodings),
            "optimization_depths": list(opt_depths),
            "evaluation_depths": list(eval_depths),
            "evaluation_depths_includes_p0": 0 in eval_depths,
            "optimization_restarts": int(restarts),
            "max_evaluations_per_restart": int(max_evals_per_restart),
            "include_secondary_per_instance_test_optimization": bool(include_secondary_per_instance_test_opt),
            "aer_repetitions_per_circuit": int(aer_seeds),
            "aer_shots_per_repetition": int(aer_shots_per_seed),
            "aer_shots_per_circuit_total": int(aer_seeds * aer_shots_per_seed),
        },
        "optimizer_objective_evaluations": {
            "unit": "statevector_cobyla_objective_evaluations",
            "primary_train_optimization_problems": int(train_opt_problems),
            "primary_train_restarts": int(train_opt_restarts),
            "primary_train_max_evaluations": int(train_max_optimizer_evals),
            "secondary_test_oracle_problems": int(sec_test_opt_problems),
            "secondary_test_oracle_restarts": int(sec_test_opt_restarts),
            "secondary_test_oracle_max_evaluations": int(sec_test_max_optimizer_evals),
            "combined_optimizer_max_evaluations": int(combined_max_optimizer_evals),
            "note": "Count includes only COBYLA objective evaluations; never mixed with circuit configs or Aer shots.",
        },
        "unique_circuit_configurations": {
            "unit": "unique_logical_and_transpiled_circuits",
            "evaluation_depths_included": list(eval_depths),
            "includes_p0_p1_p2": tuple(eval_depths) == (0, 1, 2),
            "frozen_policy_eval_circuits_total": int(frozen_policy_eval_circuits_total),
            "frozen_policy_eval_circuits_train": int(frozen_policy_eval_circuits_train),
            "frozen_policy_eval_circuits_test": int(frozen_policy_eval_circuits_test),
            "frozen_policy_eval_circuits_per_depth": int(frozen_policy_eval_circuits_per_depth),
            "secondary_oracle_eval_circuits_test": int(secondary_oracle_eval_circuits_test),
            "note": "Zero-shot Level A and Level B evaluate the exact same frozen-policy circuit set across p=0, 1, 2.",
        },
        "aer_simulation_runs": {
            "unit": "aer_density_matrix_simulator_executions",
            "unique_transpiled_circuits": int(level_b_unique_circuits),
            "repetitions_per_circuit": int(aer_seeds),
            "total_aer_runs": int(level_b_aer_runs),
        },
        "shots": {
            "unit": "measurement_shots",
            "shots_per_aer_run": int(aer_shots_per_seed),
            "shots_per_unique_circuit": int(aer_seeds * aer_shots_per_seed),
            "total_aer_shots": int(level_b_total_shots),
        },
        "estimated_serial_execution_time": {
            "is_measured_runtime": False,
            "is_heuristic_estimate": True,
            "assumption_ms_per_statevector_eval": float(assumed_ms_per_statevector_eval),
            "level_a_primary_optimizer_minutes": round(est_level_a_primary_opt_minutes, 2),
            "level_a_secondary_oracle_optimizer_minutes": round(est_level_a_secondary_opt_minutes, 2),
            "level_a_frozen_policy_eval_minutes": round(est_level_a_frozen_eval_minutes, 4),
            "assumption_sec_per_aer_run": float(assumed_sec_per_aer_circuit_run),
            "level_b_aer_serial_hours": round(est_level_b_serial_hours, 2),
            "note": "Heuristic planning estimates ONLY (never measured runtimes); Level B scales linearly across workers.",
        },
        "potential_qpu_circuit_submissions": {
            "authorized_in_cp14": False,
            "qpu_circuit_count_range": [int(qpu_candidate_circuits_min), int(qpu_candidate_circuits_max)],
            "shots_per_circuit": int(qpu_shots_per_circuit),
            "total_qpu_shots_range": [
                int(qpu_candidate_circuits_min * qpu_shots_per_circuit),
                int(qpu_candidate_circuits_max * qpu_shots_per_circuit),
            ],
            "note": "Deferred Level C only; strictly conditional on future allocation verification and explicit per-manifest approval.",
        },
    }


def build_cp14_experimental_protocol(*, repo_root: Path | None = None, save_json: bool = True) -> dict[str, Any]:
    """Assemble and validate the machine-readable CP-14 experimental protocol."""
    root = repo_root or Path(__file__).resolve().parents[3]

    # Verify protected historical and CP-13/13.1 files are intact before reading
    missing = [rel for rel in CP14_PROTECTED_RELS if not (root / rel).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required prerequisite artifacts: {missing}")

    hashes_before = {rel: _file_sha256(root / rel) for rel in CP14_PROTECTED_RELS}
    assert hashes_before[CP13_ARRAYS_REL] == EXPECTED_CP13_ARRAYS_SHA256
    assert hashes_before[CP13_MANIFEST_REL] == EXPECTED_CP13_MANIFEST_SHA256

    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    cp13_audit = json.loads((root / CP13_AUDIT_RESULTS_REL).read_text(encoding="utf-8"))
    cp10_manifest = json.loads((root / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp09_results = json.loads((root / CP09_RESULTS_REL).read_text(encoding="utf-8"))

    # Derive authoritative CP-10.3 layout directly from the saved CP-10.3 preflight manifest
    cp10_3_layout_block = cp10_manifest["physical_layout"]
    cp10_3_ordered_10q = [int(q) for q in cp10_3_layout_block["ordered_10q_prefix"]]
    cp10_3_encoding_layouts = {
        enc_name: [int(q) for q in qubits]
        for enc_name, qubits in cp10_3_layout_block["encoding_initial_layouts"].items()
    }
    cp09_historical_10q = [int(q) for q in cp09_results["physical_subgraph"]["ordered_10q_prefix"]]
    cp09_historical_encoding_layouts = {
        enc_name: [int(q) for q in qubits]
        for enc_name, qubits in cp09_results["physical_subgraph"]["encoding_initial_layouts"].items()
    }
    assert cp10_3_ordered_10q != cp09_historical_10q

    # Confirm frozen CP-13 counts & splits directly from manifest
    instances = manifest["instances"]
    train_insts = [x for x in instances if x["split"] == "train"]
    test_insts = [x for x in instances if x["split"] == "test"]
    if len(instances) != 75 or len(train_insts) != 45 or len(test_insts) != 30:
        raise RuntimeError(f"Unexpected CP-13 split counts: total={len(instances)}, train={len(train_insts)}, test={len(test_insts)}")

    # Plan A conservative subset: 5 train groups (covering all 5 models in both windows) + 5 held-out groups
    plan_a_train_groups = ["A->B", "B->D", "C->A", "D->E", "E->C"]
    plan_a_test_groups = ["A->D", "B->A", "C->E", "D->D", "E->B"]
    actual_train_groups = {"->".join(s) for s in manifest["split_config"]["train_sequences"]}
    actual_test_groups = {"->".join(s) for s in manifest["split_config"]["test_sequences"]}
    assert set(plan_a_train_groups).issubset(actual_train_groups)
    assert set(plan_a_test_groups).issubset(actual_test_groups)

    lib = default_candidate_library()
    enc_objs = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    mixer_ids = {
        "one_hot": "first_order_xy_path_product_formula",
        "domain_wall": "first_order_domain_wall_conditional_rx_product_formula",
        "binary_grover": "binary_rank_one_grover_projector",
    }
    cp07_cfg = COBYLAOptimizerConfig()
    spectral_widths = {enc.name: mixer_spectral_width(enc, num_windows=2) for enc in enc_objs}

    plan_a_budget = compute_plan_resource_budget(
        plan_id="Plan_A_Conservative",
        num_train_instances=15,
        num_test_instances=15,
        num_train_groups=5,
        num_test_groups=5,
        num_encodings=3,
        opt_depths=(1, 2),
        eval_depths=(0, 1, 2),
        restarts=4,
        max_evals_per_restart=200,
        include_secondary_per_instance_test_opt=False,
        aer_seeds=5,
        aer_shots_per_seed=CP11_SHOTS_PER_REP,
        assumed_ms_per_statevector_eval=12.0,
        assumed_sec_per_aer_circuit_run=8.0,
        qpu_candidate_circuits_min=9,
        qpu_candidate_circuits_max=18,
        qpu_shots_per_circuit=CP11_SHOTS_PER_REP,
    )
    plan_b_budget = compute_plan_resource_budget(
        plan_id="Plan_B_Full_Benchmark",
        num_train_instances=45,
        num_test_instances=30,
        num_train_groups=15,
        num_test_groups=10,
        num_encodings=3,
        opt_depths=(1, 2),
        eval_depths=(0, 1, 2),
        restarts=cp07_cfg.num_restarts,
        max_evals_per_restart=cp07_cfg.max_evaluations,
        include_secondary_per_instance_test_opt=True,
        aer_seeds=len(CP11_SEED_SCHEDULE),
        aer_shots_per_seed=CP11_SHOTS_PER_REP,
        assumed_ms_per_statevector_eval=12.0,
        assumed_sec_per_aer_circuit_run=8.0,
        qpu_candidate_circuits_min=15,
        qpu_candidate_circuits_max=36,
        qpu_shots_per_circuit=CP11_SHOTS_PER_REP,
    )

    protocol: dict[str, Any] = {
        "schema_version": CP14_SCHEMA_VERSION,
        "audit_revision": CP14_AUDIT_REVISION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_status": {
            "cp14_mode": "design_and_protocol_definition_only",
            "qaoa_optimization_executed": False,
            "aer_benchmark_executed": False,
            "ibm_runtime_accessed": False,
            "qpu_job_submitted": False,
            "quantum_advantage_claimed": False,
        },
        "dataset_reference": {
            "manifest_relpath": CP13_MANIFEST_REL,
            "manifest_sha256": EXPECTED_CP13_MANIFEST_SHA256,
            "arrays_relpath": CP13_ARRAYS_REL,
            "arrays_sha256": EXPECTED_CP13_ARRAYS_SHA256,
            "audit_relpath": CP13_AUDIT_RESULTS_REL,
            "audit_sha256": hashes_before[CP13_AUDIT_RESULTS_REL],
            "num_true_sequences": 25,
            "realizations_per_sequence": 3,
            "total_instances": 75,
            "train_instances": 45,
            "train_sequence_groups": 15,
            "held_out_instances": 30,
            "held_out_sequence_groups": 10,
            "split_seed": CP13_SPLIT_SEED,
            "cp01_reference_instance": {"instance_id": "cp13_B_D_r0", "seed": CP13_CANONICAL_SEED, "split": "train"},
            "non_recovered_classical_instances": cp13_audit["gap_and_cost_statistics"]["non_recovered_instances"],
            "held_out_difficulty_limitation": cp13_audit["held_out_split_difficulty_audit"]["interpretation_qualification"],
        },
        "problem_formulation": {
            "objective_formula": "C(i, j) = D[0, i] + D[1, j] + gamma_s * 1(i != j)",
            "num_windows": 2,
            "num_candidate_models": len(lib),
            "candidate_labels": list(lib.labels),
            "switching_penalty_gamma_s": CP13_DEFAULT_SWITCHING_PENALTY,
            "noise_std_sigma": CP13_DEFAULT_NOISE_STD,
            "classical_reference_solver": "CP-02 exact dynamic programming O(L * M^2) verified against exhaustive 5^2 enumeration",
        },
        "encodings_and_mixers": [
            {
                "encoding_name": enc.name,
                "qubits_per_window": enc.qubits_per_window,
                "total_logical_qubits_two_windows": 2 * enc.qubits_per_window,
                "mixer_identifier": mixer_ids[enc.name],
                "mixer_description": (
                    "Binary rank-one Grover-style projector mixer H_M = |s_5><s_5| (NOT Grover amplitude-amplification search)."
                    if enc.name == "binary_grover"
                    else f"First-order even-odd product-formula approximation to path-graph mixer ({enc.name})."
                ),
                "spectral_width_total_delta": float(spectral_widths[enc.name][1]),
                "code_module_reference": f"{build_qaoa_circuit.__module__}.{build_qaoa_circuit.__name__}",
            }
            for enc in enc_objs
        ],
        "central_research_question": (
            "Do the relative performance characteristics of one-hot XY, domain-wall path, and binary Grover-style "
            "rank-one projector mixers remain consistent across different underlying model sequences and noise "
            "realizations, and can their performance differences be explained by circuit resources and noise sensitivity?"
        ),
        "research_hypotheses": [
            {
                "id": "H1",
                "title": "Feasibility preservation (established invariant)",
                "status": "established_implementation_property_verify_only",
                "statement": "Under ideal Statevector evolution, all three mixers restrict amplitude to their 25-state feasible subspace (P_feas = 1.0 up to floating-point precision).",
            },
            {
                "id": "H2",
                "title": "Noisy feasibility separation",
                "status": "testable_primary",
                "statement": "Under the frozen CP-10 ibm_fez noise model at p >= 1, P_feas exhibits consistent between-encoding ordering (binary_grover vs. domain_wall vs. one_hot) across held-out sequence groups.",
                "operational_definition": {
                    "comparison_unit": "Held-out true two-window sequence group mean of pooled-shot P_feas across its 3 noise realizations at depth p in {1, 2}.",
                    "num_held_out_groups": 10,
                    "plan_a_subset_groups": 5,
                    "summary_statistic": "Kendall's coefficient of concordance W across the k=3 encodings (evaluated separately at p=1 and p=2), paired with pairwise group dominance counts and mean group differences Delta P_feas.",
                    "tie_handling": "Average mid-ranks (scipy rankdata method='average') with standard tie-correction factor in Kendall's W; exact pairwise ties (|diff| <= 1e-12) scored 0.5 and reported explicitly as strict_win/tie/loss.",
                    "uncertainty_reporting": "Paired group-level 95% Student-t CIs (df=9 for 10 held-out groups) for pairwise differences plus nonparametric group-cluster bootstrap (B=2000 resamples over held-out sequence groups) 95% percentile CI for Kendall's W and pairwise means.",
                },
            },
            {
                "id": "H3",
                "title": "Solution quality decoupling from feasibility",
                "status": "testable_primary",
                "statement": "Higher noisy P_feas does not necessarily imply proportionally higher exact-optimum probability P* or lower conditional objective E[C | F] across varying instance landscapes.",
            },
            {
                "id": "H4",
                "title": "Circuit-resource and noise-exposure dependence",
                "status": "testable_exploratory_associational",
                "statement": "Between-encoding differences associate with transpiled physical qubits, CZ count, 2Q depth, and snapshot CZ/readout error exposure; correlations are observational and do not prove causation.",
            },
            {
                "id": "H5",
                "title": "Classical identifiability and optimization difficulty",
                "status": "testable_exploratory",
                "statement": "Classical optimality gap (Delta_gap = C_2 - C*), cost span R_C = C_max - C_min, and feasible-cost spread relate to P* concentration and transferability (including D->E and E->D failure cases).",
            },
            {
                "id": "H6",
                "title": "Grouped out-of-sample parameter transfer",
                "status": "testable_primary",
                "statement": "Normalized parameters learned exclusively on the 15 training sequence groups improve E[C | F] and P* over p = 0 uniform baselines when transferred zero-shot to the 10 held-out sequence groups (analyzed at sequence-group level).",
                "operational_definition": {
                    "training_objective": "Minimize instance-normalized Statevector expected cost C_tilde = (E[C] - C_min) / R_C via COBYLA within [0, 2*pi]^{2p}; per-instance restart selection picks the finite restart with minimum final_normalized_cost (tie-broken by highest final_optimal_probability, then lowest restart_index).",
                    "group_weighting_and_policy_criterion": "For candidate normalized parameters theta = (gamma_tilde, beta_tilde), score J_train(theta) = (1 / 15) * sum_{g in G_train} [(1 / 3) * sum_{i in g} C_tilde_i(gamma_tilde / R_{C,i}, beta_tilde / Delta_total)], giving each of the 15 training groups equal 1/15 weight. Candidate pool consists strictly of the 45 per-instance training-optimal vectors plus their group-balanced Euclidean centroid.",
                    "policy_tie_breaking": "If two candidates lie within 1e-12 on J_train, select highest training group-weighted mean P*, then lowest source instance_index (with centroid prioritized before individual indices on exact tie).",
                    "held_out_isolation": "The 30 held-out instances (10 groups) never influence restart selection, centroid calculation, candidate scoring, or tie-breaking.",
                    "p0_comparison_and_evaluation": "Freeze selected policy theta* per (encoding, p in {1, 2}), denormalize per held-out instance (gamma_tilde / R_{C,j}, beta_tilde / Delta_total), and test paired group-level differences in E[C | F] and P* vs. matched encoding p=0 uniform baseline |psi_0> across the 10 held-out groups (paired Student-t CIs, df=9).",
                },
            },
        ],
        "evaluation_hierarchy": {
            "level_a_ideal": {
                "backend": "qiskit.quantum_info.Statevector (noiseless exact)",
                "optimization_performed_here": True,
                "near_zero_cost_handling": (
                    "Because classical min_cost can be ~1.5e-5 (e.g. A->A, near zero), unscaled approximation ratios "
                    "C/C* are ill-conditioned and MUST NOT be used. Report normalized objective gap "
                    "Delta_norm = (E[C] - C_min) / (C_max - C_min) in [0, 1] and raw optimality gap E[C] - C*."
                ),
            },
            "level_b_frozen_aer": {
                "simulator": "AerSimulator(method='density_matrix', enable_truncation=True)",
                "frozen_calibration_snapshot": EXPECTED_CP10_SNAPSHOT_REL,
                "frozen_calibration_canonical_sha256": EXPECTED_CP10_SNAPSHOT_SHA256,
                "frozen_calibration_file_sha256": hashes_before[EXPECTED_CP10_SNAPSHOT_REL],
                "frozen_noise_model_sha256": EXPECTED_CP10_NOISE_MODEL_SHA256,
                "authoritative_qpy_reference": EXPECTED_CP10_QPY_REL,
                "authoritative_qpy_sha256": EXPECTED_CP10_QPY_SHA256,
                "authoritative_manifest_reference": EXPECTED_CP10_MANIFEST_REL,
                "authoritative_physical_layout": {
                    "source_artifact": EXPECTED_CP10_MANIFEST_REL,
                    "selection_decision": cp10_3_layout_block["selection_decision"],
                    "ordered_10q_prefix": cp10_3_ordered_10q,
                    "encoding_initial_layouts": cp10_3_encoding_layouts,
                },
                "historical_superseded_cp09_layout": {
                    "source_artifact": CP09_RESULTS_REL,
                    "calibration_date_utc": cp09_results["frozen_calibration"]["calibration_last_update_utc"],
                    "ordered_10q_prefix": cp09_historical_10q,
                    "encoding_initial_layouts": cp09_historical_encoding_layouts,
                    "status": "superseded_in_cp10_3_never_mix_without_explicit_label",
                    "reason_superseded": cp10_manifest["supersedes_manifest"]["reason"],
                },
                "transpiler_options": {
                    "optimization_level": 1,
                    "seed_transpiler": 42,
                    "dynamical_decoupling": False,
                    "twirling": False,
                },
                "historical_comparability_warning": (
                    "Do NOT pool CP-09 (2026-12-18 calibration 5f8f49ed..., layout [0,1,2,3,4,16,5,23,6,22], 8192 shots) "
                    "with CP-10.3/11/12 (2026-12-19 calibration b66e897b..., authoritative layout [140,141,142,143,144,145,136,123,124,122], 2048 shots) "
                    "without explicit separation."
                ),
            },
            "level_c_future_qpu": {
                "status": "deferred_future_stage_requires_explicit_manifest_authorization",
                "requires_explicit_user_approval": True,
                "assumes_free_allocation": False,
                "required_manifest_fields": [
                    "backend_name",
                    "fresh_calibration_snapshot_and_sha256",
                    "circuit_ids_and_pub_order",
                    "compiled_qpy_sha256",
                    "shots_per_circuit",
                    "num_jobs_and_mode (SamplerV2 job mode)",
                    "estimated_qpu_seconds_and_max_budget",
                    "verified_account_allocation_timestamp",
                    "retry_policy (zero blind retries)",
                    "expected_result_paths",
                    "explicit_stop_conditions",
                ],
            },
        },
        "train_test_and_transfer_protocol": {
            "frozen_split_counts": {"train_groups": 15, "train_instances": 45, "test_groups": 10, "test_instances": 30},
            "primary_design": "train_group_equal_weight_zero_shot_parameter_transfer",
            "primary_design_steps": [
                "1. Optimize normalized (gamma_tilde, beta_tilde) in Level-A Statevector per training instance (45 instances).",
                "2. Select one frozen shared normalized parameter policy per (encoding, p) minimizing equal-weighted (1/15 per group) mean normalized objective across the 15 training sequence groups (anchoring B->D to 1/15 group weight).",
                "3. Freeze shared normalized angles and apply instance-specific denormalization (gamma_circuit = gamma_tilde / R_C, beta_circuit = beta_tilde / Delta_total) zero-shot to the 10 held-out test groups (30 instances) in Level A and Level B.",
            ],
            "secondary_design": "per_instance_ideal_optimization_ceiling (evaluated separately as an in-sample oracle upper bound to measure transfer gap; never labeled held-out generalization).",
            "alternatives_considered": [
                "Raw B->D (CP-07) anchor transfer to all 75 instances (secondary comparator baseline).",
                "Pure per-instance optimization across all 75 instances (rejected as primary because it precludes out-of-sample generalization claims).",
                "Joint multi-instance COBYLA directly inside noisy Aer density_matrix (rejected due to shot-noise confounding and ~10^5-10^6 runtime cost).",
            ],
        },
        "qaoa_optimization_config": {
            "recommended_primary_depths": [1, 2],
            "zero_depth_baseline": 0,
            "optimizer": "COBYLA",
            "bounds_normalized": [0.0, float(2.0 * math.pi)],
            "rhobeg": cp07_cfg.rhobeg,
            "tol": cp07_cfg.tol,
            "trotter_steps": cp07_cfg.trotter_steps,
            "restarts_plan_b_baseline": cp07_cfg.num_restarts,
            "max_evaluations_plan_b_baseline": cp07_cfg.max_evaluations,
            "restarts_plan_a_conservative": 4,
            "max_evaluations_plan_a_conservative": 200,
            "seed_policy": "CP-07 B->D retains seed=42; per-instance restart seed = 42 + instance_index * 100 (deterministic, non-overlapping).",
            "cost_normalization": "C_tilde = (<C> - C_min) / R_C where R_C = C_max - C_min over all 25 feasible states; gamma_circuit = gamma_tilde / R_C.",
            "mixer_normalization": "beta_circuit = beta_tilde / Delta_total where Delta_total = L * Delta_local (4*sqrt(3) for one_hot/domain_wall; 2.0 for binary_grover; L=2 windows).",
            "implementation_reference": {
                "module": optimize_qaoa_parameters.__module__,
                "functions": [
                    compute_cost_normalization.__name__,
                    normalize_expected_cost.__name__,
                    mixer_spectral_width.__name__,
                    normalized_to_circuit_angles.__name__,
                    optimize_qaoa_parameters.__name__,
                ],
                "verified_match_cp07": True,
            },
            "failed_restart_handling": "Retain all restarts in JSON (never drop eval-limit hits or non-converged restarts); select minimum best-objective finite restart for downstream evaluation.",
            "optimization_vs_evaluation_separation": "Optimization executes exclusively in noiseless exact Statevector; noisy Aer evaluation runs strictly on frozen final angles with disjoint seed schedule 2000..2009.",
        },
        "evaluation_metrics": {
            "primary_metrics": {
                "feasibility_probability": {"formula": "P_feas = sum_{x in F} P(x)", "zero_feas_handling": "Bounded in [0, 1]."},
                "optimal_solution_probability": {"formula": "P* = sum_{x in argmin_F C(x)} P(x)", "reference": "Exact CP-02 optimum."},
                "conditional_expected_cost": {"formula": "E[C | F] = (sum_{x in F} P(x) C(x)) / P_feas", "zero_feas_handling": "Undefined (NaN/null + flagged failure) if P_feas == 0; never substitute C_max or 0."},
                "full_space_tvd": {"formula": "TVD_full(P, Q) = 0.5 * sum_{x in Omega} |P(x) - Q(x)|", "references": ["Level B vs Level A ideal", "Level C QPU vs Level B baseline"]},
            },
            "secondary_metrics": {
                "runner_up_probability": "P_2 = P(x_2) where x_2 is CP-02 second-best assignment",
                "normalized_expected_cost_gap": "Delta_norm = (E[C | F] - C_min) / R_C (replaces ill-defined C/C* ratio when C* ~ 0)",
                "conditional_feasible_tvd": "TVD_cond(P, Q) = 0.5 * sum_{x in F} |P(x|F) - Q(x|F)| (kept strictly separate from TVD_full)",
                "circuit_resources": ["logical_qubits", "physical_qubits", "1q_gate_count", "cz_gate_count", "circuit_depth", "2q_depth", "calibration_error_exposure_estimate"],
                "classical_identifiability": ["optimality_gap", "cost_span_R_C", "true_sequence_recovered", "cp02_optimal_assignment", "near_optimal_count_within_0_05"],
            },
        },
        "statistical_analysis_plan": {
            "independent_generalization_unit": "true_two_window_sequence_group (N_train=15, N_test=10; 3 realizations nested per group, averaged per group before group-level inference).",
            "pairing_unit": "Same (instance_id, seed_schedule) across the three encodings for encoding contrasts.",
            "confidence_intervals": (
                "Held-out between-encoding contrasts use paired group-level Student-t intervals (df = N_groups - 1 = 9 on test; "
                "or df = 14 on train) supplemented by two-sample Newcombe-Wilson / multinomial bootstrap (B=2000) for per-instance shot uncertainty."
            ),
            "primary_hypothesis_family_for_multiplicity": (
                "Holm-Bonferroni / Benjamini-Hochberg FDR applied strictly to the pre-specified primary held-out family: "
                "3 pairwise encoding contrasts x 2 depths (p=1, 2) x 3 primary metrics (P_feas, P*, E[C|F]) = 18 hypotheses "
                "evaluated on the 10 held-out sequence groups (exploratory subgroup/correlational analyses kept separate and unadjusted or flagged exploratory)."
            ),
            "held_out_limitation_preserved": (
                "All test-set reports must explicitly retain that D->E and E->D are absent from the 10 held-out groups; "
                "held-out generalization is conditional on these 10 realized groups rather than difficulty-balanced."
            ),
            "traceability_fields_required": [
                "instance_id",
                "encoding_name",
                "depth_p",
                "optimizer_config",
                "seed",
                "calibration_snapshot_sha256",
                "compiled_circuit_sha256",
                "shot_count",
                "execution_id",
            ],
        },
        "execution_plans": {
            "plan_a_conservative": {
                **plan_a_budget,
                "train_groups_subset": plan_a_train_groups,
                "test_groups_subset": plan_a_test_groups,
                "purpose": "Protocol smoke & transfer validation on 30 instances before scaling to all 75 instances.",
            },
            "plan_b_full_benchmark": {
                **plan_b_budget,
                "purpose": "Complete 75-instance (45 train / 30 held-out) ideal and frozen-calibration Aer generalization benchmark.",
            },
        },
        "unresolved_design_questions": [
            "Whether cross-instance transfer medoid vs. equal-weighted group centroid converges better at p=2 across heterogeneous cost spans R_C (to be verified on training split only in CP-15).",
            "Actual remaining IBM Quantum Open Plan rolling allocation at the time of future Level-C authorization.",
        ],
        "stop_conditions": [
            "Any modification to CP-01/CP-02 equations, CP-13 arrays/manifest, or CP-09..CP-12.2 historical files.",
            "Optimizing QAOA angles on held-out test instances and claiming held-out parameter generalization.",
            "Comparing encodings with mismatched optimization restart/eval budgets without explicit justification.",
            "Submitting QPU jobs without separate explicit user approval of exact manifest and QPY hashes.",
        ],
        "protected_artifact_hashes": hashes_before,
    }

    if save_json:
        out_path = root / CP14_PROTOCOL_JSON_REL
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Verify zero mutation of any prerequisite file
    hashes_after = {rel: _file_sha256(root / rel) for rel in CP14_PROTECTED_RELS}
    assert hashes_after == hashes_before

    return protocol


def validate_cp14_protocol_consistency(
    *,
    repo_root: Path | None = None,
    protocol_json_rel: str = CP14_PROTOCOL_JSON_REL,
    protocol_docs_rel: str = CP14_PROTOCOL_DOCS_REL,
) -> dict[str, Any]:
    """Validate internal consistency across protocol JSON, Markdown doc, CP-10.3/CP-13 manifests, and code."""
    root = repo_root or Path(__file__).resolve().parents[3]
    proto = json.loads((root / protocol_json_rel).read_text(encoding="utf-8"))
    md_text = (root / protocol_docs_rel).read_text(encoding="utf-8")
    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))
    cp10_manifest = json.loads((root / EXPECTED_CP10_MANIFEST_REL).read_text(encoding="utf-8"))
    cp09_results = json.loads((root / CP09_RESULTS_REL).read_text(encoding="utf-8"))

    # 1. Execution strictly disabled
    exec_st = proto["execution_status"]
    execution_disabled = (
        exec_st["qaoa_optimization_executed"] is False
        and exec_st["aer_benchmark_executed"] is False
        and exec_st["ibm_runtime_accessed"] is False
        and exec_st["qpu_job_submitted"] is False
        and exec_st["quantum_advantage_claimed"] is False
    )

    # 2. Dataset & split checks against live manifest
    ds_ref = proto["dataset_reference"]
    dataset_matches_manifest = (
        ds_ref["manifest_sha256"] == _file_sha256(root / CP13_MANIFEST_REL)
        and ds_ref["arrays_sha256"] == _file_sha256(root / CP13_ARRAYS_REL)
        and ds_ref["total_instances"] == manifest["total_instances"] == 75
        and ds_ref["train_instances"] == 45
        and ds_ref["held_out_instances"] == 30
        and ds_ref["train_sequence_groups"] == 15
        and ds_ref["held_out_sequence_groups"] == 10
        and ds_ref["split_seed"] == manifest["split_config"]["split_seed"] == CP13_SPLIT_SEED
    )

    # 3. Encodings & spectral widths match validated CP-03/07 codebase
    enc_objs = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    enc_names = [e["encoding_name"] for e in proto["encodings_and_mixers"]]
    encodings_valid = enc_names == ["one_hot", "domain_wall", "binary_grover"] and all(
        math.isclose(
            entry["spectral_width_total_delta"],
            mixer_spectral_width(enc, num_windows=2)[1],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for entry, enc in zip(proto["encodings_and_mixers"], enc_objs)
    )

    # 4. Authoritative CP-10.3 layout vs historical CP-09 layout
    lb = proto["evaluation_hierarchy"]["level_b_frozen_aer"]
    auth_layout = lb["authoritative_physical_layout"]
    hist_layout = lb["historical_superseded_cp09_layout"]
    layout_valid = (
        "physical_layout" not in lb
        and auth_layout["ordered_10q_prefix"] == cp10_manifest["physical_layout"]["ordered_10q_prefix"]
        == [140, 141, 142, 143, 144, 145, 136, 123, 124, 122]
        and auth_layout["encoding_initial_layouts"] == cp10_manifest["physical_layout"]["encoding_initial_layouts"]
        and hist_layout["ordered_10q_prefix"] == cp09_results["physical_subgraph"]["ordered_10q_prefix"]
        == [0, 1, 2, 3, 4, 16, 5, 23, 6, 22]
        and auth_layout["ordered_10q_prefix"] != hist_layout["ordered_10q_prefix"]
    )

    # 5. Operationalized H2 & H6 and CP-07 parameter-normalization checks
    hyps = {h["id"]: h for h in proto["research_hypotheses"]}
    hypotheses_operationalized = (
        "operational_definition" in hyps["H2"]
        and "operational_definition" in hyps["H6"]
        and hyps["H2"]["operational_definition"]["num_held_out_groups"] == 10
        and "Kendall" in hyps["H2"]["operational_definition"]["summary_statistic"]
        and "1 / 15" in hyps["H6"]["operational_definition"]["group_weighting_and_policy_criterion"]
        and proto["qaoa_optimization_config"]["implementation_reference"]["verified_match_cp07"] is True
    )

    # 6. Unit-separated Plan A & Plan B budget verification
    pa = proto["execution_plans"]["plan_a_conservative"]
    pb = proto["execution_plans"]["plan_b_full_benchmark"]
    plan_a_consistent = (
        pa["instances"]["total"] == 30
        and pa["instances"]["train"] == 15
        and pa["instances"]["test"] == 15
        and pa["instances"]["train_sequence_groups"] == 5
        and pa["instances"]["test_sequence_groups"] == 5
        and pa["optimizer_objective_evaluations"]["primary_train_optimization_problems"] == 15 * 3 * 2
        and pa["optimizer_objective_evaluations"]["primary_train_restarts"] == 90 * 4
        and pa["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 360 * 200
        and pa["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 0
        and pa["optimizer_objective_evaluations"]["combined_optimizer_max_evaluations"] == 72000
        and pa["unique_circuit_configurations"]["includes_p0_p1_p2"] is True
        and pa["unique_circuit_configurations"]["frozen_policy_eval_circuits_total"] == 30 * 3 * 3
        and pa["unique_circuit_configurations"]["frozen_policy_eval_circuits_train"] == 135
        and pa["unique_circuit_configurations"]["frozen_policy_eval_circuits_test"] == 135
        and pa["aer_simulation_runs"]["unique_transpiled_circuits"] == 270
        and pa["aer_simulation_runs"]["total_aer_runs"] == 270 * 5
        and pa["shots"]["total_aer_shots"] == 1350 * 2048
        and pa["estimated_serial_execution_time"]["is_measured_runtime"] is False
        and pa["potential_qpu_circuit_submissions"]["authorized_in_cp14"] is False
    )
    plan_b_consistent = (
        pb["instances"]["total"] == 75
        and pb["instances"]["train"] == 45
        and pb["instances"]["test"] == 30
        and pb["instances"]["train_sequence_groups"] == 15
        and pb["instances"]["test_sequence_groups"] == 10
        and pb["optimizer_objective_evaluations"]["primary_train_optimization_problems"] == 45 * 3 * 2
        and pb["optimizer_objective_evaluations"]["primary_train_restarts"] == 270 * 8
        and pb["optimizer_objective_evaluations"]["primary_train_max_evaluations"] == 2160 * 250
        and pb["optimizer_objective_evaluations"]["secondary_test_oracle_problems"] == 30 * 3 * 2
        and pb["optimizer_objective_evaluations"]["secondary_test_oracle_restarts"] == 180 * 8
        and pb["optimizer_objective_evaluations"]["secondary_test_oracle_max_evaluations"] == 1440 * 250
        and pb["optimizer_objective_evaluations"]["combined_optimizer_max_evaluations"] == 540000 + 360000
        and pb["unique_circuit_configurations"]["includes_p0_p1_p2"] is True
        and pb["unique_circuit_configurations"]["frozen_policy_eval_circuits_total"] == 75 * 3 * 3
        and pb["unique_circuit_configurations"]["frozen_policy_eval_circuits_train"] == 405
        and pb["unique_circuit_configurations"]["frozen_policy_eval_circuits_test"] == 270
        and pb["unique_circuit_configurations"]["secondary_oracle_eval_circuits_test"] == 180
        and pb["aer_simulation_runs"]["unique_transpiled_circuits"] == 675
        and pb["aer_simulation_runs"]["total_aer_runs"] == 675 * 10
        and pb["shots"]["total_aer_shots"] == 6750 * 2048
        and pb["estimated_serial_execution_time"]["is_measured_runtime"] is False
        and pb["potential_qpu_circuit_submissions"]["authorized_in_cp14"] is False
    )

    # 7. Markdown agreement across hashes, layouts, normalization, H2/H6, budgets, stats & limits
    md_required_tokens = (
        EXPECTED_CP13_ARRAYS_SHA256,
        EXPECTED_CP13_MANIFEST_SHA256,
        EXPECTED_CP10_SNAPSHOT_SHA256,
        EXPECTED_CP10_NOISE_MODEL_SHA256,
        "[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]",
        "[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]",
        "A->B",
        "B->D",
        "C->A",
        "D->E",
        "E->C",
        "A->D",
        "B->A",
        "C->E",
        "D->D",
        "E->B",
        "Kendall",
        "72,000",
        "540,000",
        "360,000",
        "900,000",
        "270",
        "675",
        "1,350",
        "6,750",
        "2,764,800",
        "13,824,000",
        "COBYLA",
        "rhobeg = 0.5",
        "tol = 1e-4",
        "D->E",
        "E->D",
    )
    md_agreement = (
        all(tok in md_text for tok in md_required_tokens)
        and "sequence group" in md_text.lower()
        and "no quantum advantage" in md_text.lower()
        and "900,675" not in md_text
        and "72,270" not in md_text
    )

    # 8. Historical artifact immutability
    hashes_ok = all(
        _file_sha256(root / rel) == exp for rel, exp in proto["protected_artifact_hashes"].items()
    )

    checks = {
        "execution_disabled": execution_disabled,
        "dataset_matches_manifest": dataset_matches_manifest,
        "encodings_valid": encodings_valid,
        "layout_canonical_and_separated": layout_valid,
        "hypotheses_and_cp07_verified": hypotheses_operationalized,
        "plan_a_budget_consistent": plan_a_consistent,
        "plan_b_budget_consistent": plan_b_consistent,
        "markdown_matches_protocol_json": md_agreement,
        "protected_hashes_preserved": hashes_ok,
    }
    if not all(checks.values()):
        raise RuntimeError(f"CP-14.1 protocol consistency audit failed: {checks}")
    return checks
