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
    mixer_spectral_width,
)
from qaoa_model_selection.simulation.hardware_pilot import PREFERRED_PHYSICAL_SUBGRAPH_10Q
from qaoa_model_selection.simulation.matched_validation import (
    CP11_SEED_SCHEDULE,
    CP11_SHOTS_PER_REP,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_SNAPSHOT_REL,
    EXPECTED_CP10_SNAPSHOT_SHA256,
)

CP14_SCHEMA_VERSION = "1.0.0"
CP14_PROTOCOL_JSON_REL = "results/cp14_experimental_protocol.json"
CP14_PROTOCOL_DOCS_REL = "docs/cp14_experimental_protocol.md"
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
    """Compute exact, internally consistent resource arithmetic for an experimental plan."""
    total_instances = int(num_train_instances + num_test_instances)
    n_opt_depths = len(opt_depths)
    n_eval_depths = len(eval_depths)

    train_opt_problems = num_train_instances * num_encodings * n_opt_depths
    train_opt_restarts = train_opt_problems * restarts
    train_max_statevector_evals = train_opt_restarts * max_evals_per_restart

    sec_test_opt_problems = (num_test_instances * num_encodings * n_opt_depths) if include_secondary_per_instance_test_opt else 0
    sec_test_opt_restarts = sec_test_opt_problems * restarts
    sec_test_max_statevector_evals = sec_test_opt_restarts * max_evals_per_restart

    level_a_transfer_circuits = total_instances * num_encodings * n_eval_depths
    total_max_statevector_evals = train_max_statevector_evals + sec_test_max_statevector_evals + level_a_transfer_circuits

    level_b_circuits = total_instances * num_encodings * n_eval_depths
    level_b_aer_executions = level_b_circuits * aer_seeds
    level_b_total_shots = level_b_aer_executions * aer_shots_per_seed

    est_level_a_primary_minutes = (train_max_statevector_evals * assumed_ms_per_statevector_eval) / (1000.0 * 60.0)
    est_level_a_with_sec_minutes = (total_max_statevector_evals * assumed_ms_per_statevector_eval) / (1000.0 * 60.0)
    est_level_b_hours = (level_b_aer_executions * assumed_sec_per_aer_circuit_run) / 3600.0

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
            "optimization_restarts": int(restarts),
            "max_evaluations_per_restart": int(max_evals_per_restart),
            "include_secondary_per_instance_test_optimization": bool(include_secondary_per_instance_test_opt),
            "aer_repetitions_per_circuit": int(aer_seeds),
            "aer_shots_per_repetition": int(aer_shots_per_seed),
            "aer_shots_per_circuit_total": int(aer_seeds * aer_shots_per_seed),
        },
        "level_a_ideal_statevector": {
            "primary_train_optimization_runs": int(train_opt_problems),
            "primary_train_restarts": int(train_opt_restarts),
            "primary_max_objective_evaluations": int(train_max_statevector_evals),
            "secondary_test_optimization_runs": int(sec_test_opt_problems),
            "secondary_test_restarts": int(sec_test_opt_restarts),
            "secondary_max_objective_evaluations": int(sec_test_max_statevector_evals),
            "frozen_policy_evaluation_circuits": int(level_a_transfer_circuits),
            "combined_max_statevector_executions": int(total_max_statevector_evals),
            "assumption_ms_per_statevector_eval": float(assumed_ms_per_statevector_eval),
            "estimated_primary_runtime_minutes": round(est_level_a_primary_minutes, 2),
            "estimated_combined_runtime_minutes": round(est_level_a_with_sec_minutes, 2),
            "note": "Estimated classical runtime only (NOT measured runtime).",
        },
        "level_b_frozen_aer_density_matrix": {
            "unique_transpiled_circuits": int(level_b_circuits),
            "aer_simulation_executions": int(level_b_aer_executions),
            "shots_per_execution": int(aer_shots_per_seed),
            "total_aer_shots": int(level_b_total_shots),
            "assumption_sec_per_aer_execution": float(assumed_sec_per_aer_circuit_run),
            "estimated_serial_runtime_hours": round(est_level_b_hours, 2),
            "note": "Estimated classical runtime only; serial wall-clock reduces linearly with multi-process workers.",
        },
        "level_c_future_qpu_proposal": {
            "authorized_in_cp14": False,
            "qpu_circuit_count_range": [int(qpu_candidate_circuits_min), int(qpu_candidate_circuits_max)],
            "shots_per_circuit": int(qpu_shots_per_circuit),
            "total_qpu_shots_range": [
                int(qpu_candidate_circuits_min * qpu_shots_per_circuit),
                int(qpu_candidate_circuits_max * qpu_shots_per_circuit),
            ],
            "note": "Strictly conditional on future account allocation check and explicit per-manifest user approval.",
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
    cp10_manifest = json.loads((root / "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json").read_text(encoding="utf-8"))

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
                "frozen_calibration_sha256": EXPECTED_CP10_SNAPSHOT_SHA256,
                "frozen_noise_model_sha256": EXPECTED_CP10_NOISE_MODEL_SHA256,
                "physical_layout": list(PREFERRED_PHYSICAL_SUBGRAPH_10Q),
                "transpiler_options": {
                    "optimization_level": 1,
                    "seed_transpiler": 42,
                    "dynamical_decoupling": False,
                    "twirling": False,
                },
                "historical_comparability_warning": (
                    "Do NOT pool CP-09 (2026-12-18 calibration 5f8f49ed..., 8192 shots) with CP-10/11/12 "
                    "(2026-12-19 calibration b66e897b..., [140..122] layout, 2048 shots) without explicit separation."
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
            "cost_normalization": "C_tilde = (C - C_min) / R_C where R_C = C_max - C_min; gamma_circuit = gamma_tilde / R_C.",
            "mixer_normalization": "beta_circuit = beta_tilde / Delta_total (4*sqrt(3) for one_hot/domain_wall; 2 for binary_grover).",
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
    """Validate internal consistency across protocol JSON, Markdown doc, CP-13 manifest, and source code."""
    root = repo_root or Path(__file__).resolve().parents[3]
    proto = json.loads((root / protocol_json_rel).read_text(encoding="utf-8"))
    md_text = (root / protocol_docs_rel).read_text(encoding="utf-8")
    manifest = json.loads((root / CP13_MANIFEST_REL).read_text(encoding="utf-8"))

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
        and ds_ref["split_seed"] == manifest["split_config"]["split_seed"] == CP13_SPLIT_SEED
    )

    # 3. Encodings match validated codebase
    enc_names = [e["encoding_name"] for e in proto["encodings_and_mixers"]]
    encodings_valid = enc_names == ["one_hot", "domain_wall", "binary_grover"]

    # 4. Budget internal arithmetic verification for Plan A & Plan B
    pa = proto["execution_plans"]["plan_a_conservative"]
    pb = proto["execution_plans"]["plan_b_full_benchmark"]
    plan_a_consistent = (
        pa["instances"]["total"] == 30
        and pa["level_a_ideal_statevector"]["primary_max_objective_evaluations"] == 15 * 3 * 2 * 4 * 200
        and pa["level_b_frozen_aer_density_matrix"]["unique_transpiled_circuits"] == 30 * 3 * 3
        and pa["level_b_frozen_aer_density_matrix"]["aer_simulation_executions"] == 270 * 5
        and pa["level_b_frozen_aer_density_matrix"]["total_aer_shots"] == 1350 * 2048
    )
    plan_b_consistent = (
        pb["instances"]["total"] == 75
        and pb["level_a_ideal_statevector"]["primary_max_objective_evaluations"] == 45 * 3 * 2 * 8 * 250
        and pb["level_a_ideal_statevector"]["secondary_max_objective_evaluations"] == 30 * 3 * 2 * 8 * 250
        and pb["level_b_frozen_aer_density_matrix"]["unique_transpiled_circuits"] == 75 * 3 * 3
        and pb["level_b_frozen_aer_density_matrix"]["aer_simulation_executions"] == 675 * 10
        and pb["level_b_frozen_aer_density_matrix"]["total_aer_shots"] == 6750 * 2048
    )

    # 5. Markdown agreement on critical configuration numbers
    md_agreement = (
        "75" in md_text
        and "45" in md_text
        and "30" in md_text
        and "540,000" in md_text
        and "13,824,000" in md_text
        and "72,000" in md_text
        and "2,764,800" in md_text
        and "COBYLA" in md_text
        and "sequence group" in md_text.lower()
        and "D->E" in md_text
        and "no quantum advantage" in md_text.lower()
    )

    # 6. Historical artifact immutability
    hashes_ok = all(
        _file_sha256(root / rel) == exp for rel, exp in proto["protected_artifact_hashes"].items()
    )

    checks = {
        "execution_disabled": execution_disabled,
        "dataset_matches_manifest": dataset_matches_manifest,
        "encodings_valid": encodings_valid,
        "plan_a_budget_consistent": plan_a_consistent,
        "plan_b_budget_consistent": plan_b_consistent,
        "markdown_matches_protocol_json": md_agreement,
        "protected_hashes_preserved": hashes_ok,
    }
    if not all(checks.values()):
        raise RuntimeError(f"CP-14 protocol consistency audit failed: {checks}")
    return checks
