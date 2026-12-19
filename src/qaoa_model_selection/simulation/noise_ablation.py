"""CP-12 noise-component sensitivity and controlled ablation analysis.

Constructs nine controlled noise-model variants independently from the immutable
frozen December 19 ``ibm_fez`` calibration snapshot, executes the exact CP-10
compiled QPY circuits across ten matched seeds (``2000..2009``, ``2,048`` shots/seed)
in ``AerSimulator(..., method='density_matrix')``, quantifies non-additive component
interactions, and performs exploratory reference comparisons against CP-10 QPU counts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from scipy.stats import t as student_t

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation.hardware_pilot import _binomial_wilson_95, collect_software_versions
from qaoa_model_selection.simulation.matched_validation import (
    CP11_SEED_SCHEDULE,
    CP11_SHOTS_PER_REP,
    EXPECTED_CIRCUIT_ORDER,
    EXPECTED_CP10_HW_RESULTS_REL,
    EXPECTED_CP10_MANIFEST_REL,
    EXPECTED_CP10_NOISE_MODEL_SHA256,
    EXPECTED_CP10_QPY_REL,
    EXPECTED_CP10_RECEIPT_REL,
    EXPECTED_CP10_SNAPSHOT_REL,
    EXPECTED_CP10_SNAPSHOT_SHA256,
    compute_conditional_feasible_tvd,
    compute_full_bitstring_tvd,
    exact_full_bitstring_ideal_distribution,
    load_and_verify_cp10_artifacts,
)
from qaoa_model_selection.simulation.noise_model import (
    build_backend_from_snapshot,
    compute_noise_model_sha256,
    compute_snapshot_sha256,
    inspect_noise_model,
    load_calibration_snapshot,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    TranspiledQAOAArtifact,
    evaluate_counts_metrics,
)
from qaoa_model_selection.simulation.reporting_audit import (
    CP11_1_RESULTS_REL_PATH,
    compute_two_proportion_inference,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector
from qaoa_model_selection.simulation.statistical_audit import (
    CP09_DOCS_REL_PATH,
    CP09_RESULTS_REL_PATH,
    CP11_RESULTS_REL_PATH,
    _recompute_counts_and_cost_stats,
    _summarize_bootstrap_estimator,
    newcombe_wilson_diff_ci95,
    run_two_sample_multinomial_bootstrap,
)

CP12_SCHEMA_VERSION = "1.0.0"
CP11_2_RESULTS_REL_PATH = "results/cp11_2_reporting_consistency_audit.json"
CP12_BOOTSTRAP_RESAMPLES = 2000
CP12_BOOTSTRAP_SEED = 20261219

# Unitary single-qubit gate names in ibm_fez Target (strictly excludes "measure", "reset", "delay").
ONE_QUBIT_UNITARY_GATES: frozenset[str] = frozenset({"id", "rz", "sx", "x", "xslow"})

VARIANT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "variant_id": "baseline",
        "code": "A",
        "description": "All modeled noise components enabled (1Q gate, CZ gate, readout, thermal relaxation).",
        "one_qubit_gate_error": True,
        "cz_gate_error": True,
        "readout_error": True,
        "thermal_relaxation": True,
    },
    {
        "variant_id": "ideal",
        "code": "B",
        "description": "All modeled noise disabled (exact noiseless finite-shot density_matrix sampling).",
        "one_qubit_gate_error": False,
        "cz_gate_error": False,
        "readout_error": False,
        "thermal_relaxation": False,
    },
    {
        "variant_id": "no_1q_error",
        "code": "C",
        "description": "One-qubit unitary gate errors disabled; CZ errors, readout errors, and thermal relaxation retained.",
        "one_qubit_gate_error": False,
        "cz_gate_error": True,
        "readout_error": True,
        "thermal_relaxation": True,
    },
    {
        "variant_id": "no_cz_error",
        "code": "D",
        "description": "Two-qubit CZ gate errors disabled; one-qubit errors, readout errors, and thermal relaxation retained.",
        "one_qubit_gate_error": True,
        "cz_gate_error": False,
        "readout_error": True,
        "thermal_relaxation": True,
    },
    {
        "variant_id": "no_readout_error",
        "code": "E",
        "description": "Readout assignment errors disabled; gate errors and thermal relaxation retained.",
        "one_qubit_gate_error": True,
        "cz_gate_error": True,
        "readout_error": False,
        "thermal_relaxation": True,
    },
    {
        "variant_id": "no_thermal_relaxation",
        "code": "F",
        "description": "Thermal relaxation disabled; depolarizing gate errors calibrated to snapshot infidelities and readout retained.",
        "one_qubit_gate_error": True,
        "cz_gate_error": True,
        "readout_error": True,
        "thermal_relaxation": False,
    },
    {
        "variant_id": "gate_only",
        "code": "G",
        "description": "Only 1Q and CZ gate errors enabled; readout and thermal relaxation disabled.",
        "one_qubit_gate_error": True,
        "cz_gate_error": True,
        "readout_error": False,
        "thermal_relaxation": False,
    },
    {
        "variant_id": "readout_only",
        "code": "H",
        "description": "Only readout assignment errors enabled; all gate errors and thermal relaxation disabled.",
        "one_qubit_gate_error": False,
        "cz_gate_error": False,
        "readout_error": True,
        "thermal_relaxation": False,
    },
    {
        "variant_id": "thermal_only",
        "code": "I",
        "description": "Only T1/T2 thermal relaxation enabled; all depolarizing gate errors and readout errors disabled.",
        "one_qubit_gate_error": False,
        "cz_gate_error": False,
        "readout_error": False,
        "thermal_relaxation": True,
    },
)

VARIANT_SPEC_BY_ID: dict[str, dict[str, Any]] = {v["variant_id"]: v for v in VARIANT_SPECS}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_ablation_noise_model(
    frozen_snapshot: Mapping[str, Any],
    variant_id: str,
) -> tuple[NoiseModel | None, dict[str, Any]]:
    """Independently construct an Aer ``NoiseModel`` for a CP-12 ablation variant.

    Never mutates ``frozen_snapshot``. Uses an in-memory deep copy when removing 1Q or CZ
    target gate errors so that ``measure`` readout entries, gate durations, T1/T2 values,
    and all untouched channels remain strictly identical to the baseline snapshot.
    """
    if variant_id not in VARIANT_SPEC_BY_ID:
        raise ValueError(
            f"Unknown ablation variant_id={variant_id!r}; expected one of {tuple(VARIANT_SPEC_BY_ID)}."
        )
    spec = VARIANT_SPEC_BY_ID[variant_id]
    one_q_ge = bool(spec["one_qubit_gate_error"])
    cz_ge = bool(spec["cz_gate_error"])
    ro_err = bool(spec["readout_error"])
    th_rel = bool(spec["thermal_relaxation"])

    if not any((one_q_ge, cz_ge, ro_err, th_rel)):
        return None, {
            "variant_id": variant_id,
            "code": spec["code"],
            "description": spec["description"],
            "config_flags": {
                "one_qubit_gate_error": False,
                "cz_gate_error": False,
                "readout_error": False,
                "thermal_relaxation": False,
            },
            "noise_model_sha256": None,
            "inspection": {"is_ideal": True, "total_error_entries": 0},
            "construction_warnings": [],
        }

    snap_copy = copy.deepcopy(dict(frozen_snapshot))
    if not one_q_ge and cz_ge:
        for g in snap_copy["gates"]:
            if g["gate"] in ONE_QUBIT_UNITARY_GATES:
                g["error"] = None
        snap_copy["snapshot_sha256"] = compute_snapshot_sha256(snap_copy)
        backend_for_nm = build_backend_from_snapshot(snap_copy)
        aer_gate_error_flag = True
    elif one_q_ge and not cz_ge:
        for g in snap_copy["gates"]:
            if g["gate"] == "cz":
                g["error"] = None
        snap_copy["snapshot_sha256"] = compute_snapshot_sha256(snap_copy)
        backend_for_nm = build_backend_from_snapshot(snap_copy)
        aer_gate_error_flag = True
    elif one_q_ge and cz_ge:
        backend_for_nm = build_backend_from_snapshot(snap_copy)
        aer_gate_error_flag = True
    else:
        # Both 1Q and CZ gate errors disabled
        backend_for_nm = build_backend_from_snapshot(snap_copy)
        aer_gate_error_flag = False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nm = NoiseModel.from_backend(
            backend_for_nm,
            gate_error=aer_gate_error_flag,
            readout_error=ro_err,
            thermal_relaxation=th_rel,
        )

    nm_sha = compute_noise_model_sha256(nm)
    insp = inspect_noise_model(nm)
    if variant_id == "baseline" and nm_sha != EXPECTED_CP10_NOISE_MODEL_SHA256:
        raise RuntimeError(
            f"Baseline noise model SHA-256 {nm_sha!r} != expected {EXPECTED_CP10_NOISE_MODEL_SHA256!r}."
        )

    return nm, {
        "variant_id": variant_id,
        "code": spec["code"],
        "description": spec["description"],
        "config_flags": {
            "one_qubit_gate_error": one_q_ge,
            "cz_gate_error": cz_ge,
            "readout_error": ro_err,
            "thermal_relaxation": th_rel,
        },
        "noise_model_sha256": nm_sha,
        "inspection": insp,
        "construction_warnings": [f"{type(w.message).__name__}: {w.message}" for w in caught],
    }


def verify_ablation_channel_isolation(
    variant_models: Mapping[str, NoiseModel | None],
) -> dict[str, Any]:
    """Verify mathematically that every ablation disables ONLY its intended channel(s)."""
    nm_base = variant_models["baseline"]
    nm_no_1q = variant_models["no_1q_error"]
    nm_no_cz = variant_models["no_cz_error"]
    nm_no_ro = variant_models["no_readout_error"]
    nm_no_th = variant_models["no_thermal_relaxation"]
    nm_gate_only = variant_models["gate_only"]
    nm_ro_only = variant_models["readout_only"]
    nm_th_only = variant_models["thermal_only"]
    assert nm_base is not None and nm_no_1q is not None and nm_no_cz is not None
    assert nm_no_ro is not None and nm_no_th is not None
    assert nm_gate_only is not None and nm_ro_only is not None and nm_th_only is not None
    assert variant_models["ideal"] is None

    def _entry_map(nm: NoiseModel) -> dict[tuple[str, tuple[str, ...], tuple[int, ...]], dict[str, Any]]:
        out: dict[tuple[str, tuple[str, ...], tuple[int, ...]], dict[str, Any]] = {}
        for e in nm.to_dict()["errors"]:
            key = (str(e["type"]), tuple(str(o) for o in e["operations"]), tuple(int(q) for q in e["gate_qubits"][0]))
            out[key] = {k: v for k, v in e.items() if k != "id"}
        return out

    def _entries_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return json.dumps(a, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) == json.dumps(
            b, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
        )

    m_base = _entry_map(nm_base)
    m_no1q = _entry_map(nm_no_1q)
    m_nocz = _entry_map(nm_no_cz)
    m_noro = _entry_map(nm_no_ro)
    m_noth = _entry_map(nm_no_th)
    m_gate = _entry_map(nm_gate_only)
    m_ro = _entry_map(nm_ro_only)
    m_th = _entry_map(nm_th_only)

    cz_keys = [k for k in m_base if k[1] == ("cz",)]
    oneq_keys = [k for k in m_base if k[1] in {("sx",), ("x",), ("id",)}]
    ro_keys = [k for k in m_base if k[0] == "roerror"]

    checks = {
        "ideal_is_noiseless": variant_models["ideal"] is None,
        "no_1q_preserves_cz_and_readout": (
            all(_entries_equal(m_base[k], m_no1q[k]) for k in cz_keys)
            and all(_entries_equal(m_base[k], m_no1q[k]) for k in ro_keys)
            and all(_entries_equal(m_th[k], m_no1q[k]) for k in oneq_keys)
        ),
        "no_cz_preserves_1q_and_readout": (
            all(_entries_equal(m_base[k], m_nocz[k]) for k in oneq_keys)
            and all(_entries_equal(m_base[k], m_nocz[k]) for k in ro_keys)
            and all(_entries_equal(m_th[k], m_nocz[k]) for k in cz_keys)
        ),
        "no_readout_preserves_all_qerrors_and_removes_roerror": (
            all(_entries_equal(m_base[k], m_noro[k]) for k in cz_keys + oneq_keys)
            and not any(k[0] == "roerror" for k in m_noro)
        ),
        "no_thermal_preserves_readout_and_removes_relaxation_pass": (
            all(_entries_equal(m_base[k], m_noth[k]) for k in ro_keys)
            and len(getattr(nm_no_th, "_custom_noise_passes", [])) == 0
        ),
        "gate_only_matches_no_thermal_without_readout": (
            all(_entries_equal(m_noth[k], m_gate[k]) for k in cz_keys + oneq_keys)
            and not any(k[0] == "roerror" for k in m_gate)
            and len(getattr(nm_gate_only, "_custom_noise_passes", [])) == 0
        ),
        "readout_only_matches_baseline_readout_with_zero_qerrors": (
            all(_entries_equal(m_base[k], m_ro[k]) for k in ro_keys)
            and all(k[0] == "roerror" for k in m_ro)
            and len(getattr(nm_ro_only, "_custom_noise_passes", [])) == 0
        ),
        "thermal_only_matches_baseline_no_gate_no_readout": (
            len(m_th) == 1756
            and not any(k[0] == "roerror" for k in m_th)
            and len(getattr(nm_th_only, "_custom_noise_passes", [])) == 1
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Ablation isolation verification failed: {checks}")
    return checks


def audit_baseline_noise_channels(
    snapshot: Mapping[str, Any],
    nm_base: NoiseModel,
    circuits: Sequence[QuantumCircuit],
) -> dict[str, Any]:
    """Document every baseline Aer channel, overlap rules, and calibration fields."""
    used_ops: dict[str, int] = {}
    for qc in circuits:
        for inst in qc.data:
            name = str(inst.operation.name)
            used_ops[name] = used_ops.get(name, 0) + 1

    active_qubits = sorted(
        {
            qc.find_bit(q).index
            for qc in circuits
            for inst in qc.data
            if inst.operation.name != "barrier"
            for q in inst.qubits
        }
    )
    t1_us = [float(snapshot["qubits"][q]["t1_seconds"]) * 1e6 for q in active_qubits]
    t2_us = [float(snapshot["qubits"][q]["t2_seconds"]) * 1e6 for q in active_qubits]
    ro_errs = [float(snapshot["qubits"][q]["readout_error"]) for q in active_qubits]

    return {
        "baseline_noise_model_sha256": compute_noise_model_sha256(nm_base),
        "channels": {
            "one_qubit_gates": {
                "instructions": ["id", "sx", "x"],
                "virtual_zero_error_instructions": ["rz"],
                "channel_structure": (
                    "Single-qubit depolarizing Pauli channel (4 terms) composed sequentially with "
                    "gate-duration thermal relaxation (3 Kraus/reset terms) calibrated so the combined "
                    "process infidelity matches snapshot gate error."
                ),
            },
            "two_qubit_gates": {
                "instructions": ["cz"],
                "channel_structure": (
                    "Two-qubit 16-term Pauli depolarizing channel composed sequentially with independent "
                    "per-qubit CZ-duration thermal relaxation (48 composed branches) matching snapshot CZ error."
                ),
            },
            "readout": {
                "instructions": ["measure"],
                "channel_structure": (
                    "Independent symmetric single-qubit readout assignment matrix [[1-e, e], [e, 1-e]] "
                    "applied exclusively to 'measure' instructions (no overlap with qerror)."
                ),
            },
            "thermal_relaxation_and_delays": {
                "custom_noise_passes": [type(p).__name__ for p in getattr(nm_base, "_custom_noise_passes", [])],
                "relaxation_noise_pass_target_ops": ["Delay"],
                "delay_count_in_submitted_qpy_circuits": used_ops.get("delay", 0),
                "mechanism_note": (
                    "Submitted CP-10 QPY circuits contain zero 'delay' instructions, so RelaxationNoisePass "
                    "is never triggered; modeled T1/T2 thermal relaxation acts solely through the gate-duration "
                    "thermal channels composed inside sx, x, and cz qerrors."
                ),
            },
        },
        "channel_composition_and_non_additivity_note": (
            "Gate depolarizing error and thermal relaxation are composed at the single-gate superoperator "
            "level calibrated to total Target gate error. Disabling thermal_relaxation in "
            "NoiseModel.from_backend(thermal_relaxation=False) reallocates the entire Target gate infidelity "
            "to symmetric depolarizing noise rather than keeping residual Pauli p_dep fixed; hence "
            "ablation effects are intrinsically non-additive."
        ),
        "active_subgraph_calibration_summary": {
            "physical_qubits": active_qubits,
            "t1_us_min_median_max": [min(t1_us), float(np.median(t1_us)), max(t1_us)],
            "t2_us_min_median_max": [min(t2_us), float(np.median(t2_us)), max(t2_us)],
            "readout_error_min_median_max": [min(ro_errs), float(np.median(ro_errs)), max(ro_errs)],
        },
        "unavailable_snapshot_fields_note": (
            "Chip-wide unavailable fields (frequency_hz on 156 qubits, t2_seconds on q72, and 780 gate-error / "
            "156 duration entries for delay, reset, reset_2, measure_reset, measure_reset_2) do not touch "
            "any active physical qubit or native gate in the 9 QPY circuits (100% calibration coverage)."
        ),
    }


def _run_variant_worker(args: tuple[str, dict[str, Any], list[dict[str, Any]], int, tuple[int, ...], list[list[float]], float, tuple[str, ...], tuple[str, ...], float]) -> tuple[str, dict[str, Any]]:
    """Run all 9 circuits x 10 seeds for one noise variant (process-safe)."""
    (
        variant_id,
        frozen_snapshot,
        circuit_specs,
        shots_per_rep,
        seed_schedule,
        raw_costs_list,
        gamma_s,
        optimal_labels,
        runner_up_labels,
        classical_min_cost,
    ) = args

    from qiskit import qpy as qk_qpy

    raw_costs = np.asarray(raw_costs_list, dtype=np.float64)
    nm, nm_meta = build_ablation_noise_model(frozen_snapshot, variant_id)
    sim = (
        AerSimulator(method="density_matrix", noise_model=nm, enable_truncation=True)
        if nm is not None
        else AerSimulator(method="density_matrix", enable_truncation=True)
    )

    enc_map: dict[str, BaseDiscreteEncoding] = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }

    qpy_path = Path(circuit_specs[0]["qpy_abs_path"])
    with qpy_path.open("rb") as f_qpy:
        circs = qk_qpy.load(f_qpy)

    per_circuit: dict[str, Any] = {}
    run_warnings: list[str] = []

    for c_spec, qc in zip(circuit_specs, circs):
        cid = str(c_spec["circuit_id"])
        enc = enc_map[str(c_spec["encoding_name"])]
        ideal_bs = {str(k): float(v) for k, v in c_spec["ideal_bs"].items()}
        ideal_feas_dist = {tuple(k.split("|")): float(v) for k, v in c_spec["ideal_feas_str"].items()}
        ideal_feas_str = {str(k): float(v) for k, v in c_spec["ideal_feas_str"].items()}

        rep_records: list[dict[str, Any]] = []
        pooled_counts: dict[str, int] = {}
        aer_md: dict[str, Any] = {}
        expected_active_q = 2 * enc.qubits_per_window

        for rep_idx, seed in enumerate(seed_schedule):
            with warnings.catch_warnings(record=True) as w_list:
                warnings.simplefilter("always")
                res = sim.run(qc, shots=shots_per_rep, seed_simulator=int(seed)).result()
            if rep_idx == 0 and variant_id != "ideal":
                for w in w_list:
                    msg = f"{cid}: {type(w.message).__name__}: {w.message}"
                    if msg not in run_warnings:
                        run_warnings.append(msg)

            rep_counts = {str(k).replace(" ", ""): int(v) for k, v in sorted(res.get_counts().items())}
            md = dict(res.results[0].metadata)
            if rep_idx == 0:
                active_q = int(md.get("num_qubits", qc.num_qubits))
                remapped = bool(md.get("remapped_qubits", False))
                if not remapped or active_q != expected_active_q:
                    raise RuntimeError(
                        f"Aer active subsystem truncation failed for ({variant_id}, {cid}): "
                        f"remapped={remapped}, active={active_q}, expected={expected_active_q}."
                    )
                aer_md = {
                    "declared_circuit_width": int(qc.num_qubits),
                    "active_simulated_qubits": active_q,
                    "remapped_qubits": remapped,
                    "method": str(md.get("method", "unknown")),
                    "noise": str(md.get("noise", "none")),
                    "required_memory_mb": md.get("required_memory_mb"),
                }

            for bs, cnt in rep_counts.items():
                pooled_counts[bs] = pooled_counts.get(bs, 0) + int(cnt)

            rep_probs = {bs: float(cnt) / float(shots_per_rep) for bs, cnt in rep_counts.items()}
            m_rep = evaluate_counts_metrics(
                counts=rep_counts,
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                ideal_feasible_distribution=ideal_feas_dist,
                optimal_labels=optimal_labels,
                runner_up_labels=runner_up_labels,
                classical_min_cost=classical_min_cost,
            )
            tvd_full_id = compute_full_bitstring_tvd(ideal_bs, rep_probs)
            rep_records.append(
                {
                    "repetition": rep_idx,
                    "seed": int(seed),
                    "total_shots": m_rep["total_shots"],
                    "feasible_shots": m_rep["feasible_shots"],
                    "invalid_shots": m_rep["invalid_shots"],
                    "feasible_probability": m_rep["feasible_probability"],
                    "invalid_probability": m_rep["invalid_probability"],
                    "optimal_probability": m_rep["optimal_probability"],
                    "runner_up_probability": m_rep["runner_up_probability"],
                    "conditional_expected_cost": m_rep["conditional_expected_cost"],
                    "conditional_optimality_gap": m_rep["conditional_optimality_gap"],
                    "tvd_full_vs_ideal": float(tvd_full_id),
                    "tvd_conditional_vs_ideal": m_rep["tvd_conditional_feasible_vs_ideal_statevector"],
                }
            )

        pooled_counts = dict(sorted(pooled_counts.items()))
        pooled_stats = _recompute_counts_and_cost_stats(
            pooled_counts,
            enc,
            raw_costs,
            gamma_s,
            classical_min_cost,
            optimal_labels,
            runner_up_labels,
        )
        pooled_tvd_full_id = compute_full_bitstring_tvd(ideal_bs, pooled_stats["raw_probabilities"])
        pooled_tvd_cond_id = compute_conditional_feasible_tvd(
            ideal_feas_str, pooled_stats["conditional_feasible_probabilities"]
        )

        def _agg(values: Sequence[float]) -> dict[str, float]:
            arr = np.asarray(values, dtype=np.float64)
            mean_v = float(np.mean(arr))
            sd_v = float(np.std(arr, ddof=1))
            sem_v = sd_v / math.sqrt(len(arr))
            hw = float(student_t.ppf(0.975, df=len(arr) - 1)) * sem_v
            return {
                "n_reps": len(arr),
                "mean": mean_v,
                "std": sd_v,
                "sem": sem_v,
                "ci95_t_low": mean_v - hw,
                "ci95_t_high": mean_v + hw,
                "ci95_t_halfwidth": hw,
            }

        per_circuit[cid] = {
            "aer_execution_metadata": aer_md,
            "pooled_raw_counts": pooled_counts,
            "pooled_metrics": {
                "total_shots": pooled_stats["total_shots"],
                "feasible_shots": pooled_stats["feasible_shots"],
                "invalid_shots": pooled_stats["invalid_shots"],
                "optimal_shots": pooled_stats["optimal_shots"],
                "runner_up_shots": pooled_stats["runner_up_shots"],
                "feasible_probability": pooled_stats["feasible_probability"],
                "invalid_probability": pooled_stats["invalid_probability"],
                "optimal_probability": pooled_stats["optimal_probability"],
                "runner_up_probability": pooled_stats["runner_up_probability"],
                "conditional_expected_cost": pooled_stats["conditional_expected_cost"],
                "conditional_expected_cost_se": pooled_stats["conditional_expected_cost_se"],
                "conditional_optimality_gap": pooled_stats["conditional_optimality_gap"],
                "tvd_full_vs_ideal": float(pooled_tvd_full_id),
                "tvd_conditional_vs_ideal": float(pooled_tvd_cond_id),
            },
            "aggregates": {
                "feasible_probability": _agg([r["feasible_probability"] for r in rep_records]),
                "invalid_probability": _agg([r["invalid_probability"] for r in rep_records]),
                "optimal_probability": _agg([r["optimal_probability"] for r in rep_records]),
                "runner_up_probability": _agg([r["runner_up_probability"] for r in rep_records]),
                "conditional_expected_cost": _agg([r["conditional_expected_cost"] for r in rep_records]),
                "conditional_optimality_gap": _agg([r["conditional_optimality_gap"] for r in rep_records]),
                "tvd_full_vs_ideal": _agg([r["tvd_full_vs_ideal"] for r in rep_records]),
                "tvd_conditional_vs_ideal": _agg([r["tvd_conditional_vs_ideal"] for r in rep_records]),
            },
            "repetitions": rep_records,
        }

    nm_meta["runtime_warnings"] = run_warnings
    return variant_id, {"noise_metadata": nm_meta, "circuits": per_circuit}


def _benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_vals = [1.0] * m
    prev_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_rev]
        rank = rank_rev + 1
        adj = min(prev_min, (float(m) / float(rank)) * float(p))
        q_vals[orig_idx] = adj
        prev_min = adj
    return q_vals


def _holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj_vals = [1.0] * m
    prev_max = 0.0
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(prev_max, float(m - rank_idx) * float(p)))
        adj_vals[orig_idx] = val
        prev_max = val
    return adj_vals


def run_cp12_noise_ablation(
    *,
    repo_root: Path | None = None,
    shots_per_rep: int = CP11_SHOTS_PER_REP,
    seed_schedule: Sequence[int] = CP11_SEED_SCHEDULE,
    bootstrap_resamples: int = CP12_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = CP12_BOOTSTRAP_SEED,
    max_workers: int = 3,
    output_json_rel: str | None = "results/cp12_noise_component_ablation.json",
) -> dict[str, Any]:
    """Execute the full CP-12 controlled noise-component sensitivity and ablation benchmark."""
    root = repo_root or Path(__file__).resolve().parents[3]

    # 1. Verify CP-11.2 prerequisite and immutable source artifact hashes.
    cp11_2_path = root / CP11_2_RESULTS_REL_PATH
    cp11_1_path = root / CP11_1_RESULTS_REL_PATH
    cp11_path = root / CP11_RESULTS_REL_PATH
    if not cp11_2_path.exists():
        raise FileNotFoundError(f"CP-11.2 prerequisite artifact missing: {cp11_2_path}")
    cp11_2 = json.loads(cp11_2_path.read_text(encoding="utf-8"))
    if not cp11_2["inference_consistency_summary"]["all_36_proportion_comparisons_primary_consistent"]:
        raise RuntimeError("CP-11.2 inference consistency audit gate did not pass.")

    cp10 = load_and_verify_cp10_artifacts(repo_root=root)
    snapshot_path = root / EXPECTED_CP10_SNAPSHOT_REL
    snapshot = load_calibration_snapshot(snapshot_path, verify_hash=True)
    if snapshot["snapshot_sha256"] != EXPECTED_CP10_SNAPSHOT_SHA256:
        raise RuntimeError("CP-10 frozen snapshot SHA-256 mismatch.")

    protected_paths = (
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
    source_hashes = {rel: _file_sha256(root / rel) for rel in protected_paths}

    # 2. Audit baseline channels and verify isolation across all 9 ablation variants.
    variant_models: dict[str, NoiseModel | None] = {}
    for spec in VARIANT_SPECS:
        vid = spec["variant_id"]
        nm, _ = build_ablation_noise_model(snapshot, vid)
        variant_models[vid] = nm

    isolation_checks = verify_ablation_channel_isolation(variant_models)
    assert variant_models["baseline"] is not None
    baseline_channel_audit = audit_baseline_noise_channels(
        snapshot, variant_models["baseline"], cp10.compiled_circuits
    )

    # 3. Regenerate CP-01 problem & CP-02 classical exact reference.
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05
    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=labels)
    assert ex_ref.best_labels is not None and ex_ref.second_best_labels is not None
    optimal_labels = ex_ref.best_labels
    runner_up_labels = ex_ref.second_best_labels
    optimal_key = "|".join(optimal_labels)
    runner_up_key = "|".join(runner_up_labels)

    enc_map: dict[str, BaseDiscreteEncoding] = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }

    qpy_abs = str(root / EXPECTED_CP10_QPY_REL)
    circuit_specs: list[dict[str, Any]] = []
    ideal_ref_by_cid: dict[str, dict[str, Any]] = {}
    for rec, qc in zip(cp10.manifest["circuits"], cp10.compiled_circuits):
        cid = str(rec["circuit_id"])
        enc = enc_map[str(rec["encoding_name"])]
        p_rec = rec["parameters"]
        art = build_qaoa_circuit(
            enc, raw_costs, gamma_s, p_rec["circuit_gammas"], p_rec["circuit_betas"], trotter_steps=1
        )
        sv_ref = evaluate_qaoa_statevector(art)
        # Re-use QPY ideal bitstring mapping directly
        qpy_art = TranspiledQAOAArtifact(
            encoding_name=enc.name,
            depth_p=int(rec["depth_p"]),
            logical_circuit=qc,
            compiled_circuit=qc,
            physical_qubits=tuple(int(q) for q in rec["physical_qubits"]),
            initial_layout=tuple(int(q) for q in rec["initial_layout"]),
            clbit_to_physical_qubit={int(k): int(v) for k, v in rec["clbit_to_physical_qubit"].items()},
            transpiler_options={"source": "exact_qpy_bundle"},
            compiled_width=int(qc.num_qubits),
            transpiled_depth=int(rec["transpiled_depth"]),
            one_qubit_gate_count=int(rec["one_qubit_gate_count"]),
            two_qubit_gate_count=int(rec["two_qubit_gate_count"]),
            cz_count=int(rec["cz_count"]),
            swap_count=int(rec["swap_count"]),
            decomposed_gate_counts=dict(rec["decomposed_gate_counts"]),
            two_qubit_edge_counts={},
            calibration_audit={},
        )
        ideal_bs = exact_full_bitstring_ideal_distribution(qpy_art, enc, num_windows=2)
        ideal_feas_str = {"|".join(k): float(v) for k, v in sorted(sv_ref.feasible_distribution.items())}
        ideal_ref_by_cid[cid] = {
            "encoding_name": enc.name,
            "depth_p": int(rec["depth_p"]),
            "ideal_bs": ideal_bs,
            "ideal_feas_str": ideal_feas_str,
            "expected_cost": float(sv_ref.expected_objective),
            "optimal_probability": float(sv_ref.optimal_assignment_probability),
            "runner_up_probability": float(sv_ref.feasible_distribution[runner_up_labels]),
        }
        circuit_specs.append(
            {
                "qpy_abs_path": qpy_abs,
                "circuit_id": cid,
                "encoding_name": enc.name,
                "depth_p": int(rec["depth_p"]),
                "ideal_bs": ideal_bs,
                "ideal_feas_str": ideal_feas_str,
            }
        )

    # 4. Run all 9 variants x 9 circuits x 10 seeds (matched seeds 2000..2009, 2048 shots/seed).
    worker_tasks = [
        (
            spec["variant_id"],
            snapshot,
            circuit_specs,
            int(shots_per_rep),
            tuple(int(s) for s in seed_schedule),
            raw_costs.tolist(),
            gamma_s,
            optimal_labels,
            runner_up_labels,
            float(ex_ref.min_cost),
        )
        for spec in VARIANT_SPECS
    ]

    variant_results: dict[str, dict[str, Any]] = {}
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for vid, vres in pool.map(_run_variant_worker, worker_tasks):
                variant_results[vid] = vres
    else:
        for task_args in worker_tasks:
            vid, vres = _run_variant_worker(task_args)
            variant_results[vid] = vres

    # 5. Verify baseline reproduction against original CP-11 JSON (exact match expected on identical seeds).
    cp11_orig = json.loads(cp11_path.read_text(encoding="utf-8"))
    baseline_repro_check: dict[str, Any] = {}
    for c_orig in cp11_orig["circuits"]:
        cid = c_orig["circuit_id"]
        c_new = variant_results["baseline"]["circuits"][cid]
        if c_new["pooled_raw_counts"] != c_orig["matched_aer"]["pooled_raw_counts"]:
            raise RuntimeError(f"Baseline pooled_raw_counts mismatch vs CP-11 for {cid}!")
        baseline_repro_check[cid] = {
            "exact_pooled_counts_match": True,
            "feasible_prob_diff": abs(
                c_new["pooled_metrics"]["feasible_probability"]
                - c_orig["matched_aer"]["aggregates"]["feasible_probability"]["mean"]
            ),
            "cond_cost_diff": abs(
                c_new["pooled_metrics"]["conditional_expected_cost"]
                - c_orig["matched_aer"]["aggregates"]["conditional_expected_cost"]["mean"]
            ),
        }

    # 6. Compute delta metrics vs baseline, 2-sample bootstrap/Newcombe CIs, and non-additive interactions.
    ablation_deltas: dict[str, dict[str, Any]] = {}
    p_vals_feas: list[tuple[str, str, float]] = []
    p_vals_opt: list[tuple[str, str, float]] = []

    for cid in EXPECTED_CIRCUIT_ORDER:
        id_info = ideal_ref_by_cid[cid]
        enc = enc_map[id_info["encoding_name"]]
        base_c = variant_results["baseline"]["circuits"][cid]
        base_pm = base_c["pooled_metrics"]
        base_agg = base_c["aggregates"]
        base_counts = base_c["pooled_raw_counts"]

        ablation_deltas[cid] = {}
        for spec in VARIANT_SPECS:
            vid = spec["variant_id"]
            if vid == "baseline":
                continue
            vc = variant_results[vid]["circuits"][cid]
            vpm = vc["pooled_metrics"]
            vagg = vc["aggregates"]
            vcounts = vc["pooled_raw_counts"]

            inf_feas = compute_two_proportion_inference(
                vpm["feasible_shots"],
                vpm["total_shots"],
                base_pm["feasible_shots"],
                base_pm["total_shots"],
                aer_rep_sem=vagg["feasible_probability"]["sem"],
            )
            inf_opt = compute_two_proportion_inference(
                vpm["optimal_shots"],
                vpm["total_shots"],
                base_pm["optimal_shots"],
                base_pm["total_shots"],
                aer_rep_sem=vagg["optimal_probability"]["sem"],
            )
            inf_run = compute_two_proportion_inference(
                vpm["runner_up_shots"],
                vpm["total_shots"],
                base_pm["runner_up_shots"],
                base_pm["total_shots"],
                aer_rep_sem=vagg["runner_up_probability"]["sem"],
            )

            boot_comp = run_two_sample_multinomial_bootstrap(
                aer_pooled_counts=base_counts,
                qpu_counts=vcounts,
                ideal_bitstring_probs=id_info["ideal_bs"],
                ideal_feasible_dist=id_info["ideal_feas_str"],
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                optimal_key=optimal_key,
                runner_up_key=runner_up_key,
                n_resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            )

            # Note in run_two_sample_multinomial_bootstrap above:
            # "qpu" slot holds variant `vid` and "aer" slot holds `baseline`, so
            # qpu_minus_aer_differences gives exact (ablation - baseline)!
            delta_tvd_full = float(vpm["tvd_full_vs_ideal"] - base_pm["tvd_full_vs_ideal"])
            delta_tvd_cond = float(vpm["tvd_conditional_vs_ideal"] - base_pm["tvd_conditional_vs_ideal"])

            # Construct bootstrap delta TVDs cleanly using paired bootstrap mean differences / CIs
            ablation_deltas[cid][vid] = {
                "delta_feasible_probability": {
                    "delta": float(vpm["feasible_probability"] - base_pm["feasible_probability"]),
                    "newcombe_ci95": inf_feas["newcombe_wilson_ci95"],
                    "pooled_score_p": inf_feas["pooled_score_test"]["p_value"],
                    "interpretation": "positive_means_improvement",
                },
                "delta_invalid_probability": {
                    "delta": float(vpm["invalid_probability"] - base_pm["invalid_probability"]),
                    "newcombe_ci95": [-inf_feas["newcombe_wilson_ci95"][1], -inf_feas["newcombe_wilson_ci95"][0]],
                    "interpretation": "negative_means_improvement",
                },
                "delta_optimal_probability": {
                    "delta": float(vpm["optimal_probability"] - base_pm["optimal_probability"]),
                    "newcombe_ci95": inf_opt["newcombe_wilson_ci95"],
                    "pooled_score_p": inf_opt["pooled_score_test"]["p_value"],
                    "interpretation": "positive_means_improvement",
                },
                "delta_runner_up_probability": {
                    "delta": float(vpm["runner_up_probability"] - base_pm["runner_up_probability"]),
                    "newcombe_ci95": inf_run["newcombe_wilson_ci95"],
                    "pooled_score_p": inf_run["pooled_score_test"]["p_value"],
                },
                "delta_conditional_expected_cost": {
                    "delta": float(vpm["conditional_expected_cost"] - base_pm["conditional_expected_cost"]),
                    "bootstrap": boot_comp["qpu_minus_aer_differences"]["conditional_expected_cost"],
                    "interpretation": "negative_means_improvement",
                },
                "delta_tvd_full_vs_ideal": {
                    "delta": delta_tvd_full,
                    "interpretation": "negative_means_closer_to_ideal",
                },
                "delta_tvd_conditional_vs_ideal": {
                    "delta": delta_tvd_cond,
                    "interpretation": "negative_means_closer_to_ideal",
                },
            }
            p_vals_feas.append((cid, vid, inf_feas["pooled_score_test"]["p_value"]))
            p_vals_opt.append((cid, vid, inf_opt["pooled_score_test"]["p_value"]))

    # Multiplicity adjustments across all 72 non-baseline comparisons (BH-FDR & Holm-Bonferroni)
    bh_feas = _benjamini_hochberg_fdr([x[2] for x in p_vals_feas])
    holm_feas = _holm_bonferroni([x[2] for x in p_vals_feas])
    bh_opt = _benjamini_hochberg_fdr([x[2] for x in p_vals_opt])
    holm_opt = _holm_bonferroni([x[2] for x in p_vals_opt])

    for (cid, vid, _), qf, hf in zip(p_vals_feas, bh_feas, holm_feas):
        ablation_deltas[cid][vid]["delta_feasible_probability"]["bh_fdr_q"] = float(qf)
        ablation_deltas[cid][vid]["delta_feasible_probability"]["holm_adjusted_p"] = float(hf)
    for (cid, vid, _), qo, ho in zip(p_vals_opt, bh_opt, holm_opt):
        ablation_deltas[cid][vid]["delta_optimal_probability"]["bh_fdr_q"] = float(qo)
        ablation_deltas[cid][vid]["delta_optimal_probability"]["holm_adjusted_p"] = float(ho)

    # 7. Non-additivity & interaction analysis per circuit
    interactions: dict[str, Any] = {}
    for cid in EXPECTED_CIRCUIT_ORDER:
        id_m = variant_results["ideal"]["circuits"][cid]["pooled_metrics"]
        ba_m = variant_results["baseline"]["circuits"][cid]["pooled_metrics"]
        dl = ablation_deltas[cid]

        def _interact_for(metric_key: str) -> dict[str, float]:
            d_ideal_minus_base = float(id_m[metric_key] - ba_m[metric_key])
            sum_4_abl = float(
                variant_results["no_1q_error"]["circuits"][cid]["pooled_metrics"][metric_key]
                + variant_results["no_cz_error"]["circuits"][cid]["pooled_metrics"][metric_key]
                + variant_results["no_readout_error"]["circuits"][cid]["pooled_metrics"][metric_key]
                + variant_results["no_thermal_relaxation"]["circuits"][cid]["pooled_metrics"][metric_key]
                - 4.0 * ba_m[metric_key]
            )
            # Single-component degradations from ideal: M_only - M_ideal
            deg_base = float(ba_m[metric_key] - id_m[metric_key])
            deg_gate = float(variant_results["gate_only"]["circuits"][cid]["pooled_metrics"][metric_key] - id_m[metric_key])
            deg_ro = float(variant_results["readout_only"]["circuits"][cid]["pooled_metrics"][metric_key] - id_m[metric_key])
            deg_th = float(variant_results["thermal_only"]["circuits"][cid]["pooled_metrics"][metric_key] - id_m[metric_key])
            sum_single_deg = deg_gate + deg_ro + deg_th
            return {
                "total_ideal_minus_baseline": d_ideal_minus_base,
                "sum_four_ablation_gains": sum_4_abl,
                "ablation_interaction_residual": float(d_ideal_minus_base - sum_4_abl),
                "degradation_baseline_minus_ideal": deg_base,
                "degradation_gate_only": deg_gate,
                "degradation_readout_only": deg_ro,
                "degradation_thermal_only": deg_th,
                "sum_three_single_component_degradations": sum_single_deg,
                "single_component_interaction_residual": float(deg_base - sum_single_deg),
            }

        interactions[cid] = {
            "feasible_probability": _interact_for("feasible_probability"),
            "optimal_probability": _interact_for("optimal_probability"),
            "conditional_expected_cost": _interact_for("conditional_expected_cost"),
            "tvd_full_vs_ideal": _interact_for("tvd_full_vs_ideal"),
        }

    # 8. Exploratory p=2 comparison against CP-10 physical QPU measurements (reference only).
    hw_by_cid = {str(c["circuit_id"]): c for c in cp10.hardware_results["circuits"]}
    exploratory_qpu_p2: dict[str, Any] = {}
    for cid in ("one_hot_p2", "domain_wall_p2", "binary_grover_p2"):
        hw_c = hw_by_cid[cid]
        qpu_counts = {str(k).replace(" ", ""): int(v) for k, v in hw_c["raw_counts"].items()}
        qpu_probs = {bs: float(c) / float(sum(qpu_counts.values())) for bs, c in qpu_counts.items()}
        qpu_m = hw_c["metrics"]
        comp_rows: dict[str, Any] = {}
        for spec in VARIANT_SPECS:
            vid = spec["variant_id"]
            vc = variant_results[vid]["circuits"][cid]
            vpm = vc["pooled_metrics"]
            vprobs = {
                bs: float(c) / float(vpm["total_shots"]) for bs, c in vc["pooled_raw_counts"].items()
            }
            comp_rows[vid] = {
                "variant_feasible_probability": vpm["feasible_probability"],
                "qpu_feasible_probability": qpu_m["feasible_probability"],
                "variant_optimal_probability": vpm["optimal_probability"],
                "qpu_optimal_probability": qpu_m["optimal_probability"],
                "variant_conditional_expected_cost": vpm["conditional_expected_cost"],
                "qpu_conditional_expected_cost": qpu_m["conditional_expected_cost"],
                "tvd_full_variant_vs_qpu": float(compute_full_bitstring_tvd(vprobs, qpu_probs)),
            }
        exploratory_qpu_p2[cid] = comp_rows

    payload: dict[str, Any] = {
        "schema_version": CP12_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": collect_software_versions(),
        "source_artifact_hashes": source_hashes,
        "baseline_noise_audit": baseline_channel_audit,
        "ablation_isolation_checks": isolation_checks,
        "baseline_cp11_reproduction_check": baseline_repro_check,
        "simulation_config": {
            "method": "density_matrix",
            "enable_truncation": True,
            "shots_per_repetition": int(shots_per_rep),
            "num_repetitions": len(seed_schedule),
            "seed_schedule": [int(s) for s in seed_schedule],
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_seed": int(bootstrap_seed),
            "retranspiled": False,
        },
        "sign_convention": {
            "delta_formula": "Delta_M = M_ablation - M_baseline",
            "feasible_and_optimal_prob": "Positive Delta means higher (better) than baseline.",
            "invalid_prob_cond_cost_and_tvd": "Negative Delta means lower (better) than baseline.",
        },
        "problem_reference": {
            "classical_optimum_labels": list(optimal_labels),
            "classical_min_cost": float(ex_ref.min_cost),
            "classical_runner_up_labels": list(runner_up_labels),
            "classical_runner_up_cost": float(ex_ref.runner_up_cost),
        },
        "ideal_statevector_references": ideal_ref_by_cid,
        "variants": {spec["variant_id"]: variant_results[spec["variant_id"]] for spec in VARIANT_SPECS},
        "ablation_deltas_vs_baseline": ablation_deltas,
        "interaction_analysis": interactions,
        "exploratory_p2_vs_cp10_qpu": {
            "note": (
                "Exploratory reference against the single CP-10 ibm_fez QPU job (dcjahae3bgfs73doqkgg). "
                "The frozen baseline remains the primary model; improved agreement in an ablation does "
                "not establish physical causation or justify tuning."
            ),
            "circuits": exploratory_qpu_p2,
        },
    }

    if output_json_rel is not None:
        out_path = root / output_json_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return payload
