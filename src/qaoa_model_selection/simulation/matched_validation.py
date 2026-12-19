"""CP-11 matched-calibration Aer simulation and physical IBM QPU validation.

This module performs a strictly offline, confounder-free comparison between:

1. Exact ideal distributions reconstructed directly from the submitted QPY circuits,
2. Local Qiskit Aer ``density_matrix`` noise simulations driven by the exact frozen
   December 19 ``ibm_fez`` calibration snapshot and exact submitted QPY circuits, and
3. The immutable CP-10 physical ``ibm_fez`` hardware measurements (job ``dcjahae3bgfs73doqkgg``).

No live IBM Quantum service is contacted, no calibration is refreshed, no circuits
are re-transpiled, and no QPU jobs are submitted.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, qpy
from qiskit_aer import AerSimulator
from scipy.stats import norm, t as student_t

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation.hardware_pilot import (
    CP09_RESULTS_REL_PATH,
    _binomial_wilson_95,
    collect_software_versions,
    compute_circuit_sha256,
    compute_preflight_manifest_sha256,
)
from qaoa_model_selection.simulation.noise_model import (
    audit_transpiled_gate_calibration,
    reconstruct_frozen_backend_and_noise_model,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    TranspiledQAOAArtifact,
    _aggregate_metric,
    decode_bitstring_to_labels,
    evaluate_counts_metrics,
    extract_compiled_noiseless_probabilities,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

CP11_SCHEMA_VERSION = "1.0.0"

EXPECTED_CP10_JOB_ID = "dcjahae3bgfs73doqkgg"
EXPECTED_CP10_BACKEND_NAME = "ibm_fez"
EXPECTED_CP10_SNAPSHOT_REL = "configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json"
EXPECTED_CP10_SNAPSHOT_SHA256 = "8679a79a6323b5c07ef15acc11ef390cf1aef1899c0f780416d3f2907ee3c511"
EXPECTED_CP10_NOISE_MODEL_SHA256 = "b66e897b813a46c3f46ca9a1d26f3a6ad9ca7db7d9c934329d211bdb0268c25a"
EXPECTED_CP10_MANIFEST_REL = "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json"
EXPECTED_CP10_MANIFEST_SHA256 = "8d6c9c0e8a49124d12913ce17d14eae915c76b5f4df919aba591da190599c4f6"
EXPECTED_CP10_QPY_REL = "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy"
EXPECTED_CP10_QPY_SHA256 = "002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed"
EXPECTED_CP10_HW_RESULTS_REL = "results/cp10_qpu_hardware_results.json"
EXPECTED_CP10_RECEIPT_REL = "results/cp10_submitted_job_receipt.json"

EXPECTED_CIRCUIT_ORDER: tuple[str, ...] = (
    "one_hot_p0",
    "one_hot_p1",
    "one_hot_p2",
    "domain_wall_p0",
    "domain_wall_p1",
    "domain_wall_p2",
    "binary_grover_p0",
    "binary_grover_p1",
    "binary_grover_p2",
)

CP11_SHOTS_PER_REP = 2048
CP11_SEED_SCHEDULE: tuple[int, ...] = tuple(2000 + i for i in range(10))
CP11_BOOTSTRAP_RESAMPLES = 2000
CP11_BOOTSTRAP_SEED = 20261219


@dataclass(frozen=True)
class VerifiedCP10Artifacts:
    """Verified immutable CP-10 artifacts loaded strictly from disk."""

    manifest: dict[str, Any]
    hardware_results: dict[str, Any]
    job_receipt: dict[str, Any]
    compiled_circuits: tuple[QuantumCircuit, ...]
    qpy_file_sha256: str
    hardware_file_sha256: str
    receipt_file_sha256: str


def _encoding_registry() -> dict[str, BaseDiscreteEncoding]:
    return {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_snapshot_calibration_gaps(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Enumerate all missing or unavailable calibration fields in a frozen snapshot."""
    qubit_missing_counts: dict[str, int] = {}
    qubit_missing_indices: dict[str, list[int]] = {}
    for q_entry in snapshot.get("qubits", []):
        q_idx = int(q_entry["qubit"])
        for field in ("t1_seconds", "t2_seconds", "readout_error", "frequency_hz"):
            if q_entry.get(field) is None:
                qubit_missing_counts[field] = qubit_missing_counts.get(field, 0) + 1
                qubit_missing_indices.setdefault(field, []).append(q_idx)

    gate_missing_counts: dict[str, dict[str, int]] = {}
    total_gate_error_missing = 0
    total_gate_duration_missing = 0
    for g_entry in snapshot.get("gates", []):
        op = str(g_entry["gate"])
        if g_entry.get("error") is None:
            total_gate_error_missing += 1
            gate_missing_counts.setdefault(op, {"error_missing": 0, "duration_missing": 0})
            gate_missing_counts[op]["error_missing"] += 1
        if g_entry.get("duration_seconds") is None:
            total_gate_duration_missing += 1
            gate_missing_counts.setdefault(op, {"error_missing": 0, "duration_missing": 0})
            gate_missing_counts[op]["duration_missing"] += 1

    return {
        "num_qubits": int(snapshot["num_qubits"]),
        "num_gate_records": len(snapshot.get("gates", [])),
        "qubit_missing_field_counts": dict(sorted(qubit_missing_counts.items())),
        "qubit_missing_indices_non_frequency": {
            k: v for k, v in sorted(qubit_missing_indices.items()) if k != "frequency_hz"
        },
        "total_gate_error_missing": total_gate_error_missing,
        "total_gate_duration_missing": total_gate_duration_missing,
        "gate_missing_by_operation": dict(sorted(gate_missing_counts.items())),
    }


def extract_clbit_to_physical_qubit(circuit: QuantumCircuit) -> dict[int, int]:
    """Extract classical-bit-index to physical-qubit-index mapping from terminal measurements."""
    mapping: dict[int, int] = {}
    for inst in circuit.data:
        if inst.operation.name == "measure":
            q_idx = int(circuit.find_bit(inst.qubits[0]).index)
            c_idx = int(circuit.find_bit(inst.clbits[0]).index)
            mapping[c_idx] = q_idx
    return dict(sorted(mapping.items()))


def load_and_verify_cp10_artifacts(
    *,
    repo_root: Path | None = None,
    manifest_rel: str = EXPECTED_CP10_MANIFEST_REL,
    qpy_rel: str = EXPECTED_CP10_QPY_REL,
    hw_results_rel: str = EXPECTED_CP10_HW_RESULTS_REL,
    receipt_rel: str = EXPECTED_CP10_RECEIPT_REL,
    expected_job_id: str = EXPECTED_CP10_JOB_ID,
    expected_manifest_sha256: str = EXPECTED_CP10_MANIFEST_SHA256,
    expected_qpy_sha256: str = EXPECTED_CP10_QPY_SHA256,
) -> VerifiedCP10Artifacts:
    """Load and cryptographically verify immutable CP-10 manifest, QPY, receipt, and QPU data."""
    root = repo_root or Path(__file__).resolve().parents[3]
    manifest_path = root / manifest_rel
    qpy_path = root / qpy_rel
    hw_path = root / hw_results_rel
    receipt_path = root / receipt_rel

    for p in (manifest_path, qpy_path, hw_path, receipt_path):
        if not p.exists():
            raise FileNotFoundError(f"Required immutable CP-10 artifact missing: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    computed_manifest_sha = compute_preflight_manifest_sha256(manifest)
    if manifest.get("manifest_sha256") != computed_manifest_sha:
        raise ValueError(
            f"Manifest self-hash mismatch: stored {manifest.get('manifest_sha256')!r} "
            f"!= computed {computed_manifest_sha!r}."
        )
    if computed_manifest_sha != expected_manifest_sha256:
        raise ValueError(
            f"Manifest SHA-256 {computed_manifest_sha!r} != expected {expected_manifest_sha256!r}."
        )

    qpy_sha = _file_sha256(qpy_path)
    if qpy_sha != expected_qpy_sha256:
        raise ValueError(f"QPY SHA-256 {qpy_sha!r} != expected {expected_qpy_sha256!r}.")
    if manifest["submission_plan"]["compiled_qpy_sha256"] != qpy_sha:
        raise ValueError("Manifest compiled_qpy_sha256 does not match QPY file on disk.")

    with qpy_path.open("rb") as f_qpy:
        loaded_circuits = tuple(qpy.load(f_qpy))
    if len(loaded_circuits) != len(EXPECTED_CIRCUIT_ORDER):
        raise ValueError(
            f"Expected {len(EXPECTED_CIRCUIT_ORDER)} QPY circuits, loaded {len(loaded_circuits)}."
        )

    hardware_results = json.loads(hw_path.read_text(encoding="utf-8"))
    job_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    if job_receipt.get("job_id") != expected_job_id:
        raise ValueError(f"Receipt job_id {job_receipt.get('job_id')!r} != {expected_job_id!r}.")
    if hardware_results["job_metadata"].get("job_id") != expected_job_id:
        raise ValueError(
            f"Hardware results job_id {hardware_results['job_metadata'].get('job_id')!r} != {expected_job_id!r}."
        )
    if job_receipt.get("backend_name") != EXPECTED_CP10_BACKEND_NAME:
        raise ValueError(
            f"Receipt backend_name {job_receipt.get('backend_name')!r} != {EXPECTED_CP10_BACKEND_NAME!r}."
        )
    if hardware_results["job_metadata"].get("backend_name") != EXPECTED_CP10_BACKEND_NAME:
        raise ValueError("Hardware results backend_name does not match ibm_fez.")
    if hardware_results["job_metadata"].get("final_job_status") != "DONE":
        raise ValueError(
            f"Hardware job final status must be 'DONE', got {hardware_results['job_metadata'].get('final_job_status')!r}."
        )
    if hardware_results.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("Hardware results manifest_sha256 mismatch.")
    if job_receipt.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("Job receipt manifest_sha256 mismatch.")

    if tuple(manifest["submission_plan"]["pub_order"]) != EXPECTED_CIRCUIT_ORDER:
        raise ValueError("Manifest PUB order differs from expected 9-circuit order.")
    if tuple(hardware_results["job_metadata"]["submitted_circuit_ids"]) != EXPECTED_CIRCUIT_ORDER:
        raise ValueError("Hardware submitted_circuit_ids order differs from expected order.")
    if tuple(c["circuit_id"] for c in hardware_results["circuits"]) != EXPECTED_CIRCUIT_ORDER:
        raise ValueError("Hardware circuit result list order differs from expected order.")

    enc_map = _encoding_registry()
    for idx, (rec, qc, hw_rec) in enumerate(
        zip(manifest["circuits"], loaded_circuits, hardware_results["circuits"])
    ):
        cid = EXPECTED_CIRCUIT_ORDER[idx]
        if rec["circuit_id"] != cid or hw_rec["circuit_id"] != cid:
            raise ValueError(f"Circuit ID mismatch at position {idx}: {rec['circuit_id']} vs {hw_rec['circuit_id']}.")
        actual_c_sha = compute_circuit_sha256(qc)
        if actual_c_sha != rec["compiled_circuit_sha256"]:
            raise ValueError(
                f"QPY circuit {idx} ({cid}) SHA-256 mismatch: {actual_c_sha!r} != {rec['compiled_circuit_sha256']!r}."
            )
        clbit_phys = extract_clbit_to_physical_qubit(qc)
        expected_clbit_phys = {int(k): int(v) for k, v in rec["clbit_to_physical_qubit"].items()}
        if clbit_phys != expected_clbit_phys:
            raise ValueError(
                f"QPY measurement mapping mismatch for {cid}: {clbit_phys} != {expected_clbit_phys}."
            )
        enc = enc_map[str(rec["encoding_name"])]
        expected_n_bits = 2 * enc.qubits_per_window
        if qc.num_clbits != expected_n_bits:
            raise ValueError(f"{cid}: expected {expected_n_bits} classical bits, got {qc.num_clbits}.")
        hw_shots = sum(int(v) for v in hw_rec["raw_counts"].values())
        if hw_shots != CP11_SHOTS_PER_REP:
            raise ValueError(f"{cid}: hardware raw_counts sum to {hw_shots} != {CP11_SHOTS_PER_REP}.")
        for bs in hw_rec["raw_counts"]:
            if len(str(bs).replace(" ", "")) != expected_n_bits:
                raise ValueError(f"{cid}: invalid hardware bitstring length for {bs!r}.")

    return VerifiedCP10Artifacts(
        manifest=manifest,
        hardware_results=hardware_results,
        job_receipt=job_receipt,
        compiled_circuits=loaded_circuits,
        qpy_file_sha256=qpy_sha,
        hardware_file_sha256=_file_sha256(hw_path),
        receipt_file_sha256=_file_sha256(receipt_path),
    )


def build_transpiled_artifact_from_qpy(
    circuit: QuantumCircuit,
    manifest_record: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> TranspiledQAOAArtifact:
    """Wrap an already-compiled QPY circuit without calling ``transpile``."""
    cal_audit = audit_transpiled_gate_calibration(circuit, snapshot)
    if not cal_audit["all_used_instructions_covered"]:
        raise RuntimeError(
            f"Compiled QPY circuit {manifest_record['circuit_id']} uses uncalibrated operations or qubits: "
            f"{cal_audit['uncalibrated_instructions']} / {cal_audit['qubits_missing_relaxation_or_readout']}"
        )

    clbit_to_phys = extract_clbit_to_physical_qubit(circuit)
    one_q = 0
    two_q = 0
    edges: dict[str, int] = {}
    for inst in circuit.data:
        name = str(inst.operation.name)
        if name in {"barrier", "measure"}:
            continue
        if len(inst.qubits) == 1:
            one_q += 1
        elif len(inst.qubits) == 2:
            two_q += 1
            qa = circuit.find_bit(inst.qubits[0]).index
            qb = circuit.find_bit(inst.qubits[1]).index
            ek = f"{min(qa, qb)}-{max(qa, qb)}"
            edges[ek] = edges.get(ek, 0) + 1

    op_counts = {str(k): int(v) for k, v in sorted(circuit.count_ops().items())}
    return TranspiledQAOAArtifact(
        encoding_name=str(manifest_record["encoding_name"]),
        depth_p=int(manifest_record["depth_p"]),
        logical_circuit=circuit,
        compiled_circuit=circuit,
        physical_qubits=tuple(int(q) for q in manifest_record["physical_qubits"]),
        initial_layout=tuple(int(q) for q in manifest_record["initial_layout"]),
        clbit_to_physical_qubit=clbit_to_phys,
        transpiler_options={
            "source": "exact_qpy_bundle",
            "compiled_circuit_sha256": str(manifest_record["compiled_circuit_sha256"]),
        },
        compiled_width=int(circuit.num_qubits),
        transpiled_depth=int(circuit.depth()),
        one_qubit_gate_count=one_q,
        two_qubit_gate_count=two_q,
        cz_count=int(op_counts.get("cz", 0)),
        swap_count=int(manifest_record["swap_count"]),
        decomposed_gate_counts=op_counts,
        two_qubit_edge_counts=dict(sorted(edges.items())),
        calibration_audit=cal_audit,
    )


def exact_full_bitstring_ideal_distribution(
    compiled_artifact: TranspiledQAOAArtifact,
    encoding: BaseDiscreteEncoding,
    *,
    num_windows: int = 2,
) -> dict[str, float]:
    """Build the exact ``{bitstring: prob}`` mapping implied by ``ideal_probs`` on valid codewords."""
    compiled_probs, feas_total, inv_total = extract_compiled_noiseless_probabilities(
        compiled_artifact, encoding=encoding, num_windows=num_windows
    )
    if inv_total > 1e-10 or abs(feas_total - 1.0) > 1e-10:
        raise RuntimeError(
            f"Ideal compiled circuit {compiled_artifact.encoding_name} p={compiled_artifact.depth_p} "
            f"is not strictly in feasible subspace: feas={feas_total}, inv={inv_total}."
        )
    out: dict[str, float] = {}
    for seq_labels, p_val in compiled_probs.items():
        if p_val <= 0.0:
            continue
        codewords = encoding.encode_sequence(seq_labels)
        # In Qiskit bitstring convention, window 1 occupies the rightmost (LSB) register
        # and window 2 occupies the leftmost (MSB) register.
        bitstring = "".join(reversed(codewords))
        out[bitstring] = float(p_val)
    return dict(sorted(out.items()))


def compute_full_bitstring_tvd(
    p: Mapping[str, float],
    q: Mapping[str, float],
) -> float:
    """Compute exact Total Variation Distance ``0.5 * sum_x |p(x) - q(x)|`` over all bitstrings."""
    all_keys = set(p.keys()) | set(q.keys())
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in all_keys)


def compute_conditional_feasible_tvd(
    cond_p: Mapping[str, float],
    cond_q: Mapping[str, float],
) -> float:
    """Compute TVD over the 25-state conditional feasible distribution."""
    all_keys = set(cond_p.keys()) | set(cond_q.keys())
    return 0.5 * sum(abs(float(cond_p.get(k, 0.0)) - float(cond_q.get(k, 0.0))) for k in all_keys)


def compute_partitioned_tvd(
    uncond_p: Mapping[str, float],
    inv_p: float,
    uncond_q: Mapping[str, float],
    inv_q: float,
) -> float:
    """Compute TVD over the 26-bin partition (25 feasible assignments + lumped invalid bin)."""
    all_keys = set(uncond_p.keys()) | set(uncond_q.keys())
    return 0.5 * (
        sum(abs(float(uncond_p.get(k, 0.0)) - float(uncond_q.get(k, 0.0))) for k in all_keys)
        + abs(float(inv_p) - float(inv_q))
    )


def _counts_to_probs(counts: Mapping[str, int]) -> dict[str, float]:
    total = int(sum(int(v) for v in counts.values()))
    if total <= 0:
        raise ValueError(f"Counts total must be positive, got {total}.")
    return {str(k).replace(" ", ""): float(v) / float(total) for k, v in sorted(counts.items())}


def _compute_conditional_cost_se(
    cond_probs: Mapping[str, float],
    feasible_shots: int,
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    cond_expected_cost: float,
) -> float:
    if feasible_shots <= 1:
        return float("nan")
    from qaoa_model_selection.optimisation.objective import evaluate_objective

    label_to_idx = {lbl: i for i, lbl in enumerate(encoding.candidate_labels)}
    var_c = 0.0
    for key_str, p_cond in cond_probs.items():
        if p_cond <= 0.0:
            continue
        seq = tuple(key_str.split("|"))
        assign = tuple(label_to_idx[lbl] for lbl in seq)
        c_val = evaluate_objective(
            cost_matrix,
            assignment=assign,
            switching_penalty=switching_penalty,
            candidate_labels=encoding.candidate_labels,
        ).total_cost
        var_c += float(p_cond) * ((float(c_val) - float(cond_expected_cost)) ** 2)
    return math.sqrt(max(0.0, var_c) / float(feasible_shots))


def bootstrap_qpu_distribution_uncertainty(
    *,
    hw_counts: Mapping[str, int],
    ideal_bitstring_probs: Mapping[str, float],
    ideal_feasible_dist_str: Mapping[str, float],
    aer_pooled_bitstring_probs: Mapping[str, float],
    aer_pooled_cond_probs: Mapping[str, float],
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    classical_min_cost: float,
    optimal_key: str,
    runner_up_key: str,
    num_windows: int = 2,
    n_resamples: int = CP11_BOOTSTRAP_RESAMPLES,
    seed: int = CP11_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Estimate single-run multinomial sampling uncertainty via deterministic bootstrap."""
    from qaoa_model_selection.optimisation.objective import evaluate_objective

    cleaned = {str(k).replace(" ", ""): int(v) for k, v in sorted(hw_counts.items()) if int(v) > 0}
    bitstrings = list(cleaned.keys())
    counts_arr = np.array([cleaned[k] for k in bitstrings], dtype=np.int64)
    total_shots = int(np.sum(counts_arr))
    probs_vec = counts_arr / float(total_shots)

    # Precompute decoded label key (or None) and assignment cost for each observed bitstring.
    label_to_idx = {lbl: idx for idx, lbl in enumerate(encoding.candidate_labels)}
    decoded_keys: list[str | None] = []
    bitstring_costs: list[float] = []
    for bs in bitstrings:
        lbls = decode_bitstring_to_labels(bs, encoding, num_windows=num_windows)
        if lbls is None:
            decoded_keys.append(None)
            bitstring_costs.append(0.0)
        else:
            decoded_keys.append("|".join(lbls))
            assign = tuple(label_to_idx[lbl] for lbl in lbls)
            bitstring_costs.append(
                float(
                    evaluate_objective(
                        cost_matrix,
                        assignment=assign,
                        switching_penalty=switching_penalty,
                        candidate_labels=encoding.candidate_labels,
                    ).total_cost
                )
            )

    all_feasible_keys = tuple(sorted(ideal_feasible_dist_str.keys()))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(total_shots, probs_vec, size=n_resamples)

    tvd_id_qpu = np.empty(n_resamples, dtype=np.float64)
    tvd_aer_qpu = np.empty(n_resamples, dtype=np.float64)
    tvd_cond_id_qpu = np.empty(n_resamples, dtype=np.float64)
    tvd_cond_aer_qpu = np.empty(n_resamples, dtype=np.float64)
    cond_costs = np.empty(n_resamples, dtype=np.float64)
    feas_probs = np.empty(n_resamples, dtype=np.float64)
    opt_probs = np.empty(n_resamples, dtype=np.float64)
    run_probs = np.empty(n_resamples, dtype=np.float64)

    for b_idx in range(n_resamples):
        cnts = draws[b_idx]
        emp_bs: dict[str, float] = {}
        feas_cnts = {k: 0 for k in all_feasible_keys}
        feas_total = 0
        cost_sum = 0.0
        for j, c_val in enumerate(cnts):
            c_int = int(c_val)
            if c_int <= 0:
                continue
            p_bs = float(c_int) / float(total_shots)
            emp_bs[bitstrings[j]] = p_bs
            dkey = decoded_keys[j]
            if dkey is not None:
                feas_cnts[dkey] += c_int
                feas_total += c_int
                cost_sum += c_int * bitstring_costs[j]

        feas_probs[b_idx] = float(feas_total) / float(total_shots)
        opt_probs[b_idx] = float(feas_cnts[optimal_key]) / float(total_shots)
        run_probs[b_idx] = float(feas_cnts[runner_up_key]) / float(total_shots)

        tvd_id_qpu[b_idx] = compute_full_bitstring_tvd(ideal_bitstring_probs, emp_bs)
        tvd_aer_qpu[b_idx] = compute_full_bitstring_tvd(aer_pooled_bitstring_probs, emp_bs)

        if feas_total > 0:
            cond_emp = {k: float(feas_cnts[k]) / float(feas_total) for k in all_feasible_keys}
            cond_costs[b_idx] = cost_sum / float(feas_total)
            tvd_cond_id_qpu[b_idx] = compute_conditional_feasible_tvd(ideal_feasible_dist_str, cond_emp)
            tvd_cond_aer_qpu[b_idx] = compute_conditional_feasible_tvd(aer_pooled_cond_probs, cond_emp)
        else:
            cond_costs[b_idx] = float("nan")
            tvd_cond_id_qpu[b_idx] = 1.0
            tvd_cond_aer_qpu[b_idx] = 1.0

    def _summarize_boot(arr: np.ndarray) -> dict[str, float]:
        finite = arr[np.isfinite(arr)]
        return {
            "bootstrap_mean": float(np.mean(finite)),
            "bootstrap_se": float(np.std(finite, ddof=1)),
            "ci95_percentile_low": float(np.percentile(finite, 2.5)),
            "ci95_percentile_high": float(np.percentile(finite, 97.5)),
        }

    return {
        "method": "multinomial_bootstrap",
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "shots": int(total_shots),
        "tvd_full_bitstring_ideal_vs_qpu": _summarize_boot(tvd_id_qpu),
        "tvd_full_bitstring_aer_vs_qpu": _summarize_boot(tvd_aer_qpu),
        "tvd_conditional_feasible_ideal_vs_qpu": _summarize_boot(tvd_cond_id_qpu),
        "tvd_conditional_feasible_aer_vs_qpu": _summarize_boot(tvd_cond_aer_qpu),
        "conditional_expected_cost_qpu": _summarize_boot(cond_costs),
        "feasible_probability_qpu": _summarize_boot(feas_probs),
        "optimal_probability_qpu": _summarize_boot(opt_probs),
        "runner_up_probability_qpu": _summarize_boot(run_probs),
        "note": (
            "Multinomial bootstrap captures single-run finite-shot sampling variance from the 2,048 "
            "observed QPU shots and does not model inter-run calibration drift. Finite-sample TVD "
            "estimates carry positive Jensen/L1 upward bias across sparse bitstring supports."
        ),
    }


def _two_sided_diff_significance(
    val_qpu: float,
    se_qpu: float,
    val_aer: float,
    sem_aer: float,
) -> dict[str, Any]:
    diff = float(val_qpu - val_aer)
    se_comb = float(math.hypot(se_qpu, sem_aer))
    if not (math.isfinite(diff) and math.isfinite(se_comb) and se_comb > 0.0):
        return {
            "qpu_minus_aer": diff,
            "combined_se": float("nan"),
            "z_score": float("nan"),
            "p_value_two_sided": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "statistically_distinguishable_95": False,
        }
    z = diff / se_comb
    p_val = float(2.0 * norm.sf(abs(z)))
    z95 = 1.959963984540054
    ci_lo = diff - z95 * se_comb
    ci_hi = diff + z95 * se_comb
    return {
        "qpu_minus_aer": diff,
        "combined_se": se_comb,
        "z_score": float(z),
        "p_value_two_sided": p_val,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "statistically_distinguishable_95": bool(p_val < 0.05),
    }


def run_cp11_matched_validation(
    *,
    repo_root: Path | None = None,
    shots_per_rep: int = CP11_SHOTS_PER_REP,
    seed_schedule: Sequence[int] = CP11_SEED_SCHEDULE,
    bootstrap_resamples: int = CP11_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = CP11_BOOTSTRAP_SEED,
    output_json_rel: str | None = "results/cp11_matched_calibration_validation.json",
) -> dict[str, Any]:
    """Run the full CP-11 offline matched-calibration Aer vs. QPU validation."""
    if not seed_schedule:
        raise ValueError("seed_schedule must be non-empty.")
    if shots_per_rep <= 0:
        raise ValueError(f"shots_per_rep must be positive, got {shots_per_rep}.")

    root = repo_root or Path(__file__).resolve().parents[3]
    snapshot_path = root / EXPECTED_CP10_SNAPSHOT_REL

    # 1. Verify immutable CP-10 manifest, QPY, receipt, and hardware results.
    cp10 = load_and_verify_cp10_artifacts(repo_root=root)

    # 2. Reconstruct frozen Dec 19 backend & Aer density_matrix simulator strictly offline.
    _, bundle, snapshot, noise_model_sha256 = reconstruct_frozen_backend_and_noise_model(
        snapshot_path,
        manifest_path=None,
        simulation_method="density_matrix",
    )
    if snapshot["snapshot_sha256"] != EXPECTED_CP10_SNAPSHOT_SHA256:
        raise RuntimeError(
            f"CP-10 snapshot SHA-256 mismatch: {snapshot['snapshot_sha256']} != {EXPECTED_CP10_SNAPSHOT_SHA256}"
        )
    if noise_model_sha256 != EXPECTED_CP10_NOISE_MODEL_SHA256:
        raise RuntimeError(
            f"Reconstructed noise model SHA-256 mismatch: {noise_model_sha256} != {EXPECTED_CP10_NOISE_MODEL_SHA256}"
        )

    cal_gaps = summarize_snapshot_calibration_gaps(snapshot)

    # Verify simulator method and truncation enabled.
    sim = bundle.simulator
    if not bool(getattr(sim.options, "enable_truncation", False)):
        sim.set_options(enable_truncation=True)
    truncation_config = {
        "method": str(getattr(sim.options, "method", "density_matrix")),
        "enable_truncation": bool(getattr(sim.options, "enable_truncation", False)),
    }

    # 3. Regenerate CP-01 switching Duffing problem & CP-02 exact classical reference.
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05
    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=labels)
    assert ex_ref.best_labels is not None and ex_ref.second_best_labels is not None
    optimal_labels = ex_ref.best_labels
    runner_up_labels = ex_ref.second_best_labels
    if optimal_labels != ("B", "D") or runner_up_labels != ("B", "E"):
        raise RuntimeError(
            f"Unexpected classical reference solution: opt={optimal_labels}, runner_up={runner_up_labels}."
        )
    optimal_key = "|".join(optimal_labels)
    runner_up_key = "|".join(runner_up_labels)

    # Load CP-09 read-only results for confounder-separation comparison.
    cp09_lookup: dict[tuple[str, int], Mapping[str, Any]] = {}
    cp09_path = root / CP09_RESULTS_REL_PATH
    cp09_meta: dict[str, Any] = {"present": cp09_path.exists()}
    if cp09_path.exists():
        cp09_data = json.loads(cp09_path.read_text(encoding="utf-8"))
        cp09_meta.update(
            {
                "snapshot_sha256": cp09_data["frozen_calibration"]["snapshot_sha256"],
                "ordered_10q_prefix": cp09_data["physical_subgraph"]["ordered_10q_prefix"],
                "shots_per_repetition": cp09_data["simulation_config"]["shots_per_repetition"],
                "noise_model_sha256": cp09_data["frozen_calibration"]["reconstructed_noise_model_sha256"],
            }
        )
        for entry in cp09_data["benchmarks"]:
            cp09_lookup[(str(entry["encoding_name"]), int(entry["depth_p"]))] = entry

    enc_map = _encoding_registry()
    circuit_entries: list[dict[str, Any]] = []
    indexed_entries: dict[tuple[str, int], dict[str, Any]] = {}

    for rec, qc, hw_rec in zip(
        cp10.manifest["circuits"],
        cp10.compiled_circuits,
        cp10.hardware_results["circuits"],
    ):
        cid = str(rec["circuit_id"])
        enc_name = str(rec["encoding_name"])
        p_depth = int(rec["depth_p"])
        enc = enc_map[enc_name]

        # Build exact compiled wrapper from QPY (never re-transpiles).
        qpy_artifact = build_transpiled_artifact_from_qpy(qc, rec, snapshot)

        # Reproduce logical CP-06/CP-07 statevector from manifest parameters.
        p_rec = rec["parameters"]
        logical_art = build_qaoa_circuit(
            enc,
            raw_costs,
            gamma_s,
            p_rec["circuit_gammas"],
            p_rec["circuit_betas"],
            trotter_steps=1,
        )
        sv_ref = evaluate_qaoa_statevector(logical_art)

        # Verify exact noiseless equivalence directly on the QPY compiled circuit.
        eq_gate = validate_compiled_circuit_equivalence(
            qpy_artifact,
            encoding=enc,
            ideal_sv_result=sv_ref,
            num_windows=2,
            atol=1e-10,
        )
        ideal_bs_probs = exact_full_bitstring_ideal_distribution(
            qpy_artifact, encoding=enc, num_windows=2
        )
        ideal_feasible_str = {
            "|".join(k): float(v) for k, v in sorted(sv_ref.feasible_distribution.items())
        }
        ideal_summary = {
            "expected_cost": float(sv_ref.expected_objective),
            "optimality_gap": float(sv_ref.expected_objective_gap),
            "optimal_probability": float(sv_ref.optimal_assignment_probability),
            "runner_up_probability": float(sv_ref.feasible_distribution[runner_up_labels]),
            "feasible_probability": float(sv_ref.feasible_probability),
            "invalid_probability": float(sv_ref.invalid_probability),
            "feasible_distribution": ideal_feasible_str,
            "bitstring_probabilities": ideal_bs_probs,
            "qpy_equivalence_gate": eq_gate,
        }

        # Immutable hardware counts & exact evaluation.
        hw_raw_counts = {str(k).replace(" ", ""): int(v) for k, v in sorted(hw_rec["raw_counts"].items())}
        hw_bs_probs = _counts_to_probs(hw_raw_counts)
        hw_metrics = evaluate_counts_metrics(
            counts=hw_raw_counts,
            encoding=enc,
            cost_matrix=raw_costs,
            switching_penalty=gamma_s,
            ideal_feasible_distribution=sv_ref.feasible_distribution,
            optimal_labels=optimal_labels,
            runner_up_labels=runner_up_labels,
            classical_min_cost=ex_ref.min_cost,
        )
        # Cross-check reproduced hardware metrics against stored CP-10 values.
        for metric_key in (
            "feasible_probability",
            "invalid_probability",
            "optimal_probability",
            "runner_up_probability",
            "conditional_expected_cost",
        ):
            if not math.isclose(
                float(hw_metrics[metric_key]),
                float(hw_rec["metrics"][metric_key]),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    f"Recomputed hardware {metric_key} mismatch for {cid}: "
                    f"{hw_metrics[metric_key]} != {hw_rec['metrics'][metric_key]}"
                )

        hw_tvd_full_id = compute_full_bitstring_tvd(ideal_bs_probs, hw_bs_probs)
        hw_tvd_cond_id = compute_conditional_feasible_tvd(
            ideal_feasible_str, hw_metrics["empirical_conditional_probabilities"]
        )
        feas_ci_lo, feas_ci_hi, feas_se = _binomial_wilson_95(
            hw_metrics["feasible_probability"], shots_per_rep
        )
        inv_ci_lo, inv_ci_hi, inv_se = _binomial_wilson_95(
            hw_metrics["invalid_probability"], shots_per_rep
        )
        opt_ci_lo, opt_ci_hi, opt_se = _binomial_wilson_95(
            hw_metrics["optimal_probability"], shots_per_rep
        )
        run_ci_lo, run_ci_hi, run_se = _binomial_wilson_95(
            hw_metrics["runner_up_probability"], shots_per_rep
        )
        cond_cost_se = _compute_conditional_cost_se(
            hw_metrics["empirical_conditional_probabilities"],
            hw_metrics["feasible_shots"],
            enc,
            raw_costs,
            gamma_s,
            hw_metrics["conditional_expected_cost"],
        )

        # Run matched-calibration Aer density_matrix repetitions on the EXACT QPY circuit.
        aer_rep_records: list[dict[str, Any]] = []
        aer_metadata_sample: dict[str, Any] = {}
        pooled_raw_counts: dict[str, int] = {}
        expected_active_q = 2 * enc.qubits_per_window

        for rep_idx, seed in enumerate(seed_schedule):
            job = sim.run(qc, shots=shots_per_rep, seed_simulator=int(seed))
            res = job.result()
            rep_counts = {
                str(k).replace(" ", ""): int(v) for k, v in sorted(res.get_counts().items())
            }
            md = dict(res.results[0].metadata)
            if rep_idx == 0:
                active_q = int(md.get("num_qubits", qc.num_qubits))
                remapped = bool(md.get("remapped_qubits", False))
                if not remapped or active_q != expected_active_q:
                    raise RuntimeError(
                        f"Aer active subsystem truncation failed for {cid}: "
                        f"remapped_qubits={remapped}, active={active_q}, expected={expected_active_q}."
                    )
                aer_metadata_sample = {
                    "declared_circuit_width": int(qc.num_qubits),
                    "active_simulated_qubits": active_q,
                    "active_input_qubits": [int(q) for q in md.get("active_input_qubits", [])],
                    "remapped_qubits": remapped,
                    "method": str(md.get("method", "unknown")),
                    "noise": str(md.get("noise", "none")),
                    "required_memory_mb": md.get("required_memory_mb"),
                    "max_memory_mb": md.get("max_memory_mb"),
                    "truncate_enabled": bool(truncation_config["enable_truncation"]),
                    "measure_sampling": bool(md.get("measure_sampling", False)),
                }

            for bs, c_int in rep_counts.items():
                pooled_raw_counts[bs] = pooled_raw_counts.get(bs, 0) + int(c_int)

            rep_bs_probs = _counts_to_probs(rep_counts)
            rep_metrics = evaluate_counts_metrics(
                counts=rep_counts,
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                ideal_feasible_distribution=sv_ref.feasible_distribution,
                optimal_labels=optimal_labels,
                runner_up_labels=runner_up_labels,
                classical_min_cost=ex_ref.min_cost,
            )
            rep_tvd_id_full = compute_full_bitstring_tvd(ideal_bs_probs, rep_bs_probs)
            rep_tvd_qpu_full = compute_full_bitstring_tvd(rep_bs_probs, hw_bs_probs)
            rep_tvd_qpu_cond = compute_conditional_feasible_tvd(
                rep_metrics["empirical_conditional_probabilities"],
                hw_metrics["empirical_conditional_probabilities"],
            )
            rep_tvd_qpu_part = compute_partitioned_tvd(
                rep_metrics["empirical_unconditional_probabilities"],
                rep_metrics["invalid_probability"],
                hw_metrics["empirical_unconditional_probabilities"],
                hw_metrics["invalid_probability"],
            )

            aer_rep_records.append(
                {
                    "repetition": rep_idx,
                    "seed": int(seed),
                    "total_shots": rep_metrics["total_shots"],
                    "feasible_shots": rep_metrics["feasible_shots"],
                    "invalid_shots": rep_metrics["invalid_shots"],
                    "feasible_probability": rep_metrics["feasible_probability"],
                    "invalid_probability": rep_metrics["invalid_probability"],
                    "optimal_probability": rep_metrics["optimal_probability"],
                    "runner_up_probability": rep_metrics["runner_up_probability"],
                    "conditional_expected_cost": rep_metrics["conditional_expected_cost"],
                    "conditional_optimality_gap": rep_metrics["conditional_optimality_gap"],
                    "tvd_full_bitstring_vs_ideal": float(rep_tvd_id_full),
                    "tvd_conditional_feasible_vs_ideal": rep_metrics[
                        "tvd_conditional_feasible_vs_ideal_statevector"
                    ],
                    "tvd_full_bitstring_vs_qpu": float(rep_tvd_qpu_full),
                    "tvd_conditional_feasible_vs_qpu": float(rep_tvd_qpu_cond),
                    "tvd_partitioned_vs_qpu": float(rep_tvd_qpu_part),
                }
            )

        pooled_raw_counts = dict(sorted(pooled_raw_counts.items()))
        pooled_bs_probs = _counts_to_probs(pooled_raw_counts)
        pooled_aer_metrics = evaluate_counts_metrics(
            counts=pooled_raw_counts,
            encoding=enc,
            cost_matrix=raw_costs,
            switching_penalty=gamma_s,
            ideal_feasible_distribution=sv_ref.feasible_distribution,
            optimal_labels=optimal_labels,
            runner_up_labels=runner_up_labels,
            classical_min_cost=ex_ref.min_cost,
        )

        aer_aggregates = {
            "feasible_probability": _aggregate_metric(
                [r["feasible_probability"] for r in aer_rep_records]
            ),
            "invalid_probability": _aggregate_metric(
                [r["invalid_probability"] for r in aer_rep_records]
            ),
            "optimal_probability": _aggregate_metric(
                [r["optimal_probability"] for r in aer_rep_records]
            ),
            "runner_up_probability": _aggregate_metric(
                [r["runner_up_probability"] for r in aer_rep_records]
            ),
            "conditional_expected_cost": _aggregate_metric(
                [r["conditional_expected_cost"] for r in aer_rep_records]
            ),
            "conditional_optimality_gap": _aggregate_metric(
                [r["conditional_optimality_gap"] for r in aer_rep_records]
            ),
            "tvd_full_bitstring_vs_ideal": _aggregate_metric(
                [r["tvd_full_bitstring_vs_ideal"] for r in aer_rep_records]
            ),
            "tvd_conditional_feasible_vs_ideal": _aggregate_metric(
                [r["tvd_conditional_feasible_vs_ideal"] for r in aer_rep_records]
            ),
            "tvd_full_bitstring_vs_qpu": _aggregate_metric(
                [r["tvd_full_bitstring_vs_qpu"] for r in aer_rep_records]
            ),
            "tvd_conditional_feasible_vs_qpu": _aggregate_metric(
                [r["tvd_conditional_feasible_vs_qpu"] for r in aer_rep_records]
            ),
            "tvd_partitioned_vs_qpu": _aggregate_metric(
                [r["tvd_partitioned_vs_qpu"] for r in aer_rep_records]
            ),
        }

        pooled_tvd_id_aer = compute_full_bitstring_tvd(ideal_bs_probs, pooled_bs_probs)
        pooled_tvd_cond_id_aer = compute_conditional_feasible_tvd(
            ideal_feasible_str, pooled_aer_metrics["empirical_conditional_probabilities"]
        )
        pooled_tvd_aer_qpu = compute_full_bitstring_tvd(pooled_bs_probs, hw_bs_probs)
        pooled_tvd_cond_aer_qpu = compute_conditional_feasible_tvd(
            pooled_aer_metrics["empirical_conditional_probabilities"],
            hw_metrics["empirical_conditional_probabilities"],
        )
        pooled_tvd_part_aer_qpu = compute_partitioned_tvd(
            pooled_aer_metrics["empirical_unconditional_probabilities"],
            pooled_aer_metrics["invalid_probability"],
            hw_metrics["empirical_unconditional_probabilities"],
            hw_metrics["invalid_probability"],
        )

        # Deterministic multinomial bootstrap for hardware sampling uncertainty.
        hw_bootstrap = bootstrap_qpu_distribution_uncertainty(
            hw_counts=hw_raw_counts,
            ideal_bitstring_probs=ideal_bs_probs,
            ideal_feasible_dist_str=ideal_feasible_str,
            aer_pooled_bitstring_probs=pooled_bs_probs,
            aer_pooled_cond_probs=pooled_aer_metrics["empirical_conditional_probabilities"],
            encoding=enc,
            cost_matrix=raw_costs,
            switching_penalty=gamma_s,
            classical_min_cost=ex_ref.min_cost,
            optimal_key=optimal_key,
            runner_up_key=runner_up_key,
            num_windows=2,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )

        qpu_vs_aer_stats = {
            "feasible_probability": _two_sided_diff_significance(
                hw_metrics["feasible_probability"],
                feas_se,
                aer_aggregates["feasible_probability"]["mean"],
                aer_aggregates["feasible_probability"]["sem"],
            ),
            "invalid_probability": _two_sided_diff_significance(
                hw_metrics["invalid_probability"],
                inv_se,
                aer_aggregates["invalid_probability"]["mean"],
                aer_aggregates["invalid_probability"]["sem"],
            ),
            "optimal_probability": _two_sided_diff_significance(
                hw_metrics["optimal_probability"],
                opt_se,
                aer_aggregates["optimal_probability"]["mean"],
                aer_aggregates["optimal_probability"]["sem"],
            ),
            "runner_up_probability": _two_sided_diff_significance(
                hw_metrics["runner_up_probability"],
                run_se,
                aer_aggregates["runner_up_probability"]["mean"],
                aer_aggregates["runner_up_probability"]["sem"],
            ),
            "conditional_expected_cost": _two_sided_diff_significance(
                hw_metrics["conditional_expected_cost"],
                cond_cost_se,
                aer_aggregates["conditional_expected_cost"]["mean"],
                aer_aggregates["conditional_expected_cost"]["sem"],
            ),
        }

        cp09_entry = cp09_lookup.get((enc_name, p_depth))
        cp09_vs_cp11 = None
        if cp09_entry is not None:
            cp09_no = cp09_entry["noisy_finite_shot"]["aggregates"]
            cp09_feas = float(cp09_no["feasible_probability"]["mean"])
            cp09_opt = float(cp09_no["optimal_probability"]["mean"])
            cp09_cost = float(cp09_no["conditional_expected_cost"]["mean"])
            cp09_vs_cp11 = {
                "cp09_aer_dec18_old_layout": {
                    "feasible_probability_mean": cp09_feas,
                    "invalid_probability_mean": float(cp09_no["invalid_probability"]["mean"]),
                    "optimal_probability_mean": cp09_opt,
                    "conditional_expected_cost_mean": cp09_cost,
                    "transpiled_depth": int(cp09_entry["transpiled_resources"]["transpiled_depth"]),
                    "cz_count": int(cp09_entry["transpiled_resources"]["cz_count"]),
                },
                "calibration_and_layout_shift_cp11_aer_minus_cp09_aer": {
                    "feasible_probability_shift": float(
                        aer_aggregates["feasible_probability"]["mean"] - cp09_feas
                    ),
                    "optimal_probability_shift": float(
                        aer_aggregates["optimal_probability"]["mean"] - cp09_opt
                    ),
                    "conditional_expected_cost_shift": float(
                        aer_aggregates["conditional_expected_cost"]["mean"] - cp09_cost
                    ),
                },
                "matched_model_residual_qpu_minus_cp11_aer": {
                    "feasible_probability_shift": float(
                        hw_metrics["feasible_probability"]
                        - aer_aggregates["feasible_probability"]["mean"]
                    ),
                    "optimal_probability_shift": float(
                        hw_metrics["optimal_probability"]
                        - aer_aggregates["optimal_probability"]["mean"]
                    ),
                    "conditional_expected_cost_shift": float(
                        hw_metrics["conditional_expected_cost"]
                        - aer_aggregates["conditional_expected_cost"]["mean"]
                    ),
                },
                "unmatched_legacy_diff_qpu_minus_cp09_aer": {
                    "feasible_probability_shift": float(hw_metrics["feasible_probability"] - cp09_feas),
                    "optimal_probability_shift": float(hw_metrics["optimal_probability"] - cp09_opt),
                    "conditional_expected_cost_shift": float(
                        hw_metrics["conditional_expected_cost"] - cp09_cost
                    ),
                },
            }

        entry = {
            "pub_index": int(rec["pub_index"]),
            "circuit_id": cid,
            "encoding_name": enc_name,
            "depth_p": p_depth,
            "compiled_circuit_sha256": str(rec["compiled_circuit_sha256"]),
            "physical_layout": list(rec["initial_layout"]),
            "compiled_resources": {
                "compiled_width": int(qc.num_qubits),
                "active_qubits": len(rec["initial_layout"]),
                "transpiled_depth": int(rec["transpiled_depth"]),
                "one_qubit_gate_count": int(rec["one_qubit_gate_count"]),
                "two_qubit_gate_count": int(rec["two_qubit_gate_count"]),
                "cz_count": int(rec["cz_count"]),
                "swap_count": int(rec["swap_count"]),
                "decomposed_gate_counts": dict(rec["decomposed_gate_counts"]),
                "estimated_duration_seconds": rec.get("estimated_duration_seconds"),
                "calibration_audit": qpy_artifact.calibration_audit,
            },
            "ideal_reference": ideal_summary,
            "matched_aer": {
                "shots_per_repetition": int(shots_per_rep),
                "num_repetitions": len(aer_rep_records),
                "total_shots": int(sum(r["total_shots"] for r in aer_rep_records)),
                "seed_schedule": [int(s) for s in seed_schedule],
                "aer_execution_metadata": aer_metadata_sample,
                "pooled_metrics": pooled_aer_metrics,
                "pooled_raw_counts": pooled_raw_counts,
                "pooled_raw_probabilities": pooled_bs_probs,
                "aggregates": aer_aggregates,
                "repetitions": aer_rep_records,
            },
            "physical_qpu": {
                "job_id": EXPECTED_CP10_JOB_ID,
                "shots": int(shots_per_rep),
                "raw_counts": hw_raw_counts,
                "raw_probabilities": hw_bs_probs,
                "metrics": hw_metrics,
                "single_run_uncertainty": {
                    "feasible_probability": {
                        "se": feas_se,
                        "wilson_95": [feas_ci_lo, feas_ci_hi],
                    },
                    "invalid_probability": {
                        "se": inv_se,
                        "wilson_95": [inv_ci_lo, inv_ci_hi],
                    },
                    "optimal_probability": {
                        "se": opt_se,
                        "wilson_95": [opt_ci_lo, opt_ci_hi],
                    },
                    "runner_up_probability": {
                        "se": run_se,
                        "wilson_95": [run_ci_lo, run_ci_hi],
                    },
                    "conditional_expected_cost_se": cond_cost_se,
                    "bootstrap": hw_bootstrap,
                },
            },
            "three_way_comparison": {
                "tvd_full_bitstring": {
                    "ideal_vs_aer_pooled": float(pooled_tvd_id_aer),
                    "ideal_vs_aer_per_rep": aer_aggregates["tvd_full_bitstring_vs_ideal"],
                    "ideal_vs_qpu": float(hw_tvd_full_id),
                    "ideal_vs_qpu_bootstrap": hw_bootstrap["tvd_full_bitstring_ideal_vs_qpu"],
                    "aer_vs_qpu_pooled": float(pooled_tvd_aer_qpu),
                    "aer_vs_qpu_per_rep": aer_aggregates["tvd_full_bitstring_vs_qpu"],
                    "aer_vs_qpu_bootstrap": hw_bootstrap["tvd_full_bitstring_aer_vs_qpu"],
                },
                "tvd_conditional_feasible": {
                    "ideal_vs_aer_pooled": float(pooled_tvd_cond_id_aer),
                    "ideal_vs_aer_per_rep": aer_aggregates["tvd_conditional_feasible_vs_ideal"],
                    "ideal_vs_qpu": float(hw_tvd_cond_id),
                    "ideal_vs_qpu_bootstrap": hw_bootstrap["tvd_conditional_feasible_ideal_vs_qpu"],
                    "aer_vs_qpu_pooled": float(pooled_tvd_cond_aer_qpu),
                    "aer_vs_qpu_per_rep": aer_aggregates["tvd_conditional_feasible_vs_qpu"],
                    "aer_vs_qpu_bootstrap": hw_bootstrap["tvd_conditional_feasible_aer_vs_qpu"],
                },
                "tvd_partitioned_feasible_plus_invalid": {
                    "aer_vs_qpu_pooled": float(pooled_tvd_part_aer_qpu),
                    "aer_vs_qpu_per_rep": aer_aggregates["tvd_partitioned_vs_qpu"],
                },
                "qpu_vs_aer_metric_differences": qpu_vs_aer_stats,
            },
            "cp09_vs_cp11_confounder_analysis": cp09_vs_cp11,
        }
        circuit_entries.append(entry)
        indexed_entries[(enc_name, p_depth)] = entry

    # Cross-encoding hardware and matched-Aer pairwise contrasts at each depth.
    encoding_contrasts: list[dict[str, Any]] = []
    for p_depth in (0, 1, 2):
        for enc_a, enc_b in (
            ("binary_grover", "one_hot"),
            ("binary_grover", "domain_wall"),
            ("one_hot", "domain_wall"),
        ):
            ea = indexed_entries[(enc_a, p_depth)]
            eb = indexed_entries[(enc_b, p_depth)]
            qpu_a, qpu_b = ea["physical_qpu"], eb["physical_qpu"]
            aer_a, aer_b = ea["matched_aer"]["aggregates"], eb["matched_aer"]["aggregates"]

            encoding_contrasts.append(
                {
                    "comparison": f"{enc_a}_vs_{enc_b}",
                    "depth_p": p_depth,
                    "qpu_feasible_prob_diff": float(
                        qpu_a["metrics"]["feasible_probability"] - qpu_b["metrics"]["feasible_probability"]
                    ),
                    "qpu_feasible_prob_diff_se": float(
                        math.hypot(
                            qpu_a["single_run_uncertainty"]["feasible_probability"]["se"],
                            qpu_b["single_run_uncertainty"]["feasible_probability"]["se"],
                        )
                    ),
                    "aer_feasible_prob_diff": float(
                        aer_a["feasible_probability"]["mean"] - aer_b["feasible_probability"]["mean"]
                    ),
                    "qpu_optimal_prob_diff": float(
                        qpu_a["metrics"]["optimal_probability"] - qpu_b["metrics"]["optimal_probability"]
                    ),
                    "qpu_optimal_prob_diff_se": float(
                        math.hypot(
                            qpu_a["single_run_uncertainty"]["optimal_probability"]["se"],
                            qpu_b["single_run_uncertainty"]["optimal_probability"]["se"],
                        )
                    ),
                    "aer_optimal_prob_diff": float(
                        aer_a["optimal_probability"]["mean"] - aer_b["optimal_probability"]["mean"]
                    ),
                    "qpu_cond_cost_diff": float(
                        qpu_a["metrics"]["conditional_expected_cost"]
                        - qpu_b["metrics"]["conditional_expected_cost"]
                    ),
                    "qpu_cond_cost_diff_se": float(
                        math.hypot(
                            qpu_a["single_run_uncertainty"]["conditional_expected_cost_se"],
                            qpu_b["single_run_uncertainty"]["conditional_expected_cost_se"],
                        )
                    ),
                    "aer_cond_cost_diff": float(
                        aer_a["conditional_expected_cost"]["mean"]
                        - aer_b["conditional_expected_cost"]["mean"]
                    ),
                }
            )

    payload: dict[str, Any] = {
        "schema_version": CP11_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": collect_software_versions(),
        "immutable_cp10_evidence": {
            "job_id": EXPECTED_CP10_JOB_ID,
            "backend_name": EXPECTED_CP10_BACKEND_NAME,
            "backend_version": cp10.manifest["backend"]["backend_version"],
            "final_job_status": cp10.hardware_results["job_metadata"]["final_job_status"],
            "manifest_file": EXPECTED_CP10_MANIFEST_REL,
            "manifest_sha256": EXPECTED_CP10_MANIFEST_SHA256,
            "qpy_file": EXPECTED_CP10_QPY_REL,
            "qpy_file_sha256": cp10.qpy_file_sha256,
            "hardware_results_file": EXPECTED_CP10_HW_RESULTS_REL,
            "hardware_results_file_sha256": cp10.hardware_file_sha256,
            "job_receipt_file": EXPECTED_CP10_RECEIPT_REL,
            "job_receipt_file_sha256": cp10.receipt_file_sha256,
            "pub_order": list(EXPECTED_CIRCUIT_ORDER),
            "shots_per_circuit": int(cp10.hardware_results["job_metadata"]["shots_per_circuit"]),
            "total_shots": int(cp10.hardware_results["job_metadata"]["total_shots"]),
            "quantum_seconds": cp10.hardware_results["job_metadata"]["qpu_usage_metrics"]["usage"][
                "quantum_seconds"
            ],
        },
        "frozen_dec19_calibration": {
            "snapshot_file": EXPECTED_CP10_SNAPSHOT_REL,
            "snapshot_sha256": EXPECTED_CP10_SNAPSHOT_SHA256,
            "retrieval_timestamp_utc": snapshot["retrieval_timestamp_utc"],
            "calibration_last_update_utc": snapshot["calibration_last_update_utc"],
            "reconstructed_noise_model_sha256": noise_model_sha256,
            "reconstruction_method": bundle.construction_method,
            "noise_model_inspection": bundle.inspection,
            "unavailable_calibration_fields": cal_gaps,
        },
        "problem": {
            "true_regime_labels": list(dataset.true_regime_labels),
            "candidate_labels": list(labels),
            "switching_penalty": gamma_s,
            "raw_cost_matrix": raw_costs.tolist(),
            "classical_optimum_labels": list(optimal_labels),
            "classical_min_cost": float(ex_ref.min_cost),
            "classical_runner_up_labels": list(runner_up_labels),
            "classical_runner_up_cost": float(ex_ref.runner_up_cost),
            "classical_optimality_gap": float(ex_ref.optimality_gap),
        },
        "aer_simulation_config": {
            "shots_per_repetition": int(shots_per_rep),
            "num_repetitions": len(seed_schedule),
            "seed_schedule": [int(s) for s in seed_schedule],
            "truncation_config": truncation_config,
            "retranspiled": False,
        },
        "bootstrap_config": {
            "method": "multinomial_resample",
            "n_resamples": int(bootstrap_resamples),
            "seed": int(bootstrap_seed),
        },
        "cp09_reference_metadata": cp09_meta,
        "circuits": circuit_entries,
        "encoding_contrasts": encoding_contrasts,
    }

    if output_json_rel is not None:
        out_path = root / output_json_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return payload
