"""CP-10 physical IBM QPU pilot preflight, gated execution, and offline analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
from pathlib import Path
import platform
from statistics import median
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, qpy
from qiskit.providers import BackendV2
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.options import SamplerOptions

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation.noise_model import (
    PREFERRED_BACKEND_NAME,
    _is_subgraph_connected,
    build_backend_from_snapshot,
    compute_noise_model_sha256,
    extract_calibration_snapshot,
    load_calibration_snapshot,
    reconstruct_frozen_backend_and_noise_model,
    retrieve_ibm_backend,
    save_calibration_snapshot,
    select_connected_prefix_subgraph,
)
from qaoa_model_selection.simulation.noisy_benchmark import (
    compile_qaoa_circuit_for_backend,
    evaluate_counts_metrics,
    validate_compiled_circuit_equivalence,
)
from qaoa_model_selection.simulation.statevector import evaluate_qaoa_statevector

PREFLIGHT_SCHEMA_VERSION = "1.0.0"
HARDWARE_RESULTS_SCHEMA_VERSION = "1.0.0"
DEFAULT_PILOT_SHOTS = 2048
PREFERRED_PHYSICAL_SUBGRAPH_10Q: tuple[int, ...] = (0, 1, 2, 3, 4, 16, 5, 23, 6, 22)
CP08_SNAPSHOT_REL_PATH = "configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json"
CP09_RESULTS_REL_PATH = "results/cp09_noisy_qaoa.json"
CP07_RESULTS_REL_PATH = "results/cp07_ideal_optimization.json"

_FORBIDDEN_SUBSTRINGS = ("crn:v1:", "token", "apikey", "api_key", "secret", "password")


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def compute_circuit_sha256(circuit: QuantumCircuit) -> str:
    """Compute a deterministic canonical SHA-256 over compiled instructions and layout."""
    ops: list[list[Any]] = []
    for inst in circuit.data:
        qargs = [int(circuit.find_bit(q).index) for q in inst.qubits]
        cargs = [int(circuit.find_bit(c).index) for c in inst.clbits]
        params = [float(p) for p in inst.operation.params]
        ops.append([str(inst.operation.name), params, qargs, cargs])
    payload = {
        "name": str(circuit.name),
        "num_qubits": int(circuit.num_qubits),
        "num_clbits": int(circuit.num_clbits),
        "ops": ops,
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def compute_preflight_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a preflight manifest excluding ``manifest_sha256``."""
    cleaned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(_canonical_json_bytes(cleaned)).hexdigest()


def _assert_sanitized_text(payload: Mapping[str, Any]) -> None:
    raw = json.dumps(payload, allow_nan=False).lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in raw:
            raise ValueError(f"Potentially sensitive string fragment {bad!r} detected in artifact.")


def collect_software_versions() -> dict[str, str]:
    """Return installed versions of the pinned scientific and quantum stack."""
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


def extract_sanitized_usage_summary(service: QiskitRuntimeService) -> dict[str, Any]:
    """Extract IBM Quantum plan and allocation metrics with CRNs/secrets redacted."""
    instances_raw = service.instances()
    sanitized_instances = [
        {
            "name": inst.get("name"),
            "plan": inst.get("plan"),
            "pricing_type": inst.get("pricing_type"),
            "tags": list(inst.get("tags") or []),
        }
        for inst in instances_raw
    ]
    usage_raw = service.usage() or {}
    # Strictly omit instance_id (contains CRN) and plan_id.
    usage_summary: dict[str, Any] = {
        "usage_checked_utc": datetime.now(timezone.utc).isoformat(),
        "instances": sanitized_instances,
        "usage_consumed_seconds": usage_raw.get("usage_consumed_seconds"),
        "usage_limit_seconds": usage_raw.get("usage_limit_seconds"),
        "usage_remaining_seconds": usage_raw.get("usage_remaining_seconds"),
        "usage_consumed_ru": usage_raw.get("usage_consumed_ru"),
        "usage_limit_ru": usage_raw.get("usage_limit_ru"),
        "usage_limit_reached": usage_raw.get("usage_limit_reached"),
        "usage_period": dict(usage_raw.get("usage_period") or {}),
        "pre_submission_qpu_time_uncertainty": (
            "Exact QPU execution seconds depend on IBM Runtime control-plane execution, "
            "rep_delay, and hardware reset overhead and are only finalized in job metrics "
            "after completion."
        ),
    }
    _assert_sanitized_text(usage_summary)
    return usage_summary


def estimate_circuit_duration_seconds(
    compiled_circuit: QuantumCircuit,
    snapshot: Mapping[str, Any],
) -> float | None:
    """Compute critical-path gate duration in seconds from snapshot gate durations."""
    dur_lookup: dict[tuple[str, tuple[int, ...]], float | None] = {}
    for g_entry in snapshot["gates"]:
        key = (str(g_entry["gate"]), tuple(int(q) for q in g_entry["qubits"]))
        dur_lookup[key] = g_entry.get("duration_seconds")

    qubit_time: dict[int, float] = {}
    for inst in compiled_circuit.data:
        op_name = str(inst.operation.name)
        qargs = tuple(int(compiled_circuit.find_bit(q).index) for q in inst.qubits)
        if op_name == "barrier":
            sync_val = max((qubit_time.get(q, 0.0) for q in qargs), default=0.0)
            for q in qargs:
                qubit_time[q] = sync_val
            continue

        dur = dur_lookup.get((op_name, qargs))
        if dur is None:
            if op_name == "rz":
                dur = 0.0
            else:
                return None

        start = max((qubit_time.get(q, 0.0) for q in qargs), default=0.0)
        end = start + float(dur)
        for q in qargs:
            qubit_time[q] = end

    return float(max(qubit_time.values(), default=0.0))


def compare_calibration_snapshots(
    cp08_snapshot: Mapping[str, Any],
    cp10_snapshot: Mapping[str, Any],
    *,
    focus_qubits: Sequence[int] = PREFERRED_PHYSICAL_SUBGRAPH_10Q,
) -> dict[str, Any]:
    """Compare CP-10 fresh calibration snapshot against the frozen CP-08 baseline."""
    def _median_finite(values: Sequence[float | None]) -> float | None:
        cleaned = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        return float(median(cleaned)) if cleaned else None

    cp08_t1_med = _median_finite([q.get("t1_seconds") for q in cp08_snapshot["qubits"]])
    cp10_t1_med = _median_finite([q.get("t1_seconds") for q in cp10_snapshot["qubits"]])
    cp08_t2_med = _median_finite([q.get("t2_seconds") for q in cp08_snapshot["qubits"]])
    cp10_t2_med = _median_finite([q.get("t2_seconds") for q in cp10_snapshot["qubits"]])
    cp08_ro_med = _median_finite([q.get("readout_error") for q in cp08_snapshot["qubits"]])
    cp10_ro_med = _median_finite([q.get("readout_error") for q in cp10_snapshot["qubits"]])

    cp08_cz_med = _median_finite(
        [g.get("error") for g in cp08_snapshot["gates"] if g.get("gate") == "cz"]
    )
    cp10_cz_med = _median_finite(
        [g.get("error") for g in cp10_snapshot["gates"] if g.get("gate") == "cz"]
    )

    edges08 = {tuple(e) for e in cp08_snapshot["coupling_map"]}
    edges10 = {tuple(e) for e in cp10_snapshot["coupling_map"]}

    focus_set = set(int(q) for q in focus_qubits)
    focus_qubit_deltas: list[dict[str, Any]] = []
    for q in focus_qubits:
        q8 = cp08_snapshot["qubits"][q]
        q10 = cp10_snapshot["qubits"][q]
        focus_qubit_deltas.append(
            {
                "qubit": int(q),
                "cp08_t1_seconds": q8.get("t1_seconds"),
                "cp10_t1_seconds": q10.get("t1_seconds"),
                "cp08_t2_seconds": q8.get("t2_seconds"),
                "cp10_t2_seconds": q10.get("t2_seconds"),
                "cp08_readout_error": q8.get("readout_error"),
                "cp10_readout_error": q10.get("readout_error"),
            }
        )

    cz_edge_deltas: list[dict[str, Any]] = []
    cz08 = {
        tuple(g["qubits"]): g.get("error")
        for g in cp08_snapshot["gates"]
        if g["gate"] == "cz" and set(g["qubits"]).issubset(focus_set)
    }
    cz10 = {
        tuple(g["qubits"]): g.get("error")
        for g in cp10_snapshot["gates"]
        if g["gate"] == "cz" and set(g["qubits"]).issubset(focus_set)
    }
    for edge in sorted(set(cz08.keys()) | set(cz10.keys())):
        if edge[0] < edge[1]:
            cz_edge_deltas.append(
                {
                    "edge": list(edge),
                    "cp08_cz_error": cz08.get(edge),
                    "cp10_cz_error": cz10.get(edge),
                }
            )

    return {
        "cp08_backend_version": cp08_snapshot["backend_version"],
        "cp10_backend_version": cp10_snapshot["backend_version"],
        "cp08_calibration_last_update_utc": cp08_snapshot["calibration_last_update_utc"],
        "cp10_calibration_last_update_utc": cp10_snapshot["calibration_last_update_utc"],
        "basis_gates_identical": (
            cp08_snapshot["native_basis_gates"] == cp10_snapshot["native_basis_gates"]
        ),
        "added_basis_gates": sorted(
            set(cp10_snapshot["native_basis_gates"]) - set(cp08_snapshot["native_basis_gates"])
        ),
        "removed_basis_gates": sorted(
            set(cp08_snapshot["native_basis_gates"]) - set(cp10_snapshot["native_basis_gates"])
        ),
        "coupling_map_identical": edges08 == edges10,
        "coupling_edges_added_count": len(edges10 - edges08),
        "coupling_edges_removed_count": len(edges08 - edges10),
        "device_wide_medians": {
            "cp08_t1_seconds": cp08_t1_med,
            "cp10_t1_seconds": cp10_t1_med,
            "cp08_t2_seconds": cp08_t2_med,
            "cp10_t2_seconds": cp10_t2_med,
            "cp08_readout_error": cp08_ro_med,
            "cp10_readout_error": cp10_ro_med,
            "cp08_cz_error": cp08_cz_med,
            "cp10_cz_error": cp10_cz_med,
        },
        "focus_subgraph_qubits": focus_qubit_deltas,
        "focus_subgraph_cz_edges": cz_edge_deltas,
    }


def select_or_validate_physical_subgraph(
    snapshot: Mapping[str, Any],
    *,
    preferred_prefix: Sequence[int] = PREFERRED_PHYSICAL_SUBGRAPH_10Q,
    max_readout_error: float = 0.20,
    max_cz_error: float = 0.10,
    min_coherence_seconds: float = 1.0e-5,
) -> tuple[tuple[int, ...], str]:
    """Retain CP-09's 10Q connected prefix if valid & calibrated, else reselect via BFS."""
    num_qubits = int(snapshot["num_qubits"])
    adj: dict[int, set[int]] = {q: set() for q in range(num_qubits)}
    for u, v in snapshot["coupling_map"]:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    cz_lookup = {
        tuple(int(q) for q in g["qubits"]): g.get("error")
        for g in snapshot["gates"]
        if g["gate"] == "cz"
    }

    pref_tuple = tuple(int(q) for q in preferred_prefix)
    valid = len(pref_tuple) == 10 and len(set(pref_tuple)) == 10
    if valid:
        for k in range(1, len(pref_tuple) + 1):
            if not _is_subgraph_connected(pref_tuple[:k], adj):
                valid = False
                break
    if valid:
        for q in pref_tuple:
            if not (0 <= q < num_qubits):
                valid = False
                break
            q_rec = snapshot["qubits"][q]
            t1, t2, ro = q_rec.get("t1_seconds"), q_rec.get("t2_seconds"), q_rec.get("readout_error")
            if (
                t1 is None
                or t2 is None
                or ro is None
                or t1 < min_coherence_seconds
                or t2 < min_coherence_seconds
                or ro > max_readout_error
            ):
                valid = False
                break
    if valid:
        pref_set = set(pref_tuple)
        for u in pref_tuple:
            for v in adj[u]:
                if v in pref_set:
                    err = cz_lookup.get((u, v))
                    if err is None or err > max_cz_error:
                        valid = False
                        break
            if not valid:
                break

    if valid:
        return pref_tuple, "retained_cp09_connected_prefix"

    # Reselect deterministically using BFS over healthy calibrated qubits & edges.
    from collections import deque

    healthy_qubits = {
        int(q["qubit"])
        for q in snapshot["qubits"]
        if q.get("t1_seconds") is not None
        and q.get("t2_seconds") is not None
        and q.get("readout_error") is not None
        and float(q["t1_seconds"]) >= min_coherence_seconds
        and float(q["t2_seconds"]) >= min_coherence_seconds
        and float(q["readout_error"]) <= max_readout_error
    }
    healthy_adj: dict[int, list[int]] = {q: [] for q in healthy_qubits}
    for u in healthy_qubits:
        for v in sorted(adj[u]):
            if v in healthy_qubits:
                err_uv = cz_lookup.get((u, v))
                err_vu = cz_lookup.get((v, u))
                if (
                    err_uv is not None
                    and err_vu is not None
                    and float(err_uv) <= max_cz_error
                    and float(err_vu) <= max_cz_error
                ):
                    healthy_adj[u].append(v)

    for root in sorted(healthy_qubits):
        ordered: list[int] = []
        seen = {root}
        queue = deque([root])
        while queue and len(ordered) < len(pref_tuple):
            curr = queue.popleft()
            ordered.append(curr)
            for nxt in healthy_adj[curr]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        if len(ordered) == len(pref_tuple):
            return tuple(ordered), "reselected_deterministic_bfs_due_to_degradation"

    reselected = select_connected_prefix_subgraph(
        snapshot, max_qubits=len(pref_tuple), start_qubit=0, require_calibrated_qubits=True
    )
    return reselected, "reselected_deterministic_bfs_due_to_degradation"


def load_and_verify_cp07_parameters(
    *,
    repo_root: Path,
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, Any]]:
    """Load fixed CP-07 parameters from tracked CP-09 results and verify CP-07 parity."""
    cp09_path = repo_root / CP09_RESULTS_REL_PATH
    if not cp09_path.exists():
        raise FileNotFoundError(f"Tracked CP-09 results not found: {cp09_path}")
    cp09_data = json.loads(cp09_path.read_text(encoding="utf-8"))

    schedule_map: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in cp09_data["benchmarks"]:
        key = (str(entry["encoding_name"]), int(entry["depth_p"]))
        schedule_map[key] = dict(entry["parameters"])

    cp07_path = repo_root / CP07_RESULTS_REL_PATH
    cp07_verified = False
    max_diff = 0.0
    if cp07_path.exists():
        cp07_data = json.loads(cp07_path.read_text(encoding="utf-8"))
        for s_rec in cp07_data["optimization_summaries"]:
            key = (str(s_rec["encoding_name"]), int(s_rec["depth_p"]))
            best_r = s_rec["restarts"][s_rec["best_restart_index"]]
            loaded = schedule_map[key]
            d_g = float(
                np.max(np.abs(np.array(loaded["circuit_gammas"]) - np.array(best_r["final_circuit_gammas"])))
            )
            d_b = float(
                np.max(np.abs(np.array(loaded["circuit_betas"]) - np.array(best_r["final_circuit_betas"])))
            )
            max_diff = max(max_diff, d_g, d_b)
        if max_diff > 1e-12:
            raise ValueError(
                f"CP-07 and CP-09 parameter mismatch: max_diff={max_diff:.3e}"
            )
        cp07_verified = True

    verification_info = {
        "cp09_artifact": CP09_RESULTS_REL_PATH,
        "cp07_artifact_present": cp07_path.exists(),
        "cp07_parity_verified": cp07_verified,
        "max_circuit_angle_diff": max_diff,
    }
    return schedule_map, verification_info


def build_sampler_v2_options(shots: int = DEFAULT_PILOT_SHOTS) -> dict[str, Any]:
    """Build explicit SamplerV2 options with optional error mitigation disabled."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")
    opts = SamplerOptions()
    opts.default_shots = int(shots)
    opts.dynamical_decoupling.enable = False
    opts.twirling.enable_gates = False
    opts.twirling.enable_measure = False
    return {
        "default_shots": int(opts.default_shots),
        "dynamical_decoupling": {"enable": bool(opts.dynamical_decoupling.enable)},
        "twirling": {
            "enable_gates": bool(opts.twirling.enable_gates),
            "enable_measure": bool(opts.twirling.enable_measure),
        },
    }


def _compact_utc_stamp(iso_utc: str) -> str:
    return datetime.fromisoformat(iso_utc).strftime("%Y%m%dT%H%M%SZ")


def run_preflight_stage(
    *,
    repo_root: Path | None = None,
    backend_name: str = PREFERRED_BACKEND_NAME,
    shots_per_circuit: int = DEFAULT_PILOT_SHOTS,
    timestamped_artifacts: bool | None = None,
    previous_manifest_path: str | Path | None = None,
) -> tuple[dict[str, Any], list[QuantumCircuit]]:
    """Run complete CP-10 preflight without submitting any QPU job."""
    root = repo_root or Path(__file__).resolve().parents[3]
    if shots_per_circuit <= 0:
        raise ValueError(f"shots_per_circuit must be positive, got {shots_per_circuit}.")

    default_preflight = root / "results/cp10_qpu_preflight.json"
    use_timestamped = (
        timestamped_artifacts if timestamped_artifacts is not None else default_preflight.exists()
    )
    prev_manifest_file: Path | None = None
    if previous_manifest_path is not None:
        p_cand = Path(previous_manifest_path)
        prev_manifest_file = p_cand if p_cand.is_absolute() else (root / p_cand)
    elif default_preflight.exists():
        prev_manifest_file = default_preflight

    # 1. Connect read-only to IBM Runtime and retrieve live backend + usage.
    service = QiskitRuntimeService()
    backend = retrieve_ibm_backend(backend_name)
    is_sim = bool(getattr(backend.configuration(), "simulator", False))
    if is_sim:
        raise RuntimeError(f"Backend {backend_name!r} reports simulator=True; QPU required.")

    status_obj = backend.status()
    usage_summary = extract_sanitized_usage_summary(service)

    # 2. Capture fresh calibration snapshot (never overwriting CP-08 or prior CP-10 snapshots).
    cp10_snapshot = extract_calibration_snapshot(backend)
    utc_stamp = _compact_utc_stamp(cp10_snapshot["retrieval_timestamp_utc"])
    cp10_snap_rel = f"configs/backend_snapshots/{backend_name}_calibration_cp10_{utc_stamp}.json"
    cp10_snap_path = root / cp10_snap_rel
    save_calibration_snapshot(cp10_snapshot, cp10_snap_path)

    cp08_snapshot = load_calibration_snapshot(root / CP08_SNAPSHOT_REL_PATH, verify_hash=True)
    cal_comparison_cp08 = compare_calibration_snapshots(cp08_snapshot, cp10_snapshot)

    cal_comparison_prev: dict[str, Any] | None = None
    supersedes_info: dict[str, Any] | None = None
    if prev_manifest_file is not None and prev_manifest_file.exists():
        prev_manifest = json.loads(prev_manifest_file.read_text(encoding="utf-8"))
        prev_snap_rel = prev_manifest["calibration_snapshot"]["snapshot_file"]
        prev_snap = load_calibration_snapshot(root / prev_snap_rel, verify_hash=True)
        cal_comparison_prev = compare_calibration_snapshots(prev_snap, cp10_snapshot)
        try:
            prev_rel_display = str(prev_manifest_file.relative_to(root)).replace("\\", "/")
        except ValueError:
            prev_rel_display = str(prev_manifest_file).replace("\\", "/")
        supersedes_info = {
            "superseded_manifest_file": prev_rel_display,
            "superseded_manifest_sha256": prev_manifest["manifest_sha256"],
            "superseded_snapshot_file": prev_snap_rel,
            "superseded_snapshot_sha256": prev_snap["snapshot_sha256"],
            "superseded_calibration_last_update_utc": prev_snap["calibration_last_update_utc"],
            "reason": (
                f"Live {backend_name} calibration updated from "
                f"{prev_snap['calibration_last_update_utc']} to "
                f"{cp10_snapshot['calibration_last_update_utc']}."
            ),
        }

    # Construct local Aer reference noise model from fresh CP-10 snapshot offline.
    _, cp10_bundle, _, cp10_noise_sha256 = reconstruct_frozen_backend_and_noise_model(
        cp10_snap_path, simulation_method="density_matrix"
    )

    # 3. Verify or reselect 10Q connected-prefix physical subgraph.
    physical_subgraph, layout_decision = select_or_validate_physical_subgraph(cp10_snapshot)

    # 4. Regenerate CP-01/CP-02 reference and load verified CP-07 parameters.
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05
    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=labels)
    assert ex_ref.best_labels is not None and ex_ref.second_best_labels is not None
    param_map, param_verification = load_and_verify_cp07_parameters(repo_root=root)

    # 5. Build, compile, audit, and noiselessly verify all 9 circuits.
    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    compiled_circuits: list[QuantumCircuit] = []
    circuit_records: list[dict[str, Any]] = []

    for enc in encodings:
        for p_depth in (0, 1, 2):
            p_rec = param_map[(enc.name, p_depth)]
            art = build_qaoa_circuit(
                enc,
                raw_costs,
                gamma_s,
                p_rec["circuit_gammas"],
                p_rec["circuit_betas"],
                trotter_steps=1,
            )
            sv_ref = evaluate_qaoa_statevector(art)
            compiled_art = compile_qaoa_circuit_for_backend(
                art,
                backend=backend,
                physical_qubits_prefix=physical_subgraph,
                snapshot=cp10_snapshot,
                optimization_level=1,
                seed_transpiler=42,
            )
            eq_gate = validate_compiled_circuit_equivalence(
                compiled_art,
                encoding=enc,
                ideal_sv_result=sv_ref,
                num_windows=2,
                atol=1e-10,
            )
            duration_s = estimate_circuit_duration_seconds(
                compiled_art.compiled_circuit, cp10_snapshot
            )
            final_layout = (
                [int(q) for q in compiled_art.compiled_circuit.layout.final_index_layout()]
                if compiled_art.compiled_circuit.layout is not None
                else list(compiled_art.initial_layout)
            )
            circuit_hash = compute_circuit_sha256(compiled_art.compiled_circuit)
            circuit_id = f"{enc.name}_p{p_depth}"

            compiled_circuits.append(compiled_art.compiled_circuit)
            circuit_records.append(
                {
                    "pub_index": len(circuit_records),
                    "circuit_id": circuit_id,
                    "encoding_name": enc.name,
                    "depth_p": p_depth,
                    "parameters": p_rec,
                    "ideal_statevector_reference": {
                        "expected_cost": float(sv_ref.expected_objective),
                        "optimality_gap": float(sv_ref.expected_objective_gap),
                        "optimal_probability": float(sv_ref.optimal_assignment_probability),
                        "runner_up_probability": float(
                            sv_ref.feasible_distribution[ex_ref.second_best_labels]
                        ),
                        "feasible_probability": float(sv_ref.feasible_probability),
                        "invalid_probability": float(sv_ref.invalid_probability),
                    },
                    "physical_qubits": list(compiled_art.physical_qubits),
                    "initial_layout": list(compiled_art.initial_layout),
                    "final_layout": final_layout,
                    "clbit_to_physical_qubit": {
                        str(k): v for k, v in sorted(compiled_art.clbit_to_physical_qubit.items())
                    },
                    "compiled_width": compiled_art.compiled_width,
                    "active_physical_qubits": len(compiled_art.physical_qubits),
                    "transpiled_depth": compiled_art.transpiled_depth,
                    "one_qubit_gate_count": compiled_art.one_qubit_gate_count,
                    "two_qubit_gate_count": compiled_art.two_qubit_gate_count,
                    "cz_count": compiled_art.cz_count,
                    "swap_count": compiled_art.swap_count,
                    "decomposed_gate_counts": compiled_art.decomposed_gate_counts,
                    "estimated_duration_seconds": duration_s,
                    "calibration_audit": compiled_art.calibration_audit,
                    "noiseless_equivalence_gate": eq_gate,
                    "compiled_circuit_sha256": circuit_hash,
                }
            )

    qpy_rel = (
        f"results/cp10_compiled_circuits_{utc_stamp}.qpy"
        if use_timestamped
        else "results/cp10_compiled_circuits.qpy"
    )
    qpy_path = root / qpy_rel
    qpy_path.parent.mkdir(parents=True, exist_ok=True)
    with qpy_path.open("wb") as f_qpy:
        qpy.dump(compiled_circuits, f_qpy)
    qpy_file_sha256 = hashlib.sha256(qpy_path.read_bytes()).hexdigest()

    preflight_rel = (
        f"results/cp10_qpu_preflight_{utc_stamp}.json"
        if use_timestamped
        else "results/cp10_qpu_preflight.json"
    )

    sampler_opts = build_sampler_v2_options(shots=shots_per_circuit)
    manifest: dict[str, Any] = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "preflight_created_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_manifest_file": preflight_rel,
        "supersedes_manifest": supersedes_info,
        "software_versions": collect_software_versions(),
        "backend": {
            "backend_name": cp10_snapshot["backend_name"],
            "backend_version": cp10_snapshot["backend_version"],
            "is_simulator": is_sim,
            "operational": bool(getattr(status_obj, "operational", False)),
            "status_msg": str(getattr(status_obj, "status_msg", "")),
            "pending_jobs": int(getattr(status_obj, "pending_jobs", 0)),
            "num_qubits": int(cp10_snapshot["num_qubits"]),
            "native_basis_gates": list(cp10_snapshot["native_basis_gates"]),
            "dt_seconds": cp10_snapshot["dt_seconds"],
        },
        "calibration_snapshot": {
            "snapshot_file": cp10_snap_rel,
            "snapshot_sha256": cp10_snapshot["snapshot_sha256"],
            "retrieval_timestamp_utc": cp10_snapshot["retrieval_timestamp_utc"],
            "calibration_last_update_utc": cp10_snapshot["calibration_last_update_utc"],
            "calibration_availability": cp10_snapshot["calibration_availability"],
            "cp10_local_aer_noise_model_sha256": cp10_noise_sha256,
            "cp10_local_aer_noise_inspection": cp10_bundle.inspection,
            "comparison_vs_cp08": cal_comparison_cp08,
            "comparison_vs_previous_cp10": cal_comparison_prev,
        },
        "usage_budget": usage_summary,
        "problem": {
            "true_regime_labels": list(dataset.true_regime_labels),
            "candidate_labels": list(labels),
            "switching_penalty": gamma_s,
            "raw_cost_matrix": raw_costs.tolist(),
            "classical_optimum_labels": list(ex_ref.best_labels),
            "classical_min_cost": float(ex_ref.min_cost),
            "classical_runner_up_labels": list(ex_ref.second_best_labels),
            "classical_runner_up_cost": float(ex_ref.runner_up_cost),
            "classical_optimality_gap": float(ex_ref.optimality_gap),
        },
        "cp07_parameter_verification": param_verification,
        "physical_layout": {
            "selection_decision": layout_decision,
            "ordered_10q_prefix": list(physical_subgraph),
            "encoding_initial_layouts": {
                "one_hot": list(physical_subgraph[:10]),
                "domain_wall": list(physical_subgraph[:8]),
                "binary_grover": list(physical_subgraph[:6]),
            },
        },
        "transpiler_settings": {
            "optimization_level": 1,
            "seed_transpiler": 42,
            "native_basis_gates": list(cp10_snapshot["native_basis_gates"]),
            "target_source": "live_authenticated_ibm_fez_target",
        },
        "submission_plan": {
            "sampler_api": "qiskit_ibm_runtime.SamplerV2(mode=backend)",
            "execution_mode": "job_mode",
            "session_used": False,
            "num_circuits": len(circuit_records),
            "shots_per_circuit": int(shots_per_circuit),
            "total_shots": int(len(circuit_records) * shots_per_circuit),
            "sampler_options": sampler_opts,
            "compiled_qpy_file": qpy_rel,
            "compiled_qpy_sha256": qpy_file_sha256,
            "pub_order": [rec["circuit_id"] for rec in circuit_records],
            "submitted": False,
        },
        "circuits": circuit_records,
    }
    manifest["manifest_sha256"] = compute_preflight_manifest_sha256(manifest)
    _assert_sanitized_text(manifest)

    preflight_path = root / preflight_rel
    preflight_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest, compiled_circuits


def validate_execution_approval(
    manifest: Mapping[str, Any],
    compiled_circuits: Sequence[QuantumCircuit],
    *,
    approved: bool,
    approved_manifest_hash: str | None,
    expected_shots: int = DEFAULT_PILOT_SHOTS,
    expected_backend_name: str = PREFERRED_BACKEND_NAME,
) -> None:
    """Enforce hard pre-execution approval, hash, circuit, shot, and backend checks."""
    if approved is not True:
        raise PermissionError(
            "Explicit QPU submission approval is required (approved must be True)."
        )
    if not approved_manifest_hash:
        raise PermissionError("approved_manifest_hash must be provided.")

    computed_hash = compute_preflight_manifest_sha256(manifest)
    if manifest.get("manifest_sha256") != computed_hash:
        raise ValueError(
            f"Preflight manifest integrity failure: stored {manifest.get('manifest_sha256')!r} "
            f"!= computed {computed_hash!r}."
        )
    if approved_manifest_hash != computed_hash:
        raise PermissionError(
            f"Manifest hash mismatch: approved {approved_manifest_hash!r} != {computed_hash!r}."
        )

    plan = manifest["submission_plan"]
    if bool(plan.get("submitted", False)):
        raise ValueError("Manifest indicates this job has already been submitted.")
    if int(plan["shots_per_circuit"]) != int(expected_shots):
        raise ValueError(
            f"Shot count mismatch: expected {expected_shots}, manifest has {plan['shots_per_circuit']}."
        )
    if str(manifest["backend"]["backend_name"]) != str(expected_backend_name):
        raise ValueError(
            f"Backend mismatch: expected {expected_backend_name!r}, "
            f"manifest has {manifest['backend']['backend_name']!r}."
        )

    expected_records = manifest["circuits"]
    if len(compiled_circuits) != 9 or len(expected_records) != 9:
        raise ValueError(
            f"Expected 9 compiled circuits, got {len(compiled_circuits)} / {len(expected_records)}."
        )

    for idx, (qc, rec) in enumerate(zip(compiled_circuits, expected_records)):
        if not rec["noiseless_equivalence_gate"].get("passed", False):
            raise ValueError(f"Circuit {idx} ({rec['circuit_id']}) failed noiseless equivalence gate.")
        actual_c_hash = compute_circuit_sha256(qc)
        if actual_c_hash != rec["compiled_circuit_sha256"]:
            raise ValueError(
                f"Compiled circuit {idx} ({rec['circuit_id']}) was modified after preflight validation."
            )


def _extract_pub_counts(pub_result: Any) -> dict[str, int]:
    """Extract bitstring counts dict from a Qiskit SamplerV2 PubResult."""
    data = pub_result.data
    if hasattr(data, "meas"):
        counts = data.meas.get_counts()
    else:
        bit_arrays = [v for v in vars(data).values() if hasattr(v, "get_counts")]
        if not bit_arrays:
            raise RuntimeError("SamplerV2 PubResult contains no BitArray with get_counts().")
        counts = bit_arrays[0].get_counts()
    return {str(k): int(v) for k, v in sorted(counts.items())}


def _binomial_wilson_95(p_hat: float, n_shots: int) -> tuple[float, float, float]:
    if n_shots <= 0:
        return (float("nan"), float("nan"), float("nan"))
    z = 1.959963984540054
    denom = 1.0 + (z * z) / n_shots
    center = (p_hat + (z * z) / (2.0 * n_shots)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n_shots)) / n_shots)) / denom
    return (max(0.0, center - half), min(1.0, center + half), math.sqrt(p_hat * (1.0 - p_hat) / n_shots))


def analyze_hardware_results(
    manifest: Mapping[str, Any],
    raw_counts_by_circuit_id: Mapping[str, Mapping[str, int]],
    *,
    job_metadata: Mapping[str, Any],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Analyze saved QPU counts offline against CP-06/07 ideal and CP-09 Aer results."""
    root = repo_root or Path(__file__).resolve().parents[3]
    problem = manifest["problem"]
    raw_costs = np.asarray(problem["raw_cost_matrix"], dtype=np.float64)
    gamma_s = float(problem["switching_penalty"])
    optimal_labels = tuple(str(x) for x in problem["classical_optimum_labels"])
    runner_up_labels = tuple(str(x) for x in problem["classical_runner_up_labels"])
    min_cost = float(problem["classical_min_cost"])

    cp09_lookup: dict[tuple[str, int], Mapping[str, Any]] = {}
    cp09_path = root / CP09_RESULTS_REL_PATH
    if cp09_path.exists():
        cp09_data = json.loads(cp09_path.read_text(encoding="utf-8"))
        for entry in cp09_data["benchmarks"]:
            cp09_lookup[(str(entry["encoding_name"]), int(entry["depth_p"]))] = entry

    enc_map = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }

    analyzed_circuits: list[dict[str, Any]] = []
    for rec in manifest["circuits"]:
        cid = str(rec["circuit_id"])
        enc_name = str(rec["encoding_name"])
        p_depth = int(rec["depth_p"])
        if cid not in raw_counts_by_circuit_id:
            raise ValueError(f"Missing hardware counts for circuit_id={cid!r}.")

        counts = {str(k): int(v) for k, v in sorted(raw_counts_by_circuit_id[cid].items())}
        enc = enc_map[enc_name]

        # Regenerate exact ideal feasible distribution from verified parameters.
        p_rec = rec["parameters"]
        art = build_qaoa_circuit(
            enc,
            raw_costs,
            gamma_s,
            p_rec["circuit_gammas"],
            p_rec["circuit_betas"],
            trotter_steps=1,
        )
        sv_ref = evaluate_qaoa_statevector(art)

        metrics = evaluate_counts_metrics(
            counts=counts,
            encoding=enc,
            cost_matrix=raw_costs,
            switching_penalty=gamma_s,
            ideal_feasible_distribution=sv_ref.feasible_distribution,
            optimal_labels=optimal_labels,
            runner_up_labels=runner_up_labels,
            classical_min_cost=min_cost,
        )

        total_shots = metrics["total_shots"]
        feas_ci_low, feas_ci_high, feas_se = _binomial_wilson_95(
            metrics["feasible_probability"], total_shots
        )
        opt_ci_low, opt_ci_high, opt_se = _binomial_wilson_95(
            metrics["optimal_probability"], total_shots
        )
        run_ci_low, run_ci_high, run_se = _binomial_wilson_95(
            metrics["runner_up_probability"], total_shots
        )

        # Conditional expected-cost binomial standard error over feasible shots.
        cond_cost_se = float("nan")
        if metrics["feasible_shots"] > 1:
            label_to_idx = {lbl: i for i, lbl in enumerate(enc.candidate_labels)}
            from qaoa_model_selection.optimisation.objective import evaluate_objective

            var_c = 0.0
            mean_c = metrics["conditional_expected_cost"]
            for key_str, p_cond in metrics["empirical_conditional_probabilities"].items():
                if p_cond <= 0.0:
                    continue
                seq = tuple(key_str.split("|"))
                assign = tuple(label_to_idx[lbl] for lbl in seq)
                c_val = evaluate_objective(
                    raw_costs,
                    assignment=assign,
                    switching_penalty=gamma_s,
                    candidate_labels=enc.candidate_labels,
                ).total_cost
                var_c += p_cond * ((c_val - mean_c) ** 2)
            cond_cost_se = math.sqrt(var_c / float(metrics["feasible_shots"]))

        cp09_comp: dict[str, Any] | None = None
        cp09_entry = cp09_lookup.get((enc_name, p_depth))
        if cp09_entry is not None:
            cp09_noisy = cp09_entry["noisy_finite_shot"]
            cp09_agg = cp09_noisy["aggregates"]
            p_cp09 = cp09_noisy["pooled_unconditional_probabilities"]
            inv_cp09 = float(cp09_noisy["pooled_invalid_probability"])
            p_qpu = metrics["empirical_unconditional_probabilities"]
            inv_qpu = float(metrics["invalid_probability"])
            tvd_qpu_vs_cp09 = 0.5 * (
                sum(abs(p_qpu[k] - p_cp09[k]) for k in p_qpu) + abs(inv_qpu - inv_cp09)
            )
            cp09_comp = {
                "cp09_noisy_feasible_prob_mean": cp09_agg["feasible_probability"]["mean"],
                "cp09_noisy_invalid_prob_mean": cp09_agg["invalid_probability"]["mean"],
                "cp09_noisy_optimal_prob_mean": cp09_agg["optimal_probability"]["mean"],
                "cp09_noisy_cond_expected_cost_mean": cp09_agg["conditional_expected_cost"]["mean"],
                "qpu_minus_cp09_feasible_prob": metrics["feasible_probability"]
                - cp09_agg["feasible_probability"]["mean"],
                "qpu_minus_cp09_optimal_prob": metrics["optimal_probability"]
                - cp09_agg["optimal_probability"]["mean"],
                "qpu_minus_cp09_cond_cost": metrics["conditional_expected_cost"]
                - cp09_agg["conditional_expected_cost"]["mean"],
                "tvd_qpu_vs_cp09_pooled_noisy": float(tvd_qpu_vs_cp09),
            }

        analyzed_circuits.append(
            {
                "circuit_id": cid,
                "encoding_name": enc_name,
                "depth_p": p_depth,
                "raw_counts": counts,
                "metrics": metrics,
                "sampling_uncertainty_single_run": {
                    "feasible_prob_se": feas_se,
                    "feasible_prob_wilson_95": [feas_ci_low, feas_ci_high],
                    "optimal_prob_se": opt_se,
                    "optimal_prob_wilson_95": [opt_ci_low, opt_ci_high],
                    "runner_up_prob_se": run_se,
                    "runner_up_prob_wilson_95": [run_ci_low, run_ci_high],
                    "conditional_expected_cost_se": cond_cost_se,
                    "note": (
                        "Single hardware run reflects binomial shot noise only and does not capture "
                        "run-to-run calibration drift."
                    ),
                },
                "comparison_vs_cp06_cp07_ideal": {
                    "ideal_expected_cost": float(sv_ref.expected_objective),
                    "ideal_optimal_probability": float(sv_ref.optimal_assignment_probability),
                    "ideal_runner_up_probability": float(
                        sv_ref.feasible_distribution[runner_up_labels]
                    ),
                    "qpu_minus_ideal_cond_cost": float(
                        metrics["conditional_expected_cost"] - sv_ref.expected_objective
                    ),
                    "qpu_minus_ideal_optimal_prob": float(
                        metrics["optimal_probability"] - sv_ref.optimal_assignment_probability
                    ),
                    "tvd_full_vs_ideal_statevector": metrics["tvd_full_vs_ideal_statevector"],
                },
                "comparison_vs_cp09_frozen_aer": cp09_comp,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": HARDWARE_RESULTS_SCHEMA_VERSION,
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "backend": manifest["backend"],
        "calibration_snapshot": {
            "snapshot_file": manifest["calibration_snapshot"]["snapshot_file"],
            "snapshot_sha256": manifest["calibration_snapshot"]["snapshot_sha256"],
            "retrieval_timestamp_utc": manifest["calibration_snapshot"]["retrieval_timestamp_utc"],
            "calibration_last_update_utc": manifest["calibration_snapshot"][
                "calibration_last_update_utc"
            ],
        },
        "physical_layout": manifest["physical_layout"],
        "job_metadata": dict(job_metadata),
        "problem": problem,
        "circuits": analyzed_circuits,
    }
    _assert_sanitized_text(payload)
    return payload


def execute_approved_qpu_job(
    *,
    repo_root: Path | None = None,
    preflight_json: str | Path = "results/cp10_qpu_preflight.json",
    approved: bool = False,
    approved_manifest_hash: str | None = None,
) -> dict[str, Any]:
    """Submit the single approved 9-circuit job-mode SamplerV2 run to ``ibm_fez``."""
    root = repo_root or Path(__file__).resolve().parents[3]
    p_path = Path(preflight_json)
    preflight_path = p_path if p_path.is_absolute() else (root / p_path)
    if not preflight_path.exists():
        raise FileNotFoundError(f"Preflight manifest not found at {preflight_path}.")

    manifest = json.loads(preflight_path.read_text(encoding="utf-8"))
    qpy_path = root / manifest["submission_plan"]["compiled_qpy_file"]
    if not qpy_path.exists():
        raise FileNotFoundError(f"Compiled QPY file not found at {qpy_path}.")

    qpy_hash = hashlib.sha256(qpy_path.read_bytes()).hexdigest()
    if qpy_hash != manifest["submission_plan"]["compiled_qpy_sha256"]:
        raise ValueError("Compiled QPY file SHA-256 differs from preflight manifest.")

    with qpy_path.open("rb") as f_qpy:
        compiled_circuits = qpy.load(f_qpy)

    validate_execution_approval(
        manifest,
        compiled_circuits,
        approved=approved,
        approved_manifest_hash=approved_manifest_hash,
        expected_shots=int(manifest["submission_plan"]["shots_per_circuit"]),
        expected_backend_name=str(manifest["backend"]["backend_name"]),
    )

    backend_name = str(manifest["backend"]["backend_name"])
    shots = int(manifest["submission_plan"]["shots_per_circuit"])

    service = QiskitRuntimeService()
    backend = retrieve_ibm_backend(backend_name)
    if bool(getattr(backend.configuration(), "simulator", False)):
        raise RuntimeError(f"Refusing execution: {backend_name!r} reports simulator=True.")
    live_ver = str(getattr(backend, "backend_version", "unavailable"))
    expected_ver = str(manifest["backend"]["backend_version"])
    if live_ver != expected_ver:
        raise RuntimeError(
            f"Backend version changed since preflight: live={live_ver!r} != expected={expected_ver!r}."
        )
    live_props = backend.properties()
    live_cal_utc = (
        live_props.last_update_date.astimezone(timezone.utc).isoformat()
        if live_props is not None and getattr(live_props, "last_update_date", None) is not None
        else None
    )
    expected_cal_utc = manifest["calibration_snapshot"]["calibration_last_update_utc"]
    if live_cal_utc != expected_cal_utc:
        raise RuntimeError(
            f"Calibration update timestamp changed since preflight: live={live_cal_utc!r} "
            f"!= expected={expected_cal_utc!r}."
        )
    usage_now = extract_sanitized_usage_summary(service)
    rem_sec = usage_now.get("usage_remaining_seconds")
    if bool(usage_now.get("usage_limit_reached", False)) or (
        rem_sec is not None and float(rem_sec) <= 0.0
    ):
        raise RuntimeError(
            f"Insufficient IBM QPU allocation remaining: {rem_sec}s "
            f"(limit_reached={usage_now.get('usage_limit_reached')})."
        )

    sampler_opts = SamplerOptions()
    sampler_opts.default_shots = shots
    sampler_opts.dynamical_decoupling.enable = False
    sampler_opts.twirling.enable_gates = False
    sampler_opts.twirling.enable_measure = False

    sampler = SamplerV2(mode=backend, options=sampler_opts)
    submitted_utc = datetime.now(timezone.utc).isoformat()
    job = sampler.run(compiled_circuits, shots=shots)
    job_id = str(job.job_id())
    initial_status = str(job.status())
    receipt = {
        "job_id": job_id,
        "backend_name": backend_name,
        "submission_timestamp_utc": submitted_utc,
        "shots_per_circuit": shots,
        "num_pubs": len(compiled_circuits),
        "total_shots": shots * len(compiled_circuits),
        "manifest_sha256": str(manifest["manifest_sha256"]),
        "initial_job_status": initial_status,
    }
    _assert_sanitized_text(receipt)
    receipt_path = root / "results/cp10_submitted_job_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"SUBMITTED_QPU_JOB: job_id={job_id} backend={backend_name} pubs={len(compiled_circuits)} "
        f"shots={shots} manifest={manifest['manifest_sha256']} initial_status={initial_status} "
        f"utc={submitted_utc}",
        flush=True,
    )
    result = job.result()
    retrieved_utc = datetime.now(timezone.utc).isoformat()

    metrics_obj: dict[str, Any] = {}
    try:
        raw_metrics = job.metrics()
        if isinstance(raw_metrics, Mapping):
            metrics_obj = dict(raw_metrics)
    except Exception:
        metrics_obj = {}

    raw_counts_by_id: dict[str, dict[str, int]] = {}
    for rec, pub_res in zip(manifest["circuits"], result):
        raw_counts_by_id[str(rec["circuit_id"])] = _extract_pub_counts(pub_res)

    job_metadata = {
        "job_id": job_id,
        "backend_name": backend_name,
        "submission_timestamp_utc": submitted_utc,
        "result_retrieved_timestamp_utc": retrieved_utc,
        "shots_per_circuit": shots,
        "num_pubs": len(compiled_circuits),
        "total_shots": shots * len(compiled_circuits),
        "submitted_circuit_ids": [str(r["circuit_id"]) for r in manifest["circuits"]],
        "final_job_status": str(job.status()),
        "qpu_usage_metrics": metrics_obj,
    }
    _assert_sanitized_text(job_metadata)

    analysis = analyze_hardware_results(
        manifest, raw_counts_by_id, job_metadata=job_metadata, repo_root=root
    )
    out_path = root / "results/cp10_qpu_hardware_results.json"
    out_path.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return analysis


def _prefix_metrics_from_snapshot(
    prefix: Sequence[int],
    qmap: Mapping[int, Mapping[str, Any]],
    adj: Mapping[int, set[int]],
    sym_cz: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    sub = [int(q) for q in prefix]
    sub_set = set(sub)
    if not _is_subgraph_connected(sub, adj):
        raise ValueError(f"Prefix of length {len(sub)} ({sub}) is not connected.")

    ros = [(float(qmap[q]["readout_error"]), q) for q in sub]
    t1s = [(float(qmap[q]["t1_seconds"]) * 1e6, q) for q in sub]
    t2s = [(float(qmap[q]["t2_seconds"]) * 1e6, q) for q in sub]
    edges = [
        (sym_cz[(u, v)], (u, v))
        for u in sub
        for v in adj[u]
        if v in sub_set and u < v and (u, v) in sym_cz
    ]
    mean_ro = sum(x[0] for x in ros) / len(ros)
    max_ro, worst_q = max(ros)
    mean_cz = sum(x[0] for x in edges) / len(edges)
    max_cz, worst_e = max(edges)
    return {
        "qubits": sub,
        "num_edges": len(edges),
        "mean_readout_error": float(mean_ro),
        "max_readout_error": float(max_ro),
        "worst_readout_qubit": int(worst_q),
        "mean_cz_error": float(mean_cz),
        "max_cz_error": float(max_cz),
        "worst_cz_edge": [int(worst_e[0]), int(worst_e[1])],
        "median_t1_us": float(median(x[0] for x in t1s)),
        "median_t2_us": float(median(x[0] for x in t2s)),
        "min_t1_us": float(min(t1s)[0]),
        "min_t1_qubit": int(min(t1s)[1]),
        "min_t2_us": float(min(t2s)[0]),
        "min_t2_qubit": int(min(t2s)[1]),
    }


def evaluate_10q_layout_calibration(
    snapshot: Mapping[str, Any],
    seq: Sequence[int],
    label: str = "candidate",
) -> dict[str, Any]:
    """Evaluate a connected 10-qubit prefix layout using snapshot calibration metrics only."""
    ordered = [int(q) for q in seq]
    if len(ordered) != 10 or len(set(ordered)) != 10:
        raise ValueError(f"Expected 10 unique qubits, got {ordered}.")

    n_qubits = int(snapshot["num_qubits"])
    qmap = {int(q["qubit"]): q for q in snapshot["qubits"]}
    adj: dict[int, set[int]] = {q: set() for q in range(n_qubits)}
    for u, v in snapshot["coupling_map"]:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    cz_raw: dict[tuple[int, int], float | None] = {
        (int(g["qubits"][0]), int(g["qubits"][1])): g.get("error")
        for g in snapshot["gates"]
        if g.get("gate") == "cz"
    }

    missing_count = 0
    sym_cz: dict[tuple[int, int], float] = {}
    ordered_set = set(ordered)
    for q in ordered:
        q_rec = qmap[q]
        if (
            q_rec.get("t1_seconds") is None
            or q_rec.get("t2_seconds") is None
            or q_rec.get("readout_error") is None
        ):
            missing_count += 1
    for u in ordered:
        for v in adj[u]:
            if v in ordered_set and u < v:
                e1, e2 = cz_raw.get((u, v)), cz_raw.get((v, u))
                if e1 is None or e2 is None:
                    missing_count += 1
                else:
                    sym_cz[(u, v)] = 0.5 * (float(e1) + float(e2))

    if missing_count > 0:
        raise ValueError(
            f"Candidate {label!r} ({ordered}) has {missing_count} missing calibration fields."
        )

    m6 = _prefix_metrics_from_snapshot(ordered[:6], qmap, adj, sym_cz)
    m8 = _prefix_metrics_from_snapshot(ordered[:8], qmap, adj, sym_cz)
    m10 = _prefix_metrics_from_snapshot(ordered[:10], qmap, adj, sym_cz)

    composite_score = (
        m10["mean_readout_error"]
        + 2.0 * m10["mean_cz_error"]
        + m10["max_readout_error"]
        + 2.0 * m10["max_cz_error"]
    )
    prefix6_score = m6["mean_readout_error"] + 2.0 * m6["mean_cz_error"]
    prefix8_score = m8["mean_readout_error"] + 2.0 * m8["mean_cz_error"]

    return {
        "label": label,
        "layout": ordered,
        "missing_calibration_values": missing_count,
        "composite_error_score": float(composite_score),
        "prefix_6_error_score": float(prefix6_score),
        "prefix_8_error_score": float(prefix8_score),
        "prefix_6": m6,
        "prefix_8": m8,
        "full_10": m10,
    }


def audit_candidate_layouts_from_snapshot(
    snapshot: Mapping[str, Any],
    *,
    existing_layout: Sequence[int] = PREFERRED_PHYSICAL_SUBGRAPH_10Q,
    min_t1_seconds: float = 55.0e-6,
    min_t2_seconds: float = 55.0e-6,
    top_k: int = 10,
) -> dict[str, Any]:
    """Deterministically rank candidate 10-qubit connected-prefix layouts from calibration only."""
    n_qubits = int(snapshot["num_qubits"])
    qmap = {int(q["qubit"]): q for q in snapshot["qubits"]}
    adj: dict[int, set[int]] = {q: set() for q in range(n_qubits)}
    for u, v in snapshot["coupling_map"]:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    cz_raw: dict[tuple[int, int], float | None] = {
        (int(g["qubits"][0]), int(g["qubits"][1])): g.get("error")
        for g in snapshot["gates"]
        if g.get("gate") == "cz"
    }

    def _sym_cz(u: int, v: int) -> float | None:
        e1, e2 = cz_raw.get((u, v)), cz_raw.get((v, u))
        if e1 is None or e2 is None:
            return None
        return 0.5 * (float(e1) + float(e2))

    eligible = {
        q
        for q in range(n_qubits)
        if qmap[q].get("t1_seconds") is not None
        and qmap[q].get("t2_seconds") is not None
        and qmap[q].get("readout_error") is not None
        and float(qmap[q]["t1_seconds"]) >= min_t1_seconds
        and float(qmap[q]["t2_seconds"]) >= min_t2_seconds
    }

    existing_eval = evaluate_10q_layout_calibration(
        snapshot, existing_layout, label="existing_cp09_cp10"
    )

    candidates: list[dict[str, Any]] = [existing_eval]
    # 1. Greedy Prim expansion from every coherence-eligible physical root.
    for root in sorted(eligible):
        seq = [root]
        seen = {root}
        while len(seq) < 10:
            best: tuple[float, int] | None = None
            for u in seq:
                for w in sorted(adj[u]):
                    if w in seen or w not in eligible:
                        continue
                    ce = _sym_cz(u, w)
                    if ce is None:
                        continue
                    step_cost = (
                        float(qmap[w]["readout_error"])
                        + 2.0 * ce
                        + 2.5e-5 / float(qmap[w]["t2_seconds"])
                    )
                    cand = (step_cost, w)
                    if best is None or cand < best:
                        best = cand
            if best is None:
                break
            seq.append(best[1])
            seen.add(best[1])
        if len(seq) == 10:
            candidates.append(evaluate_10q_layout_calibration(snapshot, seq, label=f"prim_root_{root}"))

    # 2. Deterministic BFS from lowest-readout eligible roots.
    from collections import deque

    for root in sorted(eligible, key=lambda q: (float(qmap[q]["readout_error"]), q))[:10]:
        seq = []
        vis = {root}
        dq = deque([root])
        while dq and len(seq) < 10:
            u = dq.popleft()
            seq.append(u)
            for w in sorted(adj[u]):
                if w in eligible and w not in vis and _sym_cz(u, w) is not None:
                    vis.add(w)
                    dq.append(w)
        if len(seq) == 10:
            candidates.append(evaluate_10q_layout_calibration(snapshot, seq, label=f"bfs_root_{root}"))

    # Deduplicate exact ordered sequences, preserving lowest-cost/lexicographic winner per unordered set.
    by_order: dict[tuple[int, ...], dict[str, Any]] = {}
    for c in candidates:
        key_ord = tuple(c["layout"])
        if key_ord not in by_order:
            by_order[key_ord] = c

    ranked = sorted(
        by_order.values(),
        key=lambda d: (
            round(d["composite_error_score"], 12),
            round(d["prefix_6_error_score"], 12),
            round(d["prefix_8_error_score"], 12),
            d["layout"],
        ),
    )

    # Also keep one best representative per distinct 10-qubit unordered set for diversity comparison.
    by_set: dict[frozenset[int], dict[str, Any]] = {}
    for c in ranked:
        skey = frozenset(c["layout"])
        if skey not in by_set:
            by_set[skey] = c
    diverse_top = list(by_set.values())[:top_k]

    return {
        "criterion_description": (
            "Coherence-filtered (T1 >= 55 us, T2 >= 55 us, zero missing values) greedy Prim + BFS "
            "connected-prefix search ranked by composite_error_score = "
            "mean_ro + 2*mean_cz + max_ro + 2*max_cz, tie-broken by 6Q-prefix and 8Q-prefix error scores."
        ),
        "min_t1_seconds_filter": min_t1_seconds,
        "min_t2_seconds_filter": min_t2_seconds,
        "existing_layout": existing_eval,
        "best_candidate": ranked[0],
        "top_distinct_regions": diverse_top,
    }


def rebuild_manifest_with_audited_layout_from_snapshot(
    *,
    snapshot_path: str | Path,
    previous_manifest_path: str | Path,
    new_layout: Sequence[int],
    layout_audit_summary: Mapping[str, Any],
    output_tag: str = "layout142",
    repo_root: Path | None = None,
) -> tuple[dict[str, Any], list[QuantumCircuit]]:
    """Recompile and revalidate all 9 circuits offline using an audited 10Q layout."""
    root = repo_root or Path(__file__).resolve().parents[3]
    snap_p = Path(snapshot_path)
    abs_snap = snap_p if snap_p.is_absolute() else (root / snap_p)
    snapshot = load_calibration_snapshot(abs_snap, verify_hash=True)

    prev_p = Path(previous_manifest_path)
    abs_prev = prev_p if prev_p.is_absolute() else (root / prev_p)
    prev_manifest = json.loads(abs_prev.read_text(encoding="utf-8"))

    # Reconstruct exact BackendV2 offline from the CP-10.2 snapshot (no live IBM query).
    frozen_backend = build_backend_from_snapshot(snapshot)
    ordered_layout = tuple(int(q) for q in new_layout)
    if len(ordered_layout) != 10 or len(set(ordered_layout)) != 10:
        raise ValueError(f"new_layout must contain 10 unique physical qubits, got {ordered_layout}.")

    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05
    ex_ref = solve_exhaustive(raw_costs, switching_penalty=gamma_s, candidate_labels=labels)
    assert ex_ref.best_labels is not None and ex_ref.second_best_labels is not None
    param_map, param_verification = load_and_verify_cp07_parameters(repo_root=root)

    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    compiled_circuits: list[QuantumCircuit] = []
    circuit_records: list[dict[str, Any]] = []

    for enc in encodings:
        for p_depth in (0, 1, 2):
            p_rec = param_map[(enc.name, p_depth)]
            art = build_qaoa_circuit(
                enc,
                raw_costs,
                gamma_s,
                p_rec["circuit_gammas"],
                p_rec["circuit_betas"],
                trotter_steps=1,
            )
            sv_ref = evaluate_qaoa_statevector(art)
            compiled_art = compile_qaoa_circuit_for_backend(
                art,
                backend=frozen_backend,
                physical_qubits_prefix=ordered_layout,
                snapshot=snapshot,
                optimization_level=1,
                seed_transpiler=42,
            )
            eq_gate = validate_compiled_circuit_equivalence(
                compiled_art,
                encoding=enc,
                ideal_sv_result=sv_ref,
                num_windows=2,
                atol=1e-10,
            )
            duration_s = estimate_circuit_duration_seconds(
                compiled_art.compiled_circuit, snapshot
            )
            final_layout = (
                [int(q) for q in compiled_art.compiled_circuit.layout.final_index_layout()]
                if compiled_art.compiled_circuit.layout is not None
                else list(compiled_art.initial_layout)
            )
            circuit_hash = compute_circuit_sha256(compiled_art.compiled_circuit)
            compiled_circuits.append(compiled_art.compiled_circuit)
            circuit_records.append(
                {
                    "pub_index": len(circuit_records),
                    "circuit_id": f"{enc.name}_p{p_depth}",
                    "encoding_name": enc.name,
                    "depth_p": p_depth,
                    "parameters": p_rec,
                    "ideal_statevector_reference": {
                        "expected_cost": float(sv_ref.expected_objective),
                        "optimality_gap": float(sv_ref.expected_objective_gap),
                        "optimal_probability": float(sv_ref.optimal_assignment_probability),
                        "runner_up_probability": float(
                            sv_ref.feasible_distribution[ex_ref.second_best_labels]
                        ),
                        "feasible_probability": float(sv_ref.feasible_probability),
                        "invalid_probability": float(sv_ref.invalid_probability),
                    },
                    "physical_qubits": list(compiled_art.physical_qubits),
                    "initial_layout": list(compiled_art.initial_layout),
                    "final_layout": final_layout,
                    "clbit_to_physical_qubit": {
                        str(k): v for k, v in sorted(compiled_art.clbit_to_physical_qubit.items())
                    },
                    "compiled_width": compiled_art.compiled_width,
                    "active_physical_qubits": len(compiled_art.physical_qubits),
                    "transpiled_depth": compiled_art.transpiled_depth,
                    "one_qubit_gate_count": compiled_art.one_qubit_gate_count,
                    "two_qubit_gate_count": compiled_art.two_qubit_gate_count,
                    "cz_count": compiled_art.cz_count,
                    "swap_count": compiled_art.swap_count,
                    "decomposed_gate_counts": compiled_art.decomposed_gate_counts,
                    "estimated_duration_seconds": duration_s,
                    "calibration_audit": compiled_art.calibration_audit,
                    "noiseless_equivalence_gate": eq_gate,
                    "compiled_circuit_sha256": circuit_hash,
                }
            )

    utc_stamp = _compact_utc_stamp(snapshot["retrieval_timestamp_utc"])
    qpy_rel = f"results/cp10_compiled_circuits_{utc_stamp}_{output_tag}.qpy"
    qpy_path = root / qpy_rel
    qpy_path.parent.mkdir(parents=True, exist_ok=True)
    with qpy_path.open("wb") as f_qpy:
        qpy.dump(compiled_circuits, f_qpy)
    qpy_file_sha256 = hashlib.sha256(qpy_path.read_bytes()).hexdigest()

    preflight_rel = f"results/cp10_qpu_preflight_{utc_stamp}_{output_tag}.json"
    shots = int(prev_manifest["submission_plan"]["shots_per_circuit"])

    manifest: dict[str, Any] = {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "preflight_created_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_manifest_file": preflight_rel,
        "supersedes_manifest": {
            "superseded_manifest_file": prev_manifest.get(
                "preflight_manifest_file", str(previous_manifest_path)
            ),
            "superseded_manifest_sha256": prev_manifest["manifest_sha256"],
            "superseded_snapshot_file": prev_manifest["calibration_snapshot"]["snapshot_file"],
            "superseded_snapshot_sha256": prev_manifest["calibration_snapshot"]["snapshot_sha256"],
            "superseded_calibration_last_update_utc": prev_manifest["calibration_snapshot"][
                "calibration_last_update_utc"
            ],
            "reason": (
                f"CP-10.3 layout calibration audit selected {list(ordered_layout)} over "
                f"{list(prev_manifest['physical_layout']['ordered_10q_prefix'])} on the same "
                f"{snapshot['calibration_last_update_utc']} calibration snapshot."
            ),
        },
        "software_versions": collect_software_versions(),
        "backend": dict(prev_manifest["backend"]),
        "calibration_snapshot": dict(prev_manifest["calibration_snapshot"]),
        "usage_budget": dict(prev_manifest["usage_budget"]),
        "problem": dict(prev_manifest["problem"]),
        "cp07_parameter_verification": param_verification,
        "physical_layout": {
            "selection_decision": "updated_via_cp10_3_calibration_audit",
            "ordered_10q_prefix": list(ordered_layout),
            "encoding_initial_layouts": {
                "one_hot": list(ordered_layout[:10]),
                "domain_wall": list(ordered_layout[:8]),
                "binary_grover": list(ordered_layout[:6]),
            },
            "layout_audit": dict(layout_audit_summary),
        },
        "transpiler_settings": {
            "optimization_level": 1,
            "seed_transpiler": 42,
            "native_basis_gates": list(snapshot["native_basis_gates"]),
            "target_source": "reconstructed_cp10_2_snapshot_target",
        },
        "submission_plan": {
            "sampler_api": "qiskit_ibm_runtime.SamplerV2(mode=backend)",
            "execution_mode": "job_mode",
            "session_used": False,
            "num_circuits": len(circuit_records),
            "shots_per_circuit": shots,
            "total_shots": len(circuit_records) * shots,
            "sampler_options": build_sampler_v2_options(shots=shots),
            "compiled_qpy_file": qpy_rel,
            "compiled_qpy_sha256": qpy_file_sha256,
            "pub_order": [rec["circuit_id"] for rec in circuit_records],
            "submitted": False,
        },
        "circuits": circuit_records,
    }
    manifest["manifest_sha256"] = compute_preflight_manifest_sha256(manifest)
    _assert_sanitized_text(manifest)

    out_path = root / preflight_rel
    out_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest, compiled_circuits
