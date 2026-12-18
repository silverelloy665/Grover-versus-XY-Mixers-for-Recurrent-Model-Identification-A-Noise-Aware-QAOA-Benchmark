"""CP-09 noisy QAOA transpilation, validation gate, and finite-shot benchmarking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import itertools
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile
from qiskit.providers import BackendV2
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from scipy.stats import t as student_t

from qaoa_model_selection.circuits.qaoa import QAOACircuitArtifact
from qaoa_model_selection.encodings.base import (
    BaseDiscreteEncoding,
    qiskit_index_to_codeword,
    split_joint_qiskit_index,
)
from qaoa_model_selection.optimisation.objective import evaluate_objective
from qaoa_model_selection.simulation.noise_model import audit_transpiled_gate_calibration
from qaoa_model_selection.simulation.statevector import IdealQAOASimulationResult

DEFAULT_SEED_SCHEDULE: tuple[int, ...] = tuple(1000 + i for i in range(10))


@dataclass(frozen=True)
class TranspiledQAOAArtifact:
    """Compiled QAOA circuit with layout, resource counts, and calibration audit."""

    encoding_name: str
    depth_p: int
    logical_circuit: QuantumCircuit
    compiled_circuit: QuantumCircuit
    physical_qubits: tuple[int, ...]
    initial_layout: tuple[int, ...]
    clbit_to_physical_qubit: dict[int, int]
    transpiler_options: dict[str, Any]
    compiled_width: int
    transpiled_depth: int
    one_qubit_gate_count: int
    two_qubit_gate_count: int
    cz_count: int
    swap_count: int
    decomposed_gate_counts: dict[str, int]
    two_qubit_edge_counts: dict[str, int]
    calibration_audit: dict[str, Any]

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of transpiled circuit resources."""
        return {
            "encoding_name": self.encoding_name,
            "depth_p": self.depth_p,
            "physical_qubits": list(self.physical_qubits),
            "initial_layout": list(self.initial_layout),
            "clbit_to_physical_qubit": {
                str(k): v for k, v in sorted(self.clbit_to_physical_qubit.items())
            },
            "transpiler_options": dict(self.transpiler_options),
            "compiled_width": self.compiled_width,
            "transpiled_depth": self.transpiled_depth,
            "one_qubit_gate_count": self.one_qubit_gate_count,
            "two_qubit_gate_count": self.two_qubit_gate_count,
            "cz_count": self.cz_count,
            "swap_count": self.swap_count,
            "decomposed_gate_counts": dict(self.decomposed_gate_counts),
            "two_qubit_edge_counts": dict(self.two_qubit_edge_counts),
            "calibration_audit": dict(self.calibration_audit),
        }


def compile_qaoa_circuit_for_backend(
    artifact: QAOACircuitArtifact,
    backend: BackendV2,
    physical_qubits_prefix: Sequence[int],
    snapshot: Mapping[str, Any],
    *,
    optimization_level: int = 1,
    seed_transpiler: int = 42,
) -> TranspiledQAOAArtifact:
    """Attach terminal measurements and compile ``artifact.circuit`` once onto ``backend``."""
    n_logical = int(artifact.circuit.num_qubits)
    if len(physical_qubits_prefix) < n_logical:
        raise ValueError(
            f"physical_qubits_prefix length ({len(physical_qubits_prefix)}) is smaller than "
            f"circuit num_qubits ({n_logical})."
        )

    initial_layout = tuple(int(q) for q in physical_qubits_prefix[:n_logical])
    measured_logical = artifact.circuit.copy()
    measured_logical.measure_all()

    routing_swaps = 0

    def _capture_routing_swaps(**kwargs: Any) -> None:
        nonlocal routing_swaps
        pass_obj = kwargs.get("pass_")
        dag = kwargs.get("dag")
        if pass_obj is not None and dag is not None and pass_obj.name() == "SabreSwap":
            routing_swaps = int(dag.count_ops().get("swap", 0))

    compiled = transpile(
        measured_logical,
        backend=backend,
        initial_layout=list(initial_layout),
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        callback=_capture_routing_swaps,
    )

    clbit_to_phys: dict[int, int] = {}
    one_q_count = 0
    two_q_count = 0
    two_q_edges: dict[str, int] = {}
    for inst in compiled.data:
        op_name = str(inst.operation.name)
        if op_name in {"barrier"}:
            continue
        if op_name == "measure":
            q_idx = compiled.find_bit(inst.qubits[0]).index
            c_idx = compiled.find_bit(inst.clbits[0]).index
            clbit_to_phys[c_idx] = q_idx
            continue
        if len(inst.qubits) == 1:
            one_q_count += 1
        elif len(inst.qubits) == 2:
            two_q_count += 1
            q_a = compiled.find_bit(inst.qubits[0]).index
            q_b = compiled.find_bit(inst.qubits[1]).index
            edge_key = f"{min(q_a, q_b)}-{max(q_a, q_b)}"
            two_q_edges[edge_key] = two_q_edges.get(edge_key, 0) + 1

    if len(clbit_to_phys) != n_logical:
        raise RuntimeError(
            f"Expected {n_logical} measurement mappings in compiled circuit, found {len(clbit_to_phys)}."
        )

    op_counts = {str(k): int(v) for k, v in sorted(compiled.count_ops().items())}
    cal_audit = audit_transpiled_gate_calibration(compiled, snapshot)
    transpiler_options = {
        "optimization_level": optimization_level,
        "seed_transpiler": seed_transpiler,
        "initial_layout": list(initial_layout),
        "basis_gates": list(snapshot["native_basis_gates"]),
        "backend_name": str(snapshot["backend_name"]),
        "snapshot_sha256": str(snapshot["snapshot_sha256"]),
    }

    return TranspiledQAOAArtifact(
        encoding_name=artifact.encoding.name,
        depth_p=artifact.depth_p,
        logical_circuit=measured_logical,
        compiled_circuit=compiled,
        physical_qubits=initial_layout,
        initial_layout=initial_layout,
        clbit_to_physical_qubit=clbit_to_phys,
        transpiler_options=transpiler_options,
        compiled_width=int(compiled.num_qubits),
        transpiled_depth=int(compiled.depth()),
        one_qubit_gate_count=one_q_count,
        two_qubit_gate_count=two_q_count,
        cz_count=int(op_counts.get("cz", 0)),
        swap_count=routing_swaps,
        decomposed_gate_counts=op_counts,
        two_qubit_edge_counts=dict(sorted(two_q_edges.items())),
        calibration_audit=cal_audit,
    )


def extract_compiled_noiseless_probabilities(
    compiled_artifact: TranspiledQAOAArtifact,
    encoding: BaseDiscreteEncoding,
    num_windows: int,
) -> tuple[dict[tuple[str, ...], float], float, float]:
    """Compute exact noiseless probabilities directly from the transpiled unitary.

    Maps active physical wires into a compact ``K``-qubit ``Statevector`` circuit
    and decodes outcomes through ``compiled_artifact.clbit_to_physical_qubit`` so
    routing SWAPs and physical measurement layouts are verified without shot noise.
    """
    compiled = compiled_artifact.compiled_circuit
    active_wires = sorted(
        {
            compiled.find_bit(q).index
            for inst in compiled.data
            if inst.operation.name != "barrier"
            for q in inst.qubits
        }
    )
    wire_map = {phys_q: idx for idx, phys_q in enumerate(active_wires)}

    compact = QuantumCircuit(len(active_wires))
    for inst in compiled.data:
        op_name = inst.operation.name
        if op_name in {"barrier", "measure"}:
            continue
        remapped_qubits = [wire_map[compiled.find_bit(q).index] for q in inst.qubits]
        compact.append(inst.operation, remapped_qubits)

    sv = Statevector.from_instruction(compact)
    compact_probs = np.abs(sv.data) ** 2

    n_logical = compiled.num_clbits
    clbit_to_compact = [
        wire_map[compiled_artifact.clbit_to_physical_qubit[c_idx]]
        for c_idx in range(n_logical)
    ]

    # Map each 2^len(active_wires) basis outcome to its measured n_logical classical index.
    logical_probs = np.zeros(1 << n_logical, dtype=np.float64)
    for b_idx in range(compact_probs.size):
        p_val = float(compact_probs[b_idx])
        if p_val == 0.0:
            continue
        meas_idx = 0
        for c_idx, comp_q in enumerate(clbit_to_compact):
            if (b_idx >> comp_q) & 1:
                meas_idx |= 1 << c_idx
        logical_probs[meas_idx] += p_val

    width = encoding.qubits_per_window
    feasible_probs: dict[tuple[str, ...], float] = {}
    feasible_indices: set[int] = set()
    for combo in itertools.product(range(encoding.num_models), repeat=num_windows):
        seq_labels = tuple(encoding.candidate_labels[idx] for idx in combo)
        codewords = encoding.encode_sequence(seq_labels)
        joint_idx = 0
        for win_idx, cw in enumerate(codewords):
            joint_idx |= int(cw, 2) << (win_idx * width)
        feasible_indices.add(joint_idx)
        feasible_probs[seq_labels] = float(logical_probs[joint_idx])

    feasible_total = float(sum(feasible_probs.values()))
    invalid_total = float(
        sum(float(logical_probs[i]) for i in range(logical_probs.size) if i not in feasible_indices)
    )
    return feasible_probs, feasible_total, invalid_total


def validate_compiled_circuit_equivalence(
    compiled_artifact: TranspiledQAOAArtifact,
    encoding: BaseDiscreteEncoding,
    ideal_sv_result: IdealQAOASimulationResult,
    *,
    num_windows: int = 2,
    atol: float = 1e-10,
) -> dict[str, Any]:
    """Verify compiled circuit matches CP-06 ideal statevector distribution before noisy runs."""
    if not compiled_artifact.calibration_audit["all_used_instructions_covered"]:
        raise RuntimeError(
            f"Uncalibrated instructions found in compiled circuit for "
            f"{compiled_artifact.encoding_name} p={compiled_artifact.depth_p}: "
            f"{compiled_artifact.calibration_audit['uncalibrated_instructions']}"
        )

    compiled_probs, feas_total, inv_total = extract_compiled_noiseless_probabilities(
        compiled_artifact, encoding=encoding, num_windows=num_windows
    )

    max_prob_diff = 0.0
    for seq_labels, p_ideal in ideal_sv_result.feasible_distribution.items():
        diff = abs(compiled_probs[seq_labels] - p_ideal)
        if diff > max_prob_diff:
            max_prob_diff = diff

    if abs(feas_total - ideal_sv_result.feasible_probability) > atol or inv_total > atol:
        raise RuntimeError(
            f"Compiled circuit leakage detected for {compiled_artifact.encoding_name} "
            f"p={compiled_artifact.depth_p}: feasible={feas_total}, invalid={inv_total}."
        )
    if max_prob_diff > atol:
        raise RuntimeError(
            f"Compiled circuit distribution mismatch for {compiled_artifact.encoding_name} "
            f"p={compiled_artifact.depth_p}: max_prob_diff={max_prob_diff:.3e} > atol={atol:.3e}."
        )

    return {
        "passed": True,
        "max_feasible_probability_diff": float(max_prob_diff),
        "compiled_feasible_probability": float(feas_total),
        "compiled_invalid_probability": float(inv_total),
        "tolerance": float(atol),
    }


def decode_bitstring_to_labels(
    bitstring: str,
    encoding: BaseDiscreteEncoding,
    num_windows: int,
) -> tuple[str, ...] | None:
    """Decode a Qiskit measurement bitstring to model labels, or ``None`` if invalid.

    ``measure_all()`` records logical qubit ``k`` in bit ``k`` (LSB = rightmost bit
    of ``bitstring``). Splitting ``int(clean, 2)`` via ``split_joint_qiskit_index``
    produces ordered per-window MSB-first codewords consistent with CP-03.
    """
    clean = bitstring.replace(" ", "")
    expected_bits = num_windows * encoding.qubits_per_window
    if len(clean) != expected_bits:
        raise ValueError(
            f"Expected {expected_bits}-bit measurement string, got {bitstring!r} (length {len(clean)})."
        )
    joint_idx = int(clean, 2)
    per_window_ints = split_joint_qiskit_index(
        joint_idx, num_windows=num_windows, qubits_per_window=encoding.qubits_per_window
    )
    codewords = tuple(
        qiskit_index_to_codeword(w_idx, encoding.qubits_per_window)
        for w_idx in per_window_ints
    )
    try:
        return encoding.decode_sequence(codewords)
    except ValueError:
        return None


def evaluate_counts_metrics(
    counts: Mapping[str, int],
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    ideal_feasible_distribution: Mapping[tuple[str, ...], float],
    optimal_labels: tuple[str, ...],
    runner_up_labels: tuple[str, ...],
    classical_min_cost: float,
) -> dict[str, Any]:
    """Compute feasibility, conditional objective, and TVD metrics from shot counts."""
    total_shots = int(sum(counts.values()))
    if total_shots <= 0:
        raise ValueError(f"Shot counts must sum to a positive integer, got {total_shots}.")

    num_windows = len(optimal_labels)
    feasible_counts: dict[tuple[str, ...], int] = {
        seq: 0 for seq in ideal_feasible_distribution.keys()
    }
    invalid_shots = 0

    for bitstring, count in counts.items():
        if count <= 0:
            continue
        decoded = decode_bitstring_to_labels(str(bitstring), encoding, num_windows=num_windows)
        if decoded is None:
            invalid_shots += int(count)
        else:
            feasible_counts[decoded] = feasible_counts.get(decoded, 0) + int(count)

    feasible_shots = total_shots - invalid_shots
    feasible_prob = float(feasible_shots) / float(total_shots)
    invalid_prob = float(invalid_shots) / float(total_shots)

    emp_uncond = {
        seq: float(cnt) / float(total_shots) for seq, cnt in feasible_counts.items()
    }
    optimal_prob = emp_uncond[optimal_labels]
    runner_up_prob = emp_uncond[runner_up_labels]

    label_to_idx = {lbl: idx for idx, lbl in enumerate(encoding.candidate_labels)}
    if feasible_shots > 0:
        cond_probs = {
            seq: float(cnt) / float(feasible_shots) for seq, cnt in feasible_counts.items()
        }
        cond_expected_cost = 0.0
        for seq, p_cond in cond_probs.items():
            if p_cond == 0.0:
                continue
            assignment = tuple(label_to_idx[lbl] for lbl in seq)
            cost_val = evaluate_objective(
                cost_matrix,
                assignment=assignment,
                switching_penalty=switching_penalty,
                candidate_labels=encoding.candidate_labels,
            ).total_cost
            cond_expected_cost += p_cond * cost_val
        cond_opt_gap = cond_expected_cost - classical_min_cost
    else:
        cond_probs = {seq: 0.0 for seq in feasible_counts}
        cond_expected_cost = float("nan")
        cond_opt_gap = float("nan")

    # Full-outcome TVD between exact ideal statevector (invalid mass = 0) and empirical distribution.
    tvd_full_vs_sv = 0.5 * (
        sum(abs(ideal_feasible_distribution[seq] - emp_uncond[seq]) for seq in feasible_counts)
        + invalid_prob
    )
    tvd_cond_vs_sv = (
        0.5 * sum(abs(ideal_feasible_distribution[seq] - cond_probs[seq]) for seq in feasible_counts)
        if feasible_shots > 0
        else 1.0
    )

    return {
        "total_shots": total_shots,
        "feasible_shots": feasible_shots,
        "invalid_shots": invalid_shots,
        "feasible_probability": feasible_prob,
        "invalid_probability": invalid_prob,
        "optimal_probability": optimal_prob,
        "runner_up_probability": runner_up_prob,
        "conditional_expected_cost": float(cond_expected_cost),
        "conditional_optimality_gap": float(cond_opt_gap),
        "tvd_full_vs_ideal_statevector": float(tvd_full_vs_sv),
        "tvd_conditional_feasible_vs_ideal_statevector": float(tvd_cond_vs_sv),
        "empirical_unconditional_probabilities": {
            "|".join(k): v for k, v in sorted(emp_uncond.items())
        },
        "empirical_conditional_probabilities": {
            "|".join(k): v for k, v in sorted(cond_probs.items())
        },
    }


def _aggregate_metric(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)
    if n == 0:
        return {
            "n_valid": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "sem": float("nan"),
            "ci95_halfwidth": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    mean_val = float(np.mean(finite))
    median_val = float(np.median(finite))
    std_val = float(np.std(finite, ddof=1)) if n > 1 else 0.0
    sem_val = std_val / math.sqrt(n) if n > 1 else 0.0
    if n > 1:
        t_crit = float(student_t.ppf(0.975, df=n - 1))
        hw = t_crit * sem_val
    else:
        hw = 0.0
    return {
        "n_valid": n,
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "sem": sem_val,
        "ci95_halfwidth": hw,
        "ci95_low": mean_val - hw,
        "ci95_high": mean_val + hw,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def run_finite_shot_repetitions(
    compiled_artifact: TranspiledQAOAArtifact,
    simulator: AerSimulator,
    *,
    condition: str,
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    ideal_sv_result: IdealQAOASimulationResult,
    optimal_labels: tuple[str, ...],
    runner_up_labels: tuple[str, ...],
    shots: int = 8192,
    seed_schedule: Sequence[int] = DEFAULT_SEED_SCHEDULE,
) -> dict[str, Any]:
    """Run independent finite-shot repetitions of a compiled QAOA circuit."""
    if not seed_schedule:
        raise ValueError("seed_schedule must be non-empty.")
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")

    repetition_records: list[dict[str, Any]] = []
    aer_metadata_sample: dict[str, Any] = {}

    for rep_idx, seed in enumerate(seed_schedule):
        job = simulator.run(
            compiled_artifact.compiled_circuit,
            shots=shots,
            seed_simulator=int(seed),
        )
        result = job.result()
        counts = {str(k): int(v) for k, v in sorted(result.get_counts().items())}
        md = dict(result.results[0].metadata)
        if rep_idx == 0:
            aer_metadata_sample = {
                "declared_circuit_width": compiled_artifact.compiled_width,
                "active_simulated_qubits": int(md.get("num_qubits", compiled_artifact.compiled_width)),
                "active_input_qubits": list(md.get("active_input_qubits", [])),
                "remapped_qubits": bool(md.get("remapped_qubits", False)),
                "method": str(md.get("method", "unknown")),
                "noise": str(md.get("noise", "none")),
                "required_memory_mb": md.get("required_memory_mb"),
                "max_memory_mb": md.get("max_memory_mb"),
                "truncate_enabled": bool(md.get("remapped_qubits", False)),
            }

        metrics = evaluate_counts_metrics(
            counts=counts,
            encoding=encoding,
            cost_matrix=cost_matrix,
            switching_penalty=switching_penalty,
            ideal_feasible_distribution=ideal_sv_result.feasible_distribution,
            optimal_labels=optimal_labels,
            runner_up_labels=runner_up_labels,
            classical_min_cost=ideal_sv_result.classical_min_cost,
        )
        repetition_records.append(
            {
                "repetition": rep_idx,
                "seed": int(seed),
                "total_shots": metrics["total_shots"],
                "feasible_shots": metrics["feasible_shots"],
                "invalid_shots": metrics["invalid_shots"],
                "feasible_probability": metrics["feasible_probability"],
                "invalid_probability": metrics["invalid_probability"],
                "optimal_probability": metrics["optimal_probability"],
                "runner_up_probability": metrics["runner_up_probability"],
                "conditional_expected_cost": metrics["conditional_expected_cost"],
                "conditional_optimality_gap": metrics["conditional_optimality_gap"],
                "tvd_full_vs_ideal_statevector": metrics["tvd_full_vs_ideal_statevector"],
                "tvd_conditional_feasible_vs_ideal_statevector": metrics[
                    "tvd_conditional_feasible_vs_ideal_statevector"
                ],
                "empirical_unconditional_probabilities": metrics[
                    "empirical_unconditional_probabilities"
                ],
                "empirical_conditional_probabilities": metrics[
                    "empirical_conditional_probabilities"
                ],
            }
        )

    # Pooled empirical distribution across all repetitions (N_rep * shots total shots).
    total_pooled_shots = sum(r["total_shots"] for r in repetition_records)
    pooled_uncond: dict[str, float] = {}
    all_keys = repetition_records[0]["empirical_unconditional_probabilities"].keys()
    for key in all_keys:
        pooled_uncond[key] = sum(
            r["empirical_unconditional_probabilities"][key] * r["total_shots"]
            for r in repetition_records
        ) / float(total_pooled_shots)
    pooled_invalid_prob = sum(r["invalid_shots"] for r in repetition_records) / float(
        total_pooled_shots
    )

    aggregates = {
        "feasible_probability": _aggregate_metric(
            [r["feasible_probability"] for r in repetition_records]
        ),
        "invalid_probability": _aggregate_metric(
            [r["invalid_probability"] for r in repetition_records]
        ),
        "optimal_probability": _aggregate_metric(
            [r["optimal_probability"] for r in repetition_records]
        ),
        "runner_up_probability": _aggregate_metric(
            [r["runner_up_probability"] for r in repetition_records]
        ),
        "conditional_expected_cost": _aggregate_metric(
            [r["conditional_expected_cost"] for r in repetition_records]
        ),
        "conditional_optimality_gap": _aggregate_metric(
            [r["conditional_optimality_gap"] for r in repetition_records]
        ),
        "tvd_full_vs_ideal_statevector": _aggregate_metric(
            [r["tvd_full_vs_ideal_statevector"] for r in repetition_records]
        ),
        "tvd_conditional_feasible_vs_ideal_statevector": _aggregate_metric(
            [r["tvd_conditional_feasible_vs_ideal_statevector"] for r in repetition_records]
        ),
    }

    return {
        "condition": condition,
        "encoding_name": compiled_artifact.encoding_name,
        "depth_p": compiled_artifact.depth_p,
        "shots_per_repetition": int(shots),
        "num_repetitions": len(repetition_records),
        "total_shots_all_repetitions": int(total_pooled_shots),
        "seed_schedule": [int(s) for s in seed_schedule],
        "aer_execution_metadata": aer_metadata_sample,
        "pooled_unconditional_probabilities": pooled_uncond,
        "pooled_invalid_probability": float(pooled_invalid_prob),
        "aggregates": aggregates,
        "repetitions": repetition_records,
    }


def compute_ideal_vs_noisy_paired_comparison(
    ideal_run: Mapping[str, Any],
    noisy_run: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare ideal finite-shot and noisy finite-shot distributions & metrics."""
    p_ideal = ideal_run["pooled_unconditional_probabilities"]
    p_noisy = noisy_run["pooled_unconditional_probabilities"]
    inv_ideal = float(ideal_run["pooled_invalid_probability"])
    inv_noisy = float(noisy_run["pooled_invalid_probability"])

    tvd_pooled = 0.5 * (
        sum(abs(p_ideal[k] - p_noisy[k]) for k in p_ideal)
        + abs(inv_ideal - inv_noisy)
    )

    per_seed_tvds: list[float] = []
    for r_id, r_no in zip(ideal_run["repetitions"], noisy_run["repetitions"]):
        u_id = r_id["empirical_unconditional_probabilities"]
        u_no = r_no["empirical_unconditional_probabilities"]
        tvd_rep = 0.5 * (
            sum(abs(u_id[k] - u_no[k]) for k in u_id)
            + abs(r_id["invalid_probability"] - r_no["invalid_probability"])
        )
        per_seed_tvds.append(tvd_rep)

    ideal_opt = ideal_run["aggregates"]["optimal_probability"]["mean"]
    noisy_opt = noisy_run["aggregates"]["optimal_probability"]["mean"]
    ideal_cost = ideal_run["aggregates"]["conditional_expected_cost"]["mean"]
    noisy_cost = noisy_run["aggregates"]["conditional_expected_cost"]["mean"]

    return {
        "tvd_pooled_noisy_vs_ideal_finite_shot": float(tvd_pooled),
        "tvd_per_repetition_noisy_vs_ideal_finite_shot": _aggregate_metric(per_seed_tvds),
        "optimal_probability_shift_noisy_minus_ideal": float(noisy_opt - ideal_opt),
        "conditional_expected_cost_shift_noisy_minus_ideal": float(noisy_cost - ideal_cost),
    }
