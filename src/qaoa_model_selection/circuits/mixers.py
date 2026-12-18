"""Constraint-preserving QAOA mixers and reference Hamiltonians."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
import qiskit
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import RXGate, XXPlusYYGate
from scipy.linalg import expm

from qaoa_model_selection.circuits.preparation import (
    PreparationCircuitArtifact,
    build_initial_state_circuit,
    build_single_window_preparation_gate,
)
from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.encodings.binary_grover import BinaryGroverEncoding
from qaoa_model_selection.encodings.domain_wall import DomainWallEncoding
from qaoa_model_selection.encodings.one_hot import OneHotEncoding


@dataclass(frozen=True, slots=True)
class MixerArtifact:
    """Unitary constraint-preserving QAOA mixer circuit bundle.

    Attributes:
        encoding: Discrete encoding specification.
        circuit: Measurement-free, reset-free unitary Qiskit mixer circuit.
        beta: Mixer rotation angle ``beta``.
        num_windows: Number of observation windows ``L``.
        trotter_steps: Product-formula repetition count (``1`` for the rank-one Grover-style mixer).
        method: Mixer construction identifier.
        interaction_structure: Human-readable summary of qubit connectivity/gates.
    """

    encoding: BaseDiscreteEncoding
    circuit: QuantumCircuit
    beta: float
    num_windows: int
    trotter_steps: int
    method: str
    interaction_structure: str


@dataclass(frozen=True, slots=True)
class StageResourceMetrics:
    """Logical and fixed-basis decomposed metrics for a circuit stage.

    Attributes:
        stage_name: ``"preparation"``, ``"mixer"``, or ``"preparation_plus_mixer"``.
        encoding_name: Name of the encoding.
        num_windows: Number of observation windows ``L``.
        logical_qubits: Total logical qubit count.
        interaction_structure: Summary of circuit interaction pattern.
        abstract_depth: Circuit depth before fixed-basis decomposition.
        abstract_gate_count: Total instruction count before decomposition.
        abstract_gate_counts: Instruction counts before decomposition.
        abstract_multi_controlled_count: Multi-controlled gates before decomposition.
        decomposed_basis: Fixed universal basis tuple used for unrolling.
        optimization_level: Transpiler optimization level (``0`` = pure unroll).
        decomposed_depth: Circuit depth after fixed-basis decomposition.
        decomposed_u_count: Number of single-qubit ``u`` gates after decomposition.
        decomposed_cnot_count: Number of ``cx`` gates after decomposition.
        other_two_qubit_gate_count: Non-``cx`` two-qubit gates after decomposition.
        decomposed_multi_controlled_count: Multi-controlled gates remaining after decomposition.
        decomposed_gate_counts: Full gate counts after decomposition.
        qiskit_version: Installed Qiskit version string.
    """

    stage_name: str
    encoding_name: str
    num_windows: int
    logical_qubits: int
    interaction_structure: str
    abstract_depth: int
    abstract_gate_count: int
    abstract_gate_counts: dict[str, int]
    abstract_multi_controlled_count: int
    decomposed_basis: tuple[str, ...]
    optimization_level: int
    decomposed_depth: int
    decomposed_u_count: int
    decomposed_cnot_count: int
    other_two_qubit_gate_count: int
    decomposed_multi_controlled_count: int
    decomposed_gate_counts: dict[str, int]
    qiskit_version: str


def _validate_mixer_params(
    beta: float,
    num_windows: int,
    trotter_steps: int,
) -> float:
    """Validate common mixer parameters."""
    beta_val = float(beta)
    if not math.isfinite(beta_val):
        raise ValueError(f"beta must be finite, got {beta!r}.")
    if num_windows < 1:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}.")
    if trotter_steps < 1:
        raise ValueError(f"trotter_steps must be >= 1, got {trotter_steps}.")
    return beta_val


def _allocate_window_circuit(
    encoding: BaseDiscreteEncoding,
    num_windows: int,
    name: str,
) -> tuple[list[QuantumRegister], QuantumCircuit]:
    """Allocate independent per-window registers matching CP-03/CP-04 naming."""
    registers = [
        QuantumRegister(encoding.qubits_per_window, name=f"w{idx}")
        for idx in range(num_windows)
    ]
    return registers, QuantumCircuit(*registers, name=name)


def path_graph_hamiltonian_matrix(num_models: int = 5) -> NDArray[np.float64]:
    """Return the exact ``M x M`` path-graph Hamiltonian matrix on feasible states.

    Used as the exact reference generator for both the one-hot XY path mixer
    ``(1/2) sum_j (X_j X_{j+1} + Y_j Y_{j+1})`` restricted to Hamming-weight 1
    and the domain-wall path Hamiltonian ``sum_j (|w_j><w_{j+1}| + |w_{j+1}><w_j|)``.
    """
    if num_models < 2:
        raise ValueError(f"num_models must be >= 2, got {num_models}.")
    off_diag = np.ones(num_models - 1, dtype=np.float64)
    return np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)


def binary_grover_hamiltonian_matrix(
    encoding: BinaryGroverEncoding,
) -> NDArray[np.complex128]:
    """Return the exact rank-one projector ``H_M^B = |s_M><s_M|`` on ``2^n`` space."""
    s_vec = encoding.uniform_feasible_amplitudes()
    return np.outer(s_vec, s_vec.conj())


def exact_hamiltonian_evolution(
    hamiltonian: NDArray[np.floating] | NDArray[np.complexfloating],
    beta: float,
) -> NDArray[np.complex128]:
    """Compute the exact matrix exponential ``exp(-i * beta * H)``."""
    return np.asarray(expm(-1j * float(beta) * np.asarray(hamiltonian)), dtype=np.complex128)


def build_one_hot_xy_mixer(
    encoding: OneHotEncoding,
    beta: float,
    num_windows: int = 2,
    trotter_steps: int = 1,
) -> MixerArtifact:
    """Build the one-hot XY path mixer using an even-odd product formula.

    Implements a first-order Lie-Trotter approximation to ``exp(-i * beta * H_M^OH)``
    where ``H_M^OH = (1/2) sum_{j=1}^{M-1} (X_j X_{j+1} + Y_j Y_{j+1})``.
    In Qiskit, ``XXPlusYYGate(theta)`` implements ``exp(-i * (theta / 4) * (XX + YY))``
    = ``exp(-i * (theta / 2) * H_edge)``, so passing ``theta = 2 * step_beta``
    yields ``exp(-i * step_beta * H_edge)``.

    Edge schedule per Trotter step (1-based logical indices):
        - Even edges: ``(1, 2), (3, 4), ...``
        - Odd edges: ``(2, 3), (4, 5), ...``
    """
    beta_val = _validate_mixer_params(beta, num_windows, trotter_steps)
    registers, circuit = _allocate_window_circuit(
        encoding, num_windows, name=f"mixer_{encoding.name}"
    )

    n = encoding.qubits_per_window
    if beta_val != 0.0 and n >= 2:
        step_angle = 2.0 * (beta_val / trotter_steps)
        even_edges = [(j, j + 1) for j in range(0, n - 1, 2)]
        odd_edges = [(j, j + 1) for j in range(1, n - 1, 2)]
        for reg in registers:
            for _ in range(trotter_steps):
                for left_j, right_j in even_edges:
                    circuit.append(
                        XXPlusYYGate(step_angle),
                        [reg[n - 1 - left_j], reg[n - 1 - right_j]],
                    )
                for left_j, right_j in odd_edges:
                    circuit.append(
                        XXPlusYYGate(step_angle),
                        [reg[n - 1 - left_j], reg[n - 1 - right_j]],
                    )

    return MixerArtifact(
        encoding=encoding,
        circuit=circuit,
        beta=beta_val,
        num_windows=num_windows,
        trotter_steps=trotter_steps,
        method="xy_path_even_odd_product_formula",
        interaction_structure="Nearest-neighbor XX+YY path (even-odd edges) per window",
    )


def apply_domain_wall_transition(
    circuit: QuantumCircuit,
    reg: QuantumRegister,
    transition_idx: int,
    beta: float,
) -> None:
    """Append a single domain-wall conditional bit-flip rotation ``|w_j><w_{j+1}| + h.c.``.

    Implements ``exp(-i * beta * (|w_j><w_{j+1}| + |w_{j+1}><w_j|))`` using
    ``RX(2 * beta)`` controlled on adjacent bits so invalid domain-wall states
    are never entered from any valid state:
        - ``j = 0``: flip ``q_1`` conditioned on ``q_2 = 0`` (X-conjugated ``crx``).
        - ``0 < j < n - 1``: flip ``q_{j+1}`` conditioned on ``q_j = 1, q_{j+2} = 0``.
        - ``j = n - 1``: flip ``q_n`` conditioned on ``q_{n-1} = 1`` (``crx``).

    Logical bit ``q_{j+1}`` (0-based ``j`` from left) sits on wire ``reg[n - 1 - j]``.
    """
    n = len(reg)
    if transition_idx < 0 or transition_idx >= n:
        raise ValueError(
            f"transition_idx must lie in [0, {n - 1}], got {transition_idx}."
        )
    if beta == 0.0:
        return

    angle = 2.0 * float(beta)
    target = reg[n - 1 - transition_idx]

    if n == 1:
        circuit.rx(angle, target)
        return

    if transition_idx == 0:
        zero_ctrl = reg[n - 2]
        circuit.x(zero_ctrl)
        circuit.crx(angle, zero_ctrl, target)
        circuit.x(zero_ctrl)
    elif transition_idx == n - 1:
        one_ctrl = reg[1]
        circuit.crx(angle, one_ctrl, target)
    else:
        one_ctrl = reg[n - transition_idx]  # logical bit j-1
        zero_ctrl = reg[n - 2 - transition_idx]  # logical bit j+1
        circuit.x(zero_ctrl)
        circuit.append(
            RXGate(angle).control(2, annotated=False),
            [one_ctrl, zero_ctrl, target],
        )
        circuit.x(zero_ctrl)


def build_domain_wall_mixer(
    encoding: DomainWallEncoding,
    beta: float,
    num_windows: int = 2,
    trotter_steps: int = 1,
) -> MixerArtifact:
    """Build the domain-wall path mixer as a first-order product-formula approximation.

    Uses an even-odd product formula over the ``n = M - 1`` domain-wall
    transitions (even transitions ``0, 2, ...`` followed by odd ``1, 3, ...``)
    to approximate ``exp(-i * beta * H_M^DW)`` while preserving the monotonic
    ``q_1 >= q_2 >= ... >= q_n`` subspace without leakage.
    """
    beta_val = _validate_mixer_params(beta, num_windows, trotter_steps)
    registers, circuit = _allocate_window_circuit(
        encoding, num_windows, name=f"mixer_{encoding.name}"
    )

    n = encoding.qubits_per_window
    if beta_val != 0.0:
        step_beta = beta_val / trotter_steps
        even_transitions = list(range(0, n, 2))
        odd_transitions = list(range(1, n, 2))
        for reg in registers:
            for _ in range(trotter_steps):
                for trans_idx in even_transitions:
                    apply_domain_wall_transition(circuit, reg, trans_idx, step_beta)
                for trans_idx in odd_transitions:
                    apply_domain_wall_transition(circuit, reg, trans_idx, step_beta)

    return MixerArtifact(
        encoding=encoding,
        circuit=circuit,
        beta=beta_val,
        num_windows=num_windows,
        trotter_steps=trotter_steps,
        method="domain_wall_conditional_rx_product_formula",
        interaction_structure="1- and 2-controlled RX path transitions (even-odd) per window",
    )


def build_binary_grover_mixer(
    encoding: BinaryGroverEncoding,
    beta: float,
    num_windows: int = 2,
    preparation_artifact: PreparationCircuitArtifact | None = None,
) -> MixerArtifact:
    """Build the rank-one binary Grover-style mixer ``U exp(-i*beta*|000><000|) U^dagger``.

    Reuses the canonical CP-03 preparation unitary ``U`` and its inverse
    ``U^dagger`` where ``U|000> = |s_5>``. Circuit application order (left-to-right):
        1. ``U^dagger``
        2. Phase ``-beta`` conditioned on ``|0...0>`` via X-conjugated ``mcphase``
        3. ``U``
    """
    beta_val = _validate_mixer_params(beta, num_windows, trotter_steps=1)
    registers, circuit = _allocate_window_circuit(
        encoding, num_windows, name=f"mixer_{encoding.name}"
    )

    if preparation_artifact is not None:
        if preparation_artifact.encoding.name != encoding.name:
            raise ValueError("preparation_artifact encoding does not match binary encoding.")
        u_gate = preparation_artifact.single_window_unitary
        u_dg_gate = preparation_artifact.single_window_inverse
    else:
        u_gate, u_dg_gate = build_single_window_preparation_gate(encoding)

    if beta_val != 0.0:
        for reg in registers:
            circuit.append(u_dg_gate, reg[:])
            circuit.x(reg)
            if len(reg) == 1:
                circuit.p(-beta_val, reg[0])
            else:
                circuit.mcp(-beta_val, list(reg[:-1]), reg[-1])
            circuit.x(reg)
            circuit.append(u_gate, reg[:])

    return MixerArtifact(
        encoding=encoding,
        circuit=circuit,
        beta=beta_val,
        num_windows=num_windows,
        trotter_steps=1,
        method="binary_grover_rank_one_projector",
        interaction_structure="Rank-1 projector U * P_0(-beta) * U^dagger per window",
    )


def build_mixer(
    encoding: BaseDiscreteEncoding,
    beta: float,
    num_windows: int = 2,
    trotter_steps: int = 1,
) -> MixerArtifact:
    """Common interface dispatching constraint-preserving mixer construction."""
    if isinstance(encoding, OneHotEncoding):
        return build_one_hot_xy_mixer(
            encoding, beta=beta, num_windows=num_windows, trotter_steps=trotter_steps
        )
    if isinstance(encoding, DomainWallEncoding):
        return build_domain_wall_mixer(
            encoding, beta=beta, num_windows=num_windows, trotter_steps=trotter_steps
        )
    if isinstance(encoding, BinaryGroverEncoding):
        return build_binary_grover_mixer(
            encoding, beta=beta, num_windows=num_windows
        )
    raise TypeError(f"Unsupported encoding type: {type(encoding).__name__}.")


def build_preparation_plus_mixer_circuit(
    encoding: BaseDiscreteEncoding,
    beta: float,
    num_windows: int = 2,
    trotter_steps: int = 1,
) -> tuple[PreparationCircuitArtifact, MixerArtifact, QuantumCircuit]:
    """Compose CP-03 initial-state preparation followed by one mixer layer."""
    prep = build_initial_state_circuit(encoding, num_windows=num_windows)
    if isinstance(encoding, BinaryGroverEncoding):
        mixer = build_binary_grover_mixer(
            encoding,
            beta=beta,
            num_windows=num_windows,
            preparation_artifact=prep,
        )
    else:
        mixer = build_mixer(
            encoding,
            beta=beta,
            num_windows=num_windows,
            trotter_steps=trotter_steps,
        )

    combined = prep.circuit.compose(mixer.circuit)
    combined.name = f"prep_plus_mixer_{encoding.name}_{num_windows}w"
    return prep, mixer, combined


def _count_multi_controlled_gates(counts: dict[str, int]) -> int:
    """Count gates with >= 2 control qubits (e.g. mcphase, ccrx, mcx)."""
    mc_names = ("mcphase", "mcrx", "mcry", "mcrz", "mcx", "ccx", "ccrx", "c3rx", "c3x")
    total = 0
    for name, count in counts.items():
        if name in mc_names or name.startswith("mc") or name.startswith("c2") or name.startswith("c3"):
            total += count
    return total


def measure_stage_resources(
    circuit: QuantumCircuit,
    stage_name: str,
    encoding_name: str,
    num_windows: int,
    interaction_structure: str,
    basis_gates: Sequence[str] = ("u", "cx"),
) -> StageResourceMetrics:
    """Measure abstract and fixed-basis decomposed resources for a circuit stage."""
    abstract_counts = {str(k): int(v) for k, v in circuit.count_ops().items()}
    basis_tuple = tuple(basis_gates)
    decomposed = transpile(
        circuit,
        basis_gates=list(basis_tuple),
        optimization_level=0,
    )
    decomp_counts = {str(k): int(v) for k, v in decomposed.count_ops().items()}

    u_count = decomp_counts.get("u", 0)
    cx_count = decomp_counts.get("cx", 0)
    nonlocal_total = int(decomposed.num_nonlocal_gates())
    other_two_qubit = max(0, nonlocal_total - cx_count)

    return StageResourceMetrics(
        stage_name=stage_name,
        encoding_name=encoding_name,
        num_windows=num_windows,
        logical_qubits=circuit.num_qubits,
        interaction_structure=interaction_structure,
        abstract_depth=int(circuit.depth()),
        abstract_gate_count=int(sum(abstract_counts.values())),
        abstract_gate_counts=abstract_counts,
        abstract_multi_controlled_count=_count_multi_controlled_gates(abstract_counts),
        decomposed_basis=basis_tuple,
        optimization_level=0,
        decomposed_depth=int(decomposed.depth()),
        decomposed_u_count=u_count,
        decomposed_cnot_count=cx_count,
        other_two_qubit_gate_count=other_two_qubit,
        decomposed_multi_controlled_count=_count_multi_controlled_gates(decomp_counts),
        decomposed_gate_counts=decomp_counts,
        qiskit_version=str(qiskit.__version__),
    )
