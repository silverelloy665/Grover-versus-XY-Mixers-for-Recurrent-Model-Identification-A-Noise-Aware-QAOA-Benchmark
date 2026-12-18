"""Unitary initial-state preparation circuits for feasible encoding subspaces."""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import StatePreparation

from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.encodings.binary_grover import BinaryGroverEncoding
from qaoa_model_selection.encodings.domain_wall import DomainWallEncoding
from qaoa_model_selection.encodings.one_hot import OneHotEncoding


@dataclass(frozen=True, slots=True)
class PreparationCircuitArtifact:
    """Reusable unitary initial-state preparation bundle for an encoding.

    Attributes:
        encoding: Discrete encoding specification.
        num_windows: Number of observation windows ``L``.
        single_window_unitary: Single-window preparation gate ``U`` satisfying
            ``U|0...0> = |psi_single>``.
        single_window_inverse: Exact unitary inverse ``U^dagger``.
        circuit: Full ``L``-window unitary preparation circuit acting on
            registers ``w0, w1, ..., w{L-1}``.
        method: State-preparation method identifier.
    """

    encoding: BaseDiscreteEncoding
    num_windows: int
    single_window_unitary: Gate
    single_window_inverse: Gate
    circuit: QuantumCircuit
    method: str = "qiskit.circuit.library.StatePreparation"


@dataclass(frozen=True, slots=True)
class PreparationResourceMetrics:
    """Resource metrics for a preparation circuit prior to hardware transpilation.

    Attributes:
        encoding_name: Name of the encoding.
        num_windows: Number of observation windows ``L``.
        logical_qubits: Total logical qubit count.
        depth_before_transpilation: Depth of the un-decomposed ``StatePreparation`` circuit.
        gate_counts_before_transpilation: Gate counts by instruction name on ``circuit``.
        decomposed_depth: Circuit depth after decomposing ``StatePreparation`` to
            elementary ``{u, cx}`` gates (no hardware transpilation).
        decomposed_gate_counts: Elementary gate counts after decomposition.
        two_qubit_gate_count: Number of two-qubit (``cx`` / non-local) gates in the
            elementary decomposition.
        method: State-preparation method identifier.
    """

    encoding_name: str
    num_windows: int
    logical_qubits: int
    depth_before_transpilation: int
    gate_counts_before_transpilation: dict[str, int]
    decomposed_depth: int
    decomposed_gate_counts: dict[str, int]
    two_qubit_gate_count: int
    method: str


def build_single_window_preparation_gate(
    encoding: BaseDiscreteEncoding,
) -> tuple[Gate, Gate]:
    """Construct canonical unitary ``U`` and ``U^dagger`` for one observation window.

    Uses Qiskit's unitary ``StatePreparation`` (without reset or measurement)
    over the equal superposition of all feasible basis states.
    """
    amplitudes = encoding.uniform_feasible_amplitudes()
    unitary = StatePreparation(amplitudes, label=f"Prep_{encoding.name}")
    inverse_unitary = unitary.inverse()
    inverse_unitary.label = f"Prep_{encoding.name}_dg"
    return unitary, inverse_unitary


def build_initial_state_circuit(
    encoding: BaseDiscreteEncoding,
    num_windows: int = 2,
) -> PreparationCircuitArtifact:
    """Build a unitary ``num_windows``-register initial-state preparation circuit.

    Each window ``t in {0, ..., num_windows - 1}`` receives an independent
    register ``w{t}`` of ``encoding.qubits_per_window`` qubits and applies the
    canonical single-window preparation unitary ``U``.

    Args:
        encoding: Discrete encoding specification.
        num_windows: Number of observation windows ``L >= 1``.

    Returns:
        ``PreparationCircuitArtifact`` containing ``U``, ``U^dagger``, and ``circuit``.
    """
    if num_windows < 1:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}.")

    unitary, inverse_unitary = build_single_window_preparation_gate(encoding)
    n_per_window = encoding.qubits_per_window
    registers = [
        QuantumRegister(n_per_window, name=f"w{idx}") for idx in range(num_windows)
    ]
    circuit = QuantumCircuit(*registers, name=f"init_{encoding.name}_{num_windows}w")
    for reg in registers:
        circuit.append(unitary, reg[:])

    return PreparationCircuitArtifact(
        encoding=encoding,
        num_windows=num_windows,
        single_window_unitary=unitary,
        single_window_inverse=inverse_unitary,
        circuit=circuit,
    )


def prepare_one_hot_initial_state(
    num_windows: int = 2,
    encoding: OneHotEncoding | None = None,
) -> PreparationCircuitArtifact:
    """Prepare ``|W_M>^{tensor L}`` for the one-hot encoding."""
    enc = encoding if encoding is not None else OneHotEncoding()
    return build_initial_state_circuit(enc, num_windows=num_windows)


def prepare_domain_wall_initial_state(
    num_windows: int = 2,
    encoding: DomainWallEncoding | None = None,
) -> PreparationCircuitArtifact:
    """Prepare ``|psi_0^{DW}>^{tensor L}`` for the domain-wall encoding."""
    enc = encoding if encoding is not None else DomainWallEncoding()
    return build_initial_state_circuit(enc, num_windows=num_windows)


def prepare_binary_initial_state(
    num_windows: int = 2,
    encoding: BinaryGroverEncoding | None = None,
) -> PreparationCircuitArtifact:
    """Prepare ``|s_M>^{tensor L}`` and retain ``U`` and ``U^dagger`` for binary Grover."""
    enc = encoding if encoding is not None else BinaryGroverEncoding()
    return build_initial_state_circuit(enc, num_windows=num_windows)


def _decompose_to_elementary(circuit: QuantumCircuit, max_reps: int = 10) -> QuantumCircuit:
    """Decompose composite ``StatePreparation`` gates down to ``{u, cx}``."""
    decomposed = circuit
    for _ in range(max_reps):
        ops = set(decomposed.count_ops().keys())
        if ops <= {"u", "cx", "rz", "sx", "x", "ry", "rx", "id", "barrier"}:
            break
        decomposed = decomposed.decompose()
    return decomposed


def measure_preparation_resources(
    artifact: PreparationCircuitArtifact,
) -> PreparationResourceMetrics:
    """Measure pre-transpilation logical and decomposed circuit resources."""
    circuit = artifact.circuit
    decomposed = _decompose_to_elementary(circuit)
    decomposed_counts = {str(k): int(v) for k, v in decomposed.count_ops().items()}

    return PreparationResourceMetrics(
        encoding_name=artifact.encoding.name,
        num_windows=artifact.num_windows,
        logical_qubits=circuit.num_qubits,
        depth_before_transpilation=int(circuit.depth()),
        gate_counts_before_transpilation={
            str(k): int(v) for k, v in circuit.count_ops().items()
        },
        decomposed_depth=int(decomposed.depth()),
        decomposed_gate_counts=decomposed_counts,
        two_qubit_gate_count=int(decomposed.num_nonlocal_gates()),
        method=artifact.method,
    )
