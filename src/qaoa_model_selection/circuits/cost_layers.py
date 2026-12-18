"""Exact QAOA cost-layer circuits and resource metrics for all three encodings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
import qiskit
from qiskit import QuantumCircuit, QuantumRegister, transpile

from qaoa_model_selection.circuits.switching_oracles import (
    apply_binary_xor_equality_oracle,
    apply_domain_wall_switching_interaction,
    apply_one_hot_switching_interaction,
)
from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.encodings.binary_grover import BinaryGroverEncoding
from qaoa_model_selection.encodings.domain_wall import DomainWallEncoding
from qaoa_model_selection.encodings.one_hot import OneHotEncoding
from qaoa_model_selection.optimisation.objective import (
    validate_cost_matrix,
    validate_switching_penalty,
)


@dataclass(frozen=True, slots=True)
class CostLayerArtifact:
    """Constructed cost-unitary circuit ``U_C(theta_qaoa) = exp(-i * theta * C)``.

    Attributes:
        encoding: Discrete encoding specification.
        circuit: Measurement-free unitary Qiskit circuit implementing ``U_C(theta)``
            up to an explicit constant global phase.
        cost_matrix: Validated raw reconstruction-cost matrix ``D`` of shape ``(L, M)``.
        switching_penalty: Switching penalty ``gamma_s >= 0``.
        theta_qaoa: QAOA phase angle ``theta_qaoa``.
        omitted_global_phase_energy: Constant energy offset ``c_0`` omitted from
            ``circuit``, so ``exp(-i * theta * c_0) * U_circuit |s> = exp(-i * theta * C(s)) |s>``
            for every feasible state ``|s>``.
    """

    encoding: BaseDiscreteEncoding
    circuit: QuantumCircuit
    cost_matrix: NDArray[np.float64]
    switching_penalty: float
    theta_qaoa: float
    omitted_global_phase_energy: float


@dataclass(frozen=True, slots=True)
class CostLayerResourceMetrics:
    """Logical and fixed-basis decomposed metrics for a cost-layer circuit.

    Attributes:
        encoding_name: Name of the encoding.
        logical_qubits: Total logical qubit count.
        abstract_depth: Circuit depth before basis decomposition.
        abstract_gate_count: Total abstract gate count before decomposition.
        abstract_gate_counts: Instruction counts before decomposition.
        controlled_phase_count: Count of ``cp`` operations before decomposition.
        cnot_count_before_decomp: Count of ``cx`` operations before decomposition.
        multi_controlled_or_diagonal_count: Count of ``mcphase`` or ``diagonal``
            operations before decomposition.
        decomposed_basis: Fixed universal basis gate tuple used for unrolling.
        optimization_level: Transpiler optimization level used (``0`` = pure unroll).
        decomposed_depth: Circuit depth after fixed-basis decomposition.
        decomposed_gate_counts: Instruction counts after fixed-basis decomposition.
        decomposed_two_qubit_gate_count: Total two-qubit gates after decomposition.
        decomposed_cnot_count: Explicit ``cx`` count after decomposition.
        qiskit_version: Installed Qiskit version string.
    """

    encoding_name: str
    logical_qubits: int
    abstract_depth: int
    abstract_gate_count: int
    abstract_gate_counts: dict[str, int]
    controlled_phase_count: int
    cnot_count_before_decomp: int
    multi_controlled_or_diagonal_count: int
    decomposed_basis: tuple[str, ...]
    optimization_level: int
    decomposed_depth: int
    decomposed_gate_counts: dict[str, int]
    decomposed_two_qubit_gate_count: int
    decomposed_cnot_count: int
    qiskit_version: str


def _prepare_cost_circuit_inputs(
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    theta_qaoa: float,
) -> tuple[NDArray[np.float64], float, float, list[QuantumRegister], QuantumCircuit]:
    """Validate common cost-layer inputs and allocate window registers."""
    matrix = validate_cost_matrix(cost_matrix)
    gamma_s = validate_switching_penalty(switching_penalty)
    theta = float(theta_qaoa)
    if not math.isfinite(theta):
        raise ValueError(f"theta_qaoa must be finite, got {theta_qaoa!r}.")

    num_windows, num_models = matrix.shape
    if num_models != encoding.num_models:
        raise ValueError(
            f"cost_matrix has M={num_models} columns, but encoding {encoding.name!r} "
            f"expects M={encoding.num_models}."
        )

    n_per_window = encoding.qubits_per_window
    registers = [
        QuantumRegister(n_per_window, name=f"w{t_idx}")
        for t_idx in range(num_windows)
    ]
    circuit = QuantumCircuit(*registers, name=f"cost_{encoding.name}")
    return matrix, gamma_s, theta, registers, circuit


def build_one_hot_cost_layer(
    encoding: OneHotEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    theta_qaoa: float,
) -> CostLayerArtifact:
    """Build the one-hot cost unitary ``U_C(theta)`` on the feasible subspace.

    Implements ``sum_t sum_m D_{t,m} y_{t,m} - gamma_s * sum_t sum_m y_{t,m} y_{t+1,m}``,
    omitting the constant switching offset ``(L - 1) * gamma_s`` as a global phase.
    """
    matrix, gamma_s, theta, registers, circuit = _prepare_cost_circuit_inputs(
        encoding, cost_matrix, switching_penalty, theta_qaoa
    )
    num_windows, num_models = matrix.shape

    if theta != 0.0:
        for t_idx, reg in enumerate(registers):
            for model_idx in range(num_models):
                coeff = float(matrix[t_idx, model_idx])
                if coeff != 0.0:
                    wire_idx = num_models - 1 - model_idx
                    circuit.p(-theta * coeff, reg[wire_idx])

        for t_idx in range(num_windows - 1):
            apply_one_hot_switching_interaction(
                circuit,
                reg_left=registers[t_idx],
                reg_right=registers[t_idx + 1],
                switching_penalty=gamma_s,
                theta_qaoa=theta,
            )

    omitted_energy = float((num_windows - 1) * gamma_s)
    return CostLayerArtifact(
        encoding=encoding,
        circuit=circuit,
        cost_matrix=matrix,
        switching_penalty=gamma_s,
        theta_qaoa=theta,
        omitted_global_phase_energy=omitted_energy,
    )


def build_domain_wall_cost_layer(
    encoding: DomainWallEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    theta_qaoa: float,
) -> CostLayerArtifact:
    """Build the domain-wall cost unitary ``U_C(theta)`` on the feasible subspace.

    Data cost uses the exact telescoping identity:
        ``C_{data, t} = D_{t,0} + sum_{j=1}^{M-1} (D_{t,j} - D_{t,j-1}) q_{t,j}``.
    Switching cost uses the exact cross-window domain-wall equality indicator
    ``delta_t`` implemented in ``apply_domain_wall_switching_interaction``.
    The constant ``sum_t D_{t,0}`` is omitted as a global phase.
    """
    matrix, gamma_s, theta, registers, circuit = _prepare_cost_circuit_inputs(
        encoding, cost_matrix, switching_penalty, theta_qaoa
    )
    num_windows, num_models = matrix.shape
    n_qubits = encoding.qubits_per_window

    if theta != 0.0:
        for t_idx, reg in enumerate(registers):
            for j in range(n_qubits):
                delta_d = float(matrix[t_idx, j + 1] - matrix[t_idx, j])
                if delta_d != 0.0:
                    wire_idx = n_qubits - 1 - j
                    circuit.p(-theta * delta_d, reg[wire_idx])

        for t_idx in range(num_windows - 1):
            apply_domain_wall_switching_interaction(
                circuit,
                reg_left=registers[t_idx],
                reg_right=registers[t_idx + 1],
                switching_penalty=gamma_s,
                theta_qaoa=theta,
            )

    omitted_energy = float(np.sum(matrix[:, 0]))
    return CostLayerArtifact(
        encoding=encoding,
        circuit=circuit,
        cost_matrix=matrix,
        switching_penalty=gamma_s,
        theta_qaoa=theta,
        omitted_global_phase_energy=omitted_energy,
    )


def build_binary_cost_layer(
    encoding: BinaryGroverEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    theta_qaoa: float,
) -> CostLayerArtifact:
    """Build the binary cost unitary ``U_C(theta)`` with direct XOR switching oracle.

    For five candidate models ``(A, B, C, D, E)`` mapped to MSB-first bits ``(a, b, c)``,
    the data polynomial on each window ``t`` is:
        ``C_{data, t} = D_A + (D_E - D_A) a + (D_C - D_A) b + (D_B - D_A) c``
        ``              + (D_A - D_B - D_C + D_D) b c``.
    Wire mapping places ``a`` on ``reg[2]``, ``b`` on ``reg[1]``, and ``c`` on ``reg[0]``.
    Switching terms use the exact bitwise-XOR equality oracle. Constant offset
    ``sum_t D_{t,A} + (L - 1) * gamma_s`` is omitted as a global phase.
    """
    matrix, gamma_s, theta, registers, circuit = _prepare_cost_circuit_inputs(
        encoding, cost_matrix, switching_penalty, theta_qaoa
    )
    num_windows, num_models = matrix.shape
    if num_models != 5 or encoding.qubits_per_window != 3:
        raise ValueError(
            "The 5-model binary polynomial cost layer requires M=5 models on 3 qubits/window; "
            f"got M={num_models}, qubits_per_window={encoding.qubits_per_window}."
        )

    if theta != 0.0:
        for t_idx, reg in enumerate(registers):
            d_a, d_b, d_c, d_d, d_e = (float(matrix[t_idx, m]) for m in range(5))
            coeff_a = d_e - d_a
            coeff_b = d_c - d_a
            coeff_c = d_b - d_a
            coeff_bc = d_a - d_b - d_c + d_d

            if coeff_a != 0.0:
                circuit.p(-theta * coeff_a, reg[2])
            if coeff_b != 0.0:
                circuit.p(-theta * coeff_b, reg[1])
            if coeff_c != 0.0:
                circuit.p(-theta * coeff_c, reg[0])
            if coeff_bc != 0.0:
                circuit.cp(-theta * coeff_bc, reg[1], reg[0])

        for t_idx in range(num_windows - 1):
            apply_binary_xor_equality_oracle(
                circuit,
                reg_left=registers[t_idx],
                reg_right=registers[t_idx + 1],
                switching_penalty=gamma_s,
                theta_qaoa=theta,
            )

    omitted_energy = float(np.sum(matrix[:, 0])) + float((num_windows - 1) * gamma_s)
    return CostLayerArtifact(
        encoding=encoding,
        circuit=circuit,
        cost_matrix=matrix,
        switching_penalty=gamma_s,
        theta_qaoa=theta,
        omitted_global_phase_energy=omitted_energy,
    )


def build_cost_layer(
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    theta_qaoa: float,
) -> CostLayerArtifact:
    """Common interface dispatching cost-layer construction for any CP-03 encoding."""
    if isinstance(encoding, OneHotEncoding):
        return build_one_hot_cost_layer(
            encoding, cost_matrix, switching_penalty, theta_qaoa
        )
    if isinstance(encoding, DomainWallEncoding):
        return build_domain_wall_cost_layer(
            encoding, cost_matrix, switching_penalty, theta_qaoa
        )
    if isinstance(encoding, BinaryGroverEncoding):
        return build_binary_cost_layer(
            encoding, cost_matrix, switching_penalty, theta_qaoa
        )
    raise TypeError(f"Unsupported encoding type: {type(encoding).__name__}.")


def measure_cost_layer_resources(
    artifact: CostLayerArtifact,
    basis_gates: Sequence[str] = ("u", "cx"),
) -> CostLayerResourceMetrics:
    """Measure abstract and fixed-basis decomposed resources for a cost layer.

    Uses ``qiskit.transpile(..., optimization_level=0)`` on a fixed universal
    basis (default ``("u", "cx")``) with no backend coupling map or heuristic
    re-synthesis, ensuring consistent logical comparison across encodings.
    """
    circuit = artifact.circuit
    abstract_counts = {str(k): int(v) for k, v in circuit.count_ops().items()}

    basis_tuple = tuple(basis_gates)
    decomposed = transpile(
        circuit,
        basis_gates=list(basis_tuple),
        optimization_level=0,
    )
    decomposed_counts = {str(k): int(v) for k, v in decomposed.count_ops().items()}

    return CostLayerResourceMetrics(
        encoding_name=artifact.encoding.name,
        logical_qubits=circuit.num_qubits,
        abstract_depth=int(circuit.depth()),
        abstract_gate_count=int(sum(abstract_counts.values())),
        abstract_gate_counts=abstract_counts,
        controlled_phase_count=abstract_counts.get("cp", 0),
        cnot_count_before_decomp=abstract_counts.get("cx", 0),
        multi_controlled_or_diagonal_count=(
            abstract_counts.get("mcphase", 0) + abstract_counts.get("diagonal", 0)
        ),
        decomposed_basis=basis_tuple,
        optimization_level=0,
        decomposed_depth=int(decomposed.depth()),
        decomposed_gate_counts=decomposed_counts,
        decomposed_two_qubit_gate_count=int(decomposed.num_nonlocal_gates()),
        decomposed_cnot_count=decomposed_counts.get("cx", 0),
        qiskit_version=str(qiskit.__version__),
    )
