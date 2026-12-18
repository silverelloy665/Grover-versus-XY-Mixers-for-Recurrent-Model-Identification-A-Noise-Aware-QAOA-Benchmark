"""Complete unitary QAOA circuit integration reusing CP-03, CP-04, and CP-05."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit import QuantumCircuit

from qaoa_model_selection.circuits.cost_layers import (
    CostLayerArtifact,
    build_cost_layer,
)
from qaoa_model_selection.circuits.mixers import (
    MixerArtifact,
    build_binary_grover_mixer,
    build_mixer,
)
from qaoa_model_selection.circuits.preparation import (
    PreparationCircuitArtifact,
    build_initial_state_circuit,
)
from qaoa_model_selection.encodings.base import BaseDiscreteEncoding
from qaoa_model_selection.encodings.binary_grover import BinaryGroverEncoding
from qaoa_model_selection.optimisation.objective import (
    validate_cost_matrix,
    validate_switching_penalty,
)


@dataclass(frozen=True, slots=True)
class QAOACircuitArtifact:
    """Complete unitary ``p``-layer QAOA circuit bundle (no measurements or resets).

    Implements the alternating sequence:
        ``|psi_p(gammas, betas)> = U_M(beta_p) U_C(gamma_p) ... U_M(beta_1) U_C(gamma_1) |psi_0>``
    with ``p = 0`` producing the initial-state preparation ``|psi_0>`` only.

    Attributes:
        encoding: Discrete encoding specification.
        circuit: Measurement-free unitary Qiskit QAOA circuit.
        cost_matrix: Validated raw reconstruction-cost matrix ``D`` of shape ``(L, M)``.
        switching_penalty: Objective switching penalty ``gamma_s >= 0``.
        depth_p: Number of QAOA alternating layers ``p >= 0``.
        gammas: Cost-layer phase angles ``(gamma_1, ..., gamma_p)``.
        betas: Mixer-layer rotation angles ``(beta_1, ..., beta_p)``.
        omitted_global_phase_energy_sum: Accumulated ``sum_l gamma_l * c_0`` omitted
            across all ``p`` cost layers as an unobservable global phase.
        preparation_artifact: Initial-state preparation artifact from CP-03.
        layer_artifacts: Tuple of ``(CostLayerArtifact, MixerArtifact)`` per layer.
    """

    encoding: BaseDiscreteEncoding
    circuit: QuantumCircuit
    cost_matrix: NDArray[np.float64]
    switching_penalty: float
    depth_p: int
    gammas: tuple[float, ...]
    betas: tuple[float, ...]
    omitted_global_phase_energy_sum: float
    preparation_artifact: PreparationCircuitArtifact
    layer_artifacts: tuple[tuple[CostLayerArtifact, MixerArtifact], ...]


def _validate_angle_sequence(angles: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate a sequence of finite real QAOA angles."""
    if isinstance(angles, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of real numbers, not {type(angles).__name__}.")
    try:
        angle_list = list(angles)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable sequence of numbers.") from exc

    validated: list[float] = []
    for idx, val in enumerate(angle_list):
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"{name}[{idx}] must be a real scalar number, got {val!r}."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name}[{idx}] must be finite, got {val!r}.")
        validated.append(fval)
    return tuple(validated)


def build_qaoa_circuit(
    encoding: BaseDiscreteEncoding,
    cost_matrix: ArrayLike,
    switching_penalty: float,
    gammas: Sequence[float],
    betas: Sequence[float],
    trotter_steps: int = 1,
) -> QAOACircuitArtifact:
    """Assemble a complete unitary QAOA circuit from CP-03, CP-04, and CP-05 modules.

    Args:
        encoding: One of the CP-03 feasible-subspace encodings.
        cost_matrix: Raw reconstruction-cost matrix ``D`` of shape ``(L, M)``.
        switching_penalty: Objective switching penalty ``gamma_s >= 0``.
        gammas: Cost-layer angles ``(gamma_1, ..., gamma_p)``. Empty for ``p = 0``.
        betas: Mixer-layer angles ``(beta_1, ..., beta_p)``. Must match ``len(gammas)``.
        trotter_steps: Product-formula repetition count forwarded to One-Hot and
            Domain-Wall mixers (ignored by the rank-one Binary Grover mixer).

    Returns:
        ``QAOACircuitArtifact`` containing the composed unitary circuit and metadata.
    """
    matrix = validate_cost_matrix(cost_matrix)
    gamma_s = validate_switching_penalty(switching_penalty)
    gamma_tuple = _validate_angle_sequence(gammas, "gammas")
    beta_tuple = _validate_angle_sequence(betas, "betas")

    if len(gamma_tuple) != len(beta_tuple):
        raise ValueError(
            f"gammas length ({len(gamma_tuple)}) must match betas length ({len(beta_tuple)})."
        )
    if trotter_steps < 1:
        raise ValueError(f"trotter_steps must be >= 1, got {trotter_steps}.")

    num_windows, num_models = matrix.shape
    if num_models != encoding.num_models:
        raise ValueError(
            f"cost_matrix has M={num_models} columns, but encoding {encoding.name!r} "
            f"expects M={encoding.num_models}."
        )

    depth_p = len(gamma_tuple)
    prep = build_initial_state_circuit(encoding, num_windows=num_windows)
    circuit = prep.circuit.copy()
    circuit.name = f"qaoa_{encoding.name}_p{depth_p}"

    layer_artifacts: list[tuple[CostLayerArtifact, MixerArtifact]] = []
    omitted_phase_sum = 0.0

    for layer_idx in range(depth_p):
        gamma_l = gamma_tuple[layer_idx]
        beta_l = beta_tuple[layer_idx]

        cost_art = build_cost_layer(
            encoding=encoding,
            cost_matrix=matrix,
            switching_penalty=gamma_s,
            theta_qaoa=gamma_l,
        )
        circuit.compose(cost_art.circuit, inplace=True)
        omitted_phase_sum += gamma_l * cost_art.omitted_global_phase_energy

        if isinstance(encoding, BinaryGroverEncoding):
            mixer_art = build_binary_grover_mixer(
                encoding=encoding,
                beta=beta_l,
                num_windows=num_windows,
                preparation_artifact=prep,
            )
        else:
            mixer_art = build_mixer(
                encoding=encoding,
                beta=beta_l,
                num_windows=num_windows,
                trotter_steps=trotter_steps,
            )
        circuit.compose(mixer_art.circuit, inplace=True)
        layer_artifacts.append((cost_art, mixer_art))

    return QAOACircuitArtifact(
        encoding=encoding,
        circuit=circuit,
        cost_matrix=matrix,
        switching_penalty=gamma_s,
        depth_p=depth_p,
        gammas=gamma_tuple,
        betas=beta_tuple,
        omitted_global_phase_energy_sum=omitted_phase_sum,
        preparation_artifact=prep,
        layer_artifacts=tuple(layer_artifacts),
    )
