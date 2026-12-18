"""Tests for complete QAOA circuit assembly, ordering, and parameter validation."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)


ENCODINGS = [
    OneHotEncoding(),
    DomainWallEncoding(),
    BinaryGroverEncoding(),
]


@pytest.fixture(scope="module")
def cp01_raw_costs() -> np.ndarray:
    """Regenerate live CP-01 raw reconstruction matrix."""
    return generate_switching_duffing_benchmark().cost_result.raw_costs


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
def test_p0_and_zero_angles_reproduce_initial_state(
    encoding,
    cp01_raw_costs: np.ndarray,
) -> None:
    """Verify p=0 contains preparation only and zero angles reproduce |psi_0>."""
    art_p0 = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=cp01_raw_costs,
        switching_penalty=0.05,
        gammas=(),
        betas=(),
    )
    assert art_p0.depth_p == 0
    assert len(art_p0.layer_artifacts) == 0
    assert len(art_p0.circuit.data) == len(art_p0.preparation_artifact.circuit.data)
    assert "measure" not in art_p0.circuit.count_ops()
    assert "reset" not in art_p0.circuit.count_ops()

    sv_p0 = Statevector.from_instruction(art_p0.circuit)
    sv_prep = Statevector.from_instruction(art_p0.preparation_artifact.circuit)
    np.testing.assert_allclose(sv_p0.data, sv_prep.data, atol=1e-12)

    # All-zero angles for p=2 must yield exact |psi_0>.
    art_zero = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=cp01_raw_costs,
        switching_penalty=0.05,
        gammas=(0.0, 0.0),
        betas=(0.0, 0.0),
    )
    sv_zero = Statevector.from_instruction(art_zero.circuit)
    np.testing.assert_allclose(sv_zero.data, sv_prep.data, atol=1e-12)


@pytest.mark.parametrize("encoding", ENCODINGS, ids=lambda e: e.name)
def test_layer_ordering_and_independent_layer_angles(
    encoding,
    cp01_raw_costs: np.ndarray,
) -> None:
    """Verify cost-before-mixer ordering and distinct per-layer parameter binding."""
    gammas = (0.15, 0.25)
    betas = (0.35, 0.20)
    art = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=cp01_raw_costs,
        switching_penalty=0.05,
        gammas=gammas,
        betas=betas,
    )
    assert art.depth_p == 2
    assert len(art.layer_artifacts) == 2
    assert "measure" not in art.circuit.count_ops()
    assert "reset" not in art.circuit.count_ops()

    # Check layer-by-layer stored angles.
    for idx, (cost_art, mix_art) in enumerate(art.layer_artifacts):
        assert cost_art.theta_qaoa == pytest.approx(gammas[idx])
        assert mix_art.beta == pytest.approx(betas[idx])

    # Explicit step-by-step composition: Prep -> Cost1 -> Mix1 -> Cost2 -> Mix2.
    expected = art.preparation_artifact.circuit.copy()
    for cost_art, mix_art in art.layer_artifacts:
        expected.compose(cost_art.circuit, inplace=True)
        expected.compose(mix_art.circuit, inplace=True)

    sv_built = Statevector.from_instruction(art.circuit)
    sv_expected = Statevector.from_instruction(expected)
    np.testing.assert_allclose(sv_built.data, sv_expected.data, atol=1e-12)

    # Swapping layer angles must change the statevector (confirms layer-specific binding).
    art_swapped = build_qaoa_circuit(
        encoding=encoding,
        cost_matrix=cp01_raw_costs,
        switching_penalty=0.05,
        gammas=(0.25, 0.15),
        betas=(0.20, 0.35),
    )
    sv_swapped = Statevector.from_instruction(art_swapped.circuit)
    assert not np.allclose(sv_built.data, sv_swapped.data)


def test_qaoa_parameter_validation(cp01_raw_costs: np.ndarray) -> None:
    """Reject mismatched lengths, non-finite angles, bad types, and invalid counts."""
    enc = BinaryGroverEncoding()

    with pytest.raises(ValueError, match="must match"):
        build_qaoa_circuit(enc, cp01_raw_costs, 0.05, gammas=(0.1,), betas=(0.1, 0.2))
    with pytest.raises(ValueError, match="finite"):
        build_qaoa_circuit(enc, cp01_raw_costs, 0.05, gammas=(np.nan,), betas=(0.1,))
    with pytest.raises(ValueError, match="finite"):
        build_qaoa_circuit(enc, cp01_raw_costs, 0.05, gammas=(0.1,), betas=(np.inf,))
    with pytest.raises(ValueError, match="real scalar"):
        build_qaoa_circuit(enc, cp01_raw_costs, 0.05, gammas=(True,), betas=(0.1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequence"):
        build_qaoa_circuit(enc, cp01_raw_costs, 0.05, gammas="0.1", betas=(0.1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="trotter_steps"):
        build_qaoa_circuit(
            enc, cp01_raw_costs, 0.05, gammas=(0.1,), betas=(0.1,), trotter_steps=0
        )
    with pytest.raises(ValueError, match="expects M=5"):
        build_qaoa_circuit(
            enc, np.ones((2, 4)), 0.05, gammas=(0.1,), betas=(0.1,)
        )
    with pytest.raises(ValueError, match="switching_penalty"):
        build_qaoa_circuit(enc, cp01_raw_costs, -0.05, gammas=(0.1,), betas=(0.1,))
