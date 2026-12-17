"""Tests for candidate governing models and switching Duffing simulation."""

from __future__ import annotations

import numpy as np
import pytest

from qaoa_model_selection.dynamics import (
    CandidateLibrary,
    CandidateModel,
    DuffingConfig,
    default_candidate_library,
    simulate_switching_duffing,
)


def test_default_candidate_library_structure() -> None:
    """Verify the five candidate models A-E and library validation."""
    library = default_candidate_library()
    assert library.labels == ("A", "B", "C", "D", "E")
    assert len(library) == 5
    for label in library.labels:
        model = library.get(label)
        assert model.label == label
        assert np.isfinite(model.alpha)
        assert np.isfinite(model.beta)
        assert model.identifier

    with pytest.raises(ValueError, match="Duplicate candidate label"):
        CandidateLibrary(
            (
                CandidateModel(label="A", alpha=1.0, beta=1.0, identifier="m1"),
                CandidateModel(label="A", alpha=2.0, beta=1.0, identifier="m2"),
            )
        )


def test_numerical_stability_across_all_candidates() -> None:
    """Test 1: Verify trajectories are finite and bounded without NaN or Inf."""
    library = default_candidate_library()

    for label in library.labels:
        cfg = DuffingConfig(
            t_start=0.0,
            t_end=25.0,
            switching_times=(),
            regime_labels=(label,),
            x0=0.7,
            v0=-0.2,
            samples_per_segment=1251,
        )
        traj = simulate_switching_duffing(cfg, library)
        assert np.all(np.isfinite(traj.t))
        assert np.all(np.isfinite(traj.x))
        assert np.all(np.diff(traj.t) > 0.0)
        assert np.max(np.abs(traj.x)) < 10.0

    multi_cfg = DuffingConfig(
        t_start=0.0,
        t_end=24.0,
        switching_times=(8.0, 16.0),
        regime_labels=("A", "C", "E"),
        samples_per_segment=401,
    )
    multi_traj = simulate_switching_duffing(multi_cfg, library)
    assert np.all(np.isfinite(multi_traj.t))
    assert np.all(np.isfinite(multi_traj.x))
    assert len(multi_traj.segments) == 3


def test_switching_behavior_and_boundary_continuity() -> None:
    """Test 3: Verify regime parameters switch cleanly at switching times."""
    library = default_candidate_library()

    switched_cfg = DuffingConfig(
        t_start=0.0,
        t_end=20.0,
        switching_times=(10.0,),
        regime_labels=("B", "D"),
        samples_per_segment=1001,
    )
    unswitched_cfg = DuffingConfig(
        t_start=0.0,
        t_end=20.0,
        switching_times=(10.0,),
        regime_labels=("B", "B"),
        samples_per_segment=1001,
    )

    switched = simulate_switching_duffing(switched_cfg, library)
    unswitched = simulate_switching_duffing(unswitched_cfg, library)

    seg0, seg1 = switched.segments
    assert seg0.model.label == "B"
    assert seg1.model.label == "D"
    assert switched.t[seg0.slice_start] == pytest.approx(0.0)
    assert switched.t[seg0.slice_stop - 1] == pytest.approx(10.0)
    assert switched.t[seg1.slice_start] == pytest.approx(10.0)
    assert switched.t[seg1.slice_stop - 1] == pytest.approx(20.0)

    # First window [0, 10] must match identically; second window (10, 20] must diverge.
    np.testing.assert_allclose(
        switched.x[seg0.slice_start : seg0.slice_stop],
        unswitched.x[seg0.slice_start : seg0.slice_stop],
        atol=1e-12,
        rtol=1e-12,
    )
    post_switch_diff = np.max(
        np.abs(
            switched.x[seg1.slice_start + 1 : seg1.slice_stop]
            - unswitched.x[seg1.slice_start + 1 : seg1.slice_stop]
        )
    )
    assert post_switch_diff > 0.1

    # Boundary state continuity: solver diagnostics carry exact (x, v) across t=10.0.
    assert switched.diagnostics.boundary_times == (10.0,)
    boundary_x, boundary_v = switched.diagnostics.boundary_states[0]
    assert np.isfinite(boundary_v)
    assert boundary_x == pytest.approx(switched.x[seg0.slice_stop - 1], abs=1e-12)
    assert boundary_x == pytest.approx(switched.x[seg1.slice_start], abs=1e-12)
