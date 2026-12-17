"""Candidate governing model definitions for nonlinear dynamical model selection."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class CandidateModel:
    """Single candidate Duffing governing model.

    Represents the physical parameters of the Duffing oscillator
    ``x'' + delta * x' + alpha * x + beta * x^3 = F * cos(omega * t)``.

    Attributes:
        label: Short unique candidate label (e.g., ``"A"`` through ``"E"``).
        alpha: Linear stiffness coefficient ``alpha``.
        beta: Cubic nonlinearity coefficient ``beta``.
        identifier: Descriptive machine-friendly identifier for the physical regime.
        description: Human-readable physical description of the regime.
    """

    label: str
    alpha: float
    beta: float
    identifier: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.label or not self.label.strip():
            raise ValueError("CandidateModel.label must be a non-empty string.")
        if not self.identifier or not self.identifier.strip():
            raise ValueError("CandidateModel.identifier must be a non-empty string.")
        if not math.isfinite(self.alpha):
            raise ValueError(f"CandidateModel.alpha must be finite, got {self.alpha!r}.")
        if not math.isfinite(self.beta):
            raise ValueError(f"CandidateModel.beta must be finite, got {self.beta!r}.")


class CandidateLibrary:
    """Configurable, ordered collection of candidate governing models."""

    def __init__(self, models: Sequence[CandidateModel]) -> None:
        if not models:
            raise ValueError("CandidateLibrary requires at least one CandidateModel.")

        seen_labels: set[str] = set()
        seen_identifiers: set[str] = set()
        for model in models:
            if model.label in seen_labels:
                raise ValueError(f"Duplicate candidate label: {model.label!r}.")
            if model.identifier in seen_identifiers:
                raise ValueError(f"Duplicate candidate identifier: {model.identifier!r}.")
            seen_labels.add(model.label)
            seen_identifiers.add(model.identifier)

        self._models: tuple[CandidateModel, ...] = tuple(models)
        self._by_label: dict[str, CandidateModel] = {m.label: m for m in self._models}

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self) -> Iterator[CandidateModel]:
        return iter(self._models)

    def __getitem__(self, label: str) -> CandidateModel:
        return self._by_label[label]

    def __contains__(self, label: object) -> bool:
        return isinstance(label, str) and label in self._by_label

    @property
    def models(self) -> tuple[CandidateModel, ...]:
        """Ordered tuple of candidate models."""
        return self._models

    @property
    def labels(self) -> tuple[str, ...]:
        """Ordered tuple of candidate labels."""
        return tuple(m.label for m in self._models)

    def get(self, label: str) -> CandidateModel:
        """Return candidate model by label, raising KeyError with context if missing."""
        if label not in self._by_label:
            available = ", ".join(self.labels)
            raise KeyError(f"Unknown candidate label {label!r}. Available: {available}.")
        return self._by_label[label]

    def index_of(self, label: str) -> int:
        """Return the zero-based column index of ``label``."""
        for idx, model in enumerate(self._models):
            if model.label == label:
                return idx
        available = ", ".join(self.labels)
        raise KeyError(f"Unknown candidate label {label!r}. Available: {available}.")


def default_candidate_library() -> CandidateLibrary:
    """Build the default five-model Duffing candidate library (A through E)."""
    return CandidateLibrary(
        models=(
            CandidateModel(
                label="A",
                alpha=0.2,
                beta=0.3,
                identifier="soft_hardening",
                description="Weak linear stiffness with mild cubic hardening.",
            ),
            CandidateModel(
                label="B",
                alpha=1.0,
                beta=1.5,
                identifier="moderate_hardening",
                description="Classical moderate hardening Duffing oscillator.",
            ),
            CandidateModel(
                label="C",
                alpha=-1.0,
                beta=1.0,
                identifier="bistable_double_well",
                description="Bistable double-well Duffing oscillator.",
            ),
            CandidateModel(
                label="D",
                alpha=2.5,
                beta=3.5,
                identifier="strong_hardening",
                description="Stiff linear restoring force with strong cubic nonlinearity.",
            ),
            CandidateModel(
                label="E",
                alpha=4.5,
                beta=0.4,
                identifier="linear_dominated_stiff",
                description="High linear stiffness with weak cubic nonlinearity.",
            ),
        )
    )
