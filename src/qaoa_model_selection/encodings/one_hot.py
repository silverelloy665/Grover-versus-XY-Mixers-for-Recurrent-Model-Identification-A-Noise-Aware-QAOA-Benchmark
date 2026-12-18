"""One-hot encoding over M qubits per observation window."""

from __future__ import annotations

from collections.abc import Sequence

from qaoa_model_selection.encodings.base import (
    DEFAULT_CANDIDATE_LABELS,
    BaseDiscreteEncoding,
)


class OneHotEncoding(BaseDiscreteEncoding):
    """One-hot encoding mapping M candidate models to M-qubit Hamming-weight-1 states.

    For the default five-model set ``(A, B, C, D, E)``, the MSB-first codewords are:
    ``A -> 10000``, ``B -> 01000``, ``C -> 00100``, ``D -> 00010``, ``E -> 00001``.
    """

    def __init__(
        self,
        candidate_labels: Sequence[str] = DEFAULT_CANDIDATE_LABELS,
    ) -> None:
        labels = tuple(candidate_labels)
        num_models = len(labels)
        if num_models < 1:
            raise ValueError("OneHotEncoding requires at least one candidate model.")

        codeword_map = {
            label: ("0" * idx) + "1" + ("0" * (num_models - 1 - idx))
            for idx, label in enumerate(labels)
        }
        super().__init__(
            name="one_hot",
            qubits_per_window=num_models,
            candidate_labels=labels,
            codeword_map=codeword_map,
        )

    def is_valid_codeword(self, codeword: str) -> bool:
        """Return True iff ``codeword`` has length M and Hamming weight exactly 1."""
        return (
            isinstance(codeword, str)
            and len(codeword) == self.qubits_per_window
            and all(ch in ("0", "1") for ch in codeword)
            and codeword.count("1") == 1
        )
