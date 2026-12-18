"""Compact binary encoding over ceil(log2(M)) qubits for Grover-style QAOA."""

from __future__ import annotations

from collections.abc import Sequence
import math

from qaoa_model_selection.encodings.base import (
    DEFAULT_CANDIDATE_LABELS,
    BaseDiscreteEncoding,
)


class BinaryGroverEncoding(BaseDiscreteEncoding):
    """Binary encoding mapping M candidate models to ``ceil(log2(M))`` qubits.

    For the default five-model set ``(A, B, C, D, E)``, the MSB-first codewords are:
    ``A -> 000``, ``B -> 001``, ``C -> 010``, ``D -> 011``, ``E -> 100``,
    while ``101``, ``110``, and ``111`` lie outside the feasible subspace.
    """

    def __init__(
        self,
        candidate_labels: Sequence[str] = DEFAULT_CANDIDATE_LABELS,
    ) -> None:
        labels = tuple(candidate_labels)
        num_models = len(labels)
        if num_models < 2:
            raise ValueError("BinaryGroverEncoding requires at least two candidate models.")

        num_qubits = math.ceil(math.log2(num_models))
        self._num_models_threshold = num_models
        codeword_map = {
            label: format(idx, f"0{num_qubits}b") for idx, label in enumerate(labels)
        }
        super().__init__(
            name="binary_grover",
            qubits_per_window=num_qubits,
            candidate_labels=labels,
            codeword_map=codeword_map,
        )

    def is_valid_codeword(self, codeword: str) -> bool:
        """Return True iff ``codeword`` encodes an integer strictly less than M."""
        if (
            not isinstance(codeword, str)
            or len(codeword) != self.qubits_per_window
            or any(ch not in ("0", "1") for ch in codeword)
        ):
            return False
        return int(codeword, 2) < self._num_models_threshold
