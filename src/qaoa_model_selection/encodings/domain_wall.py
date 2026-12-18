"""Domain-wall encoding over (M - 1) qubits per observation window."""

from __future__ import annotations

from collections.abc import Sequence

from qaoa_model_selection.encodings.base import (
    DEFAULT_CANDIDATE_LABELS,
    BaseDiscreteEncoding,
)


class DomainWallEncoding(BaseDiscreteEncoding):
    """Domain-wall encoding mapping M models to (M - 1) monotonic qubits.

    For the default five-model set ``(A, B, C, D, E)``, the MSB-first codewords are:
    ``A -> 0000``, ``B -> 1000``, ``C -> 1100``, ``D -> 1110``, ``E -> 1111``,
    satisfying the monotonic constraint ``q_1 >= q_2 >= q_3 >= q_4``.
    """

    def __init__(
        self,
        candidate_labels: Sequence[str] = DEFAULT_CANDIDATE_LABELS,
    ) -> None:
        labels = tuple(candidate_labels)
        num_models = len(labels)
        if num_models < 2:
            raise ValueError("DomainWallEncoding requires at least two candidate models.")

        num_qubits = num_models - 1
        codeword_map = {
            label: ("1" * idx) + ("0" * (num_qubits - idx))
            for idx, label in enumerate(labels)
        }
        super().__init__(
            name="domain_wall",
            qubits_per_window=num_qubits,
            candidate_labels=labels,
            codeword_map=codeword_map,
        )

    def is_valid_codeword(self, codeword: str) -> bool:
        """Return True iff ``codeword`` satisfies ``q_1 >= q_2 >= ... >= q_{M-1}``."""
        if (
            not isinstance(codeword, str)
            or len(codeword) != self.qubits_per_window
            or any(ch not in ("0", "1") for ch in codeword)
        ):
            return False
        return all(
            codeword[i] >= codeword[i + 1] for i in range(len(codeword) - 1)
        )
