"""Base abstractions and Qiskit bit-ordering utilities for model encodings.

Bit-Ordering Convention
-----------------------
All human-readable model codewords are written in conventional left-to-right
(most-significant-bit-first, MSB-first) order:

    c = c_0 c_1 ... c_{n-1},

where ``c_0`` is the leftmost bit (logical variable ``q_1``) and ``c_{n-1}``
is the rightmost bit (logical variable ``q_n``).

In Qiskit's little-endian convention, qubit ``qr[0]`` corresponds to the least
significant bit (weight ``2^0``) and qubit ``qr[n - 1]`` corresponds to the
most significant bit (weight ``2^{n-1}``). Therefore, a codeword ``c`` maps to
computational basis index:

    idx(c) = int(c, 2) = sum_{j=0}^{n-1} int(c_j) * 2^{n - 1 - j},

placing logical bit ``c_j`` (``q_{j+1}``) on Qiskit wire ``qr[n - 1 - j]``.
With this mapping, Qiskit's printed bitstrings (e.g., ``Statevector.to_dict()``)
match the MSB-first codeword strings directly.

For multi-window circuits constructed as ``QuantumCircuit(qr_0, qr_1, ..., qr_{L-1})``
with ``n`` qubits per window, window ``t`` occupies little-endian bit slice
``[t * n : (t + 1) * n]``, so the joint basis index is:

    joint_idx = sum_{t=0}^{L-1} idx(c^{(t)}) << (t * n).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
import itertools

import numpy as np
from numpy.typing import NDArray

DEFAULT_CANDIDATE_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E")


def validate_binary_codeword(codeword: str, expected_length: int) -> str:
    """Validate that ``codeword`` is a binary string of length ``expected_length``."""
    if not isinstance(codeword, str):
        raise ValueError(f"Codeword must be a string, got {type(codeword).__name__}.")
    if len(codeword) != expected_length:
        raise ValueError(
            f"Expected codeword of length {expected_length}, got {codeword!r} "
            f"(length {len(codeword)})."
        )
    if any(ch not in ("0", "1") for ch in codeword):
        raise ValueError(
            f"Codeword must contain only '0' and '1', got {codeword!r}."
        )
    return codeword


def codeword_to_qiskit_index(codeword: str) -> int:
    """Convert an MSB-first codeword string into a single-register Qiskit index."""
    if not isinstance(codeword, str) or not codeword:
        raise ValueError("Codeword must be a non-empty binary string.")
    validate_binary_codeword(codeword, expected_length=len(codeword))
    return int(codeword, 2)


def qiskit_index_to_codeword(index: int, num_qubits: int) -> str:
    """Convert a single-register Qiskit statevector index into an MSB-first codeword."""
    if num_qubits < 1:
        raise ValueError(f"num_qubits must be >= 1, got {num_qubits}.")
    if index < 0 or index >= (1 << num_qubits):
        raise ValueError(
            f"Basis index {index} out of range for {num_qubits} qubits [0, {(1 << num_qubits) - 1}]."
        )
    return format(index, f"0{num_qubits}b")


def joint_codewords_to_qiskit_index(codewords: Sequence[str]) -> int:
    """Convert ordered per-window MSB-first codewords ``(w0, w1, ...)`` to Qiskit index.

    Register ``w0`` occupies the lowest ``n`` qubits (bits ``0..n-1``), ``w1``
    occupies ``n..2n-1``, and so forth in Qiskit's little-endian register order.
    """
    if not codewords:
        raise ValueError("At least one window codeword is required.")
    width = len(codewords[0])
    joint_idx = 0
    for window_idx, cw in enumerate(codewords):
        validate_binary_codeword(cw, expected_length=width)
        joint_idx |= int(cw, 2) << (window_idx * width)
    return joint_idx


def split_joint_qiskit_index(
    joint_index: int,
    num_windows: int,
    qubits_per_window: int,
) -> tuple[int, ...]:
    """Split a multi-window Qiskit basis index into ordered per-window indices."""
    if num_windows < 1 or qubits_per_window < 1:
        raise ValueError("num_windows and qubits_per_window must be >= 1.")
    total_dim = 1 << (num_windows * qubits_per_window)
    if joint_index < 0 or joint_index >= total_dim:
        raise ValueError(
            f"joint_index {joint_index} out of range [0, {total_dim - 1}]."
        )
    mask = (1 << qubits_per_window) - 1
    return tuple(
        (joint_index >> (t_idx * qubits_per_window)) & mask
        for t_idx in range(num_windows)
    )


class BaseDiscreteEncoding(ABC):
    """Abstract base class for discrete model-selection qubit encodings."""

    name: str
    qubits_per_window: int
    candidate_labels: tuple[str, ...]
    _encode_map: dict[str, str]
    _decode_map: dict[str, str]

    def __init__(
        self,
        name: str,
        qubits_per_window: int,
        candidate_labels: Sequence[str],
        codeword_map: Mapping[str, str],
    ) -> None:
        labels = tuple(candidate_labels)
        if not labels:
            raise ValueError("candidate_labels must be non-empty.")
        if len(set(labels)) != len(labels):
            raise ValueError("candidate_labels must be unique.")
        if qubits_per_window < 1:
            raise ValueError("qubits_per_window must be >= 1.")
        if set(codeword_map.keys()) != set(labels):
            raise ValueError("codeword_map keys must match candidate_labels.")

        self.name = name
        self.qubits_per_window = qubits_per_window
        self.candidate_labels = labels

        encode_map: dict[str, str] = {}
        decode_map: dict[str, str] = {}
        for label in labels:
            cw = validate_binary_codeword(
                codeword_map[label], expected_length=qubits_per_window
            )
            if not self.is_valid_codeword(cw):
                raise ValueError(
                    f"Codeword {cw!r} for label {label!r} violates {name} validity."
                )
            if cw in decode_map:
                raise ValueError(f"Duplicate codeword {cw!r} in {name} encoding.")
            encode_map[label] = cw
            decode_map[cw] = label

        self._encode_map = encode_map
        self._decode_map = decode_map

    @property
    def num_models(self) -> int:
        """Number of candidate governing models ``M``."""
        return len(self.candidate_labels)

    @abstractmethod
    def is_valid_codeword(self, codeword: str) -> bool:
        """Return True iff ``codeword`` satisfies this encoding's feasibility condition."""

    def total_qubits(self, num_windows: int) -> int:
        """Total logical qubits required for ``num_windows`` observation windows."""
        if num_windows < 1:
            raise ValueError(f"num_windows must be >= 1, got {num_windows}.")
        return num_windows * self.qubits_per_window

    def encode(self, label: str) -> str:
        """Encode a candidate label into its MSB-first binary codeword."""
        if label not in self._encode_map:
            available = ", ".join(self.candidate_labels)
            raise KeyError(f"Unknown model label {label!r}. Available: {available}.")
        return self._encode_map[label]

    def decode(self, codeword: str) -> str:
        """Decode an MSB-first binary codeword into its candidate model label."""
        cw = validate_binary_codeword(codeword, expected_length=self.qubits_per_window)
        if not self.is_valid_codeword(cw) or cw not in self._decode_map:
            raise ValueError(
                f"Invalid {self.name} codeword {cw!r}: outside the feasible subspace."
            )
        return self._decode_map[cw]

    def encode_to_index(self, label: str) -> int:
        """Encode a candidate label directly to its single-window Qiskit basis index."""
        return codeword_to_qiskit_index(self.encode(label))

    def decode_from_index(self, index: int) -> str:
        """Decode a single-window Qiskit basis index into its candidate model label."""
        cw = qiskit_index_to_codeword(index, num_qubits=self.qubits_per_window)
        return self.decode(cw)

    def encode_sequence(self, labels: Sequence[str]) -> tuple[str, ...]:
        """Encode an ordered sequence of window labels into per-window codewords."""
        return tuple(self.encode(label) for label in labels)

    def decode_sequence(self, codewords: Sequence[str]) -> tuple[str, ...]:
        """Decode an ordered sequence of per-window codewords into model labels."""
        return tuple(self.decode(cw) for cw in codewords)

    def decode_joint_index(self, joint_index: int, num_windows: int) -> tuple[str, ...]:
        """Decode a multi-window Qiskit statevector index into ordered window labels."""
        local_indices = split_joint_qiskit_index(
            joint_index=joint_index,
            num_windows=num_windows,
            qubits_per_window=self.qubits_per_window,
        )
        return tuple(self.decode_from_index(idx) for idx in local_indices)

    def valid_codewords(self) -> tuple[str, ...]:
        """Ordered tuple of all valid MSB-first codewords corresponding to candidate_labels."""
        return tuple(self._encode_map[label] for label in self.candidate_labels)

    def valid_indices(self) -> tuple[int, ...]:
        """Ordered tuple of valid single-window Qiskit statevector basis indices."""
        return tuple(codeword_to_qiskit_index(cw) for cw in self.valid_codewords())

    def invalid_codewords(self) -> tuple[str, ...]:
        """All invalid ``n``-bit codewords outside the feasible subspace."""
        valid_set = set(self.valid_codewords())
        all_words = (
            format(idx, f"0{self.qubits_per_window}b")
            for idx in range(1 << self.qubits_per_window)
        )
        return tuple(cw for cw in all_words if cw not in valid_set)

    def joint_feasible_indices(self, num_windows: int) -> tuple[int, ...]:
        """All feasible multi-window Qiskit basis indices for ``num_windows`` windows."""
        if num_windows < 1:
            raise ValueError(f"num_windows must be >= 1, got {num_windows}.")
        valid_local = self.valid_indices()
        joint: list[int] = []
        for combo in itertools.product(valid_local, repeat=num_windows):
            idx = 0
            for win_i, local_idx in enumerate(combo):
                idx |= local_idx << (win_i * self.qubits_per_window)
            joint.append(idx)
        return tuple(joint)

    def uniform_feasible_amplitudes(self) -> NDArray[np.complex128]:
        """Return the normalized single-window equal superposition over feasible states."""
        dim = 1 << self.qubits_per_window
        amplitudes = np.zeros(dim, dtype=np.complex128)
        amp_val = 1.0 / np.sqrt(self.num_models)
        for idx in self.valid_indices():
            amplitudes[idx] = amp_val
        return amplitudes
