"""Tests for model encodings, validity rules, and Qiskit bit ordering."""

from __future__ import annotations

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
    joint_codewords_to_qiskit_index,
)


EXPECTED_TABLES = [
    (
        OneHotEncoding(),
        {
            "A": "10000",
            "B": "01000",
            "C": "00100",
            "D": "00010",
            "E": "00001",
        },
        ("00000", "11000", "11111", "00101"),
    ),
    (
        DomainWallEncoding(),
        {
            "A": "0000",
            "B": "1000",
            "C": "1100",
            "D": "1110",
            "E": "1111",
        },
        ("0001", "0100", "1010", "0111"),
    ),
    (
        BinaryGroverEncoding(),
        {
            "A": "000",
            "B": "001",
            "C": "010",
            "D": "011",
            "E": "100",
        },
        ("101", "110", "111"),
    ),
]


@pytest.mark.parametrize(("encoding", "expected_map", "invalid_words"), EXPECTED_TABLES)
def test_encoding_correctness_and_invalid_rejection(
    encoding,
    expected_map: dict[str, str],
    invalid_words: tuple[str, ...],
) -> None:
    """Test A: Five unique valid codewords, round-trip encode/decode, invalid errors."""
    valid_words = encoding.valid_codewords()
    assert len(valid_words) == 5
    assert len(set(valid_words)) == 5

    for label, expected_cw in expected_map.items():
        encoded = encoding.encode(label)
        assert encoded == expected_cw
        assert encoding.is_valid_codeword(encoded)
        assert encoding.decode(encoded) == label

    for bad_cw in invalid_words:
        assert not encoding.is_valid_codeword(bad_cw)
        with pytest.raises(ValueError, match="Invalid"):
            encoding.decode(bad_cw)

    # Wrong length or non-binary characters must also raise ValueError.
    with pytest.raises(ValueError):
        encoding.decode("0")
    with pytest.raises(ValueError):
        encoding.decode("x" * encoding.qubits_per_window)


@pytest.mark.parametrize(("encoding", "expected_map", "_"), EXPECTED_TABLES)
def test_qiskit_little_endian_bit_ordering_single_window(
    encoding,
    expected_map: dict[str, str],
    _: tuple[str, ...],
) -> None:
    """Test B: Verify MSB-first codewords map cleanly to Qiskit statevector indices."""
    n = encoding.qubits_per_window
    for label, codeword in expected_map.items():
        qc = QuantumCircuit(n)
        # Bit j from left of MSB-first codeword sits on Qiskit wire (n - 1 - j).
        for j, bit in enumerate(codeword):
            if bit == "1":
                qc.x(n - 1 - j)

        sv = Statevector.from_instruction(qc)
        nonzero_indices = [i for i, amp in enumerate(sv.data) if abs(amp) > 1e-12]
        assert nonzero_indices == [encoding.encode_to_index(label)]
        assert list(sv.to_dict().keys()) == [codeword]
        assert encoding.decode_from_index(nonzero_indices[0]) == label


@pytest.mark.parametrize(("encoding", "_map", "_inv"), EXPECTED_TABLES)
def test_qiskit_joint_bit_ordering_two_windows(encoding, _map, _inv) -> None:
    """Test B (two-window): Verify w0 occupies low bits and w1 occupies high bits."""
    n = encoding.qubits_per_window
    seq = ("B", "D")
    cw0, cw1 = encoding.encode_sequence(seq)

    qc = QuantumCircuit(2 * n)
    for j, bit in enumerate(cw0):
        if bit == "1":
            qc.x(n - 1 - j)
    for j, bit in enumerate(cw1):
        if bit == "1":
            qc.x(n + (n - 1 - j))

    sv = Statevector.from_instruction(qc)
    expected_idx = joint_codewords_to_qiskit_index((cw0, cw1))
    nonzero = [i for i, amp in enumerate(sv.data) if abs(amp) > 1e-12]
    assert nonzero == [expected_idx]
    assert list(sv.to_dict().keys()) == [cw1 + cw0]
    assert encoding.decode_joint_index(expected_idx, num_windows=2) == seq
