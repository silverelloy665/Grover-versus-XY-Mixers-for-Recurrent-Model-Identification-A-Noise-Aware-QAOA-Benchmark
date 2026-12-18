"""Switching-cost interaction circuits and binary XOR equality oracles."""

from __future__ import annotations

import math

from qiskit import QuantumCircuit, QuantumRegister


def _validate_oracle_inputs(
    reg_left: QuantumRegister,
    reg_right: QuantumRegister,
    switching_penalty: float,
    theta_qaoa: float,
) -> tuple[float, float]:
    """Validate register compatibility and real scalar parameters."""
    if len(reg_left) != len(reg_right) or len(reg_left) < 1:
        raise ValueError(
            "Adjacent window registers must have identical non-zero length; "
            f"got {len(reg_left)} and {len(reg_right)}."
        )
    gamma_s = float(switching_penalty)
    theta = float(theta_qaoa)
    if not math.isfinite(gamma_s) or gamma_s < 0.0:
        raise ValueError(
            f"switching_penalty must be finite and >= 0, got {switching_penalty!r}."
        )
    if not math.isfinite(theta):
        raise ValueError(f"theta_qaoa must be finite, got {theta_qaoa!r}.")
    return gamma_s, theta


def apply_one_hot_switching_interaction(
    circuit: QuantumCircuit,
    reg_left: QuantumRegister,
    reg_right: QuantumRegister,
    switching_penalty: float,
    theta_qaoa: float,
) -> None:
    """Append one-hot switching interactions ``exp(+i * theta * gamma_s * sum_m y_{t,m} y_{t+1,m})``.

    On the valid one-hot subspace, ``1 - sum_m y_{t,m} y_{t+1,m}`` equals ``1(s_t != s_{t+1})``.
    The constant offset ``gamma_s`` contributes only a global phase and is omitted.
    Under MSB-first convention, model ``m`` sits on ``reg[M - 1 - m]``.
    """
    gamma_s, theta = _validate_oracle_inputs(
        reg_left, reg_right, switching_penalty, theta_qaoa
    )
    phi = theta * gamma_s
    if phi == 0.0:
        return

    num_models = len(reg_left)
    for model_idx in range(num_models):
        wire_idx = num_models - 1 - model_idx
        circuit.cp(phi, reg_left[wire_idx], reg_right[wire_idx])


def apply_domain_wall_switching_interaction(
    circuit: QuantumCircuit,
    reg_left: QuantumRegister,
    reg_right: QuantumRegister,
    switching_penalty: float,
    theta_qaoa: float,
) -> None:
    """Append domain-wall switching phase ``exp(-i * theta * gamma_s * (1 - delta_t))``.

    Uses the exact domain-wall equality indicator over ``n = M - 1`` qubits:
        ``delta_t = 1 - q_{t,1} - q_{t+1,1} + 2 * sum_{j=1}^n q_{t,j} q_{t+1,j}``
        ``          - sum_{j=1}^{n-1} (q_{t,j} q_{t+1,j+1} + q_{t,j+1} q_{t+1,j})``
    so ``1 - delta_t`` cancels the constant term exactly. Logical qubit ``q_{t,j}``
    (1-based from left) maps to Qiskit wire ``reg_t[n - j]``.
    """
    gamma_s, theta = _validate_oracle_inputs(
        reg_left, reg_right, switching_penalty, theta_qaoa
    )
    if gamma_s == 0.0 or theta == 0.0:
        return

    n = len(reg_left)
    linear_phi = -theta * gamma_s
    diag_phi = 2.0 * theta * gamma_s
    cross_phi = -theta * gamma_s

    # Logical bit j (0-based from left: 0..n-1) sits on wire (n - 1 - j).
    wire_q1_left = reg_left[n - 1]
    wire_q1_right = reg_right[n - 1]
    circuit.p(linear_phi, wire_q1_left)
    circuit.p(linear_phi, wire_q1_right)

    for j in range(n):
        wire_j = n - 1 - j
        circuit.cp(diag_phi, reg_left[wire_j], reg_right[wire_j])

    for j in range(n - 1):
        wire_j = n - 1 - j
        wire_j1 = n - 1 - (j + 1)
        # q_{t, j} * q_{t+1, j+1} + q_{t, j+1} * q_{t+1, j}
        circuit.cp(cross_phi, reg_left[wire_j], reg_right[wire_j1])
        circuit.cp(cross_phi, reg_left[wire_j1], reg_right[wire_j])


def apply_binary_xor_equality_oracle(
    circuit: QuantumCircuit,
    reg_left: QuantumRegister,
    reg_right: QuantumRegister,
    switching_penalty: float,
    theta_qaoa: float,
) -> None:
    """Append exact direct XOR equality oracle ``exp(+i * theta * gamma_s * delta_equal)``.

    Implements:
        1. Bitwise XOR of ``reg_left`` into ``reg_right`` via CNOTs.
        2. Multi-controlled phase ``+theta * gamma_s`` conditioned on ``reg_right == |0...0>``
           using X-conjugated ``mcphase``.
        3. Uncomputation of the bitwise XOR CNOTs.

    Because ``exp(-i * theta * gamma_s * (1 - delta_equal)) = exp(-i * theta * gamma_s) *
    exp(+i * theta * gamma_s * delta_equal)``, applying ``+theta * gamma_s`` on the
    zero-XOR state implements the exact switching unitary up to discarded global phase.
    """
    gamma_s, theta = _validate_oracle_inputs(
        reg_left, reg_right, switching_penalty, theta_qaoa
    )
    phi = theta * gamma_s
    if phi == 0.0:
        return

    n = len(reg_left)
    if n < 2:
        raise ValueError(
            f"Binary XOR equality oracle requires >= 2 qubits per register, got {n}."
        )

    for k in range(n):
        circuit.cx(reg_left[k], reg_right[k])

    circuit.x(reg_right)
    circuit.mcp(phi, list(reg_right[:-1]), reg_right[-1])
    circuit.x(reg_right)

    for k in reversed(range(n)):
        circuit.cx(reg_left[k], reg_right[k])


def build_binary_switching_oracle_circuit(
    switching_penalty: float,
    theta_qaoa: float,
    num_qubits_per_window: int = 3,
) -> QuantumCircuit:
    """Build a standalone two-register binary XOR equality oracle circuit."""
    reg_left = QuantumRegister(num_qubits_per_window, name="w0")
    reg_right = QuantumRegister(num_qubits_per_window, name="w1")
    circuit = QuantumCircuit(reg_left, reg_right, name="binary_xor_oracle")
    apply_binary_xor_equality_oracle(
        circuit,
        reg_left=reg_left,
        reg_right=reg_right,
        switching_penalty=switching_penalty,
        theta_qaoa=theta_qaoa,
    )
    return circuit
