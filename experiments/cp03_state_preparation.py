"""CP-03 verification and resource-reporting script for all three encodings."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qaoa_model_selection.circuits import (
    measure_preparation_resources,
    prepare_binary_initial_state,
    prepare_domain_wall_initial_state,
    prepare_one_hot_initial_state,
)


def main() -> None:
    """Validate prepared states and print resource metrics for L=1 and L=2."""
    preparers = (
        prepare_one_hot_initial_state,
        prepare_domain_wall_initial_state,
        prepare_binary_initial_state,
    )

    print("=== CP-03 Encodings and Initial-State Preparation ===")
    for preparer in preparers:
        for num_windows in (1, 2):
            art = preparer(num_windows=num_windows)
            metrics = measure_preparation_resources(art)
            sv = Statevector.from_instruction(art.circuit)
            probs = np.abs(sv.data) ** 2
            feasible = set(art.encoding.joint_feasible_indices(num_windows))
            nonzero = {i for i, p in enumerate(probs) if p > 1e-12}
            assert nonzero == feasible

            u_mat = Operator(art.single_window_unitary).data
            u_err = float(
                np.max(
                    np.abs(
                        u_mat.conj().T @ u_mat
                        - np.eye(1 << art.encoding.qubits_per_window)
                    )
                )
            )
            rt = QuantumCircuit(art.encoding.qubits_per_window)
            rt.append(art.single_window_unitary, range(art.encoding.qubits_per_window))
            rt.append(art.single_window_inverse, range(art.encoding.qubits_per_window))
            rt_err = float(
                np.linalg.norm(
                    Statevector.from_instruction(rt).data
                    - np.eye(1 << art.encoding.qubits_per_window)[0]
                )
            )

            print(
                f"\n[{metrics.encoding_name} | L={num_windows} window(s)] "
                f"qubits={metrics.logical_qubits}, method={metrics.method}"
            )
            print(
                f"  Before decompose: depth={metrics.depth_before_transpilation}, "
                f"ops={metrics.gate_counts_before_transpilation}"
            )
            print(
                f"  Elementary decomp: depth={metrics.decomposed_depth}, "
                f"ops={metrics.decomposed_gate_counts}, "
                f"two_qubit_gates={metrics.two_qubit_gate_count}"
            )
            print(
                f"  Statevector check: feasible_states={len(nonzero)}, "
                f"norm={np.sum(probs):.12f}, "
                f"unitary_err={u_err:.2e}, roundtrip_err={rt_err:.2e}"
            )


if __name__ == "__main__":
    main()
