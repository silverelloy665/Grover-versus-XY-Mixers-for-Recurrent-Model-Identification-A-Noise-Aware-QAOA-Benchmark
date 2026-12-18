"""CP-05 numerical verification and 3-stage resource benchmark for QAOA mixers."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Operator, Statevector

from qaoa_model_selection.circuits import (
    binary_grover_hamiltonian_matrix,
    build_mixer,
    build_preparation_plus_mixer_circuit,
    exact_hamiltonian_evolution,
    measure_stage_resources,
    path_graph_hamiltonian_matrix,
)
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)


def main() -> None:
    """Verify unitarity, subspace leakage, Hamiltonian errors, and resources."""
    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())
    betas = (0.0, 0.1, 0.25, 0.5, 1.0)
    h_path = path_graph_hamiltonian_matrix(num_models=5)

    print("=== CP-05 Constraint-Preserving QAOA Mixers ===")

    # 1. Single-window unitarity, leakage, and Hamiltonian approximation errors
    print("\n--- Single-window unitarity, leakage, and Hamiltonian comparison ---")
    for enc in encodings:
        valid_idx = list(enc.valid_indices())
        dim = 1 << enc.qubits_per_window
        invalid_idx = [i for i in range(dim) if i not in valid_idx]

        if isinstance(enc, BinaryGroverEncoding):
            h_ref_full = binary_grover_hamiltonian_matrix(enc)
        else:
            h_ref_full = None

        print(f"\n[{enc.name}] qubits={enc.qubits_per_window}")
        for beta in betas:
            mix = build_mixer(enc, beta=beta, num_windows=1)
            u_mat = Operator(mix.circuit).data
            u_err = float(np.max(np.abs(u_mat.conj().T @ u_mat - np.eye(dim))))
            leak = float(np.max(np.abs(u_mat[np.ix_(invalid_idx, valid_idx)])))

            if h_ref_full is not None:
                u_exact_full = exact_hamiltonian_evolution(h_ref_full, beta)
                ham_err = float(np.linalg.norm(u_mat - u_exact_full, ord=2))
                err_label = f"exact_proj_err={ham_err:.3e}"
            else:
                u_exact_5 = exact_hamiltonian_evolution(h_path, beta)
                u_sub = u_mat[np.ix_(valid_idx, valid_idx)]
                pf_err = float(np.linalg.norm(u_sub - u_exact_5, ord=2))
                err_label = f"pf_err(1step)={pf_err:.6f}"

            print(
                f"  beta={beta:<4.2f} | unitary_err={u_err:.2e} | "
                f"max_leak={leak:.2e} | {err_label}"
            )

    # 2. Two-window 25-state leakage & repeated mixer check at beta=0.25
    print("\n--- Two-window 25-state invariance & repeated application (beta=0.25) ---")
    beta_ref = 0.25
    for enc in encodings:
        prep, mix, _ = build_preparation_plus_mixer_circuit(
            enc, beta=beta_ref, num_windows=2
        )
        dim2 = 1 << enc.total_qubits(2)
        feasible2 = set(enc.joint_feasible_indices(2))
        invalid_mask = np.array([i not in feasible2 for i in range(dim2)], dtype=bool)

        max_basis_leak = 0.0
        for idx in feasible2:
            ket = np.zeros(dim2, dtype=np.complex128)
            ket[idx] = 1.0
            sv_out = Statevector(ket).evolve(mix.circuit)
            probs = np.abs(sv_out.data) ** 2
            max_basis_leak = max(max_basis_leak, float(np.sum(probs[invalid_mask])))

        sv_rep = Statevector.from_instruction(prep.circuit)
        for _ in range(5):
            sv_rep = sv_rep.evolve(mix.circuit)
        rep_leak = float(np.sum((np.abs(sv_rep.data) ** 2)[invalid_mask]))
        print(
            f"  {enc.name:<13s} | max_25_basis_leak={max_basis_leak:.3e} | "
            f"5x_repeated_leak={rep_leak:.3e}"
        )

    # 3. Independent 3-stage resource measurements (L=2 windows, beta=0.25)
    print(
        "\n--- Independent 3-stage resource measurements "
        "(L=2, beta=0.25, basis=('u','cx'), opt=0) ---"
    )
    for enc in encodings:
        prep, mix, combined = build_preparation_plus_mixer_circuit(
            enc, beta=beta_ref, num_windows=2
        )
        stages = (
            measure_stage_resources(
                prep.circuit, "preparation", enc.name, 2, "StatePreparation (CP-03)"
            ),
            measure_stage_resources(
                mix.circuit, "mixer", enc.name, 2, mix.interaction_structure
            ),
            measure_stage_resources(
                combined,
                "preparation_plus_mixer",
                enc.name,
                2,
                f"Prep + {mix.interaction_structure}",
            ),
        )
        print(f"\n[{enc.name}] (qiskit={stages[0].qiskit_version}, qubits={stages[0].logical_qubits})")
        for m in stages:
            print(
                f"  {m.stage_name:<22s} | abs_depth={m.abstract_depth:<2d} "
                f"abs_ops={m.abstract_gate_counts} (abs_mc={m.abstract_multi_controlled_count}) | "
                f"decomp_depth={m.decomposed_depth:<3d} u={m.decomposed_u_count:<3d} "
                f"cx={m.decomposed_cnot_count:<3d} other_2q={m.other_two_qubit_gate_count} "
                f"mc={m.decomposed_multi_controlled_count}"
            )


if __name__ == "__main__":
    main()
