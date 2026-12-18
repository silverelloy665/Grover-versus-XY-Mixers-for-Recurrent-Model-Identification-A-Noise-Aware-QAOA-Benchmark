"""CP-04 verification and resource benchmark for cost layers and switching oracles."""

from __future__ import annotations

import itertools

import numpy as np
from qiskit.quantum_info import Operator

from qaoa_model_selection.circuits import (
    build_binary_switching_oracle_circuit,
    build_cost_layer,
    measure_cost_layer_resources,
)
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
    joint_codewords_to_qiskit_index,
)
from qaoa_model_selection.optimisation import evaluate_objective


def main() -> None:
    """Verify all 25 feasible phases, 64 binary oracle pairs, and resource counts."""
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_switch = 0.05
    angles = (0.1, 0.37, 0.8)
    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())

    print("=== CP-04 Cost Hamiltonians & Switching Oracles ===")
    print("Actual CP-01 raw reconstruction matrix D_raw (shape 2x5):")
    print(np.array2string(raw_costs, precision=6, suppress_small=False))
    print(f"Switching penalty gamma_switch = {gamma_switch}")

    # 1. Phase verification across theta in {0.1, 0.37, 0.8}
    print("\n--- Max 25-pair phase errors across encodings & QAOA angles ---")
    for enc in encodings:
        for theta in angles:
            art = build_cost_layer(enc, raw_costs, gamma_switch, theta)
            diag = np.diag(Operator(art.circuit).data)
            max_err = 0.0
            for i, j in itertools.product(range(5), repeat=2):
                idx = joint_codewords_to_qiskit_index(
                    enc.encode_sequence((labels[i], labels[j]))
                )
                c_ij = evaluate_objective(
                    raw_costs, (i, j), switching_penalty=gamma_switch
                ).total_cost
                shifted = np.exp(-1j * theta * art.omitted_global_phase_energy) * diag[idx]
                err = abs(shifted - np.exp(-1j * theta * c_ij))
                max_err = max(max_err, float(err))
            print(f"  {enc.name:<13s} | theta={theta:<4.2f} | max_phase_err={max_err:.3e}")

    # 2. Print 25-pair verification summary at theta = 0.37
    theta_ref = 0.37
    diags = {}
    offsets = {}
    for enc in encodings:
        art = build_cost_layer(enc, raw_costs, gamma_switch, theta_ref)
        diags[enc.name] = np.diag(Operator(art.circuit).data)
        offsets[enc.name] = art.omitted_global_phase_energy

    print(f"\n--- All 25 feasible assignment phase checks (theta={theta_ref}) ---")
    for i, j in itertools.product(range(5), repeat=2):
        seq = (labels[i], labels[j])
        c_ij = evaluate_objective(raw_costs, (i, j), switching_penalty=gamma_switch).total_cost
        target = np.exp(-1j * theta_ref * c_ij)
        errs = {}
        for enc in encodings:
            idx = joint_codewords_to_qiskit_index(enc.encode_sequence(seq))
            shifted = np.exp(-1j * theta_ref * offsets[enc.name]) * diags[enc.name][idx]
            errs[enc.name] = abs(shifted - target)
        print(
            f"  {seq[0]}->{seq[1]} | C={c_ij:9.6f} | "
            f"err_OH={errs['one_hot']:.2e} "
            f"err_DW={errs['domain_wall']:.2e} "
            f"err_BG={errs['binary_grover']:.2e}"
        )

    # 3. 64-state binary XOR equality oracle verification
    oracle = build_binary_switching_oracle_circuit(gamma_switch, theta_ref)
    oracle_diag = np.diag(Operator(oracle).data)
    eq_errs = []
    neq_errs = []
    for x0, x1 in itertools.product(range(8), repeat=2):
        idx = x0 + (x1 << 3)
        if x0 == x1:
            eq_errs.append(abs(oracle_diag[idx] - np.exp(1j * theta_ref * gamma_switch)))
        else:
            neq_errs.append(abs(oracle_diag[idx] - 1.0))
    print(
        f"\n--- Binary XOR equality oracle (64 pairs, theta={theta_ref}) ---\n"
        f"  8 equal pairs max err:   {max(eq_errs):.3e}\n"
        f"  56 unequal pairs max err:{max(neq_errs):.3e}"
    )

    # 4. Fixed-basis resource measurements
    print("\n--- Cost-layer resource measurements (basis=('u', 'cx'), opt_level=0) ---")
    for enc in encodings:
        art = build_cost_layer(enc, raw_costs, gamma_switch, theta_ref)
        m = measure_cost_layer_resources(art, basis_gates=("u", "cx"))
        print(
            f"\n[{m.encoding_name}] qiskit={m.qiskit_version}, qubits={m.logical_qubits}"
        )
        print(
            f"  Abstract: depth={m.abstract_depth}, gates={m.abstract_gate_count}, "
            f"ops={m.abstract_gate_counts}"
        )
        print(
            f"  Special ops before decomp: cp={m.controlled_phase_count}, "
            f"cx={m.cnot_count_before_decomp}, mcphase/diag={m.multi_controlled_or_diagonal_count}"
        )
        print(
            f"  Decomposed ({','.join(m.decomposed_basis)}, opt={m.optimization_level}): "
            f"depth={m.decomposed_depth}, ops={m.decomposed_gate_counts}, "
            f"two_qubit_gates={m.decomposed_two_qubit_gate_count}, cx={m.decomposed_cnot_count}"
        )


if __name__ == "__main__":
    main()
