"""CP-06 ideal statevector verification across all three encodings (p = 0, 1, 2)."""

from __future__ import annotations

import itertools

import numpy as np

from qaoa_model_selection.circuits import build_qaoa_circuit
from qaoa_model_selection.dynamics import generate_switching_duffing_benchmark
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
    joint_codewords_to_qiskit_index,
)
from qaoa_model_selection.optimisation import solve_exhaustive
from qaoa_model_selection.simulation import (
    evaluate_qaoa_statevector,
    reduced_feasible_subspace_evolution,
)


def main() -> None:
    """Regenerate CP-01/CP-02 reference and run p=0, 1, 2 ideal statevector checks."""
    dataset = generate_switching_duffing_benchmark()
    raw_costs = dataset.cost_result.raw_costs
    labels = dataset.cost_result.candidate_labels
    gamma_s = 0.05

    ex_ref = solve_exhaustive(
        raw_costs, switching_penalty=gamma_s, candidate_labels=labels
    )

    # Fixed deterministic smoke-test angles (not optimized; scaled to raw_costs).
    schedules: tuple[tuple[int, tuple[float, ...], tuple[float, ...]], ...] = (
        (0, (), ()),
        (1, (0.20,), (0.30,)),
        (2, (0.15, 0.25), (0.35, 0.20)),
    )
    encodings = (OneHotEncoding(), DomainWallEncoding(), BinaryGroverEncoding())

    print("=== CP-06 Full QAOA Ideal Statevector Verification ===")
    print("Actual CP-01 raw reconstruction matrix D_raw (shape 2x5):")
    print(np.array2string(raw_costs, precision=6, suppress_small=False))
    print(f"Switching penalty gamma_s = {gamma_s}")
    print(
        f"Classical exact optimum (CP-02): {ex_ref.best_labels} "
        f"with C* = {ex_ref.min_cost:.8f}"
    )
    print(
        f"Classical runner-up (CP-02):     {ex_ref.second_best_labels} "
        f"with C_2 = {ex_ref.runner_up_cost:.8f} (gap = {ex_ref.optimality_gap:.8f})"
    )

    print(
        "\n--- Ideal Statevector Results (Smoke-Test Angles; Not Variationally Optimized) ---"
    )
    header = (
        f"{'Encoding':<14s} | {'p':>1s} | {'Norm Err':>9s} | {'P(Feas)':>10s} | "
        f"{'P(Invalid)':>10s} | {'P(B,D)':>9s} | {'<C>':>10s} | "
        f"{'<C>-C*':>10s} | {'25D Amp Err':>11s}"
    )
    print(header)
    print("-" * len(header))

    for enc in encodings:
        for depth_p, gammas, betas in schedules:
            artifact = build_qaoa_circuit(
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                gammas=gammas,
                betas=betas,
            )
            res = evaluate_qaoa_statevector(artifact)

            psi_25 = reduced_feasible_subspace_evolution(
                encoding=enc,
                cost_matrix=raw_costs,
                switching_penalty=gamma_s,
                gammas=gammas,
                betas=betas,
            )
            amps_25 = np.array(
                [
                    res.statevector.data[
                        joint_codewords_to_qiskit_index(
                            enc.encode_sequence((labels[i], labels[j]))
                        )
                    ]
                    for i, j in itertools.product(range(5), repeat=2)
                ],
                dtype=np.complex128,
            )
            aligned = np.exp(-1j * artifact.omitted_global_phase_energy_sum) * amps_25
            amp_err = float(np.linalg.norm(aligned - psi_25, ord=2))

            print(
                f"{res.encoding_name:<14s} | {res.depth_p:>1d} | "
                f"{res.normalization_error:>9.2e} | {res.feasible_probability:>10.8f} | "
                f"{res.invalid_probability:>10.2e} | {res.optimal_assignment_probability:>9.6f} | "
                f"{res.expected_objective:>10.6f} | {res.expected_objective_gap:>10.6f} | "
                f"{amp_err:>11.2e}"
            )


if __name__ == "__main__":
    main()
