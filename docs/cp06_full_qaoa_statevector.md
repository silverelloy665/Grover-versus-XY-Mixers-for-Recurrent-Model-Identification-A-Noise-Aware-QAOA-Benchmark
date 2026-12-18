# CP-06: Full QAOA Circuit Integration and Ideal Statevector Verification

## 1. Mathematical Circuit Definition and Parameter Conventions

Given the raw weak-form reconstruction matrix $D \in \mathbb{R}^{2 \times 5}$ from CP-01 and switching penalty $\gamma_s = 0.05$, the classical objective over the $25$ feasible joint assignments $(i, j) \in \{0, \dots, 4\}^2$ is:

$$
C(i, j) = D_{1i} + D_{2j} + \gamma_s \mathbf{1}(i \neq j).
$$

A $p$-layer QAOA circuit prepares the state:

$$
|\psi_p(\boldsymbol{\gamma}, \boldsymbol{\beta})\rangle
=
U_M(\beta_p)\,U_C(\gamma_p)\cdots U_M(\beta_1)\,U_C(\gamma_1)\,|\psi_0\rangle,
$$

with $p = 0$ producing only the uniform $25$-state feasible superposition $|\psi_0\rangle$. We strictly distinguish:
- $\gamma_s = 0.05$: classical objective switching penalty,
- $\gamma_\ell \in \mathbb{R}$: cost-layer phase angle for layer $\ell \in \{1, \dots, p\}$,
- $\beta_\ell \in \mathbb{R}$: mixer-layer rotation angle for layer $\ell \in \{1, \dots, p\}$.

All circuits are unitary and contain no measurements or resets.

## 2. Encoding-Specific Integration

`build_qaoa_circuit` in `src/qaoa_model_selection/circuits/qaoa.py` composes the CP-03, CP-04, and CP-05 modules directly without modification:
- **One-Hot XY (`10` qubits)**: CP-03 `StatePreparation` ($|W_5\rangle^{\otimes 2}$), CP-04 single-qubit data phases + `cp` switching terms, and CP-05 first-order even–odd product-formula XY path mixer.
- **Domain-Wall (`8` qubits)**: CP-03 `StatePreparation` ($|\psi_0^{\mathrm{DW}}\rangle^{\otimes 2}$), CP-04 telescopic data + cross-window switching terms, and CP-05 first-order even–odd product-formula conditional-`RX` path mixer.
- **Binary Grover-Style (`6` qubits)**: CP-03 `StatePreparation` ($|s_5\rangle^{\otimes 2}$, retaining $U$ and $U^\dagger$), CP-04 5-model polynomial + direct XOR equality oracle, and CP-05 rank-one Grover-style projector mixer $U e^{-i\beta|000\rangle\langle 000|} U^\dagger$ (not Grover amplitude-amplification search).

The one-hot and domain-wall mixers remain **first-order product-formula approximations** to $e^{-i\beta H_{\mathrm{path}}}$ (sharing identical 25-dimensional feasible-subspace evolution), whereas the binary mixer implements exact rank-one projector evolution $e^{-i\beta |s_5\rangle\langle s_5|}$.

## 3. Ideal Statevector Simulation Methodology & Smoke-Test Parameters

`evaluate_qaoa_statevector` evolves the integrated circuit with `qiskit.quantum_info.Statevector.from_instruction` and decodes probabilities using CP-03's MSB-first `joint_codewords_to_qiskit_index` mapping (never assuming Qiskit's printed bitstrings match codeword order without explicit conversion).

### Smoke-Test Angle Schedules (Unoptimized)

Because the raw matrix entries span $[2.35 \times 10^{-5},\, 27.82]$ (and $C(i, j) \in [0.050108,\, 36.488788]$), we use small deterministic smoke-test angles in $\mathcal{O}(0.1\text{–}0.35)$ radians so cost phases vary smoothly across low- and intermediate-energy states:

| Depth $p$ | $\boldsymbol{\gamma}$ | $\boldsymbol{\beta}$ | Purpose |
| :---: | :--- | :--- | :--- |
| `0` | `()` | `()` | Initial-state preparation baseline ($P = 1/25$ uniform) |
| `1` | `(0.20,)` | `(0.30,)` | Single-layer cost + mixer integration check |
| `2` | `(0.15, 0.25)` | `(0.35, 0.20)` | Multi-layer independent-angle ordering check |

These parameters are strictly **unoptimized smoke-test values**; no parameter optimization or grid search was performed.

## 4. Actual Executed Results ($p = 0, 1, 2$)

Run:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp06_qaoa_statevector.py
```

- **CP-02 Classical Reference**: Optimum `('B', 'D')` with $C^\star = 0.05010764$; runner-up `('B', 'E')` with $C_2 = 0.62093738$ (optimality gap $0.57082975$).
- **Uniform $p = 0$ Expectation**: $\frac{1}{25}\sum_{i,j} C(i, j) = 13.101856$.

| Encoding | $p$ | Norm Error | $P(\text{Feasible})$ | $P(\text{Invalid})$ | $P(\text{B, D})$ | $\langle C \rangle$ | $\langle C \rangle - C^\star$ | 25D Amp Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `one_hot` | `0` | `9.55e-15` | `1.00000000` | `8.93e-30` | `0.040000` | `13.101856` | `13.051749` | `5.77e-15` |
| `one_hot` | `1` | `9.77e-15` | `1.00000000` | `8.93e-30` | `0.001509` | `12.688261` | `12.638153` | `5.83e-15` |
| `one_hot` | `2` | `9.55e-15` | `1.00000000` | `8.93e-30` | `0.003813` | `15.568122` | `15.518015` | `5.69e-15` |
| `domain_wall` | `0` | `6.66e-15` | `1.00000000` | `1.92e-30` | `0.040000` | `13.101856` | `13.051749` | `3.67e-15` |
| `domain_wall` | `1` | `7.33e-15` | `1.00000000` | `1.93e-30` | `0.001509` | `12.688261` | `12.638153` | `4.08e-15` |
| `domain_wall` | `2` | `5.44e-15` | `1.00000000` | `1.91e-30` | `0.003813` | `15.568122` | `15.518015` | `3.26e-15` |
| `binary_grover` | `0` | `4.44e-16` | `1.00000000` | `2.46e-32` | `0.040000` | `13.101856` | `13.051749` | `5.58e-16` |
| `binary_grover` | `1` | `6.66e-16` | `1.00000000` | `1.05e-31` | `0.022126` | `13.340645` | `13.290537` | `1.60e-15` |
| `binary_grover` | `2` | `4.44e-16` | `1.00000000` | `1.46e-31` | `0.020987` | `14.662971` | `14.612863` | `2.42e-15` |

All circuits satisfy normalization (`< 1e-12`), feasible-subspace preservation (`P(Feasible) = 1` within `1e-12`), $\langle C \rangle \ge C^\star$, and exact amplitude agreement (after restoring each cost layer's omitted constant phase offset) against an independent $25$-dimensional reduced feasible-subspace matrix evolution (`<= 5.83e-15`).

## 5. Limitations and Hardware Distinction

1. **Classical tractability**: The two-window model-selection objective is solved to exact global optimality classically in $\mathcal{O}(L M^2)$ polynomial time via CP-02 dynamic programming; no quantum advantage or speedup is claimed.
2. **Unoptimized smoke-test angles**: Because $\boldsymbol{\gamma}$ and $\boldsymbol{\beta}$ are fixed smoke-test values rather than variationally optimized angles, $\langle C \rangle$ and $P(\text{B, D})$ do not reflect optimized QAOA performance.
3. **Ideal simulation vs. hardware**: Ideal `Statevector` simulation assumes noiseless gates, all-to-all connectivity, and infinite shot precision; physical execution on noisy heavy-hex IBM Quantum backends (`ibm_fez`, `ibm_marrakesh`) introduces gate errors, readout noise, and routing overhead that are deferred to future checkpoints.
