# CP-05: Constraint-Preserving QAOA Mixer Implementation

## 1. Common Feasible-Subspace Invariance Condition

For each encoding, the mixer unitary $U_M(\beta) = e^{-i\beta H_M}$ must preserve the feasible subspace $\mathcal{F}$ for all $\beta \in \mathbb{R}$:

$$
P_{\mathcal{F}}^{\perp}\, U_M(\beta)\, P_{\mathcal{F}} = 0, \qquad U_M(\beta)^\dagger U_M(\beta) = I,
$$

where $P_{\mathcal{F}}$ projects onto the $5$-dimensional single-window feasible basis (and the $25$-dimensional two-window tensor-product subspace). Multi-window mixers apply independent single-window mixers on registers `w0` and `w1`.

## 2. Three Mixer Hamiltonians and Circuit Realizations

### A. One-Hot XY Path Mixer ($n = 5$ qubits/window)

- **Exact Hamiltonian**:
  $$H_M^{\mathrm{OH}} = \frac{1}{2}\sum_{j=1}^{4} \left( X_j X_{j+1} + Y_j Y_{j+1} \right),$$
  which conserves total Hamming weight and acts on the $5$ single-excitation states $\{|10000\rangle, |01000\rangle, |00100\rangle, |00010\rangle, |00001\rangle\}$ as the $5$-node path-graph adjacency matrix $H_{\mathrm{path}}$.
- **Qiskit convention & product formula**: In Qiskit, `XXPlusYYGate(theta)` implements $\exp\!\big(-i\frac{\theta}{4}(XX + YY)\big) = \exp\!\big(-i\frac{\theta}{2} H_{\mathrm{edge}}\big)$, so each edge receives angle $\theta = 2\beta$. Because adjacent edges do not commute, we use a first-order even–odd Lie–Trotter product formula:
  1. Even edges: `(1, 2), (3, 4)` $\to$ wires `(w[4], w[3])` and `(w[2], w[1])`.
  2. Odd edges: `(2, 3), (4, 5)` $\to$ wires `(w[3], w[2])` and `(w[1], w[0])`.
  Each `XXPlusYYGate` conserves Hamming weight individually, so the product-formula unitary preserves $\mathcal{F}$ **exactly** (zero leakage), while differing from $e^{-i\beta H_{\mathrm{path}}}$ by an $\mathcal{O}(\beta^2)$ Trotter error.

### B. Domain-Wall Path Mixer ($n = 4$ qubits/window)

- **Exact Hamiltonian**: On the ordered monotonic basis $|w_0\rangle=|0000\rangle, |w_1\rangle=|1000\rangle, |w_2\rangle=|1100\rangle, |w_3\rangle=|1110\rangle, |w_4\rangle=|1111\rangle$:
  $$H_M^{\mathrm{DW}} = \sum_{j=0}^{3} \left(|w_j\rangle\langle w_{j+1}| + |w_{j+1}\rangle\langle w_j|\right).$$
- **Conditional bit-flip circuit**: Each transition $T_j$ implements $\exp\!\big(-i\beta(|w_j\rangle\langle w_{j+1}| + |w_{j+1}\rangle\langle w_j|)\big)$ via controlled `RX(2 * beta)` (since $RX(2\beta) = e^{-i\beta X}$), using `X`-conjugation for zero-controls (`q_k = 0`) and direct control for one-controls (`q_k = 1`):
  - $T_0$: flip $q_1$ (`w[3]`) conditioned on $q_2 = 0$ (`w[2]`).
  - $T_1$: flip $q_2$ (`w[2]`) conditioned on $q_1 = 1, q_3 = 0$ (`w[3]=1, w[1]=0`).
  - $T_2$: flip $q_3$ (`w[1]`) conditioned on $q_2 = 1, q_4 = 0$ (`w[2]=1, w[0]=0`).
  - $T_3$: flip $q_4$ (`w[0]`) conditioned on $q_3 = 1$ (`w[1]`).
  Applying even transitions `(T_0, T_2)` followed by odd transitions `(T_1, T_3)` yields a first-order product-formula approximation to $e^{-i\beta H_M^{\mathrm{DW}}}$ that preserves the feasible subspace $\mathcal{F}$ with zero leakage, while matching the One-Hot even–odd product formula identically on $\mathcal{F}$ (with the same $\mathcal{O}(\beta^2)$ Trotter discrepancy relative to $e^{-i\beta H_{\mathrm{path}}}$).

### C. Binary Grover-Style Mixer ($n = 3$ qubits/window)

- **Exact Hamiltonian**: Using the CP-03 equal-superposition state $|s_5\rangle = U|000\rangle = \frac{1}{\sqrt{5}}\sum_{m=0}^4 |m\rangle$:
  $$H_M^B = |s_5\rangle\langle s_5|, \qquad U_M^B(\beta) = e^{-i\beta |s_5\rangle\langle s_5|} = U\,e^{-i\beta |000\rangle\langle 000|}\,U^\dagger.$$
- **Circuit ordering**: Because matrix multiplication acts right-to-left, the circuit appends left-to-right:
  1. $U^\dagger$ (`single_window_inverse` from CP-03),
  2. `X` on all 3 qubits $\to$ `mcp(-beta, [w[0], w[1]], w[2])` $\to$ `X` on all 3 qubits,
  3. $U$ (`single_window_unitary` from CP-03).
  This implements the rank-one Grover-style mixer unitary (not Grover amplitude-amplification search) with zero Trotter error relative to $e^{-i\beta |s_5\rangle\langle s_5|}$, and leaves invalid states $\{101, 110, 111\}$ invariant with phase $1$.

## 3. Numerical Verification & Product-Formula Approximation Errors

Run:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp05_mixer_verification.py
```

### Single-Window Unitarity, Leakage, and Reference Hamiltonian Error

| Encoding | $\beta$ | Unitary Error $\|U^\dagger U - I\|_\infty$ | Max Subspace Leakage | Reference Error $\|U_{\text{circ}}|_{\mathcal F} - e^{-i\beta H_{\text{ref}}}\|_2$ |
| :--- | :---: | :---: | :---: | :---: |
| `one_hot` | `0.00` | `0.00e+00` | `0.00e+00` | `0.000000` (identity) |
| `one_hot` | `0.10` | `6.66e-16` | `0.00e+00` | `0.007061` (1-step PF) |
| `one_hot` | `0.25` | `3.33e-16` | `0.00e+00` | `0.043812` (1-step PF) |
| `one_hot` | `0.50` | `2.22e-16` | `0.00e+00` | `0.170713` (1-step PF) |
| `one_hot` | `1.00` | `4.44e-16` | `0.00e+00` | `0.614041` (1-step PF) |
| `domain_wall` | `0.00` | `0.00e+00` | `0.00e+00` | `0.000000` (identity) |
| `domain_wall` | `0.10` | `6.66e-16` | `6.94e-18` | `0.007061` (1-step PF) |
| `domain_wall` | `0.25` | `6.66e-16` | `1.54e-33` | `0.043812` (1-step PF) |
| `domain_wall` | `0.50` | `4.44e-16` | `2.70e-33` | `0.170713` (1-step PF) |
| `domain_wall` | `1.00` | `4.44e-16` | `2.78e-17` | `0.614041` (1-step PF) |
| `binary_grover` | `0.00` | `0.00e+00` | `0.00e+00` | `0.000e+00` (exact) |
| `binary_grover` | `0.10` | `8.89e-16` | `3.97e-16` | `1.112e-15` (exact) |
| `binary_grover` | `0.25` | `8.89e-16` | `3.10e-16` | `1.106e-15` (exact) |
| `binary_grover` | `0.50` | `1.78e-15` | `3.51e-16` | `1.279e-15` (exact) |
| `binary_grover` | `1.00` | `1.78e-15` | `3.89e-16` | `1.336e-15` (exact) |

Two-window ($L=2, \beta=0.25$) verification across all 25 feasible joint states and 5 repeated mixer applications confirmed leakage $\le 8.93 \times 10^{-30}$ across all three encodings.

## 4. Independent Pre-Routing Three-Stage Resource Comparison ($L = 2, \beta = 0.25$)

Fixed-basis pre-routing decomposition uses `qiskit == 2.3.1`, `transpile(..., basis_gates=['u', 'cx'], optimization_level=0)` (these are **pre-routing logical estimates**, not hardware costs):

| Encoding | Qubits | Stage | Abstract Depth | Abstract Gates | Abstract MC Gates | Pre-Routing Depth | Pre-Routing `u` | Pre-Routing `cx` | Other 2Q |
| :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `one_hot` | `10` | `preparation` | `1` | `state_preparation: 2` | `0` | `53` | `62` | `52` | `0` |
| `one_hot` | `10` | `mixer` | `2` | `xx_plus_yy: 8` | `0` | `17` | `96` | `16` | `0` |
| `one_hot` | `10` | `preparation_plus_mixer` | `3` | `state_preparation: 2, xx_plus_yy: 8` | `0` | `69` | `158` | `68` | `0` |
| `domain_wall` | `8` | `preparation` | `1` | `state_preparation: 2` | `0` | `23` | `30` | `22` | `0` |
| `domain_wall` | `8` | `mixer` | `8` | `x: 12, crx: 4, ccrx: 4` | `4` | `38` | `84` | `40` | `0` |
| `domain_wall` | `8` | `preparation_plus_mixer` | `9` | `state_preparation: 2, x: 12, crx: 4, ccrx: 4` | `4` | `61` | `114` | `62` | `0` |
| `binary_grover` | `6` | `preparation` | `1` | `state_preparation: 2` | `0` | `4` | `10` | `4` | `0` |
| `binary_grover` | `6` | `mixer` | `5` | `x: 12, state_preparation: 2, state_preparation_dg: 2, mcphase: 2` | `2` | `21` | `46` | `20` | `0` |
| `binary_grover` | `6` | `preparation_plus_mixer` | `6` | `x: 12, state_preparation: 4, state_preparation_dg: 2, mcphase: 2` | `2` | `25` | `56` | `24` | `0` |

## 5. Known Limitations

1. **Product-formula approximation**: First-order even–odd splitting in the One-Hot and Domain-Wall mixers matches $e^{-i\beta H_{\mathrm{path}}}$ up to $\mathcal{O}(\beta^2)$ error (e.g., `0.043812` at $\beta = 0.25$); higher-order or multi-step Trotterization increases gate depth.
2. **Pre-routing logical estimates only**: Unrouted `['u', 'cx']` counts do not account for IBM Quantum heavy-hex coupling maps (`ibm_fez`, `ibm_marrakesh`), native gate sets, or SWAP routing; routed two-qubit counts on heavy-hex hardware are typically 2–3× higher than pre-routing estimates and must not be treated as hardware costs.
3. **Full QAOA loop deferred**: Multi-layer $p$-depth QAOA parameter optimization and noise-aware simulations are outside CP-05.
