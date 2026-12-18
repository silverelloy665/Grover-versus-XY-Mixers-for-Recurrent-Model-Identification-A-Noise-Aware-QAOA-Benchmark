# CP-04: Exact Cost Hamiltonians and Switching Oracles

## 1. Common Objective and Cost-Unitary Convention

Using the actual raw weak-form reconstruction matrix $D \in \mathbb{R}^{2 \times 5}$ regenerated from CP-01 (`A, B, C, D, E`) and classical switching penalty $\gamma_s = 0.05$:

```text
D_raw =
[[9.443227e+00, 2.350811e-05, 7.819107e+00, 2.781942e+01, 2.003633e+00],
 [6.417129e+00, 2.616377e+00, 8.619367e+00, 8.412836e-05, 5.709139e-01]]
```

For feasible model assignments $(i, j) \in \{0, \dots, 4\}^2$, the objective is:

$$
C(i, j) = D_{1i} + D_{2j} + \gamma_s \mathbf{1}(i \neq j),
$$

and for QAOA angle $\theta_{\mathrm{QAOA}} \in \mathbb{R}$, the cost unitary is:

$$
U_C(\theta_{\mathrm{QAOA}}) = e^{-i \theta_{\mathrm{QAOA}} C}.
$$

In Qiskit, `p(phi, q)` implements $\mathrm{diag}(1, e^{i\phi})$ and `cp(phi, q_0, q_1)` implements $\mathrm{diag}(1, 1, 1, e^{i\phi})$, so a Hamiltonian term $w q$ (or $w q_0 q_1$) corresponds to gate angle $\phi = -\theta_{\mathrm{QAOA}} w$.

## 2. Qiskit Bit-Ordering Convention

Per CP-03, MSB-first codewords $c = c_0 c_1 \dots c_{n-1}$ place logical bit $c_j$ (or $q_{t, j+1}$) on Qiskit wire `w_t[n - 1 - j]`. Two-window registers `QuantumCircuit(w0, w1)` place `w0` on bits `[0 : n]` and `w1` on bits `[n : 2n]`.

## 3. Encoding-Specific Cost Formulations & Global-Phase Treatment

### A. One-Hot Encoding ($n = 5$ qubits/window)

With assignment bits $y_{t,m} \in \{0, 1\}$ on wire `w_t[4 - m]`:

$$
C_{\mathrm{OH}} = \sum_{t=0}^{1}\sum_{m=0}^{4} D_{t,m} y_{t,m} + \gamma_s\left(1 - \sum_{m=0}^{4} y_{0,m} y_{1,m}\right).
$$

- **Data gates**: `p(-theta * D[t, m], w_t[4 - m])`.
- **Switching gates**: `cp(+theta * gamma_s, w_0[4 - m], w_1[4 - m])`.
- **Omitted global-phase energy**: $c_0^{\mathrm{OH}} = (L - 1)\gamma_s = 0.05$.

### B. Domain-Wall Encoding ($n = 4$ qubits/window)

Using indicators $I_A = 1 - q_1$, $I_B = q_1 - q_2$, $I_C = q_2 - q_3$, $I_D = q_3 - q_4$, $I_E = q_4$, with $q_{t,j}$ on wire `w_t[4 - j]`:

- **Data cost** (telescopic sum):
  $$C_{\mathrm{data}, t} = D_{t,A} + (D_{t,B} - D_{t,A}) q_{t,1} + (D_{t,C} - D_{t,B}) q_{t,2} + (D_{t,D} - D_{t,C}) q_{t,3} + (D_{t,E} - D_{t,D}) q_{t,4}.$$
- **Switching cost**: From the exact same-model indicator on valid domain-wall states:
  $$\delta_t = 1 - q_{t,1} - q_{t+1,1} + 2\sum_{j=1}^{4} q_{t,j} q_{t+1,j} - \sum_{j=1}^{3} \left( q_{t,j} q_{t+1,j+1} + q_{t,j+1} q_{t+1,j} \right),$$
  we obtain $C_{\mathrm{switch}, t} = \gamma_s (1 - \delta_t)$, whose constant $1 - 1 = 0$ cancels cleanly:
  $$C_{\mathrm{switch}, t} = \gamma_s \left[ q_{t,1} + q_{t+1,1} - 2\sum_{j=1}^{4} q_{t,j} q_{t+1,j} + \sum_{j=1}^{3} \left( q_{t,j} q_{t+1,j+1} + q_{t,j+1} q_{t+1,j} \right) \right].$$
- **Omitted global-phase energy**: $c_0^{\mathrm{DW}} = \sum_{t=0}^{L-1} D_{t,A} = 15.860356$.

### C. Binary Encoding ($n = 3$ qubits/window)

With MSB-first bits $(a, b, c)$ on wires `(w_t[2], w_t[1], w_t[0])`:

- **Data polynomial** (exact on `{000, 001, 010, 011, 100}`):
  $$C_{\mathrm{data}, t} = D_A + (D_E - D_A)a + (D_C - D_A)b + (D_B - D_A)c + (D_A - D_B - D_C + D_D)bc.$$
- **Direct XOR switching oracle**:
  1. Compute `w1[k] ^= w0[k]` via `cx(w0[k], w1[k])` for $k \in \{0, 1, 2\}$.
  2. Apply phase $+\theta_{\mathrm{QAOA}}\gamma_s$ conditional on `w1 == |000>` via `X`-conjugated `mcp(+theta * gamma_s, [w1[0], w1[1]], w1[2])`.
  3. Uncompute the three `cx` gates.

  Since
  $$e^{-i\theta\gamma_s(1 - \delta_{\mathrm{equal}})} = e^{-i\theta\gamma_s}\, e^{+i\theta\gamma_s \delta_{\mathrm{equal}}},$$
  applying $+\theta\gamma_s$ on the zero-XOR state implements the exact switching unitary on all $64$ three-bit input pairs up to discarded global phase $e^{-i\theta\gamma_s}$.
- **Omitted global-phase energy**: $c_0^{\mathrm{BG}} = \sum_{t=0}^{L-1} D_{t,A} + (L - 1)\gamma_s = 15.910356$.

## 4. Verification & Fixed-Basis Resource Comparison

Run:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp04_cost_layer_verification.py
```

- **Phase & energy equivalence**: Across $\theta \in \{0.1, 0.37, 0.8\}$ and all $25$ feasible pairs, all three circuits matched $e^{-i\theta C(i, j)}$ (after restoring $c_0$) to maximum error $\le 4.441 \times 10^{-15}$, remained strictly diagonal and unitary ($U_C^\dagger U_C = I$), and emitted zero switching phases when $\gamma_s = 0$.
- **64-pair binary XOR oracle**: Verified at $\theta = 0.37$ across all $64$ input pairs (valid and invalid) with max error $1.110 \times 10^{-16}$.
- **Pre-routing logical resource measurements** (`qiskit == 2.3.1`, `transpile(..., basis_gates=['u', 'cx'], optimization_level=0)`; not routed hardware costs):

| Encoding | Logical Qubits | Abstract Depth | Abstract Gate Counts | Pre-Decomp `cp` / `cx` / `mcphase` | Pre-Routing `{u, cx}` Depth | Pre-Routing `{u, cx}` Counts | Pre-Routing Two-Qubit (`cx`) Gates |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| `one_hot` | `10` | `2` | `p: 10, cp: 5` (15) | `5 / 0 / 0` | `6` | `u: 25, cx: 10` | `10` |
| `domain_wall` | `8` | `6` | `p: 10, cp: 10` (20) | `10 / 0 / 0` | `19` | `u: 40, cx: 20` | `20` |
| `binary_grover` | `6` | `7` | `p: 6, cx: 6, x: 6, cp: 2, mcphase: 1` (21) | `2 / 6 / 1` | `22` | `u: 25, cx: 16` | `16` |

## 5. Known Limitations

1. **Logical pre-routing estimates only**: Reported depths and CNOT counts reflect unrouted logical decomposition into `['u', 'cx']`; routed two-qubit counts on heavy-hex hardware topologies (`ibm_fez`, `ibm_marrakesh`) are typically 2–3× higher than pre-routing estimates and are not yet measured.
2. **Feasible-subspace validity assumption**: One-hot and domain-wall cost expressions match $C(i, j)$ on their feasible subspaces and rely on future constraint-preserving mixers to remain inside those subspaces.
3. **Binary $M = 5$ polynomial**: `build_binary_cost_layer` implements the explicit 5-model `(a, b, c, bc)` polynomial for $M = 5$ on 3 qubits/window.
4. **Mixers deferred**: XY, domain-wall, and Grover-style mixers are not implemented in CP-04.
