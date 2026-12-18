# CP-03: Quantum State Encodings and Initial-State Preparation

## 1. Encoding Mappings and Validity Conditions

All codewords below are expressed in conventional left-to-right (most-significant-bit-first, MSB-first) notation $c = c_0 c_1 \dots c_{n-1}$ over the five candidate governing models $M = 5$ (`A, B, C, D, E`).

### A. One-Hot Encoding ($n = M = 5$ qubits/window)

| Model | Codeword | Basis Index |
| :---: | :---: | :---: |
| `A` | `10000` | `16` |
| `B` | `01000` | `8` |
| `C` | `00100` | `4` |
| `D` | `00010` | `2` |
| `E` | `00001` | `1` |

- **Validity condition**: Hamming weight $\sum_{j=0}^{4} c_j = 1$ ($5$ feasible states, $27$ invalid states).
- **Single-window initial state**:
  $$|W_5\rangle = \frac{1}{\sqrt{5}}\big(|10000\rangle + |01000\rangle + |00100\rangle + |00010\rangle + |00001\rangle\big)$$
- **Two-window initial state** ($10$ logical qubits, $25$ feasible states):
  $$|\psi_0^{\text{OH}}\rangle = |W_5\rangle_1 \otimes |W_5\rangle_2$$

### B. Domain-Wall Encoding ($n = M - 1 = 4$ qubits/window)

| Model | Codeword | Basis Index |
| :---: | :---: | :---: |
| `A` | `0000` | `0` |
| `B` | `1000` | `8` |
| `C` | `1100` | `12` |
| `D` | `1110` | `14` |
| `E` | `1111` | `15` |

- **Validity condition**: Monotonic domain-wall ordering $q_1 \ge q_2 \ge q_3 \ge q_4$ ($5$ feasible states, $11$ invalid states).
- **Single-window initial state**:
  $$|\psi_0^{\text{DW}}\rangle = \frac{1}{\sqrt{5}}\big(|0000\rangle + |1000\rangle + |1100\rangle + |1110\rangle + |1111\rangle\big)$$
- **Two-window initial state** ($8$ logical qubits, $25$ feasible states):
  $$|\psi_0^{\text{DW}, 2}\rangle = |\psi_0^{\text{DW}}\rangle_1 \otimes |\psi_0^{\text{DW}}\rangle_2$$

### C. Binary Encoding ($n = \lceil \log_2 M \rceil = 3$ qubits/window)

| Model | Codeword | Basis Index |
| :---: | :---: | :---: |
| `A` | `000` | `0` |
| `B` | `001` | `1` |
| `C` | `010` | `2` |
| `D` | `011` | `3` |
| `E` | `100` | `4` |

- **Validity condition**: $\text{int}(c, 2) < 5$. The remaining $3$ basis states (`101`, `110`, `111`) are invalid.
- **Single-window initial state**:
  $$|s_5\rangle = \frac{1}{\sqrt{5}}\big(|000\rangle + |001\rangle + |010\rangle + |011\rangle + |100\rangle\big)$$
- **Two-window initial state** ($6$ logical qubits, $25$ feasible states):
  $$|\psi_0^{\text{B}}\rangle = |s_5\rangle_1 \otimes |s_5\rangle_2$$

## 2. Qiskit Bit-Ordering Convention

In Qiskit's little-endian wire convention, wire `qr[0]` holds the least significant bit ($2^0$) and `qr[n - 1]` holds the most significant bit ($2^{n-1}$). An MSB-first codeword $c = c_0 c_1 \dots c_{n-1}$ maps to basis index:

$$
\text{idx}(c) = \sum_{j=0}^{n-1} c_j 2^{n - 1 - j} = \texttt{int}(c, 2),
$$

so logical bit $c_j$ (equivalently $q_{j+1}$) resides on Qiskit wire `qr[n - 1 - j]`. Under this convention, Qiskit's `Statevector.to_dict()` keys match the MSB-first codeword strings directly.

For $L$ windows constructed as `QuantumCircuit(w0, w1, ..., w{L-1})`, register `w0` occupies bits `[0 : n]` (rightmost $n$ characters of Qiskit's printed bitstring), and `w1` occupies bits `[n : 2n]` (leftmost $n$ characters), giving joint statevector index:

$$
\text{joint\_idx} = \sum_{t=0}^{L-1} \text{idx}(c^{(t)}) \cdot 2^{t \cdot n}.
$$

## 3. Unitary Initial-State Preparation

Each encoding prepares its single-window uniform feasible superposition via Qiskit's unitary `qiskit.circuit.library.StatePreparation` (avoiding non-unitary `reset` or measurement operations). Two-window circuits apply the single-window unitary $U$ independently to registers `w0` and `w1`.

For every encoding—and specifically required for the future binary Grover-style mixer $U e^{-i\beta |0\dots 0\rangle\langle 0\dots 0|} U^\dagger$—both the preparation gate $U$ (`single_window_unitary`) and its exact inverse $U^\dagger$ (`single_window_inverse`) are retained on `PreparationCircuitArtifact`.

## 4. Numerical Verification and Resource Comparison

Run the reproducible CP-03 measurement script:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp03_state_preparation.py
```

Measured pre-routing logical resource results (`StatePreparation` decomposed to elementary `{u, cx}` gates for gate-level visibility; these are **pre-routing estimates**, not routed heavy-hex hardware costs):

| Encoding | $L$ | Logical Qubits | Abstract Depth | Abstract Ops | Pre-Routing `{u, cx}` Depth | Pre-Routing `{u, cx}` Ops | Pre-Routing Two-Qubit (`cx`) Gates | Unitary Error $\|U^\dagger U - I\|_\infty$ | Round-Trip $\|U^\dagger U|0\rangle - |0\rangle\|_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `one_hot` | 1 | `5` | `1` | `state_preparation: 1` | `53` | `u: 31, cx: 26` | `26` | `5.44e-15` | `5.26e-15` |
| `one_hot` | 2 | `10` | `1` | `state_preparation: 2` | `53` | `u: 62, cx: 52` | `52` | `5.44e-15` | `5.26e-15` |
| `domain_wall` | 1 | `4` | `1` | `state_preparation: 1` | `23` | `u: 15, cx: 11` | `11` | `3.06e-15` | `3.43e-15` |
| `domain_wall` | 2 | `8` | `1` | `state_preparation: 2` | `23` | `u: 30, cx: 22` | `22` | `3.06e-15` | `3.43e-15` |
| `binary_grover` | 1 | `3` | `1` | `state_preparation: 1` | `4` | `u: 5, cx: 2` | `2` | `8.88e-16` | `6.44e-16` |
| `binary_grover` | 2 | `6` | `1` | `state_preparation: 2` | `4` | `u: 10, cx: 4` | `4` | `8.88e-16` | `6.44e-16` |

All six configurations verified exact normalization (`1.000000000000`), exact feasible support (`5` states at probability `0.2` for $L=1$, `25` states at probability `0.04` for $L=2$), and zero invalid-state probability within $10^{-12}$.

## 5. Known Limitations

1. **Generic `StatePreparation` synthesis overhead**: Because `StatePreparation` uses general isometry synthesis, the 5-qubit one-hot and 4-qubit domain-wall preparation baselines consume `26` and `11` `cx` gates per window, respectively. Hand-optimized $W$-state and domain-wall ladder circuits may reduce preparation gate counts in future optimization work, and any such improvement must be benchmarked against these baseline metrics.
2. **Pre-routing logical metrics only**: Reported gate counts and depths are unrouted `{u, cx}` estimates before layout, routing, or native basis transpilation. Routed two-qubit gate counts on heavy-hex topologies are typically 2–3× higher than pre-routing estimates and are not hardware costs.
3. **Scope boundary**: Cost Hamiltonians, switching penalties, QAOA mixers, parameter optimization, and noise simulation are intentionally deferred to subsequent checkpoints.
