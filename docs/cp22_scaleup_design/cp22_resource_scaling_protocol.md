# CP-22 Resource-Scaling and Classical-vs-Quantum Crossover Protocol

## 1. Exact Quantum Circuit & Simulator Resource Formulas (`L = 2`)

Direct code inspection of [`encodings/`](../../src/qaoa_model_selection/encodings/), [`preparation.py`](../../src/qaoa_model_selection/circuits/preparation.py), [`cost_layers.py`](../../src/qaoa_model_selection/circuits/cost_layers.py), [`mixers.py`](../../src/qaoa_model_selection/circuits/mixers.py), and [`switching_oracles.py`](../../src/qaoa_model_selection/circuits/switching_oracles.py) determines the abstract circuit resource scaling across $M \in \{5, 8, 12, 16\}$ (`L = 2`):

### A. Qubit, Invalid-State, and Exact Logical Gate Scaling (`per layer l` + `prep`)
| Metric | `one_hot` ($M=5,8,12,16$) | `domain_wall` ($M=5,8,12,16$) | `binary_grover` ($M=5,8,12,16$) | Code Status |
|---|---|---|---|---|
| Total Qubits $Q$ | `10, 16, 24, 32` | `8, 14, 22, 30` | `6, 6, 8, 8` | `[Verified existing design]` |
| Invalid States / Win | `27, 248, 4084, 65520` | `11, 120, 2036, 32752` | `3, 0, 4, 0` | `[Verified existing design]` |
| Initial Prep $U$ (`existing` `StatePreparation`) | $O(2^M)$ CNOT/win (`~2^16` at $M=16$) | $O(2^{M-1})$ CNOT/win (`~2^15` at $M=16$) | `3Q` ($M=5$; `0` 2Q at $M=8$ via $H^{\otimes 3}$!), `4Q` (`12,16`) | `[Not currently supported by the implementation]` cleanly at $M \ge 8$ without structured $W_M$/DW prep |
| Initial Prep $U$ (`proposed structured`) | $O(M)$ `RY+CNOT` ($W_M$ ladder) | $O(M)$ `RY+CNOT` (DW staircase) | $H^{\otimes n}$ ($M=8,16$ exact!) / `StatePreparation` (`4Q` at $M=12$) | `[Proposed new design]` |
| Cost Layer (Data + Switch) | `2M` `P` + `M` `CP` (`32 P + 16 CP` at $M=16$) | `2M-2` `P` + `3M-5` `CP` + `2 P` (`32 P + 43 CP` at $M=16$) | Up to `2(2^n-1)` Walsh terms (`M != 5` **blocked**) + `2n` `CX` + `1 C^{n-1}P` | `[Not currently supported by the implementation]` (`build_binary_cost_layer` raises for $M \ne 5$) |
| Mixer Layer (`trotter_steps=1`) | `2(M-1)` `XXPlusYY` (`30` at $M=16$) | `4` `CRX` + `2(M-3)` `CCRX` (`26` `CCRX` at $M=16$) | `2*(U_dg + C^{n-1}P + U)` per layer (`C^2P` at `5,8`; `C^3P` at `12,16`) | `[Verified existing design]` (API accepts $M$; `CCRX`/`C^3P` heavy-hex cost explodes) |

### B. Binary Non-Power-of-Two vs Power-of-Two Crucial Distinction
1. **At $M \in \{8, 16\}$ (`n = 3, 4`)**: $|s_M\rangle = H^{\otimes n}|0\rangle^{\otimes n}$ prepares the exact equal superposition with **zero CNOT/CZ gates**! Using generic `StatePreparation` is unnecessary if specialized to $H^{\otimes n}$, leaving only `C^{n-1}P` (`X`-conjugated multi-controlled phase) inside the projector mixer.
2. **At non-power-of-two $M = 12$ (`n = 4`)**: `4` invalid computational states (`1100..1111`) force general 4-qubit `StatePreparation` (`<= 16` amplitudes) for $U$ and $U^\dagger$ on **every window and every mixer layer** ($2 L p$ calls to 4-qubit `StatePreparation` + `C^3P`) AND requires non-trivial Walsh-Hadamard / `DiagonalGate` synthesis on 4 qubits for the data cost layer! Therefore projector mixer cost **jumps discontinuously** between $M=8$, $M=12$, and $M=16$.

### C. Required Compiled Quantum Resource Metrics (Measured at Execution Stage, Not Run in CP-22)
At execution, record for every circuit: logical qubits $Q$, active physical qubits, compiled 1Q count, `cz` count, total 2Q gate count, SWAP count, full compiled depth, 2Q gate depth, isolated stage gate shares (`prep`, `cost`, `mixer`), wall-clock transpilation time (`optimization_level=1, seed_transpiler=42`), serialized QPY bytes, and fixed shot budget (`10 seeds x 2,048 shots = 20,480 shots/circuit`).

---

## 2. Simulator Memory Barrier (`density_matrix` vs Quantum Trajectories)

CP-09, CP-16A, and CP-18 used `AerSimulator(method="density_matrix")` (`2^{2Q} \times 16` bytes complex128 state):
- $Q = 10$: $2^{20} \times 16 = 16\ \mathrm{MiB}$ (fast).
- $Q = 14$ (`M=8` DW): $2^{28} \times 16 = 4\ \mathrm{GiB}$.
- **$Q = 16$ (`M=8` OH)**: $2^{32} \times 16 = \mathbf{64\ GiB}$ — exceeds workstation/consumer RAM for batched simulation!
- **$Q = 24$ (`M=12` OH)** and **$Q = 32$ (`M=16` OH)**: $2^{48} \times 16 \approx 4.5\ \mathrm{PiB}$ and $\approx 2^{68}$ bytes — **physically impossible via exact `density_matrix`**.

**Preregistered Resolution (`[Open decision requiring approval]`)**:
- Keep exact `density_matrix` for `Q <= 14` (`M=5` all encodings, `M=8` DW & Bin, `M=12, 16` Bin), and transition `Q in {16..32}` either to **quantum trajectory sampling** (`method="statevector"` up to $Q=24$ (`256 MiB`/trajectory) and **`method="matrix_product_state"`** at $Q \in \{22..32\}$ with documented bond-dimension convergence audit vs `statevector` at $Q=14, 16$) OR cap `one_hot` / `domain_wall` dense simulations at `Q <= 24` (`M=12` trajectory / `M=8` full)!

---

## 3. Classical Resources & Multi-Dimensional Crossover Definition

Separate and never conflate classical algorithmic cost with quantum execution (`[Proposed new design]`):
1. **ODE + Weak-Form Preprocessing**: $O(L \cdot K \cdot N_w + L \cdot M \cdot K)$, sub-second for $M \le 16$.
2. **Exact Classical DP (`O(LM^2)`)**: Evaluates `25, 64, 144, 256` transitions at $L=2$ in `< 1 ms`.
3. **QAOA Policy Optimization Cost**: `N_train x restarts x 250` Statevector evaluations + H6 scoring `(N_train + 1) x N_train` evaluations.
4. **Compilation & Shot Acquisition**: `t_transpile + t_aer_or_qpu` across `N_circuits x 20,480` shots.

**Operational Crossover Definition**: Because classical DP solves $L=2, M \le 16$ in `< 1 ms`, **no runtime crossover can occur for CP-22** (and must not be claimed). Instead, CP-22 defines **intra-quantum encoding crossover thresholds** — the candidate scale $M^*$ or compiled CZ threshold where either (a) `binary_grover` conditional quality separation vs `one_hot`/`domain_wall` crosses zero due to 4-qubit Walsh-Boolean / multi-controlled overhead at $M=12$, or (b) `domain_wall` outperforms `one_hot` consistently despite `CCRX` growth — alongside end-to-end wall-clock tracking if a future multi-window ($L \gg 2$) regime ever enters classical-solver regimes.
