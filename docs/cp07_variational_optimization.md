# CP-07 — Controlled Variational Optimization and Fair Ideal-Statevector Benchmarking

## 1. Objective and Preserved Formulation

Checkpoint 07 evaluates the ideal-statevector variational performance of the three QAOA encodings implemented in CP-03 through CP-06:

1. **One-hot XY** (`one_hot`): 10 qubits, one-hot constraint-preserving XY first-order product-formula path mixer.
2. **Domain-wall** (`domain_wall`): 8 qubits, domain-wall constraint-preserving first-order product-formula path mixer.
3. **Binary Grover-style** (`binary_grover`): 6 qubits, exact rank-one Grover-style projector mixer $H_M^B = |s_5\rangle\langle s_5|$ (not Grover search or amplitude amplification).

The underlying CP-01/CP-02 two-window, five-candidate switching Duffing oscillator instance is preserved unchanged:

$$
C(i, j) = D_{1i} + D_{2j} + \gamma_s \mathbf{1}(i \neq j), \qquad \gamma_s = 0.05
$$

No activation variables, model-count penalties, noise models, finite-shot sampling, or hardware routing/transpilation are included in this checkpoint.

From the regenerated CP-01 weak-form reconstruction matrix and CP-02 exact solver:

- **Exact classical optimum**: $(\text{B}, \text{D})$, $C^\star = 0.05010764$
- **Exact classical runner-up**: $(\text{B}, \text{E})$, $C_2 = 0.62093738$
- **Classical optimality gap**: $C_2 - C^\star = 0.57082975$

## 2. Normalized Optimization Parameterization

To avoid tuning arbitrary raw angle scales differently across encodings while preserving each encoding's distinct mixer Hamiltonian and product-formula circuit, optimization uses dimensionless normalized angles:

$$
\widetilde{\gamma}_\ell \in [0, 2\pi], \qquad \widetilde{\beta}_\ell \in [0, 2\pi], \qquad \ell = 1, \dots, p.
$$

### 2.1 Cost Hamiltonian Normalization

Over the $25$ feasible joint assignments $F$, we compute:

$$
C_{\min} = \min_{s \in F} C(s) = 0.050108, \qquad C_{\max} = \max_{s \in F} C(s) = 36.488788, \qquad R_C = C_{\max} - C_{\min} = 36.438680.
$$

The normalized objective on the feasible subspace is:

$$
\widetilde{C}(s) = \frac{C(s) - C_{\min}}{R_C} \in [0, 1].
$$

Because CP-04 cost circuits implement $e^{-i \gamma_\ell^{\mathrm{circuit}} C}$ directly on the raw cost values, normalized cost angles are mapped to circuit angles via:

$$
\gamma_\ell^{\mathrm{circuit}} = \frac{\widetilde{\gamma}_\ell}{R_C}.
$$

Subtracting $C_{\min}$ contributes only a global phase $e^{+i \widetilde{\gamma}_\ell C_{\min} / R_C}$ and leaves all state probabilities unchanged.

### 2.2 Mixer Spectral-Width Normalization

- **One-hot and domain-wall path mixers**: The ideal 5-node path Hamiltonian has eigenvalues $\{\sqrt{3}, 1, 0, -1, -\sqrt{3}\}$, giving local spectral width $\Delta_{\mathrm{path}} = 2\sqrt{3}$. Because the two-window mixer sums two independent local window mixers, its total spectral width is:

$$
\Delta_{\mathrm{total}}^{\mathrm{path}} = 4\sqrt{3} \approx 6.928203.
$$

- **Binary rank-one Grover-style projector mixer**: The local projector $H_M^B = |s_5\rangle\langle s_5|$ has eigenvalues $\{0, 1\}$, giving local spectral width $\Delta_{\mathrm{binary}} = 1$ and two-window total spectral width:

$$
\Delta_{\mathrm{total}}^{\mathrm{binary}} = 2.
$$

The normalized mixer angles map to CP-05 circuit mixer angles via:

$$
\beta_\ell^{\mathrm{circuit}} = \frac{\widetilde{\beta}_\ell}{\Delta_{\mathrm{total}}}.
$$

Note carefully:

- The one-hot and domain-wall circuit mixers remain **first-order product-formula approximations** of the path-graph Hamiltonian, not exact exponentials.
- Spectral normalization places the angle bounds on a consistent spectral scale; it does **not** make the binary rank-one projector ansatz mathematically equivalent to the path-graph mixers.

## 3. Controlled Optimization Protocol

All encodings and depths ($p = 1, 2$) use the identical optimizer configuration implemented in `src/qaoa_model_selection/optimisation/qaoa_optimizer.py`:

- **Optimizer**: SciPy `COBYLA`
- **Restarts**: $8$ independent restarts per `(encoding, p)`
- **Evaluation limit**: $250$ objective evaluations per restart (total budget $2000$ evaluations per `(encoding, p)`)
- **Initial trust-region radius (`rhobeg`)**: $0.5$
- **Termination tolerance (`tol`)**: $10^{-4}$
- **Parameter bounds**: $[0, 2\pi]^{2p}$
- **Random seed**: `42` (deterministic NumPy PCG64 generator)
- **Matched initial points**: At each depth $p$, the exact same $8$ normalized starting points are passed to all three encodings. No warm-starting from $p = 1$ or across encodings is performed.
- **Objective minimized**: Expected original cost $\langle C \rangle = \sum_{s \in F} P(s) C(s)$ (equivalently $\langle \widetilde{C} \rangle$, which shares the exact same minimizer). Optimality gap is reported as $G = \langle C \rangle - C^\star$.

## 4. Benchmark Results (Ideal Statevector Simulation)

### 4.1 Uniform Baseline ($p = 0$)

All three encodings prepare the uniform $25$-state feasible superposition with identical baseline metrics:

| Encoding | $\langle C \rangle$ | $\langle \widetilde{C} \rangle$ | $P(\text{B},\text{D})$ | Gap $\langle C \rangle - C^\star$ | $P(\text{Feasible})$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `one_hot` | 13.101856 | 0.358184 | 0.040000 | 13.051749 | 1.00000000 |
| `domain_wall` | 13.101856 | 0.358184 | 0.040000 | 13.051749 | 1.00000000 |
| `binary_grover` | 13.101856 | 0.358184 | 0.040000 | 13.051749 | 1.00000000 |

### 4.2 Summary Across $p = 1$ and $p = 2$

| Encoding | $p$ | Best $\langle C \rangle$ | Median $\langle C \rangle$ | Mean $\langle C \rangle$ | Worst $\langle C \rangle$ | Best $P^\star$ | Median $P^\star$ | Best Gap | Mean Evals | OK / Limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `one_hot` | 1 | 13.099001 | 13.100428 | 13.100428 | 13.101856 | 0.025251 | 0.032625 | 13.048893 | 12.38 | 8 / 0 |
| `domain_wall` | 1 | 13.099001 | 13.100428 | 13.100428 | 13.101856 | 0.025251 | 0.032625 | 13.048893 | 13.00 | 8 / 0 |
| `binary_grover` | 1 | 13.101856 | 13.101856 | 14.440598 | 23.811790 | 0.040000 | 0.040000 | 13.051749 | 13.25 | 8 / 0 |
| `one_hot` | 2 | 8.158552 | 8.158552 | 8.212880 | 8.593174 | 0.040145 | 0.040145 | 8.108444 | 131.88 | 8 / 0 |
| `domain_wall` | 2 | 8.158552 | 8.158552 | 8.212880 | 8.593174 | 0.040145 | 0.040145 | 8.108444 | 136.25 | 8 / 0 |
| `binary_grover` | 2 | 5.604157 | 6.137710 | 7.678664 | 13.101856 | 0.140656 | 0.099319 | 5.554049 | 60.25 | 8 / 0 |

### 4.3 Best-Run Parameters (Normalized and Circuit Angles)

- **`one_hot` ($p=1$, restart 1)**: normalized $\widetilde{\gamma} = [6.283185]$, $\widetilde{\beta} = [6.283185]$; circuit $\gamma = [0.172432]$, $\beta = [0.906900]$.
- **`domain_wall` ($p=1$, restart 1)**: normalized $\widetilde{\gamma} = [6.283185]$, $\widetilde{\beta} = [6.283185]$; circuit $\gamma = [0.172432]$, $\beta = [0.906900]$.
- **`binary_grover` ($p=1$, restart 5)**: normalized $\widetilde{\gamma} = [0.000000]$, $\widetilde{\beta} = [0.571980]$; circuit $\gamma = [0.000000]$, $\beta = [0.285990]$.
- **`one_hot` ($p=2$, restart 2)**: normalized $\widetilde{\gamma} = [3.887659, 3.390403]$, $\widetilde{\beta} = [2.748285, 6.283185]$; circuit $\gamma = [0.106690, 0.093044]$, $\beta = [0.396681, 0.906900]$.
- **`domain_wall` ($p=2$, restart 7)**: normalized $\widetilde{\gamma} = [3.887710, 3.390342]$, $\widetilde{\beta} = [2.748319, 6.283185]$; circuit $\gamma = [0.106692, 0.093042]$, $\beta = [0.396686, 0.906900]$.
- **`binary_grover` ($p=2$, restart 2)**: normalized $\widetilde{\gamma} = [6.283185, 6.283185]$, $\widetilde{\beta} = [2.364286, 6.283185]$; circuit $\gamma = [0.172432, 0.172432]$, $\beta = [1.182143, 3.141593]$.

All restarts across all encodings and depths preserved $P(\text{Feasible}) = 1.00000000$ within floating-point precision and converged cleanly (`OK / Limit = 8 / 0`).

## 5. One-Hot vs. Domain-Wall Equivalence Verification

Because the one-hot XY path mixer and domain-wall path mixer represent the same path-graph transitions on their respective $5$-dimensional local feasible subspaces, they must produce matching feasible-state probability distributions when evaluated at identical normalized angles.

Observed differences on the best-run benchmark summaries:

- $p = 1$: $|\text{Best}\langle C \rangle_{\mathrm{OH}} - \text{Best}\langle C \rangle_{\mathrm{DW}}| = 2.309 \times 10^{-14}$, $|\text{Best } P^\star_{\mathrm{OH}} - \text{Best } P^\star_{\mathrm{DW}}| = 6.939 \times 10^{-17}$.
- $p = 2$: $|\text{Best}\langle C \rangle_{\mathrm{OH}} - \text{Best}\langle C \rangle_{\mathrm{DW}}| = 8.457 \times 10^{-10}$, $|\text{Best } P^\star_{\mathrm{OH}} - \text{Best } P^\star_{\mathrm{DW}}| = 3.695 \times 10^{-8}$ (reflecting slight COBYLA stopping-point differences across restarts 2 and 7; fixed-angle checks in `tests/test_path_mixer_equivalence.py` verify exact distributional equivalence).

## 6. Reproducibility

Run the full experiment and save machine-readable output (`results/cp07_ideal_optimization.json`):

```powershell
$env:PYTHONPATH = "src"
python experiments/cp07_variational_optimization.py
```

Run the test suite:

```powershell
python -m pytest -v
```

## 7. Limitations and Scientific Caveats

1. **Ideal Statevector Only**: All CP-07 metrics are computed via exact noiseless statevector simulation. They do **not** incorporate shot noise, gate/readout error, transpilation overhead, or heavy-hex routing penalties. Hardware performance can diverge substantially because deeper multi-controlled operations (such as the binary Grover-style mixer and binary XOR switching oracle) incur higher routed two-qubit gate counts than logical summaries suggest.
2. **Bounded Normalized Cost Angles**: Restricting $\widetilde{\gamma}_\ell \in [0, 2\pi]$ maps to $\gamma_\ell^{\mathrm{circuit}} \in [0, 2\pi / R_C] \approx [0, 0.1724]$ for $R_C = 36.438680$. With $p=1$, this small maximum raw cost angle limits phase separation in a single layer, whereas $p=2$ allows substantially stronger cost-mixer interference ($\langle C \rangle = 8.158552$ for path mixers, $\langle C \rangle = 5.604157$ and $P^\star = 0.140656$ for binary Grover-style).
3. **No Quantum Advantage Claim**: The underlying two-window problem ($25$ joint assignments) is solved exactly in $O(LM^2)$ classical operations by the CP-02 dynamic programming solver. This benchmark isolates ansatz expressibility under fair ideal-statevector optimization prior to future noise-aware studies.
