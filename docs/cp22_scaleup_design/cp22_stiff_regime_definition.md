# CP-22 Track B: Quantitative Stiff-Regime Definition, Solver Validation & Weak-Form Analysis

## 1. First-Order Dynamical Formulation and Exact Jacobian

In [`duffing.py`](../../src/qaoa_model_selection/dynamics/duffing.py#L168-L184), the continuous state on regime $r$ is $\mathbf{z}(t) = [x(t), v(t)]^T$ satisfying:
$$\dot{\mathbf{z}} = f_r(\mathbf{z}, t) = \begin{pmatrix} v \\ -\delta v - \alpha_r x - \beta_r x^3 + F\cos(\omega t) \end{pmatrix}.$$
Differentiating with respect to $\mathbf{z}$ gives the exact $2 \times 2$ instantaneous Jacobian (`[Verified existing design]`):
$$J_r(\mathbf{z}, t) = \frac{\partial f_r}{\partial \mathbf{z}} = \begin{pmatrix} 0 & 1 \\ -k_{\mathrm{tan},r}(x) & -\delta \end{pmatrix}, \qquad k_{\mathrm{tan},r}(x) = \alpha_r + 3\beta_r x^2,$$
with trace $\mathrm{tr}(J_r) = -\delta$, determinant $\det(J_r) = k_{\mathrm{tan},r}(x)$, and instantaneous eigenvalues:
$$\lambda_{\pm, r}(x) = \frac{-\delta \pm \sqrt{\delta^2 - 4 k_{\mathrm{tan}, r}(x)}}{2}.$$

### Why a Naive Eigenvalue Ratio Fails for Underdamped Duffing Oscillators
A naive stiffness ratio $\rho_{\mathrm{raw}} = |\mathrm{Re}(\lambda_-)| / |\mathrm{Re}(\lambda_+)|$ or $|\lambda_-|/|\lambda_+|$ is **mathematically invalid as a universal Duffing stiffness indicator** (`[Proposed new design]` analysis of Hairer & Wanner Vol. II Ch. IV):
1. Whenever $\delta^2 < 4 k_{\mathrm{tan},r}(x)$ (all standard underdamped hardening parameters and high-$\alpha,\beta$ regimes with moderate damping), both eigenvalues are complex conjugates $-\frac{\delta}{2} \pm i\omega_{\mathrm{inst}}(x)$ with **identical real part** $-\delta/2$ and **identical modulus** $\sqrt{k_{\mathrm{tan},r}(x)}$, making $|\mathrm{Re}(\lambda_-)| / |\mathrm{Re}(\lambda_+)| = |\lambda_-| / |\lambda_+| \equiv 1.0000$ identically—even if $\alpha = 10^4$!
2. Furthermore, because $f_r(\mathbf{z}, t)$ is non-autonomous ($F\cos(\omega t)$ forcing) and nonlinear ($3\beta_r x^2$), local linearized eigenvalues vary continuously over $x(t)$ and do not capture forcing-vs-relaxation timescale mismatch when trajectories revisit negative-curvature double-well regions ($k_{\mathrm{tan}} < 0$ gives positive local growth $\mathrm{Re}(\lambda_+) > 0$ only transiently inside a globally bounded quartic well).

---

## 2. Two-Mechanism Quantitative Stiffness Classification Rule (Preregistered)

To prevent invalid classification, CP-22 partitions genuine numerical stiffness into two explicit physical sub-regimes verified operationally by Hairer & Wanner's explicit-vs-implicit step-size criterion (`[Proposed new design]`):

### Diagnostic Metrics Computed Over Trajectory Grids (`[0, 20]`)
1. **Dissipative Real-Eigenvalue Stiffness Ratio** (valid strictly on segments where $\delta^2 > 4\max_t k_{\mathrm{tan}}(x(t)) > 0$):
   $$\rho_{\mathrm{diss}} = \min_{t : k_{\mathrm{tan}}>0} \frac{|\mathrm{Re}(\lambda_-(x(t)))|}{|\mathrm{Re}(\lambda_+(x(t)))|} \approx \frac{\delta^2}{\max_t k_{\mathrm{tan}}(x(t))}.$$
2. **Dimensionless Oscillatory Stability-Horizon Product**:
   $$\kappa_{\mathrm{osc}} = T_{\mathrm{win}} \cdot \max_{t \in [0, 20]} |\lambda_{\pm}(x(t))|, \qquad T_{\mathrm{win}} = 10.0\ \mathrm{s}.$$
3. **Operational Solver-Efficiency Stiffness Ratio** (Hairer & Wanner stability criterion at `rtol=1e-9, atol=1e-11`):
   $$\mathcal{S}_{\mathrm{solver}} = \frac{N_{\mathrm{fev}}(\text{DOP853})}{N_{\mathrm{fev}}(\text{Radau})}.$$
   - In standard CP-13 trajectories ($\delta = 0.2, \alpha \le 4.5$), `DOP853` is accuracy-limited rather than stability-limited.
   - A parameter regime is classified as **genuinely stiff / multi-scale** ONLY if either:
     - **Criterion S1 (Dissipative Stiff Sub-Regime)**: $\delta^2 > 4 \max_t k_{\mathrm{tan}}(x(t))$, $\rho_{\mathrm{diss}} \ge 10.0$, **and** $\mathcal{S}_{\mathrm{solver}} \ge 2.0$ (`Radau` requires fewer RHS evaluations than explicit `DOP853`), OR
     - **Criterion S2 (High-Stiffness Multi-Scale Oscillatory Regime)**: $\max_t |\lambda_\pm(x(t))| / \omega \ge 4.0$ ($\kappa_{\mathrm{osc}} \ge 60.0$) with validated quadrature sampling $N_{\mathrm{per}} \ge 20$ points per shortest instantaneous oscillation period.

### Preregistered Regime Parameter Sets (`[Proposed new design]` + `[Open decision requiring approval]`)

| Regime | Library / Constants | $\delta$ | $F$ | $\omega$ | Parameter Range $(\alpha, \beta)$ | Expected Stiffness Behavior & Classification Boundary |
|---|---|---:|---:|---:|---|---|
| **Standard (Reference)** | $\mathcal{M}_5$–$\mathcal{M}_{16}$ | `0.2` | `2.5` | `1.4` | $\alpha \in [-2.5, 7.5], \beta \in [0.15, 5.5]$ | Non-stiff explicit reference (`rho_diss` N/A underdamped; low $\kappa_{\mathrm{osc}}$). `[Verified existing design]` |
| **Stiff Sub-Regime S1 (Primary Track B Test)** | Shared $\mathcal{M}_M$ (`A..E` / `A..P`) | `12.0` | `12.0` | `1.4` | Shared $(\alpha_m, \beta_m)$ where $\delta^2 = 144 > 4 k_{\mathrm{tan}}$ on soft/moderate wells (`A, B, C, E, K, O, P`) | **Dissipative timescale separation**: $\tau_{\mathrm{fast}} \approx 1/12\ \mathrm{s} = 0.083\ \mathrm{s}$ vs forcing period $4.49\ \mathrm{s}$. Note boundary: high-stiffness `I, L, M, N` at large $x$ reduce $\rho_{\mathrm{diss}} < 10$ if $k_{\mathrm{tan}} > 3.6$, shifting toward underdamped! `[Proposed new design]` |
| **Stiff Sub-Regime S2 (Co-Test / High-Frequency)** | Scaled library $\mathcal{M}^{\mathrm{stiff}}_5$ ($\times 10$ $(\alpha,\beta)$ of $\mathcal{M}_5$: `A':(2,3)`, `B':(10,15)`, `C':(-10,10)`, `D':(25,35)`, `E':(45,4)`) | `0.8` | `18.0` | `1.4` | $\alpha \in [-10, 45]$, $\beta \in [3, 35]$ | **Multi-scale oscillatory regime** ($\omega_0 / \omega \approx 1$–$5$, $\kappa_{\mathrm{osc}} \sim 60$–$180$). Does NOT satisfy real-eigenvalue `rho_diss` (underdamped), so classified strictly via **S2** oscillatory timescale separation + `WF-refined` quadrature audit. `[Open decision requiring approval]` |

*(Limitation disclosure: Higher $\delta \ge 40$ on a shared $\mathcal{M}_M$ library suppresses $x(t)$ amplitude so strongly via $\dot{x} \sim F/\delta$ that $x^3$ nonlinear contrast vanishes and candidates become nearly unidentifiable under `sigma = 0.01` noise. Conversely, S2 changes candidate $(\alpha,\beta)$ scales and must use a separately documented stiff library rather than claiming frozen-policy parameter transfer across unscaled $D_{\mathrm{raw}}$ magnitudes unless $R_C$ normalization absorbs the `10x` energy scale.)*

---

## 3. Numerical Integration Validation Protocol (`[Proposed new design]`)

1. **Piecewise Segment Splitting**: Continue integrating `[0, 10]` then `[10, 20]` separately across $t_s = 10.0$ enforcing exact $C^1$ endpoint state $[x(t_s), v(t_s)]$.
2. **Primary vs. Cross-Validation Solvers**:
   - Standard regime: `DOP853` (`rtol=1e-9, atol=1e-11`), cross-checked on `10%` of sequences against implicit `Radau` (`rtol=1e-10, atol=1e-12`).
   - Stiff S1 / S2 regimes: **Implicit 5th-order Radau IIA (`method="Radau"`, `rtol=1e-10, atol=1e-12`)** is preregistered as the primary ground-truth integrator, cross-checked against tight-tolerance `DOP853` (`rtol=1e-11, atol=1e-13`) and tightened `Radau` (`rtol=1e-12, atol=1e-14`).
3. **Pass Criteria**:
   - Zero failed solver statuses (`sol.success == True` on every segment); all states finite.
   - Trajectory agreement against tightened reference tolerance: $\max_t |x_{\mathrm{primary}}(t) - x_{\mathrm{tight}}(t)| < 10^{-7}$ (at least $10^5\times$ below observation noise $\sigma = 0.01$).
   - Record segment `nfev`, `njev`, `nlu`, and operational ratio $\mathcal{S}_{\mathrm{solver}} = N_{\mathrm{fev}}(\text{DOP853}) / N_{\mathrm{fev}}(\text{Radau})$.

---

## 4. Weak-Form Reconstruction Sensitivity Under Regime Shift

In [`weak_form.py`](../../src/qaoa_model_selection/dynamics/weak_form.py#L44-L53), `WeakFormConfig` defaults to `K=8` `(1-u^2)^4` bumps with `support_fraction=0.45`, `trapezoid` quadrature, and `1001` samples/window ($\Delta t = 0.01\ \mathrm{s}$).
- **Quadrature & Bandwidth Risk**: In Stiff S1 ($\delta = 12.0$), solution modes follow slow forcing ($\omega = 1.4$ rad/s) cleanly on $\Delta t = 0.01\ \mathrm{s}$, **but** initial-condition transients decay rapidly within $[0, 0.3]\ \mathrm{s}$ (`tau_fast = 0.083 s`), requiring dense resolution near $t=0$ and $t_s = 10$ if a jump occurs. In Stiff S2 ($\omega_{\mathrm{eff}}$ up to $\sim 15$–$25$ rad/s), $N_{\mathrm{per}} \approx \frac{2\pi}{25 \times 0.01} \approx 25$ samples/cycle places 2nd-order `trapezoid` right near its accuracy limit, and a $4.5\ \mathrm{s}$ wide bump averages $\sim 10$–$18$ oscillation cycles, potentially reducing residual contrast between candidates.
- **Explicit Methodological Variants (Never Mixed Without Attribution)**:
  - **`WF-orig` (`[Verified existing design]`)**: Preserved unchanged (`K=8, p=4, support_fraction=0.45, trapezoid, N_w=1001`). Evaluated in S1 directly to test exact pipeline transfer.
  - **`WF-refined` (`[Proposed new design]`)**: Explicitly labeled variant for S2 / high-frequency checks (`N_w=4001`, $\Delta t = 0.0025\ \mathrm{s}$, `K=12`, `support_fraction=0.25`, `quadrature="simpson"`, `p=4`). Must NEVER be pooled or compared as if identical to `WF-orig`.
