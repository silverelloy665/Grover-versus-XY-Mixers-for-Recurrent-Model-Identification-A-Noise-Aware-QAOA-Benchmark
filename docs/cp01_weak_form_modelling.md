# CP-01: Switching Duffing Oscillator and Weak-Form Mathematical Modelling

## 1. Switching Duffing Oscillator Formulation

We consider a driven, damped Duffing oscillator whose restoring force switches across $L$ discrete operating regimes $r_\ell$ over contiguous time intervals $I_\ell = [t_\ell, t_{\ell+1}]$:

$$
\ddot{x}(t) + \delta \dot{x}(t) + \alpha_{r_\ell} x(t) + \beta_{r_\ell} x^3(t) = F \cos(\omega t), \qquad t \in [t_\ell, t_{\ell+1}],
$$

where:
- $x(t)$ is the observed scalar displacement (position),
- $\delta \ge 0$ is the viscous damping coefficient,
- $\alpha_{r}$ is the regime-dependent linear stiffness coefficient,
- $\beta_{r}$ is the regime-dependent cubic nonlinearity coefficient,
- $F$ and $\omega$ are the harmonic forcing amplitude and angular frequency.

Only noisy position observations $\tilde{x}(t_i) = x(t_i) + \varepsilon_i$, $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, are exposed to the reconstruction pipeline. Velocity $\dot{x}(t)$ is strictly an internal state variable of the ODE integrator.

## 2. First-Order Numerical Integration Representation

To integrate with `scipy.integrate.solve_ivp` (defaulting to the 8th-order Dormand–Prince method `DOP853` with `rtol = 1e-9`, `atol = 1e-11`), the second-order ODE is written as a first-order autonomous-in-state system for $y(t) = [x(t),\, v(t)]^\top$ with $v = \dot{x}$:

$$
\frac{d}{dt}
\begin{bmatrix}
x \\
v
\end{bmatrix}
=
\begin{bmatrix}
v \\
-\delta v - \alpha_{r_\ell} x - \beta_{r_\ell} x^3 + F \cos(\omega t)
\end{bmatrix}.
$$

## 3. Switching Regime Implementation

Because $(\alpha_r, \beta_r)$ changes discontinuously at switching times $t_1 < t_2 < \dots < t_{L-1}$, integrating directly across a discontinuity with an adaptive Runge–Kutta solver causes step rejections and degraded local error control. Instead, `simulate_switching_duffing` partitions $[t_{\text{start}}, t_{\text{end}}]$ at every switching boundary:

1. Segment $\ell$ is integrated strictly on $[t_\ell, t_{\ell+1}]$ with fixed parameters $(\alpha_{r_\ell}, \beta_{r_\ell})$.
2. At $t_{\ell+1}$, the exact terminal solver state $[x(t_{\ell+1}),\, v(t_{\ell+1})]^\top$ is extracted and passed as the initial condition `y0` for segment $\ell + 1$, enforcing $C^1$ state continuity across every regime switch.
3. Global arrays `(t, x)` concatenate segments without duplicate boundary timestamps, while window slices `[slice_start : slice_stop]` cover $[t_\ell, t_{\ell+1}]$ inclusively at both endpoints.

## 4. Weak-Form Derivation

To eliminate numerical differentiation of noisy position data $\tilde{x}(t)$, we multiply the ODE on window $I_\ell = [t_a, t_b]$ by a smooth compact-support test function $\psi(t) \in C^2([t_a, t_b])$ satisfying clamped boundary conditions:

$$
\psi(t_a) = \psi(t_b) = 0, \qquad \psi'(t_a) = \psi'(t_b) = 0.
$$

Integrating over $[t_a, t_b]$ yields:

$$
\int_{t_a}^{t_b} \psi(t)\ddot{x}(t)\,dt
+ \delta \int_{t_a}^{t_b} \psi(t)\dot{x}(t)\,dt
+ \alpha \int_{t_a}^{t_b} \psi(t)x(t)\,dt
+ \beta \int_{t_a}^{t_b} \psi(t)x^3(t)\,dt
= F \int_{t_a}^{t_b} \psi(t)\cos(\omega t)\,dt.
$$

Integrating the second-order term by parts twice:

$$
\begin{aligned}
\int_{t_a}^{t_b} \psi(t)\ddot{x}(t)\,dt
&= \Big[\psi(t)\dot{x}(t)\Big]_{t_a}^{t_b} - \int_{t_a}^{t_b} \psi'(t)\dot{x}(t)\,dt \\
&= -\Big[\psi'(t)x(t)\Big]_{t_a}^{t_b} + \int_{t_a}^{t_b} \psi''(t)x(t)\,dt \\
&= \int_{t_a}^{t_b} \psi''(t)x(t)\,dt,
\end{aligned}
$$

and integrating the first-order damping term by parts once:

$$
\delta \int_{t_a}^{t_b} \psi(t)\dot{x}(t)\,dt
= \delta \Big[\psi(t)x(t)\Big]_{t_a}^{t_b} - \delta \int_{t_a}^{t_b} \psi'(t)x(t)\,dt
= -\delta \int_{t_a}^{t_b} \psi'(t)x(t)\,dt,
$$

produces the derivative-free weak-form identity:

$$
\int_{t_a}^{t_b} \psi''(t)x(t)\,dt
- \delta \int_{t_a}^{t_b} \psi'(t)x(t)\,dt
+ \alpha \int_{t_a}^{t_b} \psi(t)x(t)\,dt
+ \beta \int_{t_a}^{t_b} \psi(t)x^3(t)\,dt
= F \int_{t_a}^{t_b} \psi(t)\cos(\omega t)\,dt.
$$

## 5. Test-Function Design and Numerical Quadrature

On each window $[t_a, t_b]$, we construct $K = 8$ overlapping compactly supported polynomial bump functions supported on sub-intervals $[c_k, d_k] \subset [t_a, t_b]$ of width $w = 0.45\,(t_b - t_a)$. Mapping $[c_k, d_k] \to [-1, 1]$ via $u(t) = \frac{2t - (c_k + d_k)}{d_k - c_k}$ with scale factor $s = \frac{2}{d_k - c_k}$, we define:

$$
\phi_p(u) = (1 - u^2)^p, \qquad p = 4,
$$

with exact analytical derivatives:

$$
\phi_p'(u) = -2p\,u\,(1 - u^2)^{p-1}, \qquad
\phi_p''(u) = 2p\,(1 - u^2)^{p-2}\big((2p - 1)u^2 - 1\big),
$$

and chain-rule scaling $\psi_k'(t) = s\,\phi_p'(u(t))$, $\psi_k''(t) = s^2\,\phi_p''(u(t))$. Choosing $p = 4 \ge 3$ ensures $\psi_k$, $\psi_k'$, and $\psi_k''$ all vanish continuously at $c_k$ and $d_k$. Each test function is normalized to unit $L^2$ norm on the window grid so residuals remain scale-comparable across window widths.

Integrals are evaluated using the composite trapezoidal rule (`numpy.trapezoid`) as the default quadrature method (with `scipy.integrate.simpson` available as an option). The composite trapezoidal rule avoids alternating Simpson weight amplification on noisy samples, supports arbitrary sample counts, and achieves high-order quadrature accuracy on smooth signals because the compactly supported integrands vanish smoothly at support endpoints.

## 6. Candidate Library and Reconstruction-Cost Definition

The five default candidate governing models are:

| Label | Identifier | $\alpha$ | $\beta$ | Physical Regime |
| :--- | :--- | :---: | :---: | :--- |
| `A` | `soft_hardening` | $0.2$ | $0.3$ | Weak linear stiffness with mild cubic hardening |
| `B` | `moderate_hardening` | $1.0$ | $1.5$ | Classical moderate hardening Duffing oscillator |
| `C` | `bistable_double_well` | $-1.0$ | $1.0$ | Bistable double-well Duffing oscillator |
| `D` | `strong_hardening` | $2.5$ | $3.5$ | Stiff linear restoring force with strong cubic nonlinearity |
| `E` | `linear_dominated_stiff` | $4.5$ | $0.4$ | High linear stiffness with weak cubic nonlinearity |

For window $\ell \in \{0, \dots, L-1\}$, candidate $m \in \{0, \dots, M-1\}$, and test function $k \in \{0, \dots, K-1\}$, the signed weak-form residual is:

$$
r_{\ell, m, k} =
\int \psi_k''(t)\tilde{x}(t)\,dt
- \delta \int \psi_k'(t)\tilde{x}(t)\,dt
+ \alpha_m \int \psi_k(t)\tilde{x}(t)\,dt
+ \beta_m \int \psi_k(t)\tilde{x}^3(t)\,dt
- F \int \psi_k(t)\cos(\omega t)\,dt.
$$

Aggregating over the $K$ test functions yields the raw cost matrix $D^{\text{raw}} \in \mathbb{R}^{L \times M}$:

$$
D_{\ell, m}^{\text{raw}} = \frac{1}{K} \sum_{k=0}^{K-1} r_{\ell, m, k}^2,
$$

and row-max normalization yields $D^{\text{norm}} \in \mathbb{R}^{L \times M}$ (`raw_residuals`, `raw_costs`, and `normalized_costs` are all retained separately in `ReconstructionCostResult`).

## 7. Assumptions and Limitations

1. **Known global parameters**: Damping $\delta$ and harmonic forcing $(F, \omega)$ are assumed known and fixed across windows; only $(\alpha_r, \beta_r)$ vary across candidate regimes.
2. **Aligned window boundaries**: In CP-01, observation windows align with the true switching boundaries. Unaligned windows spanning a switch inside a single window will produce mixed residuals and will be studied in later stages.
3. **Cubic noise bias**: Under additive zero-mean Gaussian noise $\tilde{x} = x + \varepsilon$ with variance $\sigma^2$, $\mathbb{E}[\tilde{x}^3] = x^3 + 3\sigma^2 x$, introducing an $O(\sigma^2)$ bias in the cubic integral at large noise amplitudes.
4. **Excitation requirement**: Identifiability of $(\alpha, \beta)$ requires sufficient trajectory excitation ($x$ and $x^3$ not linearly collinear over the window).

## 8. Reproducible Example (`B -> D`)

Run:

```powershell
$env:PYTHONPATH = "src"
python experiments/cp01_duffing_weak_form.py
```

Observed output (`t in [0, 20]`, switch at `t = 10.0`, `x0 = 0.5`, `v0 = 0.0`, `delta = 0.2`, `F = 2.5`, `omega = 1.4`, `noise_std = 0.01`, `seed = 42`, `2001` samples):

- Clean position range: `[-1.824992, 1.957180]`
- Noisy position range: `[-1.839113, 1.968326]`
- Raw reconstruction cost matrix $D^{\text{raw}} \in \mathbb{R}^{2 \times 5}$ (columns `A, B, C, D, E`):

```text
[[9.443227e+00, 2.350811e-05, 7.819107e+00, 2.781942e+01, 2.003633e+00],
 [6.417129e+00, 2.616377e+00, 8.619367e+00, 8.412836e-05, 5.709139e-01]]
```

- Row-max normalized cost matrix $D^{\text{norm}} \in \mathbb{R}^{2 \times 5}$:

```text
[[3.394473e-01, 8.450252e-07, 2.810665e-01, 1.000000e+00, 7.202282e-02],
 [7.445013e-01, 3.035463e-01, 1.000000e+00, 9.760388e-06, 6.623618e-02]]
```

- Minimum-cost recovered regime sequence: `('B', 'D')`, matching ground truth.
