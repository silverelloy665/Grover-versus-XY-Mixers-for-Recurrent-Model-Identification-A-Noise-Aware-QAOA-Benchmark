# CP-22 Group-Level Power and Sample-Size Analysis

## 1. Anchor Empirical Inputs (`CP-16B.1` & `CP-19`)

Observed sequence-group paired feasibility differences from frozen `CP-16B` (`n = 5`, `df = 4`, `results/cp16b_plan_a_held_out_inference/cp16b_h2_primary_comparisons.json`) and `CP-19` (`n = 10`, `df = 9`, `results/cp19_plan_b_held_out_inference/cp19_h2_primary_comparisons.json`) provide empirical variance baselines (`[Verified existing design]`):

| Comparison | Plan A $\bar{d}$ / $\mathrm{SD}$ ($n=5$) | Plan B $\bar{d}$ / $\mathrm{SD}$ ($n=10$) | Observed Cohen's $d_z = |\bar{d}|/\mathrm{SD}$ |
|---|---:|---:|---:|
| `p1__one_hot_minus_domain_wall` | `-0.187812` / `0.000327` | `-0.183916` / `0.000173` | `1065.8` (Plan B) |
| `p1__one_hot_minus_binary_grover` | `-0.284609` / `0.003117` | `-0.289152` / `0.002804` | `103.1` (Plan B) |
| `p1__domain_wall_minus_binary_grover` | `-0.096797` / `0.003257` | `-0.105236` / `0.002785` | `37.78` (Plan B) |
| **`p2__one_hot_minus_domain_wall`** | **`-0.086992` / `0.013642`** | **`-0.084585` / `0.009757`** | **`8.669` (Plan B min)** |
| `p2__one_hot_minus_binary_grover` | `-0.370410` / `0.003376` | `-0.373258` / `0.003031` | `123.2` (Plan B) |
| `p2__domain_wall_minus_binary_grover` | `-0.283418` / `0.010360` | `-0.288674` / `0.009961` | `28.98` (Plan B) |

*(Notice: Millions of Aer shots (`5.53M` in CP-19) reduce **within-group Monte Carlo noise** only; they NEVER increase the inferential denominator `n` or eliminate cross-group variance across distinct dynamical regimes.)*

---

## 2. Sensitivity Scenarios & Method (`[Proposed new design]`)

Two-sided exact paired Student-$t$ statistical power $1 - \beta = P\!\left(|T| > t_{1-\alpha_{\mathrm{step1}}/2,\, n-1} \,\middle|\, \mathrm{nc} = \frac{|\delta|\sqrt{n}}{\mathrm{SD}}\right)$ was integrated via Gauss–Kronrod chi-quadrature over $\sqrt{\chi^2_{n-1}/(n-1)}$ (`scipy.integrate.quad`, exact to `1e-12`) across:
1. **Observed Minimum Feasibility Effect**: $|\delta| = 0.084585$, $\mathrm{SD} = 0.009757$, $d_z = 8.6692$ (`CP-19` `p2_OH_DW`).
2. **Moderately Reduced Effect (`~50%` smaller $\delta$, `~2.56x` larger $\mathrm{SD}$)**: $|\delta| = 0.042292$, $\mathrm{SD} = 0.025000$, $d_z = 1.6917$.
3. **Substantially Reduced Effect (`3.4x` smaller $\delta$, `~3.1x` larger $\mathrm{SD}$)**: $|\delta| = 0.025000$, $\mathrm{SD} = 0.030000$, $d_z = 0.8333$.
4. **Small Residual Effect (Sensitivity Lower Bound, e.g., noisy `P*` contrasts)**: $|\delta| = 0.020000$, $\mathrm{SD} = 0.030000$, $d_z = 0.6667$.

Assessed at worst-case Holm–Bonferroni step-1 critical thresholds covering `F2` (`0.05/48 = 0.001042`), `F1` (`0.05/32 = 0.001563`), `16`-test subset (`0.05/16`), single-scale `6`-test (`0.05/6`), and unadjusted `0.05`.

### Exact Power Matrix by Independent Sequence-Group Count $n$ (`df = n - 1`)

| Scenario ($|\delta|$, $\mathrm{SD}$, $d_z$) | $n=10$ | $n=15$ | $n=20$ | $n=24$ | **`n=30` (Target)** | $n=36$ |
|---|---:|---:|---:|---:|---:|---:|
| **1. Observed Min** (`0.0846`, `0.0098`, `8.67`) `@ 0.05/48` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | `1.0000` |
| **2. Moderate Reduced** (`0.0423`, `0.025`, `1.69`) `@ 0.05/48` | `0.6918` | `0.9751` | `0.9992` | `1.0000` | **`1.0000`** | `1.0000` |
| **2. Moderate Reduced** (`0.0423`, `0.025`, `1.69`) `@ 0.05/32` | `0.7596` | `0.9846` | `0.9996` | `1.0000` | **`1.0000`** | `1.0000` |
| **3. Substantial Reduced** (`0.025`, `0.030`, `0.833`) `@ 0.05/48` | `0.0888` | `0.2597` | `0.4718` | `0.6287` | **`0.8050`** | `0.9086` |
| **3. Substantial Reduced** (`0.025`, `0.030`, `0.833`) `@ 0.05/32` | `0.1165` | `0.3115` | `0.5313` | `0.6828` | **`0.8423`** | `0.9298` |
| **3. Substantial Reduced** (`0.025`, `0.030`, `0.833`) `@ 0.05/6` | `0.3105` | `0.5748` | `0.7713` | `0.8707` | **`0.9501`** | `0.9824` |
| **4. Small Effect Limit** (`0.020`, `0.030`, `0.667`) `@ 0.05/48` | `0.0425` | `0.1225` | `0.2403` | `0.3493` | **`0.5146`** | `0.6606` |
| **4. Small Effect Limit** (`0.020`, `0.030`, `0.667`) `@ 0.05/32` | `0.0575` | `0.1544` | `0.2866` | `0.4026` | **`0.5695`** | `0.7091` |

*(Note: Splitting total FWER `0.05` evenly between `F1` and `F2` gives `alpha_step1(F1) = 0.025/32 = 0.000781` and `alpha_step1(F2) = 0.025/48 = 0.000521`; at `n=30`, `d_z = 0.833` remains `> 0.77` at `0.025/32` and `> 0.80` for `n=32`, or `>= 0.80` directly under a single primary family `F1` (`0.05/32` = `0.8423`) or hierarchical gate.)*

---

## 3. Sample-Size Recommendation & Honest Limitations

- **Recommended Group Count (`[Proposed new design]`)**:
  - **`n = 30` held-out sequence groups per `(M, regime)` cell** (`df = 29`, `90` held-out instances/cell) for $M \in \{12, 16\}$.
  - **`n = 24` sequence-disjoint held-out groups** (`df = 23`, `72` instances/cell) for $M = 8$ (finite `M^2 = 64` ceiling after reserving `16` train + `24` std + `24` stiff; gives `0.6828` power at `dz=0.833, 0.05/32` and `1.0000` for moderate `dz >= 1.69`).
  - **`n = 10` held-out groups** for $M = 5$ (`M^2 = 25` finite combinatorial limit after `15` train; gives `> 0.75` power for moderate `dz = 1.69` and `1.000` at observed effects, `< 0.12` for tiny `dz = 0.83`).
- **Limitation Disclosure on `F2` (`P*`)**: Because `CP-19` `P*` at $M=5$ showed small absolute spreads (~`0.015`–`0.039`, and potentially smaller `O(1/M)` spreads at $M=16$), true $P^\star$ differences at larger $M$ can fall into Scenario 4 (`dz <= 0.67`) where `n=30` attains `51%`–`57%` power. Thus `F2` (`P*`) carries explicitly higher false-negative risk than `F1` (`P(Feas)`), and conservative group range `n in [24, 36]` is recommended (`[Proposed new design]`).
