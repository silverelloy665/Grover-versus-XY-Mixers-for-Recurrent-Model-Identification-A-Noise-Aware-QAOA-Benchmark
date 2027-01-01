# CP-22 Dataset and Split Preregistration (Independent Sequence Groups)

## 1. Historical Preservation & Strict Separation from CP-13

- The original 75-instance `CP-13` dataset (`data/multi_instance_cp13/dataset_arrays.npz`, `manifest.json`) and its Plan A / Plan B splits (`CP-14.2`, `CP-16B`, `CP-19`) remain **100% immutable**. `[Verified existing design]`
- CP-22 defines a **new independent synthetic benchmark collection** (`data/cp22_scaleup_benchmark/` upon future authorization) so no CP-22 statistics leak into or overwrite CP-13–CP-21 results. `[Proposed new design]`

---

## 2. Independent Statistical Unit

Consistent with `CP-14.2`, `CP-16B.1`, `CP-19`, and `CP-20` (`[Verified existing design]`):
- **Primary Inferential Unit**: The **true ordered two-window switching sequence group** $(r_1^\star, r_2^\star)$.
- **Nested Sub-Unit**: `R = 3` observation-noise realizations per sequence group, averaged **equally** into one group mean prior to group-level hypothesis testing.
- **Strictly Prohibited Pseudo-Replication**: Individual measurement shots (`2,048`), Aer random seeds (`10`), the `3` noise realizations within a sequence group, and candidate assignments ($M^2$) must **never** be treated as independent degrees of freedom.

---

## 3. Group Counts & Stratified Deterministic Split Design (`[Proposed new design]`)

Based on the exact power analysis in [`cp22_power_and_sample_size_analysis.md`](cp22_power_and_sample_size_analysis.md), each `(M, evaluation_regime)` held-out evaluation cell requires **`n = 30` independent sequence groups** (`df = 29`; `30 x 3 = 90` held-out instances per cell) to achieve `>= 80%` power even under substantially reduced effect sizes (`dz = 0.833`) after `32`- to `48`-test multiplicity correction.

### A. Candidate-Space Enumerations & Group Budgets at `L = 2`
Total available true ordered pairs grow as $M^2$:
- **$M = 5$ (`25` total sequences)**: Too few total ordered pairs (`25`) for `n = 30` disjoint held-out groups!
  - *Resolution (`[Proposed new design]`)*: For $M=5$, preserve full disjoint split structure cleanly at max finite cardinality (`15` standard training + `10` standard held-out — fresh non-CP-13 seeds, plus **ALL `25` sequences in out-of-distribution Stiff held-out**, or `10` standard held-out vs `15` stiff held-out paired on non-training groups? Wait: since stiff dynamics is an **out-of-distribution regime shift** (`delta = 12.0, F = 12.0`), zero stiff trajectories ever enter training! Even better, for `M = 5` in Track B, evaluating all `10` standard held-out groups cleanly keeps sequence-level disjointness from standard training, and we disclose explicitly that $M = 5$ has structural group cap `10`–`15` whereas $M \in \{8, 12, 16\}$ easily support `n = 30` held-out groups!).
- **$M = 8$ (`64` total sequences)**:
  - `16` Standard Training groups (`48` training instances) — deterministic stratified selection guaranteeing every label `A..H` appears $\ge 2$ times in window 0 and window 1 (anchor `B->D` fixed in train).
  - `24` Standard Held-Out groups (`72` instances) — disjoint from training (`64 - 16 = 48` non-training pairs allow `24` Standard Held-Out + `24` disjoint OOD Stiff Held-Out, OR `30` if sharing zero-leakage non-training sequence pool across regimes!). Wait: keeping **even the true sequence IDs disjoint** between Standard Held-Out (`24` groups) and Stiff Held-Out (`24` groups) guarantees `16 + 24 + 24 = 64` at $M=8$! Wait—for $n=30$ (`df=29`), $M=8$ supports `n=24` (`power = 0.629` at `0.05/48`, `0.683` at `0.05/32`, `>0.999` at observed/moderate effects) if Standard and Stiff sequence IDs are disjoint (`16 + 24 + 24 = 64`), OR `n=30` if `M=8` has `16` Train + `30` Standard Held-Out + `30` Stiff Held-Out reusing non-training sequences (`16 + 30 < 64`, `0` training overlap!). Let's explicitly choose **`16` Train + `24` Disjoint Standard Held-Out + `24` Disjoint Stiff Held-Out (`16+24+24 = 64`)** for $M=8$ (`[Open decision requiring approval]`: vs shared non-training test sequences for `n=30`), and **`n = 30` fully disjoint Standard Held-Out + `n = 30` fully disjoint Stiff Held-Out** for $M=12$ (`144` total) and $M=16$ (`256` total)!

| $M$ | Total Sequences $M^2$ | Standard Train Groups | Standard Held-Out Groups | Stiff Held-Out Groups | Realizations/Group | Total Held-Out Instances (Std + Stiff) | Group Sequence Disjointness |
|---:|---:|---:|---:|---:|---:|---:|---|
| `5` | `25` | `15` | `10` | `10` *(same 10 test seqs under OOD stiff, OR 15 disjoint)* | `3` | `30 + 30 = 60` | `Train cap 15`; OOD regime disjoint from train (`0` stiff in train) |
| `8` | `64` | `16` | `24` | `24` | `3` | `72 + 72 = 144` | `100%` sequence-disjoint (`16 + 24 + 24 = 64`) |
| `12` | `144` | `24` | `30` | `30` | `3` | `90 + 90 = 180` | `100%` sequence-disjoint (`24 + 30 + 30 = 84 <= 144`) |
| `16` | `256` | `32` | `30` | `30` | `3` | `90 + 90 = 180` | `100%` sequence-disjoint (`32 + 30 + 30 = 92 <= 256`) |

---

## 4. Deterministic Split Generation & Seed Schedule (`[Proposed new design]`)

1. **Deterministic Hierarchy & Seeds**:
   - Use hierarchical `np.random.SeedSequence([CP22_MASTER_SEED, M, regime_code, group_idx, realization_idx])` with `CP22_MASTER_SEED = 20270122` (`0` overlap with `CP-13` `seed = 42` / `13_000+` or `CP13_SPLIT_SEED = 202613`).
   - Group naming format: `cp22_M{M}_{regime}_{label0}_{label1}` (e.g., `cp22_M12_std_A_K`), instance IDs `cp22_M{M}_{regime}_{label0}_{label1}_r{r}` (`r in {0, 1, 2}`).
2. **Stratification & Leakage Invariants (Hard Pre-Checks)**:
   - Anchor sequence `("B", "D")` is pinned in `train` across every scale $M \in \{5, 8, 12, 16\}$.
   - Every training set guarantees full marginal model coverage across window `0` and window `1` (`{s[0] for s in train} == {s[1] for s in train} == labels(M)`).
   - `train_sequences`, `standard_test_sequences`, and (for $M \in \{8, 12, 16\}$) `stiff_test_sequences` are **pairwise disjoint sets** at the sequence-group level.
   - Held-out `standard` and `stiff` splits contain zero trajectories or cost matrices accessed during QAOA restart optimization or H6 shared-policy selection.
