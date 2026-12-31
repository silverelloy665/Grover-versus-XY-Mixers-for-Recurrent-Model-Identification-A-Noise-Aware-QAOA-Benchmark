# CP-21 — Literature Verification and Honest Novelty Assessment

## 1. Taxonomy of Verified Literature (Sections A–F)

All `27` bibliographic entries included in [`cp21_references.bib`](cp21_references.bib) and audited in [`cp21_reference_verification.json`](cp21_reference_verification.json) were verified against publisher, DOI, arXiv, or standard book records. No unverified metadata was retained.

### 1.1 Foundational Literature
- **QAOA & Constraint-Preserving Ansatz**: Farhi, Goldstone, and Gutmann (`arXiv:1411.4028`, 2014) introduced QAOA; Hadfield et al. (`DOI:10.3390/a12020034`, *Algorithms* 2019) generalized QAOA to the Quantum Alternating Operator Ansatz with hard constraints restricted to feasible subspaces.
- **One-Hot XY Mixers & Dicke State Prep**: Wang et al. (`DOI:10.1103/PhysRevA.101.012320`, *Phys. Rev. A* 2020) analyzed ring and complete XY mixers for Hamming-weight-1 subspaces; Bärtschi and Eidenbenz (`DOI:10.1007/978-3-030-25027-0_9`, FCT 2019) provided deterministic $O(kn)$-gate, $O(n)$-depth linear-nearest-neighbor Dicke-state circuits.
- **Domain-Wall Encoding**: Chancellor (`DOI:10.1088/2058-9565/ab33c2`, *Quantum Sci. Technol.* 2019) introduced the $(M-1)$-qubit domain-wall mapping for discrete variables in quantum annealing and QAOA, showing linear savings over one-hot encodings and two-body transition terms.
- **Rank-One Projector Mixers (`GM-QAOA`)**: Bärtschi and Eidenbenz (`DOI:10.1109/QCE49297.2020.00020`, IEEE QCE 2020) introduced Grover Mixers for QAOA, shifting circuit complexity from continuous-time mixer Trotterization to feasible-state preparation $U$ via $U(I - (1 - e^{-i\beta})|0\cdots 0\rangle\langle 0\cdots 0|)U^\dagger$. Importantly, `binary_grover` in our codebase implements precisely this tensor-product per-window **rank-one Grover-style projector mixer**, NOT Grover amplitude amplification search.
- **Dynamical Identification & Weak Form**: Kovacic and Brennan (`DOI:10.1002/9780470977859`, Wiley 2011) establish canonical forced Duffing dynamics; Brunton et al. (`DOI:10.1073/pnas.1517384113`, *PNAS* 2016) established SINDy; Messenger and Bortz (`DOI:10.1137/20M1343166`, *Multiscale Model. Simul.* 2021; `DOI:10.1016/j.jcp.2021.110525`, *J. Comput. Phys.* 2021) formalized Galerkin Weak SINDy using compact-support polynomial bump test functions $\phi_p(u)=(1-u^2)^p$ to avoid derivative amplification on noisy measurements.
- **Noisy Quantum Hardware & Statistical Tools**: Harrigan et al. (`DOI:10.1038/s41567-020-01105-y`, *Nature Physics* 2021) quantified SWAP/routing overhead on planar processors; Stilck França and García-Patrón (`DOI:10.1038/s41567-021-01356-3`, *Nature Physics* 2021) proved noise-rate entropy contraction barriers for NISQ optimization; Bellman (`ISBN:0-691-07951-X`, 1957), Powell (`DOI:10.1007/978-94-015-8330-5_4`, 1994), Holm (`DOI:10.2307/4615733`, 1979), Kendall and Babington Smith (`DOI:10.1214/aoms/1177732186`, 1939), and Newcombe (`DOI:10.1002/(SICI)1097-0258(19980430)17:8<873::AID-SIM779>3.0.CO;2-I`, 1998) ground exact DP, COBYLA, Holm–Bonferroni control, Kendall's $W$, and proportion difference intervals.

### 1.2 Closely Related & Direct Overlap Research
- Cook, Eidenbenz, and Bärtschi (`DOI:10.1109/QCE49297.2020.00021`, IEEE QCE 2020) compared ring and complete-graph XY mixers with Dicke initial states; Chen, Stollenwerk, and Chancellor (`DOI:10.1109/TQE.2021.3094280`, *IEEE TQE* 2021) and Berwald, Chancellor, and Dridi (`DOI:10.1098/rsta.2021.0410`, *Phil. Trans. R. Soc. A* 2023) analyzed domain-wall versus one-hot performance experimentally and theoretically in quantum annealing.
- Sawaya et al. (`DOI:10.1038/s41534-020-0278-0`, *npj Quantum Inf.* 2020) compared unary, binary, and Gray encodings on gate depth/qubit trade-offs.
- Golden et al. (`DOI:10.1109/QCE52317.2021.00030`, IEEE QCE 2021) and Xie et al. (`arXiv:2405.03173`, 2024) extended Grover-mixer theory and bounds.
- **Direct methodological overlap on local Grover vs XY mixers**: Choi, Lee, and Ryu (`arXiv:2606.11530`, 2026) directly benchmarked locally acting Grover mixers acting on disjoint subsystems with product-structured initial states against partitioned XY-ring mixers, explicitly highlighting the trade-off between global multi-controlled gates and tensor-product local rank-one projectors. Our binary implementation independently adopts the tensor-product per-window rank-one projector construction on 3-qubit registers ($L=2$ subsystems).
- **Hardware heavy-hex QAOA benchmarking**: Weidenfeller et al. (`DOI:10.22331/q-2022-12-07-870`, *Quantum* 2022) and Pelofske et al. (`DOI:10.1038/s41534-024-00906-w`, *npj Quantum Inf.* 2024) characterized scaling, compilation overhead, and noise bottlenecks of QAOA on IBM superconducting heavy-hex processors.
- **Weak-form noisy ODE identification**: Reinbold, Gurevich, and Grigoriev (`DOI:10.1103/PhysRevE.101.010203`, *Phys. Rev. E* 2020) paired with Messenger and Bortz (`2021`) form the classical weak-form residual reconstruction used in our CP-01 pipeline.

---

## 2. Explicit Assessment of Novelty & Attribution Boundaries

1. **What is NOT novel (must not be claimed as new)**:
   - QAOA, XY mixers, domain-wall encodings, and Grover-style rank-one projector mixers (`Bärtschi & Eidenbenz 2020`) are established prior art.
   - Tensor-product / locally acting rank-one Grover mixers against partitioned XY mixers are studied in prior literature (`Choi et al. 2026`, `Bärtschi & Eidenbenz 2020`).
   - Weak-form polynomial-bump ODE reconstruction (`Reinbold et al. 2020`; `Messenger & Bortz 2021`) and $O(LM^2)$ Bellman dynamic programming (`Bellman 1957`) are established classical algorithms.
   - Solving `M=5, L=2` (`25` states) classically takes microseconds; quantum computational advantage is strictly absent.

2. **What constitutes the genuine empirical & methodological contribution**:
   - **Matched three-way noise-aware head-to-head benchmark**: An exact, controlled empirical comparison across **all three** canonical discrete constraint encodings—10Q one-hot XY (`trotter_steps=1`), 8Q domain-wall path (`trotter_steps=1`), and 6Q binary rank-one projector—on a shared `ibm_fez` (`CP-10.3`) calibration-derived `density_matrix` model and physical layout `[140..122]` using dimensionless zero-shot policy transfer.
   - **Empirical findings with statistical rigor**: Demonstrating with zero held-out policy leakage and preregistered sequence-group clustering (`df=4` Plan A; `df=9` Plan B) that (a) compact 6Q binary rank-one projector circuits preserve substantially higher feasibility than 8Q domain-wall and 10Q one-hot XY on heavy-hex hardware noise, (b) `domain_wall` suffers a depth/CZ inversion at `p=2` (`337` CZ vs `284` CZ for `one_hot`) due to multi-controlled `RX` synthesis, (c) feasibility preservation decouples from conditional objective quality (`H3`), and (d) `CP-12.1` isolated channel ablation identifies two-qubit CZ and thermal relaxation errors (rather than readout) as the primary `p=2` drivers without Aer's `thermal_relaxation=False` depolarizing confounding.

3. **Title Reassessment**:
   - **Critical evaluation**: The historical repository title *"Grover versus XY Mixers for Recurrent Model Identification: A Noise-Aware QAOA Benchmark"* invites misinterpretation that Grover's unordered search algorithm was implemented.
   - **Recommended Manuscript Title**: **"A Noise-Aware Comparison of Feasible-Subspace QAOA Mixers for Recurrent Model Identification"** — accurately encompasses all three tested mixers (`one-hot XY`, `domain-wall path`, and `binary rank-one projector`) without implying Grover search.
