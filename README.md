# Constraint-Preserving QAOA for Structured Model Selection in Nonlinear Dynamical Systems

## Research Motivation

Identifying governing dynamical regimes from noisy time-series observations is a central problem in nonlinear science and engineering. When a system switches between multiple candidate physical regimes over time, structured model selection naturally reduces to a constrained combinatorial optimization problem over discrete regime assignments (e.g., selecting exactly one active dynamical model per time window or transition block).

Standard penalty-based QUBO formulations enforce hard cardinality and structural constraints via large quadratic penalty weights. On noisy intermediate-scale quantum (NISQ) processors, large penalty terms distort the energy landscape, flatten optimization gradients, and amplify two-qubit gate errors. Constraint-preserving Quantum Approximate Optimization Algorithm (QAOA) architectures restrict quantum evolution directly to the feasible subspace through structured encodings and symmetry-preserving mixers—offering a principled alternative whose circuit depth, qubit overhead, and noise resilience remain poorly characterized on modern superconducting hardware.

## Central Research Question

**How do constraint-preserving QAOA encodings and mixers—specifically one-hot with XY mixers, domain-wall with constraint-preserving mixers, and binary with Grover-style mixers—compare in feasibility preservation, solution quality, circuit resource overhead, and noise resilience when applied to recurrent regime identification in nonlinear dynamical systems on ideal simulators, noisy simulators, and IBM Quantum hardware (`ibm_fez` and `ibm_marrakesh`)?**

## Three Proposed QAOA Approaches

All three approaches are **proposed for future implementation** and systematic head-to-head benchmarking:

1. **One-Hot Encoding with XY Mixer**
   - Encodes $M$ candidate regimes using $M$ qubits per selection block with Hamming-weight $1$ constraints.
   - Preserves feasibility via Dicke/W-state initialization and partial/ring XY mixers ($XX + YY$ interactions).
2. **Domain-Wall Encoding with Constraint-Preserving Mixer**
   - Encodes $M$ candidate regimes using $M - 1$ qubits via monotonic domain-wall bitstrings.
   - Eliminates one qubit per selection block relative to one-hot encoding while preserving feasibility through domain-wall-preserving local mixer operators.
3. **Binary Encoding with Grover-Style Mixer**
   - Encodes $M$ candidate regimes compactly in $\lceil \log_2 M \rceil$ qubits.
   - Restricts state evolution to the feasible computational subspace using a Grover-style diffusion mixer constructed from an exact feasible-state preparation unitary.

## Mathematical Application

The benchmark application is **recurrent regime identification in nonlinear dynamical systems**, beginning with a **switching Duffing oscillator**. Using weak-form integral formulations to suppress sensitivity to numerical differentiation of noisy trajectory data, candidate dynamical models are evaluated over segmented time windows, and regime selection is cast into structured QUBO/Ising Hamiltonians suitable for classical exact verification and quantum optimization.

## Broad Nine-Month Scope

| Phase | Planned Focus | Status |
| :--- | :--- | :--- |
| **Phase 0** | Project initialization, environment verification, reproducibility baseline, Git setup | **Completed** (Checkpoint 1) |
| **Phase 1** | Weak-form mathematical modelling & switching Duffing oscillator data generation | Proposed |
| **Phase 2** | Classical optimization, exact brute-force / MILP ground-truth verification | Proposed |
| **Phase 3** | QUBO & Ising Hamiltonian construction for structured model selection | Proposed |
| **Phase 4** | Implementation of One-Hot (XY), Domain-Wall, and Binary (Grover) QAOA circuits | Proposed |
| **Phase 5** | Ideal statevector and Qiskit Aer noisy simulation benchmarks | Proposed |
| **Phase 6** | Hardware execution on IBM Quantum (`ibm_fez` and `ibm_marrakesh`) | Proposed |
| **Phase 7** | Comparative statistical analysis, ablation studies, and publication preparation | Proposed |

## Current Development Status

### Completed (Checkpoint 1)
- Inspected and verified the local Python 3.13.12 scientific and quantum computing stack (`qiskit`, `qiskit-aer`, `qiskit-ibm-runtime`, `numpy`, `scipy`, `matplotlib`, `pytest`).
- Established a clean `src`-layout repository structure (`src/qaoa_model_selection`), `tests/`, and isolated directories for configurations, datasets, documentation, experiments, and results.
- Configured dependency specifications (`pyproject.toml`, `requirements.txt`), `.gitignore` (covering virtual environments, generated datasets, outputs, and credentials), and initial environment smoke tests.

### Proposed / Not Yet Implemented
- Switching Duffing oscillator simulator and weak-form residual formulation.
- Classical ground-truth solver and QUBO/Hamiltonian builders.
- Quantum circuits, mixers, transpilation pipelines, Aer noise models, and IBM Quantum runtime runners.
- Experimental datasets, benchmark figures, and comparative results.

## Repository Structure

```text
.
├── configs/                        # Experiment, simulator, and backend configurations (planned)
├── data/                           # Generated datasets (gitignored except .gitkeep)
├── docs/                           # Mathematical derivations and research notes (planned)
├── experiments/                    # Reproducible benchmark scripts (planned)
├── results/                        # Simulation/hardware outputs and figures (gitignored except .gitkeep)
├── src/
│   └── qaoa_model_selection/       # Core research Python package
│       └── __init__.py
├── tests/                          # Automated unit and verification tests
│   └── test_environment.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Reproducibility & Environment Management

### Verified Local Environment
- **Python**: `3.13.12`
- **Core Stack**:
  - `qiskit == 2.3.1`
  - `qiskit-aer == 0.17.2`
  - `qiskit-ibm-runtime == 0.45.1`
  - `numpy == 2.4.3`
  - `scipy == 1.17.1`
  - `matplotlib == 3.10.8`
  - `pytest == 9.1.1`

### Dependency Management Approach
Project metadata and package boundaries are defined in [`pyproject.toml`](pyproject.toml) using a standard `src`-layout, while [`requirements.txt`](requirements.txt) pins the exact verified versions of the core scientific and quantum software stack for deterministic reproduction without capturing unrelated global packages.

To reproduce the environment in an isolated virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

### Verification

Run the Checkpoint 1 verification suite:

```powershell
pytest
```
