# Adaptive Hybrid QAOA for Large Traveling Salesman Problems

This repository implements a graduation-project-ready hybrid quantum-classical framework for the Traveling Salesman Problem (TSP).

The important design choice is that the project **does not run QAOA on tiny 4-city TSP permutations** and it also **does not claim to encode a full 75-city TSP directly into qubits**. The default workflow uses a large TSP route, then applies a real Qiskit QAOA circuit to a binary QUBO subproblem: selecting a compatible subset of candidate 2-opt moves.

## What the project does

1. Generate a large Euclidean TSP instance.
2. Build an initial route using Nearest Neighbor.
3. Apply deliberately limited 2-opt preprocessing so the quantum stage still receives non-trivial move candidates.
4. Generate candidate 2-opt moves from the large route.
5. Use a Discounted-UCB adaptive controller to choose candidate-generation operators and QAOA configurations.
6. Formulate selected candidate moves as a QUBO:

   ```text
   minimize E(x) = - sum_i gain_i x_i + P sum_(i,j conflicts) x_i x_j
   ```

7. Convert the QUBO to an Ising Hamiltonian and build a real Qiskit QAOA circuit using:
   - Hadamard initialization
   - QUBO-derived `RZ` one-qubit cost terms
   - QUBO-derived `RZZ` two-qubit cost terms
   - `RX` mixer
   - measurement/sampling
8. Run a gatekeeper before using QAOA so quantum budget is not wasted on trivial move sets.
9. Compare QAOA against greedy and exact classical move-selection diagnostics on the same candidate set.
10. Report marginal QAOA gain, gap to exact move selection, runtime, circuit depth, selected moves, and route-cost improvement.

## What this project does not claim

This project does **not** claim quantum advantage. It does **not** claim to beat OR-Tools or state-of-the-art TSP solvers. The research question is more realistic:

> Can real QAOA be integrated as a budget-limited move-selection module inside an adaptive large-scale TSP optimization pipeline?

That framing is safer and more defensible than claiming that QAOA directly solves large TSP instances.

## Why this is quantum but still realistic

The project uses a real gate-model QAOA circuit, not a fake permutation simulator. The QAOA phase separator is built from `RZ/RZZ` gates derived from the QUBO coefficients. This is more hardware-friendly than appending a full precomputed `Diagonal` unitary.

The large TSP route may contain 75 or 100 cities, but the quantum module receives a smaller move-selection QUBO, usually 10-14 qubits by default. This is intentional decomposition: full TSP encodings scale poorly, while local move-set selection is a realistic near-term quantum subroutine.

## Installation

Create and activate a virtual environment first.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional strong classical baseline:

```bash
python -m pip install ortools
```

## Run the main large quantum workflow

```bash
python -m src.main --config config.yaml
```

Default configuration uses a 75-city instance and real Qiskit QAOA. Outputs are saved to:

```text
results/csv/large_qaoa_summary.csv
results/csv/large_qaoa_history.csv
```

## Run a classical smoke test without Qiskit

This does not produce quantum results. It only verifies the large-instance pipeline before installing Qiskit.

```bash
python -m experiments.exp_large_classical_smoke
```

## Run quantum experiments

```bash
python -m experiments.exp_large_quantum
```

## Run tests

```bash
python -m unittest discover tests -v
```

The test suite covers:

- route validity
- 2-opt move generation
- compatible move application
- QUBO conflict penalties
- QUBO-to-Ising coefficient correctness
- confirmation that the QAOA module uses `RZ/RZZ`, not a full `Diagonal` gate
- exact move-selection diagnostics
- quantum gatekeeper behavior
- large TSP workflow smoke testing
- legacy local permutation solver sanity checks

## Main project structure

```text
src/
├── adaptive/
│   └── discounted_ucb.py
├── classical/
│   ├── nearest_neighbor.py
│   ├── two_opt.py
│   ├── two_opt_moves.py
│   └── ortools_baseline.py
├── quantum/
│   ├── qiskit_move_qaoa.py   # default real Qiskit RZ/RZZ QAOA module
│   └── permutation_qaoa.py    # legacy comparison module, not default
├── hybrid/
│   ├── large_quantum_search.py
│   └── hybrid_search.py       # legacy local-repair workflow
├── data/
├── evaluation/
└── utils/
```

## Recommended report framing

Use this sentence in your report:

> This project investigates an adaptive hybrid quantum-classical TSP workflow in which QAOA is used as a real Qiskit-based move-selection optimizer for large-route improvement, rather than as a direct full TSP solver.

## Limitations

- The full TSP is not encoded with `n^2` qubits; that is not practical for large `n` on current simulators/hardware.
- The QAOA module optimizes a selected move-subproblem with roughly 10-14 qubits by default.
- For these candidate sets, exact classical enumeration is still possible, so the project reports QAOA gap to exact move selection honestly.
- Real hardware execution would require backend selection, transpilation, queue handling, noise-aware analysis, and shot-based optimization.

## Suggested defense claim

Strong and realistic:

> The contribution is an adaptive decomposition framework that connects large TSP route optimization with a real gate-model QAOA module for candidate move selection.

Weak and wrong:

> QAOA solves large TSP better than classical solvers.

## Windows one-click runner

A full Windows batch runner is included:

```bat
run_all.bat
```

It creates `.venv`, installs requirements, runs tests, runs the large classical smoke test, runs the main Qiskit-QAOA workflow, and generates basic plots.

For the heavier multi-size quantum experiment:

```bat
run_all.bat full
```

For rerunning without reinstalling packages:

```bat
run_all.bat noinstall
```

See `docs/RUN_ALL_USAGE_FA.md` for the Persian usage guide.
