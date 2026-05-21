# Suggested Report Outline

## 1. Abstract
Briefly state that the project proposes an adaptive hybrid quantum-classical workflow for large TSP route improvement using Qiskit QAOA for candidate 2-opt move selection.

## 2. Introduction
Explain TSP, why full quantum encoding is not practical for large instances, and why decomposition is used.

## 3. Background

### 3.1 Traveling Salesman Problem
Define the route-cost objective.

### 3.2 2-opt Local Search
Explain edge exchange and move gain.

### 3.3 QAOA
Explain QAOA as alternating cost and mixer unitaries.

### 3.4 Hybrid Quantum-Classical Optimization
Explain why classical preprocessing and quantum subproblem solving are combined.

## 4. Methodology

### 4.1 Large TSP Route Construction
Nearest Neighbor + limited 2-opt. Explain why full 2-opt is used as a baseline, not as preprocessing for the quantum workflow.

### 4.2 Candidate 2-opt Move Generation
Operators: gain, long_edge, hybrid, random.

### 4.3 QUBO Formulation
Binary variable x_i selects candidate move i.

```text
E(x) = - sum_i gain_i x_i + P sum_(i,j conflicts) x_i x_j
```

### 4.4 QUBO-to-Ising Conversion
Show that x_i=(1-Z_i)/2 converts the QUBO into one- and two-qubit Ising terms.

### 4.5 Qiskit QAOA Circuit
Hadamard initialization, RZ/RZZ cost phase separator, RX mixer, measurement. Mention that a full Diagonal unitary is not used.

### 4.6 Adaptive Controller
Discounted-UCB for operator and QAOA configuration selection.

### 4.7 Quantum Gatekeeper
Explain QAOA budget, minimum positive moves, exact diagnostic, and skip reasons.

### 4.8 Acceptance Rule
Apply selected compatible moves only if the route improves.

## 5. Experiments

### 5.1 Instances
Use n = 30, 50, 75, 100 with several seeds.

### 5.2 Baselines
- Nearest Neighbor
- Limited 2-opt
- Full 2-opt
- Greedy move selection on same candidates
- Exact move selection on same candidate QUBO, diagnostic only
- Optional OR-Tools
- Adaptive Qiskit-QAOA move selection

### 5.3 Metrics
- Final route cost
- Improvement percentage
- Marginal QAOA gain over greedy selection
- QAOA gap to exact move selection
- Runtime
- QAOA calls
- QAOA skipped iterations
- Circuit depth
- Two-qubit terms
- Selected moves

## 6. Results and Discussion
Discuss honestly whether QAOA adds marginal gain. If gain is small, frame the result as a realistic limitation of near-term QAOA.

## 7. Limitations
No quantum advantage claim; full TSP QAOA is avoided because of qubit scaling. Explain that exact enumeration is still possible for diagnostic candidate sets.

## 8. Conclusion
Summarize the adaptive decomposition framework.
