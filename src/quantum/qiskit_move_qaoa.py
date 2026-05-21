from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import time
import numpy as np

from src.classical.two_opt_moves import TwoOptMove, conflict_matrix, moves_conflict


class QiskitUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class MoveQAOAConfig:
    name: str
    p: int = 1
    shots: int = 512
    maxiter: int = 60
    num_moves: int = 10
    optimizer: str = "COBYLA"
    restarts: int = 2
    conflict_penalty_multiplier: float = 1.25


@dataclass
class MoveQUBO:
    linear: np.ndarray
    quadratic: np.ndarray
    offset: float
    conflict_penalty: float
    gain_scale: float

    def energy_from_bits(self, bits: Sequence[int]) -> float:
        x = np.asarray(bits, dtype=float)
        e = float(self.offset + np.dot(self.linear, x))
        m = len(x)
        for i in range(m):
            for j in range(i + 1, m):
                qij = float(self.quadratic[i, j])
                if qij != 0.0:
                    e += qij * float(x[i] * x[j])
        return float(e)

    def energies_by_index(self) -> np.ndarray:
        m = len(self.linear)
        out = np.zeros(1 << m, dtype=float)
        for idx in range(1 << m):
            bits = [(idx >> q) & 1 for q in range(m)]
            out[idx] = self.energy_from_bits(bits)
        return out


@dataclass(frozen=True)
class IsingCoefficients:
    """Ising representation of a QUBO after x_i=(1-Z_i)/2.

    The QUBO energy is represented as:
        E(x) = constant + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j
    where Z_i has eigenvalue +1 for bit 0 and -1 for bit 1.
    """

    constant: float
    h: np.ndarray
    J: np.ndarray
    scale: float


def build_move_selection_qubo(moves: Sequence[TwoOptMove], config: MoveQAOAConfig) -> MoveQUBO:
    """Build a QUBO for selecting non-conflicting 2-opt moves.

    We minimize:
        E(x) = - sum_i normalized_gain_i x_i + P sum_(i,j conflicts) x_i x_j

    A selected bit x_i=1 means applying candidate 2-opt move i. Conflict
    penalties discourage incompatible moves from being selected together.
    """

    if not moves:
        raise ValueError("moves must not be empty")
    gains = np.array([max(0.0, float(mv.gain)) for mv in moves], dtype=float)
    max_gain = float(np.max(gains)) if len(gains) else 0.0
    gain_scale = max(max_gain, 1e-12)
    normalized = gains / gain_scale
    linear = -normalized
    conflicts = conflict_matrix(moves)
    positive_mass = float(np.sum(normalized))
    penalty = max(1.0, config.conflict_penalty_multiplier * positive_mass)
    quadratic = np.zeros((len(moves), len(moves)), dtype=float)
    for i in range(len(moves)):
        for j in range(i + 1, len(moves)):
            if conflicts[i, j]:
                quadratic[i, j] = quadratic[j, i] = penalty
    return MoveQUBO(linear=linear, quadratic=quadratic, offset=0.0, conflict_penalty=penalty, gain_scale=gain_scale)


def qubo_to_ising(qubo: MoveQUBO, normalize: bool = True) -> IsingCoefficients:
    """Convert QUBO coefficients to hardware-friendly Ising coefficients.

    This function is used by the QAOA circuit builder. Unlike a full Diagonal
    unitary, it decomposes the cost Hamiltonian into one- and two-qubit terms
    that can be implemented with RZ and RZZ gates.
    """

    linear = np.asarray(qubo.linear, dtype=float)
    quadratic = np.asarray(qubo.quadratic, dtype=float)
    m = len(linear)
    h = np.zeros(m, dtype=float)
    J = np.zeros((m, m), dtype=float)
    constant = float(qubo.offset)

    for i in range(m):
        li = float(linear[i])
        constant += li / 2.0
        h[i] += -li / 2.0

    for i in range(m):
        for j in range(i + 1, m):
            qij = float(quadratic[i, j])
            if qij == 0.0:
                continue
            constant += qij / 4.0
            h[i] += -qij / 4.0
            h[j] += -qij / 4.0
            J[i, j] = J[j, i] = qij / 4.0

    coeff_abs = [abs(float(x)) for x in h]
    coeff_abs.extend(abs(float(J[i, j])) for i in range(m) for j in range(i + 1, m))
    scale = max(max(coeff_abs, default=0.0), 1.0) if normalize else 1.0
    return IsingCoefficients(constant=constant / scale, h=h / scale, J=J / scale, scale=scale)


@dataclass
class MoveQAOAResult:
    selected_indices: List[int]
    selected_bitstring: str
    selected_energy: float
    expected_energy: float
    valid: bool
    runtime: float
    counts: Dict[str, int]
    params: List[float]
    backend: str
    num_qubits: int
    circuit_depth: int
    two_qubit_terms: int

    @property
    def qaoa_calls(self) -> int:
        return 1


class QiskitMoveSelectionQAOA:
    """Qiskit-circuit QAOA for 2-opt move selection on large TSP routes.

    The full TSP is not encoded with n^2 qubits. Instead, a large route creates
    a candidate set of 2-opt moves. QAOA solves a binary QUBO that chooses a
    compatible subset of those moves. The phase separator is decomposed into
    QUBO-derived RZ and RZZ gates, not a precomputed full Diagonal matrix.
    """

    def __init__(self, seed: int | None = None, prefer_aer: bool = True):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.prefer_aer = prefer_aer

    @staticmethod
    def _require_qiskit():
        try:
            import qiskit  # noqa: F401
            from qiskit import QuantumCircuit  # noqa: F401
            from qiskit.quantum_info import Statevector  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on environment
            raise QiskitUnavailableError(
                "Qiskit is required for the real quantum module. Install with: "
                "pip install -r requirements.txt"
            ) from exc

    @staticmethod
    def _bits_to_bitstring(bits: Sequence[int]) -> str:
        # User-facing strings are shown in qubit order q0...q(m-1).
        return "".join(str(int(b)) for b in bits)

    @staticmethod
    def _bitstring_to_bits(bitstring: str) -> List[int]:
        compact = bitstring.replace(" ", "")
        # Qiskit count keys are big-endian display strings. Reverse to q0 order.
        return [int(ch) for ch in compact[::-1]]

    def _apply_cost_phase_rz_rzz(self, qc, ising: IsingCoefficients, gamma: float) -> None:
        m = len(ising.h)
        for q in range(m):
            coeff = float(ising.h[q])
            if coeff != 0.0:
                qc.rz(2.0 * float(gamma) * coeff, q)
        for i in range(m):
            for j in range(i + 1, m):
                coeff = float(ising.J[i, j])
                if coeff != 0.0:
                    # RZZ(theta) = exp(-i theta/2 Z_i Z_j)
                    qc.rzz(2.0 * float(gamma) * coeff, i, j)

    def _build_ansatz(self, qubo: MoveQUBO, config: MoveQAOAConfig, params: Sequence[float], measure: bool):
        self._require_qiskit()
        from qiskit import QuantumCircuit

        m = len(qubo.linear)
        p = int(config.p)
        if len(params) != 2 * p:
            raise ValueError("params must contain p gammas followed by p betas")

        ising = qubo_to_ising(qubo, normalize=True)
        qc = QuantumCircuit(m)
        qc.h(range(m))
        gammas = params[:p]
        betas = params[p:]
        for layer in range(p):
            self._apply_cost_phase_rz_rzz(qc, ising, float(gammas[layer]))
            for q in range(m):
                qc.rx(2.0 * float(betas[layer]), q)
        if measure:
            qc.measure_all()
        return qc

    def _expected_energy(self, qubo: MoveQUBO, config: MoveQAOAConfig, params: Sequence[float]) -> float:
        self._require_qiskit()
        from qiskit.quantum_info import Statevector

        qc = self._build_ansatz(qubo, config, params, measure=False)
        state = Statevector.from_instruction(qc)
        probs = np.asarray(state.probabilities(), dtype=float)
        energies = qubo.energies_by_index()
        return float(np.dot(probs, energies))

    def _optimize_params(self, qubo: MoveQUBO, config: MoveQAOAConfig) -> List[float]:
        p = int(config.p)
        restarts = max(1, int(config.restarts))
        maxiter = max(1, int(config.maxiter))
        optimizer = str(config.optimizer).upper()
        if optimizer != "COBYLA":
            raise ValueError(
                f"Unsupported optimizer '{config.optimizer}'. This implementation supports COBYLA. "
                "Add a real SPSA implementation before using optimizer='SPSA'."
            )
        best_params: List[float] | None = None
        best_value = float("inf")

        def objective(x: Sequence[float]) -> float:
            return self._expected_energy(qubo, config, x)

        try:
            from scipy.optimize import minimize
            use_scipy = True
        except Exception:  # pragma: no cover
            use_scipy = False

        for _ in range(restarts):
            x0 = np.concatenate([
                self.rng.uniform(0.0, math.pi, size=p),
                self.rng.uniform(0.0, math.pi / 2.0, size=p),
            ])
            if use_scipy:
                res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter, "disp": False})
                cand = np.asarray(res.x, dtype=float)
                val = float(res.fun)
            else:  # simple fallback random search
                cand = x0
                val = objective(cand)
                for _j in range(maxiter):
                    trial = np.concatenate([
                        self.rng.uniform(0.0, math.pi, size=p),
                        self.rng.uniform(0.0, math.pi / 2.0, size=p),
                    ])
                    trial_val = objective(trial)
                    if trial_val < val:
                        cand, val = trial, trial_val
            if val < best_value:
                best_value = val
                best_params = [float(x) for x in cand]
        assert best_params is not None
        return best_params

    def _sample_counts(self, qubo: MoveQUBO, config: MoveQAOAConfig, params: Sequence[float]) -> Tuple[Dict[str, int], str]:
        self._require_qiskit()
        shots = int(config.shots)
        if self.prefer_aer:
            try:  # pragma: no cover - depends on optional qiskit-aer
                from qiskit_aer import AerSimulator
                from qiskit import transpile

                circuit = self._build_ansatz(qubo, config, params, measure=True)
                backend = AerSimulator(seed_simulator=self.seed)
                tqc = transpile(circuit, backend)
                result = backend.run(tqc, shots=shots).result()
                raw_counts = result.get_counts()
                return {str(k): int(v) for k, v in raw_counts.items()}, "AerSimulator"
            except Exception:
                pass

        # Statevector sampling fallback. Still uses the same Qiskit circuit.
        from qiskit.quantum_info import Statevector

        circuit = self._build_ansatz(qubo, config, params, measure=False)
        state = Statevector.from_instruction(circuit)
        probs = np.asarray(state.probabilities(), dtype=float)
        probs = probs / np.sum(probs)
        indices = self.rng.choice(len(probs), size=shots, replace=True, p=probs)
        counts: Dict[str, int] = {}
        m = len(qubo.linear)
        for idx in indices:
            # Statevector probabilities are indexed with q0 as the least significant bit.
            # Count keys are displayed as q(m-1)...q0, matching Qiskit's counts format.
            qiskit_key = format(int(idx), f"0{m}b")
            counts[qiskit_key] = counts.get(qiskit_key, 0) + 1
        return counts, "StatevectorSamplerFallback"

    @staticmethod
    def _repair_selected_indices(moves: Sequence[TwoOptMove], selected: Sequence[int]) -> List[int]:
        repaired: List[int] = []
        for idx in sorted(selected, key=lambda i: moves[i].gain, reverse=True):
            if all(not moves_conflict(moves[idx], moves[j]) for j in repaired):
                repaired.append(idx)
        repaired.sort()
        return repaired

    def solve(self, moves: Sequence[TwoOptMove], config: MoveQAOAConfig) -> MoveQAOAResult:
        start = time.perf_counter()
        if len(moves) == 0:
            raise ValueError("moves must not be empty")
        moves = list(moves)
        if len(moves) > int(config.num_moves):
            moves = moves[: int(config.num_moves)]
        if len(moves) > 18:
            raise ValueError("Too many candidate moves for local statevector QAOA; use <=18, recommended <=14")

        qubo = build_move_selection_qubo(moves, config)
        params = self._optimize_params(qubo, config)
        expected = self._expected_energy(qubo, config, params)
        counts, backend_name = self._sample_counts(qubo, config, params)

        best_bits: List[int] | None = None
        best_energy = float("inf")
        for key, _count in counts.items():
            bits = self._bitstring_to_bits(key)
            if len(bits) != len(moves):
                continue
            energy = qubo.energy_from_bits(bits)
            if energy < best_energy:
                best_energy = energy
                best_bits = bits
        if best_bits is None:
            best_bits = [0] * len(moves)
            best_energy = qubo.energy_from_bits(best_bits)

        selected = [i for i, bit in enumerate(best_bits) if bit == 1 and moves[i].gain > 0]
        repaired = self._repair_selected_indices(moves, selected)
        runtime = time.perf_counter() - start
        # Build once more without measurement to report circuit depth/term count.
        qc = self._build_ansatz(qubo, config, params, measure=False)
        two_qubit_terms = int(np.count_nonzero(np.triu(qubo.quadratic, k=1)))
        return MoveQAOAResult(
            selected_indices=repaired,
            selected_bitstring=self._bits_to_bitstring(best_bits),
            selected_energy=float(best_energy),
            expected_energy=float(expected),
            valid=True,
            runtime=float(runtime),
            counts=counts,
            params=params,
            backend=backend_name,
            num_qubits=len(moves),
            circuit_depth=int(qc.depth()),
            two_qubit_terms=two_qubit_terms,
        )
