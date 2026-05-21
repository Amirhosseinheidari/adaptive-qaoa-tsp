# Validation Notes

This file records the checks performed before packaging the corrected project.

## Static and unit checks

```bash
python -m compileall -q .
python -m unittest discover tests -v
```

Expected result: all tests pass.

## Important implementation checks

- The default quantum module is `src/quantum/qiskit_move_qaoa.py`.
- It no longer imports or appends Qiskit's full `Diagonal` gate.
- The QUBO phase separator is implemented through QUBO-to-Ising conversion and `RZ/RZZ` gates.
- Exact move selection is diagnostic only and is reported in the history CSV.
- QAOA is controlled by a gatekeeper with skip reasons.
- The default config uses a 75-city route and limited 2-opt preprocessing.

## Environment limitation

If Qiskit is not installed, the classical smoke tests still run, but the quantum circuit execution is skipped or raises `QiskitUnavailableError` depending on `require_qiskit`.

To run the real quantum workflow:

```bash
python -m pip install -r requirements.txt
python -m src.main --config config.yaml
```

## Honest interpretation

The project is a real Qiskit-QAOA move-selection workflow for large TSP route improvement. It is not a direct full-TSP quantum solver and it does not claim quantum advantage.
