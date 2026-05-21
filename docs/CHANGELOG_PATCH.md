# Patch Changelog

## Corrected version

Major fixes applied:

1. Replaced full `Diagonal` cost phase with QUBO-to-Ising `RZ/RZZ` phase separator.
2. Added exact classical move-selection diagnostic on the same candidate QUBO.
3. Added quantum gatekeeper with explicit skip reasons.
4. Reduced default preprocessing from full-ish 2-opt to limited 2-opt so QAOA receives non-trivial candidate sets.
5. Updated default instance to 75 cities.
6. Restricted optimizer support to COBYLA to avoid pretending SPSA exists when it is not implemented.
7. Added circuit-depth and two-qubit-term reporting to history logs.
8. Added tests for QUBO-to-Ising correctness, absence of full Diagonal usage, gatekeeper behavior, and exact diagnostics.
9. Added validation notes and updated README/report framing.
10. Removed generated cache files from the packaged ZIP.
