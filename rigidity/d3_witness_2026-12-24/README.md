# Witness preservation fails: 153-ray critical KS set (24 Dec 2026)
Supports the flagship's Remark conj:witness. Requires numpy, python-sat.
- `set153.npy` / `set153.txt`: 153 unit rays in R^3 (double precision near an exact solution).
- `verify.py set153.npy`: graph (264 pairs, 55 triads), uncolorable and critical (SAT), Newton refinement, Kantorovich constant, real flex 39, and the 5 first-order changes of sum P along flexes. Output: verify_153.txt; `verify.py ks117.npy` gives verify_117.txt.
- `independent_check_153.py`: a separate re-check written independently (graph, sum P = 51 I, uncolorable, critical, flex 39, rank 5).
- `blocks_and_triads.py`: signed triad counts (Peres-33, KS-117).
The construction script of the referee (c.py/build_153.py) depends on a private helper path and is not included.
