# d=4 mechanisms: free pair and no-x criticality (24 Dec 2026)
Supports the d=4 circle paper, Propositions prop:freepair and prop:noX. Requires numpy, sympy, python-sat.
- `free_pair_21.py`: the 21-ray set (19 fixed rays + an orthonormal pair u, v): orthogonality graph, 11 bases with even incidence (hand parity proof), exact flex 2 at x = 2 and at a non-real point.
- `mechanisms_noX.py NAME` (NAME in M11a, M12a, M13a, M11b): complete SAT enumeration of the 2238 maximal colourable subsets of the 40 rays over {0,±1}; adding all x-using rays leaves each colourable. Helpers: gen4.py, flexlib.py. About 3 s each.
- `d4_cores_sample.json`: random critical cores of the M10 and M9 stable graphs (Fable deep pass, 24 Dec).
- `core_flex_modp_M10.py` (x = 2i) and `core_flex_modp_M9.py` (x = (3+4i)/5): Hermitian flex of each core by rank modulo two 31/61-bit primes (an upper bound; equal to 1 exactly where the forward lemma gives flex >= 1).
