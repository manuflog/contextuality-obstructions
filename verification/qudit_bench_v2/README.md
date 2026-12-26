# Scripts of the qudit benchmark (version 2)

Requirements: Python 3 with numpy (scipy for rounds.py); GAP for the two `.g` files.
Run each command from the folder that holds the script.

| Command | Checks |
|---|---|
| `python3 square_check.py` | the 6-context square at every even d (exact and high-precision phases) |
| `python3 matrix_check.py` | operator check: F_6 is satisfied by two 6-level systems; F_4 on two qubits is not (residual 2) |
| `python3 solution_group_check.py` | the 17-context family F_d: Weyl signs in {0, d/2}, reduction d = 2^n k -> 2^n, Todd–Coxeter on the solution group |
| `python3 independent/matrix_and_bounds.py` | independent matrix check and bounds |
| `gap independent/solution_group.g` | solution group from the operator relations in GAP (independent of the Python Todd–Coxeter) |
| `python3 budget.py` | the constants in the error budget of the d = 4 gap theorem |
| `python3 rounds.py` | the round counts in Section 7.1 (needs scipy) |
| `cd twelve-contexts; python3 verify12.py best_dim4.npz best_dim8.npz` | the stored strategies in dimensions 4 and 8: normalization and scores |
| `cd twelve-contexts; python3 gapcheck.py` | the rank bound of the gap argument for 12 and 17 contexts |
| `cd twelve-contexts; python3 verify_mixture.py mixture12.npz` (also `mixture17.npz`) | the stored mixtures of strategies |
| `cd twelve-contexts; python3 fresh.py D SECONDS` (D = 8, 9, 10, 12 or 15) | see-saw searches with new seeds; saved logs in `fresh-searches/` |
| `gap twelve-contexts/g12.g` | the solution group of the 12-context game in GAP |
| `cd imperfect-d4; python3 verify_strategy.py strat4.npz` (also `strat8.npz`) | the stored imperfect d=4 strategies (win probability, POVM error) |
| `cd imperfect-d4; python3 seesaw.py D [F] [T] [seed]` | the see-saw search that produced them (slow; not needed to check the stored files) |

`game.py` is a module used by `fresh.py`; run alone it prints nothing. A short run of `seesaw.py` (`python3 seesaw.py 4 F 25`, about 25 s) works from a fresh copy. Every command above was run from a fresh copy on 24 Dec 2026; `fresh.py` only as a short run at D = 8.
