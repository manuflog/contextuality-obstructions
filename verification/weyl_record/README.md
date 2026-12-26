# Scripts of the Weyl certificates record

Requirements: Python 3 with numpy (scipy for `one_qudit_d6_states.py`). Run from this folder; the data files are in the parent folder.

| Command | Checks |
|---|---|
| `python3 record.py ../ ../d16_witnesses.json` | caps and attainment at d = 8 and 32, the two d = 16 assignments, odd scaling, small one-qudit cases |
| `python3 d16.py ../ ../d16_witnesses.json` | deficits, scores and spectra of the d = 16 assignments, in both lifts |
| `python3 up16.py ../` | the upper bound 356 + 7 cos(pi/8) at d = 16 |
| `python3 up16.py ../ 6` | the same search with a planted pattern of six deficits, which it must find |
| `python3 one_qudit_all_d.py 2 4 6 8 12` | the explicit one-qudit assignment on every commuting pair, at the listed d |
| `python3 one_qudit_d6_states.py` | contextual fraction of one-qudit states at d = 6 (numerical) |

`../cert32_construct.py` builds the d = 32 pool and certificate; `../weyl_pool_check.py` is a second program for the pool.
