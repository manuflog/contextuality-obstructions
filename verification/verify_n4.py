"""Referee checks for Proposition N4 (when the compressed coordinates are complete). Needs numpy and scipy.
1. Criterion (i): brute force over Z_d^2, d <= 10, in Smith-form invariants.
2. Part (iii) as first written is false: a d = 4 family with no character-complete context, whose listed
   observables nevertheless cover every character.
3. Part (ii) needs joint-spectrum assignments: at d = 6 all contexts are character-complete, and with the
   papers' L (context phase + single spectra) a state has c(rho) in conv L but CF >= 1/3. Exact mixture.
4. The five-context census family: which characters no listed observable covers.
5. d = 4, 8: all order-2 Weyl labels commute. A d = 8 character-complete family on noncommuting u, v has
   CF = 0 on random states (numerical), as the forest argument in REPORT-N4.md proves.
"""
import itertools
from fractions import Fraction
from math import gcd
import numpy as np
from scipy.optimize import linprog


def multiples(v, d):
    return {tuple(k * x % d for x in v) for k in range(d)}


def group(u, v, d):
    return {tuple((a * x + b * y) % d for x, y in zip(u, v)) for a in range(d) for b in range(d)}


def solve(cols, rhs):
    """Exact solution of sum x_i cols[i] = rhs for linearly independent integer columns."""
    n = len(cols)
    rows = [[Fraction(c[i]) for c in cols] + [Fraction(rhs[i])] for i in range(len(rhs))]
    for k in range(n):
        piv = next(i for i in range(k, len(rows)) if rows[i][k])
        rows[k], rows[piv] = rows[piv], rows[k]
        rows[k] = [x / rows[k][k] for x in rows[k]]
        for i in range(len(rows)):
            if i != k and rows[i][k]:
                f = rows[i][k]
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[k])]
    assert all(r[n] == 0 for r in rows[n:])
    return [rows[k][n] for k in range(n)]


def criterion():
    for d in range(2, 11):
        els = [x for x in itertools.product(range(d), repeat=2) if any(x)]
        cyc = {x: multiples(x, d) for x in els}
        for u, v in itertools.product(els, repeat=2):
            w = tuple((-a - b) % d for a, b in zip(u, v))
            if not any(w):
                continue
            minors = [u[0] * v[1] - u[1] * v[0], d * d] + [d * x for x in u + v]
            g1 = gcd(d, *u, *v)
            n1, n2 = d // g1, d * g1 // gcd(*minors)      # Gamma = Z_n1 x Z_n2
            U, V, W = cyc[u], cyc[v], cyc[w]
            covered = len(U | V | W) == n1 * n2
            cyclic = max(len(U), len(V), len(W)) == n1 * n2
            klein = n2 == 2 and n1 % 4 == 2 and len(U) == len(V) == len(W) == n1 and U != V != W != U
            assert covered == (cyclic or klein)
    print("1. criterion (i): no mismatch, d = 2..10")


def part_iii():
    lab = lambda i, j: (i, 0, j, 0)
    F = [[lab(1, 0), lab(0, 1), lab(3, 3)], [lab(1, 2), lab(2, 1), lab(1, 1)], [lab(1, 3), lab(1, 0), lab(2, 1)]]
    listed = set().union(*(multiples(v, 4) for C in F for v in C))
    for C in F:
        assert all(sum(v[i] for v in C) % 4 == 0 for i in range(4))
        assert set().union(*(multiples(v, 4) for v in C)) < group(C[0], C[1], 4) <= listed
    print("2. d = 4, three contexts, none character-complete, all characters listed: (iii) as written is false")


def part_ii():
    # labels 3a + 2x: a runs over a two-qubit Peres-Mermin square, x is one common Z_3 label. The Z_3 part of
    # every observable is the same operator; the papers' L lets it take different values t_u with line sums 0.
    lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7)]        # deleted context (2, 5, 8)
    # signs +1 on the five lines; product of the six is -1, so quantum has s2 s5 s8 = -1 and L has +1
    S = [s for s in itertools.product((1, -1), repeat=9) if all(s[a] * s[b] * s[c] == 1 for a, b, c in lines)]
    T = [t for t in itertools.product(range(3), repeat=9) if all((t[a] + t[b] + t[c]) % 3 == 0 for a, b, c in lines)]
    # rho = (1/3) [sector 0: joint eigenstate with (s2, s5, s8) = (1, 1, -1)] + (2/3) [sectors 1, 2: maximally mixed]
    ghost = {2: 1, 5: 1, 8: -1}
    target = [Fraction(1, 3) if j == 0 else Fraction(ghost.get(u, 0) if k == 0 else 0, 3)
              for u in range(9) for k in range(3) for j in range(2)]
    pts = [(s, t) for s in S for t in T]
    vec = lambda s, t: [int(t[u] == k) * (s[u] if j else 1) for u in range(9) for k in range(3) for j in range(2)]
    V = np.array([vec(s, t) for s, t in pts], float)
    r = linprog(np.zeros(len(pts)), A_eq=V.T, b_eq=[float(x) for x in target], method="highs-ds")
    assert r.status == 0
    support = [p for p, x in zip(pts, r.x) if x > 1e-9]
    mix = dict(zip(support, solve([vec(*p) for p in support], target)))
    total = [sum(q * vec(*p)[i] for p, q in mix.items()) for i in range(len(target))]
    assert total == target and sum(mix.values()) == 1 and min(mix.values()) > 0
    # in sector 0 every joint-spectrum assignment has s2 s5 s8 = +1, but rho has -1 there: weight 1/3 is contextual
    assert all(s[2] * s[5] * s[8] == 1 for s in S)
    print(f"3. d = 6: c(rho) is an exact mixture of {len(mix)} assignments in the papers' L ({len(pts)}), CF >= 1/3")


def census():
    lab = lambda s: tuple(map(int, s))
    F = [["0020", "2100", "2320"], ["0021", "2000", "2023"], ["0021", "2100", "2323"], ["0101", "2020", "2323"],
         ["0101", "2023", "2320"]]
    F = [[lab(v) for v in C] for C in F]
    listed = set().union(*(multiples(v, 4) for C in F for v in C))
    un = sorted(set().union(*(group(C[0], C[1], 4) for C in F)) - listed)
    assert {lab("0220"), lab("2002"), lab("2222")} <= set(un)
    print("4. census family: characters no listed observable covers:", ["".join(map(str, v)) for v in un])


def weyl(v, d):
    X, Z = np.roll(np.eye(d), 1, axis=0), np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    p = np.linalg.matrix_power
    phase = np.exp(-1j * np.pi / d * (v[0] * v[1] + v[2] * v[3]))
    return phase * np.kron(p(X, v[0]) @ p(Z, v[1]), p(X, v[2]) @ p(Z, v[3]))


def contextual_fraction(F, rho, d):
    """CF over assignments that respect every context's joint spectrum."""
    w = np.exp(2j * np.pi / d)
    proj = {v: [sum(w ** (-j * k) * np.linalg.matrix_power(weyl(v, d), k) for k in range(d)) / d
                for j in range(d)] for C in F for v in C}
    outcomes = [[(a, P) for a in itertools.product(range(d), repeat=3)
                 if np.trace(P := proj[C[0]][a[0]] @ proj[C[1]][a[1]] @ proj[C[2]][a[2]]).real > 1e-9] for C in F]
    sols = [{}]
    for C, outs in zip(F, outcomes):
        sols = [{**s, **dict(zip(C, a))} for s in sols for a, _ in outs if all(s.get(v, x) == x for v, x in zip(C, a))]
    rows = [[float(all(s[v] == x for v, x in zip(C, a))) for s in sols] for C, outs in zip(F, outcomes) for a, _ in outs]
    e = [max(np.trace(rho @ P).real, 0) for outs in outcomes for _, P in outs]
    r = linprog(-np.ones(len(sols)), A_ub=np.array(rows), b_ub=e, method="highs")
    return 1 + r.fun, len(sols)


def prime_power():
    for d in (4, 8):
        els = [x for x in itertools.product((0, d // 2), repeat=4)]
        assert all((u[1] * v[0] - u[0] * v[1] + u[3] * v[2] - u[2] * v[3]) % d == 0 for u in els for v in els)
    d, u, v = 8, (1, 0, 0, 0), (0, 1, 0, 0)
    z = (1, 1, 0, 0)
    m = lambda k, x: tuple(k * t % d for t in x)
    F = [(x, m(3, x), m(4, x)) for x in (u, v, z)] + [(m(4, u), m(4, v), m(4, z))]
    rng = np.random.default_rng(0)
    cfs = []
    for _ in range(5):
        x = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
        cf, n = contextual_fraction(F, np.outer(x, x.conj()) / np.vdot(x, x).real, d)
        cfs.append(cf)
    assert max(cfs) < 1e-7
    print(f"5. order-2 labels all commute at d = 4, 8; d = 8 character-complete family ({n} assignments): CF = 0")


if __name__ == "__main__":
    criterion(); part_iii(); part_ii(); census(); prime_power()
