"""Exact checks for Paper C, "when averages suffice", items (5) and (6). Needs numpy and scipy.

Two qutrits, W(a,b)|x> = omega^(2ab + bx)|x+a> on each. Labels are elements of Z_3^4.
Test state: rho = (I - P)/8 with P|x> = |-x>; tr rho W(v) = -1/8 for every v != 0.
Family M: one triple in each of the 40 isotropic planes, W(v) and W(-v) = W(v)^2 counted as ONE observable.
    Every label is a multiple of an observable of M, so c determines the model (criterion (1)).
Family S: two triples in each plane, W(v) and W(-v) counted as TWO observables, as in the definition of c and L
    in Paper C when labels are the observables. Every label is again a multiple of an observable.
For both: c(rho) is in conv c(L^J), but rho is contextual. So criterion (1) does not make the averages suffice.
With W(v), W(-v) identified, S is tied and rho is outside the hull.
The LP solver only proposes certificates; both directions are then checked in rational arithmetic.
"""
import itertools
import json
import os
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import linprog

V = [v for v in itertools.product(range(3), repeat=4) if any(v)]
neg = lambda v: tuple(-x % 3 for x in v)
add = lambda u, v: tuple((x + y) % 3 for x, y in zip(u, v))
form = lambda u, v: (u[1] * v[0] - u[0] * v[1] + u[3] * v[2] - u[2] * v[3]) % 3


def weyl(v):
    a, b, c, d = v
    return {(x, y): (((x + a) % 3, (y + c) % 3), (2 * a * b + b * x + 2 * c * d + d * y) % 3)
            for x in range(3) for y in range(3)}


def mul(A, B):
    return {k: (A[m][0], (e + A[m][1]) % 3) for k, (m, e) in B.items()}


def check_operators():
    W = {v: weyl(v) for v in V + [(0, 0, 0, 0)]}
    for u in V:
        for v in V:
            if form(u, v) == 0:
                assert mul(W[u], W[v]) == W[add(u, v)]
        # tr(P W(u)): sum over k with image of k equal to -k
        fixed = [e for k, (m, e) in W[u].items() if tuple(-x % 3 for x in m) == k]
        assert fixed == [0]
        diag = [e for k, (m, e) in W[u].items() if m == k]
        assert diag.count(0) == diag.count(1) == diag.count(2)    # tr W(u) = 0
    print("operators: W(u)W(v) = W(u+v) on commuting pairs; tr rho W(v) = -1/8 for all v != 0")


def analyse(F, merge):
    canon = (lambda v: min(v, neg(v))) if merge else (lambda v: v)
    obs = sorted({canon(v) for C in F for v in C})
    pos = {o: i for i, o in enumerate(obs)}

    def functional(v):
        f = [0] * len(obs)
        f[pos[canon(v)]] = 1 if canon(v) == v else 2
        return f
    rows = [[sum(t) % 3 for t in zip(*map(functional, C))] for C in F]
    piv, R = [], [r[:] for r in rows]
    for c in range(len(obs)):
        p = next((i for i in range(len(piv), len(R)) if R[i][c]), None)
        if p is None:
            continue
        r = len(piv)
        R[r], R[p] = R[p], R[r]
        R[r] = [x * R[r][c] % 3 for x in R[r]]
        R = [row if i == r else [(x - row[c] * y) % 3 for x, y in zip(row, R[r])] for i, row in enumerate(R)]
        piv.append(c)
    basis = []
    for c in set(range(len(obs))) - set(piv):
        b = [0] * len(obs)
        b[c] = 1
        for i, p in enumerate(piv):
            b[p] = -R[i][c] % 3
        assert all(sum(x * y for x, y in zip(r, b)) % 3 == 0 for r in rows)
        basis.append(b)
    L = np.array(list(itertools.product(range(3), repeat=len(basis)))) @ np.array(basis) % 3
    # real part of the character value: 1 or -1/2, stored doubled as an integer. rho and L^J are symmetric under
    # lambda -> -lambda, so symmetric mixtures have real characters and only real parts are needed.
    val = lambda f: np.where(L @ np.array(f) % 3 == 0, 2, -1)
    lab = lambda f: tuple(L @ np.array(f) % 3)
    c = np.array([val(functional(o)) for o in obs])
    chars = []
    for u, v, w in F:
        for a, b in ((1, 0), (0, 1), (1, 1), (1, 2)):
            chars.append([(a * x + b * y) % 3 for x, y in zip(functional(u), functional(v))])
    e = np.array([val(f) for f in chars])
    covered = {x for o in obs for x in (o, neg(o))}
    assert covered == set(V)
    table = {}
    for o in obs:
        table.setdefault(o, set()).add(lab(functional(o)))
        table.setdefault(neg(o), set()).add(lab([2 * x for x in functional(o)]))
    untied = 0
    for u, v, w in F:
        for a, b in itertools.product(range(3), repeat=2):
            if a or b:
                g = tuple((a * x + b * y) % 3 for x, y in zip(u, v))
                untied += lab([a * x + b * y for x, y in zip(functional(u), functional(v))]) not in table[g]
    return obs, L, c, e, untied


def exact_solution(M, rhs, n):
    A = [[Q(int(x)) for x in row] + [Q(r)] for row, r in zip(M, rhs)]
    for k in range(n):
        p = next(i for i in range(k, len(A)) if A[i][k])
        A[k], A[p] = A[p], A[k]
        A[k] = [x / A[k][k] for x in A[k]]
        A = [r if i == k or not r[k] else [x - r[k] * y for x, y in zip(r, A[k])] for i, r in enumerate(A)]
    assert all(r[n] == 0 for r in A[n:])
    return [A[k][n] for k in range(n)]


def in_hull(c):
    """Exact mixture p with sum p = 1 and every listed observable at -1/8 (doubled: -1/4)."""
    M = np.vstack([np.unique(c, axis=0), np.ones(c.shape[1], int)])
    r = linprog(np.zeros(c.shape[1]), A_eq=M, b_eq=[-0.25] * (len(M) - 1) + [1], method="highs-ds")
    if r.status:
        return None
    s = np.flatnonzero(r.x > 1e-10)
    p = exact_solution(M[:, s], [Q(-1, 4)] * (len(M) - 1) + [1], len(s))
    assert min(p) > 0 and sum(p) == 1
    return len(p)


def witness(e):
    """Integer y with sum_f y_f chi_f(lambda) >= m for all lambda and value on rho < m (all values doubled)."""
    U = np.unique(e, axis=0)
    n = len(U)
    r = linprog(np.r_[np.full(n, -0.25), -1], A_ub=np.hstack([-U.T, np.ones((U.shape[1], 1))]), b_ub=np.zeros(U.shape[1]),
                bounds=[(-1, 1)] * n + [(None, None)], method="highs")
    y = np.rint(r.x[:n] * 5040).astype(int)
    m, value = int((y @ U).min()), Q(-int(y.sum()), 4)
    return Q(m) - value


if __name__ == "__main__":
    check_operators()
    fam = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "u4_families.json")))
    for name, merge in (("M", True), ("S", False), ("S", True)):
        F = [[tuple(map(int, v)) for v in C] for C in fam[name]]
        for C in F:
            assert len(set(C)) == 3 and add(add(C[0], C[1]), C[2]) == (0, 0, 0, 0) and form(C[0], C[1]) == 0
        obs, L, c, e, untied = analyse(F, merge)
        size, gap = in_hull(c), witness(e)
        assert gap > 0
        assert (size is None) == (name == "S" and merge)
        print(f"{name}, +-labels {'identified' if merge else 'separate'}: {len(F)} contexts, {len(obs)} observables, "
              f"|L^J| = {len(L)}, untied pairs {untied}; c(rho) in hull: "
              f"{'exact mixture of %d' % size if size else 'no'}; rho contextual (exact witness)")
    print("PASS")
