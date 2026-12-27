"""Exact 6-torus of realizations of the 280-ray core in C^6 (standalone; needs numpy and python-flint).
Usage: python3 sixtorus.py d6galois_core_final.cache.json
Every nonzero entry m*X^e of ray i, coordinate c is multiplied by exp(i * s.w[i,c]) with integer weights w[i,c] in Z^6.
1. For each orthogonal pair the inner product is grouped by (power of X, weight difference); every group must have coefficient sum 0.
   Then all orthogonalities hold identically in (theta, s): a finite integer check, valid to all orders.
2. The six tangent vectors are independent modulo the full gauge algebra (all ray phases and all of u(6)) at two rational points of the circle.
   A rank modulo one prime bounds the rational rank from below. With flex = 6 (rank J = 3039) this torus is, near these points, all realizations.
Integers only, except the final numerical illustration."""
import json, sys
from fractions import Fraction as Fr
import numpy as np, flint
P = 2**31 - 1
val = {'0': (0, 0), '1': (1, 0), '-1': (-1, 0), 'X': (1, 1), '-X': (-1, 1)}
S = json.load(open(sys.argv[1]))['core_syms']
m = np.array([[val[c][0] for c in v] for v in S]); ex = np.array([[val[c][1] for c in v] for v in S]); V, d = m.shape
def buckets(i, j):
    B = {}
    for c in range(d):
        if m[i, c] and m[j, c]: B.setdefault(int(ex[j, c] - ex[i, c]), []).append((c, int(m[i, c] * m[j, c])))
    return B
E = [(i, j) for i in range(V) for j in range(i + 1, V) if all(sum(x for _, x in t) == 0 for t in buckets(i, j).values())]
idx = {(int(i), int(c)): k for k, (i, c) in enumerate(np.argwhere(m))}; n = len(idx)
rows = set()                                   # first-order condition for a rephasing g: sum over a bucket of coeff*(g_jc - g_ic) = 0
for i, j in E:
    for t in buckets(i, j).values():
        r = {}
        for c, x in t: r[idx[j, c]] = x; r[idx[i, c]] = -x
        rows.add(tuple(sorted(r.items())))
M = np.zeros((len(rows), n), int)
for k, r in enumerate(sorted(rows)):
    for c, x in r: M[k, c] = x
R, rk = flint.fmpz_mat(M.tolist()).rref()[0], flint.fmpz_mat(M.tolist()).rank()
den = flint.fmpz_mat(M.tolist()).rref()[1]; pc = []; c = 0
for r in range(rk):
    while R[r, c] == 0: c += 1
    pc.append(c)
free = sorted(set(range(n)) - set(pc)); N = [[Fr(0)] * len(free) for _ in range(n)]
for k, f in enumerate(free):
    N[f][k] = Fr(1)
    for r in range(rk): N[pc[r]][k] = Fr(-int(R[r, f]), int(den))
L = np.lcm.reduce([x.denominator for q in N for x in q]); N = np.array([[int(x * int(L)) for x in q] for q in N]); assert not (M @ N).any()
g = np.zeros((n, V + d), int)
for (i, c), k in idx.items(): g[k, i] = 1; g[k, V + c] = 1
rank = lambda A: flint.fmpz_mat(A.tolist()).rank()
print('rays', V, 'orthogonal pairs', len(E), 'nonzero entries', n, 'phase solutions', len(free), 'of which ray and diagonal phases', rank(g))
W = []; cur = g
for k in range(len(free)):
    t = np.c_[cur, N[:, k]]
    if rank(t) > rank(cur): W.append(k); cur = t
w = np.zeros((V, d, len(W)), int)
for (i, c), k in idx.items(): w[i, c] = N[k, W]
nb = 0
for i, j in E:
    for e, t in buckets(i, j).items():
        s = {}; nb += 1
        for c, x in t: q = tuple(w[j, c] - w[i, c]); s[q] = s.get(q, 0) + x
        assert not any(s.values()), (i, j, e)
print('torus dimension', len(W), ': all', nb, 'coefficient groups vanish identically; largest weight', abs(w).max())
for re, im, dn in ((3, 4, 5), (5, 12, 13)):
    A = np.where(ex == 0, m * dn, m * re); Q = np.where(ex == 0, 0, m * im); C = []
    add = lambda r, q: C.append(np.stack([r, q], -1).ravel().tolist())
    for i in range(V):
        r = np.zeros((V, d), int); q = r.copy(); r[i] = -Q[i]; q[i] = A[i]; add(r, q)
    for a in range(d):
        r = np.zeros((V, d), int); q = r.copy(); r[:, a] = -Q[:, a]; q[:, a] = A[:, a]; add(r, q)
        for b in range(a + 1, d):
            r = np.zeros((V, d), int); q = r.copy(); r[:, a] = A[:, b]; q[:, a] = Q[:, b]; r[:, b] = -A[:, a]; q[:, b] = -Q[:, a]; add(r, q)
            r = np.zeros((V, d), int); q = r.copy(); r[:, a] = -Q[:, b]; q[:, a] = A[:, b]; r[:, b] = -Q[:, a]; q[:, b] = A[:, a]; add(r, q)
    r0 = flint.nmod_mat([[x % P for x in v] for v in C], P).rank()
    for k in range(len(W)): add(-Q * w[:, :, k], A * w[:, :, k])
    r1 = flint.nmod_mat([[x % P for x in v] for v in C], P).rank()
    print('point (%d+%di)/%d: gauge rank' % (re, im, dn), r0, ', gauge and torus', r1, ', independent directions', r1 - (V + d * d - 1)); assert r1 - (V + d * d - 1) == len(W)
z = (m * np.exp(.9j * ex)).astype(complex); u = z * np.exp(1j * (w @ np.random.default_rng(3).uniform(-3, 3, len(W)))); I, J = np.array(E).T
print('illustration: largest inner product after a finite random move %.1e, largest change of a Gram modulus %.2f' % (abs((u[I].conj() * u[J]).sum(1)).max(), abs(abs(u.conj() @ u.T) - abs(z.conj() @ z.T)).max()))
np.save('sixtorus_weights.npy', w) if len(sys.argv) > 2 else None
