# cert32_construct.py  V1 (2026-08-08) -- STANDALONE; qudit_bench.py is NOT modified.
#
# THE d = 32 RUNG (first gap of the calibrated witness tower): construction,
# exact verification, and first calibration pass of a Weyl certificate at
# (d, m) = (32, 2), Hilbert dimension 1024, from cert16 by the FIBER DOUBLING
# mechanism of paperB ("the pure fiber pool over the minimal attaining family
# one level below") -- the same construction that produced cert16 from cert8
# (fiber16_ctxs.json IS the pure fiber pool over cert8's 89 contexts: all 7808
# contexts reduce mod 8 into cert8; re-verified here).  Archaeology note,
# recorded honestly: cert8 itself is NOT the pure fiber pool over cert4 (61 of
# its 62 triples reduce mod 4 OUTSIDE cert4's 6 contexts, and its 27 antipodal
# pairs {v, -v} have no cert4 counterpart), so the "uniform construction" claim
# of paperB holds verbatim for 8 -> 16 (and now 16 -> 32) but not for 4 -> 8.
#
# CLAIM (everything below re-verified in exact arithmetic when this file runs;
# labels PROVED / COMPUTATIONAL / CONDITIONAL / OPEN are load-bearing):
#   (1) MECHANISM (verified 16 -> 32 here, 8 -> 16 here, both constructive).
#     Base: the 363 support contexts of cert16 (fiber16_ctxs.json +
#     cert16_lambda.npy).  Fiber pool: for each base context C (letters in
#     Z_16^4) take ALL lifts v -> v + 16*x (x in {0,1}^4 per letter) that keep
#     the context commuting and closed mod 32 -- an affine GF(2) solution
#     space per context (kernel dims: 7 on the 343 triples, 4 on the 20 pairs)
#     -- giving a pool of 44,224 contexts on 5,708 observables, every one
#     verified: closed mod 32, pairwise symplectic form == 0 (mod 32), context
#     product an exact omega-scalar in the monomial Weyl algebra (scalars =
#     powers of tau = e^{i pi/32}, exponents mod 64, i.e. Z[x]/(x^32+1)).
#   (2) DEPTH (why no cheap certificate exists; PROVED by exhaustion over the
#     pool).  EVERY pool context scalar s is EVEN.  Hence every "parity"
#     certificate lam = 16*(GF(2) vector) has value 16*sum(s_C) == 0 (mod 32):
#     the mod-2 shadow route to value 16 is EMPTY at d = 32.  This is paperB's
#     Depth Rigidity in action: the obstruction lives at the top 2-adic layer
#     and needs weights of low 2-adic valuation.
#   (3) cert32 (PROVED, direct verification).  A mod-32 Howell-form solve of
#     lam^T [A | s] = (0,...,0,16) over a deterministic 5,808-row sub-pool
#     (first 16 lifts per base context) yields a certificate supported on 32
#     contexts (30 triples + 2 antipodal pairs, lifts of only 10 base
#     contexts) with 43 observables and weights lam in {+1, -1} (16 each)
#     forming an INTEGER left-kernel: signed multiplicities are EXACTLY 0 over
#     Z for all 43 observables, and the integer value is sum lam*s = -16, so
#     sum lam_C s(C) == 16 = d/2 (mod 32).  AvN: no assignment g: obs -> Z_32
#     solves A g == s (mod 32); value invariant under 50 random mu_32 relifts.
#     Pinned to cert32_min.json (cert8_min.json format); the construction is
#     deterministic and the pinned file is byte-compared on re-runs.
#   (4) VALUE GROUP (positive part PROVED; negative part COMPUTATIONAL).
#     {c : (0,...,0,c) in rowspace_Z32 [A|s]} over the FULL 44,224-row pool is
#     {0, 16}: 16 by the explicit certificate (re-verified directly), and the
#     exclusion of 8 (hence of every proper divisor value) by Howell-form
#     membership -- the Howell routine is unit-tested in-script against brute
#     force on random instances, but completeness on the big instance is not
#     separately certified, so the exclusion is labeled COMPUTATIONAL.
#     Cross-check: the base 363-family's mod-16 value group computes to {0, 8}
#     the same way, consistent with paperB's Fiber Projection theorem
#     (VG(Fib(F)) subset 2*VG(F), proved there): 2*{0,8} = {0,16}.
#   (5) CALIBRATION (first pass -- and, unexpectedly, COMPLETE: the cap is
#     ATTAINED, unlike d = 16).  Quantum value = n_C = 32 on EVERY state
#     (each context product == omega^{s(C)} I exactly -- operator identity,
#     so each cos-correlator is 1; v_mixed = 32 as well, state-depolarizing
#     threshold UNDEFINED (0/0) as for PM).  Forced congruence: for every
#     assignment g, sum_C lam_C delta_C == 16 (mod 32) with lam in {+-1}.
#     Exact min-plus DP over congruence classes with costs 1 - cos(2 pi k/32)
#     in the real cyclotomic field Q(cos(pi/16)) (degree 8, minimal polynomial
#     x^8 - 2x^6 + 5/4 x^4 - 1/4 x^2 + 1/128 = T_8(x)/128, faithful
#     representation, signs by exact interval bisection; NO float on any
#     decision path):  K_32 = 16*(1 - cos(pi/16)), i.e. sixteen unit deficits.
#     The cap  32 - K_32 = 16 + 16 cos(pi/16) ~ 31.6926  is ATTAINED by the
#     pinned assignment _G32_ATTAIN (found by seeded annealing; NOTHING about
#     how it was found is load-bearing): exactly sixteen unit deficits (eleven
#     +1, five -1), congruence instance 16, exact cost K_32, and ALL 43 values
#     lie in the observables' exact eigenphase sets.  Hence
#         ambient classical max = spectra-constrained classical max
#                               = 16 + 16 cos(pi/16)   EXACTLY (both attained),
#         quantum value 32 every state, gap 16(1 - cos(pi/16)) ~ 0.3074,
#         visibility threshold eta* = (1 + cos(pi/16))/2,
#         eps* = (1 - cos(pi/16))/2 ~ 0.00961.
#   (6) THE GENERAL 2^n QUESTION (labels):  PROVED (paperB Thm "Fiber
#     projection" + this file's exhaustions): the pure-pool value group can
#     only sit in the top layer, VG(Fib(F)) subset 2*VG(F).  VERIFIED AT 32
#     (this file) and at 16 (repo): the reflect direction "base attains =>
#     pool attains d/2" -- now n = 1..5 (d = 2, 4, 8, 16, 32).  CONJECTURAL:
#     cert(2^n) for ALL n (paperB Conjecture "fiber doubling law", reflect
#     direction; no proof; each new n needs one mod-2^n kernel solve, which
#     succeeded at every level tried so far).  With the odd-scaling theorem
#     (V58 stage oddscale, proved there), cert32 extends to d == 32 (mod 64)
#     as value-d/2 certificates (instances not run here), so the even gap
#     list of the program shrinks from d == 0 (mod 32) to d == 0 (mod 64):
#     first gaps 64, 128, 192.
#
# EXPECTED FINAL LINE: "cert32_construct PASS" (nonzero exit on any failure).
# Runtime: ~2-4 minutes (the full-pool Howell form for the value group
# dominates); everything is deterministic (pinned seeds only in cross-checks
# and in the non-load-bearing provenance of _G32_ATTAIN).

import os, sys, json, itertools
from fractions import Fraction
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

D0, D, MOD = 16, 32, 64          # base level, fiber level, tau-exponent modulus
M = 2                             # two 32-level qudits, Hilbert dim 1024
N = D ** M

# ----------------------------------------------------------------------------------
# Exact monomial algebra over tau = e^{i pi/32}, exponents mod 64 (Z[x]/(x^32+1)).
# Tuple form ports qudit_bench.py (convention pinned by weyl.py/verify_cert8/16);
# the vectorized form is the same arithmetic on int64 arrays (exact, no floats)
# and is cross-checked against the tuple form below.
# ----------------------------------------------------------------------------------

def m_id(n, mod):
    return (n, mod, tuple(range(n)), (0,) * n)

def m_mul(A, B):
    nA, modA, pA, eA = A; nB, modB, pB, eB = B
    assert nA == nB and modA == modB
    perm = tuple(pA[pB[j]] for j in range(nA))
    exps = tuple((eB[j] + eA[pB[j]]) % modA for j in range(nA))
    return (nA, modA, perm, exps)

def m_kron(A, B):
    nA, mod, pA, eA = A; nB, modB, pB, eB = B
    assert mod == modB
    n = nA * nB
    perm = [0] * n; exps = [0] * n
    for jA in range(nA):
        for jB in range(nB):
            J = jA * nB + jB
            perm[J] = pA[jA] * nB + pB[jB]
            exps[J] = (eA[jA] + eB[jB]) % mod
    return (n, mod, tuple(perm), tuple(exps))

def m_phase(A, k):
    n, mod, p, e = A
    return (n, mod, p, tuple((x + k) % mod for x in e))

def m_pow(A, k):
    R = m_id(A[0], A[1])
    for _ in range(k):
        R = m_mul(R, A)
    return R

def m_scalar(A):
    n, mod, p, e = A
    if p != tuple(range(n)): return None
    if any(x != e[0] for x in e): return None
    return e[0]

def weyl_builder(d, m):
    mod = 2 * d
    X = (d, mod, tuple((j + 1) % d for j in range(d)), (0,) * d)
    Z = (d, mod, tuple(range(d)), tuple((2 * j) % mod for j in range(d)))
    def T1(a, b):
        return m_mul(m_pow(X, a % d), m_pow(Z, b % d))
    def W(v):
        v = [int(x) % d for x in v]
        Mx = T1(v[0], v[1])
        for i in range(1, m):
            Mx = m_kron(Mx, T1(v[2 * i], v[2 * i + 1]))
        q = sum(v[2 * i] * v[2 * i + 1] for i in range(m))
        return m_phase(Mx, (-q) % mod)
    return W

def eig_omega_set(A, d):
    """Exact eigenphase set {j : omega^j in spec(A)} for monomial A, A^d = I."""
    n, mod, p, e = A
    assert mod == 2 * d
    assert m_scalar(m_pow(A, d)) == 0, "operator order does not divide d"
    seen = [False] * n
    js = set()
    for j0 in range(n):
        if seen[j0]: continue
        L = 0; E = 0; j = j0
        while not seen[j]:
            seen[j] = True
            E = (E + e[j]) % mod
            j = p[j]; L += 1
        sols = [jj for jj in range(d) if (2 * jj * L - E) % mod == 0]
        assert len(sols) == L, "cycle eigenphase count"
        js.update(sols)
    return js

# vectorized exact monomial Weyl operators at (d, m) = (32, 2), int64, no floats
_IDX1, _IDX2 = np.divmod(np.arange(N), D)
_IDENT = np.arange(N)

def wv(v):
    a1, b1, a2, b2 = [int(x) % D for x in v]
    perm = ((_IDX1 + a1) % D) * D + (_IDX2 + a2) % D
    ph = (2 * (b1 * _IDX1 + b2 * _IDX2) - (a1 * b1 + a2 * b2)) % MOD
    return perm, ph

def wv_scalar_of_context(C, cache):
    """Exact product of the (commuting) context word; returns omega-exponent s
    with product = omega^s I = tau^{2s} I, asserting perm-identity and constant
    even phase (the monomial-algebra scalar identity)."""
    perm, ph = _IDENT, np.zeros(N, dtype=np.int64)
    for v in C:
        if v not in cache: cache[v] = wv(v)
        pB, eB = cache[v]
        perm, ph = perm[pB], (eB + ph[pB]) % MOD
    assert (perm == _IDENT).all(), ("context product not perm-identity", C)
    e = int(ph[0])
    assert (ph == e).all(), ("context product not scalar", C)
    assert e % 2 == 0, ("scalar with odd tau exponent", C)
    return (e // 2) % D

def symp(u, v):
    return sum(u[2 * i + 1] * v[2 * i] - u[2 * i] * v[2 * i + 1] for i in range(M))

# ----------------------------------------------------------------------------------
# Fiber lift solution space (port of arf2.fiber_solspace): all lifts of a base
# context C at level d that stay commuting and closed at level 2d; an affine
# GF(2) space in the lift bits.  Deterministic RREF -> deterministic pool order.
# ----------------------------------------------------------------------------------

def fiber_solspace(C, d):
    m2 = len(C[0]); L = len(C); nb = m2 * L
    rows = []; rhs = []
    sc = [sum(C[i][c] for i in range(L)) for c in range(m2)]
    for c in range(m2):                       # closure: sum of lifted letters == 0 (mod 2d)
        row = [0] * nb
        for i in range(L): row[i * m2 + c] = 1
        rows.append(row); rhs.append((sc[c] // d) % 2)
    for i in range(L):                        # commutation: symplectic == 0 (mod 2d)
        for j in range(i + 1, L):
            row = [0] * nb
            for k in range(M):
                row[j * m2 + 2 * k]     ^= C[i][2 * k + 1] % 2
                row[j * m2 + 2 * k + 1] ^= C[i][2 * k] % 2
                row[i * m2 + 2 * k]     ^= C[j][2 * k + 1] % 2
                row[i * m2 + 2 * k + 1] ^= C[j][2 * k] % 2
            rows.append(row); rhs.append((symp(C[i], C[j]) // d) % 2)
    A = np.array(rows, dtype=np.int64) % 2; b = np.array(rhs, dtype=np.int64) % 2
    rn = len(A)
    Mx = np.concatenate([A, b.reshape(-1, 1)], axis=1) % 2
    piv = []; r = 0
    for c in range(nb):
        pr = next((i for i in range(r, rn) if Mx[i, c]), None)
        if pr is None: continue
        Mx[[r, pr]] = Mx[[pr, r]]
        for i in range(rn):
            if i != r and Mx[i, c]: Mx[i] ^= Mx[r]
        piv.append(c); r += 1
        if r == rn: break
    for i in range(r, rn):
        if Mx[i, nb] == 1 and not Mx[i, :nb].any():
            return None, None
    free = [c for c in range(nb) if c not in piv]
    x0 = np.zeros(nb, dtype=np.int64)
    for idx, c in enumerate(piv): x0[c] = Mx[idx, nb]
    ker = []
    for f in free:
        v = np.zeros(nb, dtype=np.int64); v[f] = 1
        for idx, c in enumerate(piv): v[c] = Mx[idx, f]
        ker.append(v % 2)
    return x0 % 2, ker

# ----------------------------------------------------------------------------------
# Howell row-space form over Z_{2^k} with optional transform tracking.  Used to
# (a) EXTRACT the certificate (positive claim: re-verified directly, so Howell
# correctness is NOT load-bearing there) and (b) decide value-group membership
# (negative claim: labeled COMPUTATIONAL; the routine is unit-tested below
# against brute force on random instances).
# ----------------------------------------------------------------------------------

class Howell:
    def __init__(self, nc, mod):
        self.nc = nc; self.mod = mod
        self.k = mod.bit_length() - 1
        assert 1 << self.k == mod
        self.piv = {}                          # col -> (row, transform, valuation)
    def _v2(self, a):
        a = int(a) % self.mod
        if a == 0: return self.k
        v = 0
        while a % 2 == 0: a //= 2; v += 1
        return v
    def _norm(self, row, tr, j):
        a = int(row[j]) % self.mod; v = self._v2(a)
        u = pow(a >> v, -1, self.mod)
        row = (row * u) % self.mod
        if tr is not None: tr = (tr * u) % self.mod
        return row, tr, v
    def insert(self, row, tr=None):
        queue = [(row.astype(np.int64) % self.mod, tr)]
        while queue:
            r, t = queue.pop()
            while True:
                nz = np.nonzero(r)[0]
                if len(nz) == 0: break
                j = int(nz[0]); a = int(r[j]); va = self._v2(a)
                if j in self.piv:
                    prow, ptr, vp = self.piv[j]
                    if va >= vp:
                        fac = (a >> vp) % self.mod
                        r = (r - fac * prow) % self.mod
                        if t is not None: t = (t - fac * ptr) % self.mod
                        continue
                    r, t, va = self._norm(r, t, j)
                    self.piv[j] = (r, t, va)
                    queue.append((prow, ptr))
                    if va > 0:
                        mlt = 1 << (self.k - va)
                        queue.append(((r * mlt) % self.mod,
                                      None if t is None else (t * mlt) % self.mod))
                    break
                r, t, va = self._norm(r, t, j)
                self.piv[j] = (r, t, va)
                if va > 0:
                    mlt = 1 << (self.k - va)
                    queue.append(((r * mlt) % self.mod,
                                  None if t is None else (t * mlt) % self.mod))
                break
    def reduce(self, row, tr=None):
        r = row.astype(np.int64) % self.mod; t = tr
        while True:
            nz = np.nonzero(r)[0]
            if len(nz) == 0: return r, t
            j = int(nz[0]); a = int(r[j]); va = self._v2(a)
            if j not in self.piv: return r, t
            prow, ptr, vp = self.piv[j]
            if va < vp: return r, t
            fac = (a >> vp) % self.mod
            r = (r - fac * prow) % self.mod
            if t is not None: t = (t - fac * ptr) % self.mod

def howell_unit_test():
    """Row-space membership vs brute force over all 32^3 combinations of 3
    random rows in Z_32^3; also mod 16.  Failure raises."""
    rng = np.random.default_rng(3232)
    for mod in (16, 32):
        for trial in range(4):
            Mrows = rng.integers(0, mod, size=(3, 3)).astype(np.int64)
            H = Howell(3, mod)
            for i in range(3):
                H.insert(Mrows[i].copy())
            cs = np.array(list(itertools.product(range(mod), repeat=3)),
                          dtype=np.int64)
            space = {tuple(x) for x in (cs @ Mrows % mod)}
            for tgt in itertools.product(range(mod), repeat=3):
                r, _ = H.reduce(np.array(tgt, dtype=np.int64))
                assert (not r.any()) == (tuple(np.array(tgt) % mod) in space), \
                    ("Howell membership mismatch", mod, trial, tgt)
    print("[howell] unit test vs brute force (mod 16, mod 32; 4+4 random instances): PASS")

# ----------------------------------------------------------------------------------
# Exact real cyclotomic field Q(cos(pi/16)) = Q(cos(2 pi/32)) (port of the
# qudit_bench _RealCyc pattern).  g = cos(pi/16) has minimal polynomial
# T_8(x)/128 = x^8 - 2x^6 + 5/4 x^4 - 1/4 x^2 + 1/128 (degree 8 = phi(32)/2,
# irreducible -- the real-cyclotomic polynomial of Q(zeta_32); representation
# faithful, equality = coefficient identity).  Signs by exact interval
# bisection on the isolating interval [97/100, 99/100] (the next root of T_8
# is cos(3 pi/16) ~ 0.831); NO float on any decision path.
# ----------------------------------------------------------------------------------

class RealCyc:
    def __init__(self, name, red, pcoeffs, lo, hi):
        self.name = name
        self.n = len(red)
        self.red = tuple(Fraction(c) for c in red)
        self.p = tuple(Fraction(c) for c in pcoeffs)
        self.lo, self.hi = Fraction(lo), Fraction(hi)
        assert self._psign(self.lo) < 0 < self._psign(self.hi), "isolating interval"
        pows = [[Fraction(0)] * self.n for _ in range(2 * self.n - 1)]
        for k in range(self.n):
            pows[k][k] = Fraction(1)
        for k in range(self.n, 2 * self.n - 1):
            prev = pows[k - 1]
            carry = prev[self.n - 1]
            row = [Fraction(0)] + prev[:-1]
            pows[k] = [row[i] + carry * self.red[i] for i in range(self.n)]
        self.pows = pows
        for _ in range(80):
            self._refine()
    def _psign(self, x):
        v = Fraction(0)
        for c in reversed(self.p):
            v = v * x + c
        return -1 if v < 0 else (1 if v > 0 else 0)
    def _refine(self):
        mid = (self.lo + self.hi) / 2
        if self._psign(mid) < 0: self.lo = mid
        else:                    self.hi = mid
    def el(self, *coeffs):
        c = [Fraction(x) for x in coeffs] + [Fraction(0)] * (self.n - len(coeffs))
        return RCElem(self, tuple(c[:self.n]))
    def gen(self):
        return self.el(0, 1)
    def _bounds(self, c):
        lo, hi = self.lo, self.hi
        plo = [lo ** k for k in range(self.n)]
        phi = [hi ** k for k in range(self.n)]
        a = sum(ci * plo[i] if ci >= 0 else ci * phi[i] for i, ci in enumerate(c))
        b = sum(ci * phi[i] if ci >= 0 else ci * plo[i] for i, ci in enumerate(c))
        return a, b
    def sign(self, c):
        if all(x == 0 for x in c): return 0
        for _ in range(500):
            a, b = self._bounds(c)
            if a > 0: return 1
            if b < 0: return -1
            self._refine()
        raise RuntimeError("sign undecided for nonzero element (cannot happen)")

class RCElem:
    __slots__ = ("F", "c")
    def __init__(self, F, c):
        self.F, self.c = F, c
    def __add__(self, o):
        return RCElem(self.F, tuple(a + b for a, b in zip(self.c, o.c)))
    def __sub__(self, o):
        return RCElem(self.F, tuple(a - b for a, b in zip(self.c, o.c)))
    def __mul__(self, o):
        F = self.F; n = F.n
        prod = [Fraction(0)] * (2 * n - 1)
        for i, a in enumerate(self.c):
            if a == 0: continue
            for j, b in enumerate(o.c):
                if b: prod[i + j] += a * b
        out = [Fraction(0)] * n
        for k, ck in enumerate(prod):
            if ck:
                row = F.pows[k]
                for i in range(n):
                    out[i] += ck * row[i]
        return RCElem(F, tuple(out))
    def __eq__(self, o):
        return self.c == o.c
    def __lt__(self, o):
        return self.F.sign(tuple(a - b for a, b in zip(self.c, o.c))) < 0
    def __le__(self, o):
        return not (o < self)
    def __hash__(self):
        return hash(self.c)
    def dec(self, digits=12):
        lo, hi = self.F.lo, self.F.hi
        while True:
            a, b = self.F._bounds(self.c)
            if b - a < Fraction(1, 10 ** (digits + 2)):
                return float((a + b) / 2)
            self.F._refine()

def rc_costs(F, d):
    """cos(2 pi k/d) = T_k(g) by the exact Chebyshev recurrence; self-checked:
    T_{d-k} = T_k, T_{d/2} = -1, sum_k T_k = 0."""
    g = F.gen(); one = F.el(1)
    T = [one, g]
    for _ in range(2, d):
        T.append(F.el(2) * g * T[-1] - T[-2])
    for k in range(1, d):
        assert T[k] == T[d - k]
    assert T[d // 2] == F.el(-1)
    tot = F.el(0)
    for k in range(d):
        tot = tot + T[k]
    assert tot == F.el(0)
    return T, [one - T[k] for k in range(d)]

def dp_congruence_min(d, cost, lams, target):
    """Exact min of sum_C cost[delta_C] over ALL delta in Z_d^n with
    sum lam_C delta_C == target (mod d); min-plus DP over residues, every
    comparison exact.  Relaxation over a SUPERSET of realizable deficit
    vectors => n_C - result is a sound upper bound on the classical value."""
    tabs = {}
    for lam in set(l % d for l in lams):
        t = [None] * d
        for delta in range(d):
            r = (lam * delta) % d
            c = cost[delta]
            if t[r] is None or c < t[r]:
                t[r] = c
        tabs[lam] = t
    dp = [None] * d
    dp[0] = cost[0]
    for lam in lams:
        t = tabs[lam % d]
        nd = [None] * d
        for r0 in range(d):
            v0 = dp[r0]
            if v0 is None: continue
            for r1 in range(d):
                c1 = t[r1]
                if c1 is None: continue
                r = (r0 + r1) % d
                v = v0 + c1
                if nd[r] is None or v < nd[r]:
                    nd[r] = v
        dp = nd
    return dp[target % d]

# ----------------------------------------------------------------------------------
# Pinned attaining assignment (omega-exponent per observable, sorted-observable
# order).  Found by seeded simulated annealing (rng seed 0) on the cos-deficit
# functional; NOTHING about how it was found is load-bearing: it is fully
# re-verified below in exact arithmetic (deficits, congruence, cost, spectra).
# ----------------------------------------------------------------------------------
_G32_ATTAIN = (4, 20, 22, 14, 10, 15, 16, 26, 14, 4, 26, 13, 1, 11, 17, 18, 25,
               13, 29, 11, 2, 27, 17, 21, 17, 11, 6, 20, 26, 0, 16, 30, 25, 18,
               10, 26, 2, 10, 25, 18, 16, 30, 17)

CERT_PATH = "cert32_min.json"
PERCTX = 16                       # deterministic sub-pool: first 16 lifts per base ctx

def main():
    print("=" * 78)
    print("cert32_construct V1 - fiber doubling cert16 -> cert32 (d = 32, m = 2,")
    print("  Hilbert dim 1024); exact arithmetic throughout; standalone")
    print("=" * 78)

    # ---- 0. Howell unit test (guards the value-group exclusion below) ------------
    howell_unit_test()

    # ---- 1. base: cert16 support family, re-verified (premise) ------------------
    ctxs16 = [[tuple(v) for v in C] for C in json.load(open("fiber16_ctxs.json"))]
    lam16v = np.load("cert16_lambda.npy")
    supp16 = [i for i in range(len(ctxs16)) if int(lam16v[i]) % D0]
    base = [ctxs16[i] for i in supp16]
    lam16 = [int(lam16v[i]) % D0 for i in supp16]
    assert len(base) == 363
    idx1_16, idx2_16 = np.divmod(np.arange(D0 * D0), D0)
    ident16 = np.arange(D0 * D0)
    def wv16(v):
        a1, b1, a2, b2 = [int(x) % D0 for x in v]
        perm = ((idx1_16 + a1) % D0) * D0 + (idx2_16 + a2) % D0
        ph = (2 * (b1 * idx1_16 + b2 * idx2_16) - (a1 * b1 + a2 * b2)) % (2 * D0)
        return perm, ph
    s16 = []
    cache16 = {}
    for C in base:
        assert len(C) in (2, 3) and len(set(C)) == len(C)
        assert all(sum(v[c] for v in C) % D0 == 0 for c in range(4)), "closure mod 16"
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                assert symp(C[i], C[j]) % D0 == 0, "base commutation"
        perm, ph = ident16, np.zeros(D0 * D0, dtype=np.int64)
        for v in C:
            if v not in cache16: cache16[v] = wv16(v)
            pB, eB = cache16[v]
            perm, ph = perm[pB], (eB + ph[pB]) % (2 * D0)
        assert (perm == ident16).all() and (ph == ph[0]).all() and int(ph[0]) % 2 == 0
        s16.append((int(ph[0]) // 2) % D0)
    mult16 = Counter()
    tot16 = 0
    for C, l, s in zip(base, lam16, s16):
        for v in C: mult16[v] += l
        tot16 = (tot16 + l * s) % D0
    assert all(c % D0 == 0 for c in mult16.values()) and tot16 == 8
    print(f"[base] cert16 support re-verified: 363 contexts, {len(mult16)} observables,")
    print("       lam^T A == 0 (mod 16), value 8 = d/2 (monomial-algebra scalars)")
    # provenance of cert16 itself: the pure fiber pool over cert8 (archaeology)
    c8 = json.load(open("cert8_min.json"))
    base8keys = {tuple(sorted(tuple(x % 8 for x in v) for v in it["ctx"]))
                 for it in c8["items"]}
    n_in8 = sum(1 for C in ctxs16
                if tuple(sorted(tuple(x % 8 for x in v) for v in C)) in base8keys)
    assert n_in8 == len(ctxs16) == 7808
    c4 = json.load(open("cert4_min.json"))
    base4keys = {tuple(sorted(tuple(x % 4 for x in v) for v in it["ctx"]))
                 for it in c4["items"]}
    tri8_out = sum(1 for it in c8["items"] if len(it["ctx"]) == 3 and
                   tuple(sorted(tuple(x % 4 for x in v) for v in it["ctx"]))
                   not in base4keys)
    pairs8 = sum(1 for it in c8["items"] if len(it["ctx"]) == 2)
    print(f"[archaeology] fiber16_ctxs.json IS the pure fiber pool over cert8:")
    print(f"       all 7808 contexts reduce (mod 8) into cert8's 89.  cert8 is NOT")
    print(f"       a pure pool over cert4: {tri8_out} of 62 triples reduce outside")
    print(f"       cert4, and it has {pairs8} antipodal pairs (recorded honestly).")

    # ---- 2. the fiber pool 16 -> 32 ---------------------------------------------
    pool = []; pool_base = []
    kdims = Counter()
    for bi, C in enumerate(base):
        x0, ker = fiber_solspace(C, D0)
        assert x0 is not None, ("base context admits no lift", C)
        kdims[len(ker)] += 1
        space = [x0]
        for kvec in ker:
            space = [(s + t * kvec) % 2 for s in space for t in (0, 1)]
        m2 = len(C[0])
        for x in space:
            lifted = tuple(tuple(int(C[i][c] + D0 * x[i * m2 + c]) for c in range(m2))
                           for i in range(len(C)))
            pool.append(lifted); pool_base.append(bi)
    assert dict(kdims) == {7: 343, 4: 20}, kdims
    assert len(pool) == 44224
    assert len({tuple(sorted(C)) for C in pool}) == 44224, "pool has duplicates"
    for C in pool:                            # every pool context: exact validity
        assert all(sum(v[c] for v in C) % D == 0 for c in range(4)), "closure mod 32"
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                assert symp(C[i], C[j]) % D == 0, "pool commutation (symplectic)"
    cache = {}
    svals = np.array([wv_scalar_of_context(C, cache) for C in pool], dtype=np.int64)
    obs_pool = sorted(cache)
    assert len(obs_pool) == 5708
    print(f"[pool] pure fiber pool over the 363 base contexts: 44,224 contexts")
    print(f"       (lift-space dims {{7: 343, 4: 20}}), 5,708 observables; every")
    print(f"       context closed mod 32, commuting, product an exact omega-scalar")

    # ---- 3. depth: the parity shortcut is EMPTY ----------------------------------
    assert int((svals % 2).sum()) == 0, "expected: every pool scalar is even"
    print("[depth] EVERY pool scalar s(C) is EVEN (44,224/44,224) => any parity")
    print("       certificate lam = 16*(mod-2 vector) has value 0 (mod 32): the")
    print("       mod-2 shadow route to value 16 is EMPTY -- Depth Rigidity; the")
    print("       certificate below needs weights of 2-adic valuation 0")

    # ---- 4. certificate extraction (deterministic Howell solve, sub-pool) --------
    bygroup = [[] for _ in range(len(base))]
    for i, b in enumerate(pool_base): bygroup[b].append(i)
    idxs = []
    for g in bygroup: idxs += g[:PERCTX]
    obs_sub = sorted({v for i in idxs for v in pool[i]})
    oi_sub = {v: k for k, v in enumerate(obs_sub)}
    nc = len(obs_sub) + 1
    assert len(idxs) == 5808 and len(obs_sub) == 4154
    H = Howell(nc, D)
    nr = len(idxs)
    for k, i in enumerate(idxs):
        row = np.zeros(nc, dtype=np.int64)
        for v in pool[i]: row[oi_sub[v]] += 1
        row[-1] = int(svals[i])
        tr = np.zeros(nr, dtype=np.int64); tr[k] = 1
        H.insert(row, tr)
    tgt = np.zeros(nc, dtype=np.int64); tgt[-1] = D // 2
    r, t = H.reduce(tgt, np.zeros(nr, dtype=np.int64))
    assert not r.any(), "sub-pool does not span the target (construction FAILED)"
    lam = (-t) % D                            # t accumulates -coefficients
    Bmat = np.zeros((nr, nc), dtype=np.int64)
    for k, i in enumerate(idxs):
        for v in pool[i]: Bmat[k, oi_sub[v]] += 1
        Bmat[k, -1] = int(svals[i])
    assert ((lam @ Bmat) % D == tgt % D).all(), "extracted lam fails re-check"
    supp = np.nonzero(lam)[0]
    items = [(pool[idxs[k]], int(lam[k]), int(svals[idxs[k]])) for k in supp]
    print(f"[construct] Howell solve of lam^T [A|s] = (0,...,0,16) mod 32 on the")
    print(f"       deterministic {nr}-row sub-pool (first {PERCTX} lifts/context):")
    print(f"       SOLVED; support {len(items)} contexts, weights " +
          str(dict(Counter(l for _, l, _ in items))))

    # ---- 5. the certificate, verified from scratch (load-bearing block) ----------
    assert len(items) == 32
    assert Counter(len(C) for C, _, _ in items) == Counter({3: 30, 2: 2})
    assert Counter(l for _, l, _ in items) == Counter({1: 16, 31: 16})
    nbase_used = len({tuple(sorted(tuple(x % D0 for x in v) for v in C))
                      for C, _, _ in items})
    assert nbase_used == 10
    W32 = weyl_builder(D, M)
    I1024 = m_id(N, MOD)
    obs_cert = sorted({v for C, _, _ in items for v in C})
    assert len(obs_cert) == 43
    Wc = {v: W32(v) for v in obs_cert}
    for v in obs_cert:                        # order: W(v)^32 = I exactly
        assert m_scalar(m_pow(Wc[v], D)) == 0, ("order violation", v)
    mult = Counter(); tot_int = 0
    for C, l, s in items:
        Ws = [Wc[v] for v in C]
        for i in range(len(Ws)):              # pairwise commutation, both orders
            for j in range(i + 1, len(Ws)):
                assert m_mul(Ws[i], Ws[j]) == m_mul(Ws[j], Ws[i]), ("noncommuting", C)
        P = I1024
        for A in Ws: P = m_mul(P, A)
        e = m_scalar(P)
        assert e is not None and e % 2 == 0, ("context product not scalar", C)
        assert (e // 2) % D == s, ("s mismatch", C, e // 2, s)
        w = 1 if l == 1 else -1               # lam in {1, 31} -> {+1, -1} over Z
        for v in C: mult[v] += w
        tot_int += w * s
    assert all(c == 0 for c in mult.values()), \
        "INTEGER multiplicity identity fails (expected exact 0 over Z)"
    assert tot_int == -16 and tot_int % D == 16
    print(f"[cert32] 32 contexts (30 triples + 2 antipodal pairs; lifts of")
    print(f"       {nbase_used} base contexts), 43 observables; weights +-1 form an")
    print(f"       INTEGER left-kernel (all 43 signed multiplicities EXACTLY 0);")
    print(f"       integer value sum lam*s = -16 == 16 = d/2 (mod 32)")
    print(f"       => AvN: no assignment g: obs -> Z_32 solves A g == s (mod 32)")
    rng = np.random.default_rng(32)
    for _ in range(50):                       # value invariant under mu_32 relifts
        c = {v: int(rng.integers(0, D)) for v in obs_cert}
        tot = 0
        for C, l, s in items:
            tot = (tot + l * (s + sum(c[v] for v in C))) % D
        assert tot == 16
    print("       value invariant under 50 random mu_32 relifts of all letters")

    # ---- 6. pin / compare cert32_min.json ----------------------------------------
    payload = {"value": 16,
               "items": [{"ctx": [list(v) for v in C], "lam": l, "s": s}
                         for C, l, s in items]}
    if os.path.exists(CERT_PATH):
        pinned = json.load(open(CERT_PATH))
        assert pinned == payload, "pinned cert32_min.json differs from reconstruction"
        print(f"[pin] {CERT_PATH} matches the deterministic reconstruction")
    else:
        with open(CERT_PATH, "w") as fh:
            json.dump(payload, fh)
        print(f"[pin] wrote {CERT_PATH}")

    # ---- 7. value group of the FULL pool (positive PROVED / negative COMPUTATIONAL)
    obs_all = sorted(cache)
    oi_all = {v: k for k, v in enumerate(obs_all)}
    ncf = len(obs_all) + 1
    Hf = Howell(ncf, D)
    for i in range(len(pool)):
        row = np.zeros(ncf, dtype=np.int64)
        for v in pool[i]: row[oi_all[v]] += 1
        row[-1] = int(svals[i])
        Hf.insert(row)
    vg = [c for c in range(D)
          if not Hf.reduce(np.array([0] * (ncf - 1) + [c], dtype=np.int64))[0].any()]
    assert vg == [0, 16], ("full-pool value group", vg)
    # cross-check at the base level: VG of the 363-family mod 16 should be {0, 8}
    obs_b = sorted({v for C in base for v in C})
    oi_b = {v: k for k, v in enumerate(obs_b)}
    Hb = Howell(len(obs_b) + 1, D0)
    for C, s in zip(base, s16):
        row = np.zeros(len(obs_b) + 1, dtype=np.int64)
        for v in C: row[oi_b[v]] += 1
        row[-1] = s
        Hb.insert(row)
    vgb = [c for c in range(D0)
           if not Hb.reduce(np.array([0] * len(obs_b) + [c], dtype=np.int64))[0].any()]
    assert vgb == [0, 8], ("base value group", vgb)
    print("[value group] full 44,224-context pool at d = 32: {0, 16} --")
    print("       16 PROVED (explicit certificate); '8 unreachable' COMPUTATIONAL")
    print("       (Howell membership; routine unit-tested, instance not separately")
    print("       certified).  Base 363-family at d = 16: {0, 8} (same method),")
    print("       consistent with paperB Fiber Projection VG(Fib) subset 2*VG(base)")

    # ---- 8. calibration (exact field Q(cos(pi/16))) ------------------------------
    F32 = RealCyc("Q(cos(pi/16))",
                  [Fraction(-1, 128), 0, Fraction(1, 4), 0, Fraction(-5, 4), 0, 2, 0],
                  [Fraction(1, 128), 0, Fraction(-1, 4), 0, Fraction(5, 4), 0, -2, 0, 1],
                  Fraction(97, 100), Fraction(99, 100))
    COS32, COST32 = rc_costs(F32, D)
    assert COS32[1] == F32.gen()
    lams = [l for _, l, _ in items]
    svec = np.array([s for _, _, s in items], dtype=np.int64)
    A32 = np.zeros((len(items), 43), dtype=np.int64)
    oi_c = {v: k for k, v in enumerate(obs_cert)}
    for r_, (C, _, _) in enumerate(items):
        for v in C: A32[r_, oi_c[v]] += 1
    lamv = np.array([1 if l == 1 else -1 for l in lams], dtype=np.int64)
    assert not (lamv @ A32).any() and int((lamv * svec).sum()) == -16
    K32 = dp_congruence_min(D, COST32, lams, D // 2)
    assert K32 == F32.el(16, -16), "K_32 = 16(1 - cos(pi/16))"
    cap = F32.el(len(items)) - K32
    assert cap == F32.el(16, 16)
    # pinned attainer: deficits, congruence, exact cost, spectra
    gatt = np.array(_G32_ATTAIN, dtype=np.int64)
    assert len(gatt) == 43 and (gatt < D).all()
    dv = (A32 @ gatt - svec) % D
    assert Counter(int(x) for x in dv) == Counter({0: 16, 1: 11, 31: 5})
    assert int(sum(int(l) * int(x) for l, x in zip(lams, dv))) % D == 16
    Satt = F32.el(0)
    for x in dv:
        Satt = Satt + COS32[int(x)]
    assert Satt == cap, "attainment: S(g) = 16 + 16 cos(pi/16) exactly"
    spec = {v: eig_omega_set(Wc[v], D) for v in obs_cert}
    assert all(int(gatt[oi_c[v]]) in spec[v] for v in obs_cert), \
        "attainer must respect all 43 exact eigenphase sets"
    # float cross-check (never a decision): random assignments stay below the cap
    Sf = np.cos(2 * np.pi * ((rng.integers(0, D, size=(20000, 43)) @ A32.T
                              - svec) % D) / D).sum(axis=1)
    assert Sf.max() <= cap.dec() + 1e-6
    eps = RCElem(F32, tuple(c / 2 for c in (F32.el(1) - F32.gen()).c))
    print("[calibration] forced congruence sum lam_C delta_C == 16 (mod 32);")
    print("       exact DP floor K_32 = 16(1 - cos(pi/16)) ~ %.6f" % K32.dec())
    print("       classical max (ambient AND spectra-constrained, both ATTAINED")
    print("       by the pinned assignment _G32_ATTAIN: sixteen unit deficits,")
    print("       11 x (+1) and 5 x (-1), all 43 spectra respected):")
    print("           16 + 16 cos(pi/16) ~ %.6f  EXACT in Q(cos(pi/16))" % cap.dec())
    print("       quantum value 32 on EVERY state (context products are scalar")
    print("       operator identities); v_mixed = 32 => state-depolarizing")
    print("       threshold UNDEFINED (0/0), as for PM; visibility S(eta) = 32 eta:")
    print("       eta* = (1 + cos(pi/16))/2, eps* = (1 - cos(pi/16))/2 ~ %.6f"
          % eps.dec())
    print("       (unlike d = 16, whose exact classical max stays OPEN, the d = 32")
    print("       witness is CALIBRATED: cap attained, spectra-respecting)")

    # ---- 9. the general 2^n statement (honest labels) ----------------------------
    print("[tower] PROVED (paperB Thm 'Fiber projection' + this file): pure-pool")
    print("       value groups can only halve upward: VG(Fib(F)) subset 2*VG(F).")
    print("       VERIFIED HERE: the doubling construction lands at n = 5 (d = 32,")
    print("       from cert16), as it did at d = 16 (from cert8).  CONJECTURAL:")
    print("       cert(2^n) exists for ALL n (paperB fiber-doubling conjecture,")
    print("       reflect direction; verified n <= 5, no proof).  COROLLARY (via")
    print("       the V58 odd-scaling theorem, instances not run here): cert32 x k")
    print("       covers d == 32 (mod 64); the program's even gap list shrinks to")
    print("       d == 0 (mod 64) -- first gaps 64, 128, 192.")
    print("cert32_construct PASS")

if __name__ == "__main__":
    main()
