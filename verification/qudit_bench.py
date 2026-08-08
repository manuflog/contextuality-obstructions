# V58 - QUDIT BENCHMARKING SUITE, STAGE 1: witness inventory + exact robustness
# margins + compatibility-assumption ledger + honest scope. (M3 of QC_BRIDGE.md.)
#
# CLAIM. (i) INVENTORY (stage 1) + stage cert4bound (stage 2): the program possesses
#   exactly TWO state-independent operator witnesses with certified deterministic
#   bounds. (1) The Peres-Mermin witness on two qubits (Hilbert dim 4): quantum
#   value 6 (every state, incl. maximally mixed), noncontextual bound 4 (brute
#   force over all 512 sign assignments). (2) NEW, stage cert4bound: the paperB
#   cos-functional on the six cert4 contexts (Weyl d=4, m=2, Hilbert dim 16):
#   quantum value 6 (every state - each context correlator is a scalar identity),
#   deterministic bound 4 by exhaustion over ALL 4^9 = 262,144 assignments (and
#   the same bound on the 32,768 spectra-constrained ones) - the program's first
#   operator-witness bound above d=2. (3) NEW, stage towerbounds: the same
#   cos-functional on the cert8 contexts (Weyl d=8, m=2, Hilbert dim 64) is a
#   calibrated witness with EXACT classical maximum 88 + sqrt2/2 (quantum 89 on
#   every state): upper bound from the certificate's forced congruence
#   sum lam_C delta_C == d/2 (mod d) via an exact min-plus DP in Q(sqrt2),
#   attained by a pinned, fully re-verified, spectra-respecting assignment.  At
#   cert16 (d=16, dim 256) the same DP cap 362 + cos(pi/8) holds but is PROVABLY
#   not attained; kernel-certified exclusion refines it to <= 357 + 6cos(pi/8),
#   and V60's pinned degree-2 attainer (imported read-only from
#   contextuality_degree.py and fully re-verified here: two deficits
#   delta = 8 = d/2, ALL 361 exact spectra respected) attains S = 359 EXACTLY -
#   exact sandwich 359 <= max <= 357 + 6cos(pi/8), lower end attained on BOTH
#   the ambient and spectra-constrained spaces, exact maximum OPEN (labeled);
#   the syndrome group Z_16^363/Im(A) of the coset minimum-weight problem has
#   order EXACTLY 2^144 = 16^36 (verified Smith form, U and V units mod 16).
#   (4) NEW, stage cert6: canonical d=6 certificate
#   (cert6_min.json: the PM x3 closed-triple family at m=2, Hilbert dim 36, six
#   contexts, lam=(1,1,1,5,5,5), value 3 = d/2) with EXACT calibrated bounds:
#   quantum 6 on every state; ambient classical max 9/2 (full 6^9 exhaustion;
#   equals the lam-congruence DP cap, attained), spectra-constrained max 4
#   (2^9; PM's own histogram - the KS spectral constraint is load-bearing at
#   d=6, unlike d=4 and d=8); minimal (no proper subfamily certifies); and at
#   m=1 NO closed-triple certificate exists at all (a pinned spectra-respecting
#   assignment solves ALL 56 closed commuting triples on the 35 single-qudit
#   labels) - the last even rung <= 8, closed. The d=4 census's 61 facet classes
#   (23,256 facets; tier-2 sub-orbit: 21,504 exact {0,+-1}-lifts with integer
#   bounds {6,7}) are STATE-DEPENDENT witnesses (CF(rho)>0 <=> facet violated,
#   V43). At single-qudit d=6,8,10,12 the program has KS-colorability
#   obstructions only (V57); NO operator witness with a deterministic bound
#   exists there today (the d=6 witness above lives at m=2, dim 36; stage cert6
#   PROVES the single-qudit closed-triple route empty at d=6).
# (ii) MARGINS, all exact rational arithmetic: PM has v_mixed = 6 = v_Q, so the
#   state-depolarizing threshold eps* = (v_Q-bound)/(v_Q-v_mixed) is UNDEFINED (0/0):
#   state noise never degrades a state-independent witness. Under the uniform context-
#   correlator visibility model S(eta)=6*eta the exact threshold is eta*=2/3, i.e.
#   tolerated effective noise eps* = 1/3. The ibm_fez calibration point S = 4.6125 =
#   369/80 gives eps_eff = 1 - S/6 = 37/160 exactly, margin to threshold 49/480.
#   For the census facets the maximally mixed state's moment vector is computed
#   EXACTLY (monomial Weyl traces over Z[zeta_8]); every one of the 23,256 facets is
#   satisfied at it (=> CF(mixed)=0, certified), and the per-class mixed-state margin
#   M0 is the exact denominator datum in eps*(rho) = V(rho)/(V(rho)+M0).
# PROOF SKETCH. All operator algebra is done in an exact monomial representation:
#   a Weyl word is (permutation, exponent vector) over tau = e^{i*pi/d}, multiplied
#   by integer arithmetic on exponents mod 2d; scalars, traces and eigenvalue sets
#   are decided by exact reduction modulo Phi_{2d}(x) = x^d + 1 (2d a power of two
#   for every dimension needing traces: d = 2,4,8,16; the d=6 stage decides only
#   scalars and eigenphase sets, which need no cyclotomic reduction - monomial
#   exponents live in Z_12 exactly). No float enters any certificate
#   path; numpy is used only for exact int64 linear algebra on small integers.
#   Deterministic bounds by exhaustive enumeration (512 PM sign assignments; 64
#   census vertices rebuilt from scratch). Caches are read ONLY
#   (cert*_min.json, fiber16_ctxs.json, cert16_lambda.npy, d4_facet_classes.npz,
#   d4_tier2_orbit_data.npz); no file is written or modified.
# STAGES (CLI):  python3 qudit_bench.py
#   [inventory|margins|cert4bound|cert6|towerbounds|ledger|report|all]
#   (default: all). EXPECTED FINAL OUTPUT LINE:  V58 PASS  (~1 min: the
#   towerbounds exclusion machinery dominates; all other stages are < 1 s)
import sys, os, json, itertools
from fractions import Fraction
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

# ----------------------------------------------------------------------------------
# Exact monomial algebra over tau = e^{i pi / d}, exponents mod 2d.
# A monomial matrix M is (n, mod, perm, exps): M|j> = tau^{exps[j]} |perm[j]>.
# Convention pinned by weyl.py / verify_cert8.py / verify_cert16.py:
#   X|j> = |j+1 mod d>,  Z|j> = w^j |j>  (w = tau^2),
#   W(v) = tau^{-sum a_i b_i} kron_i X^{a_i} Z^{b_i}.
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

def m_inv(A):
    n, mod, p, e = A
    perm = [0] * n; exps = [0] * n
    for j in range(n):
        perm[p[j]] = j
        exps[p[j]] = (-e[j]) % mod
    return (n, mod, tuple(perm), tuple(exps))

def m_scalar(A):
    """Return exponent s with A = tau^s * I, else None."""
    n, mod, p, e = A
    if p != tuple(range(n)): return None
    if any(x != e[0] for x in e): return None
    return e[0]

def m_trace_coeffs(A, d):
    """Exact trace as integer coefficient vector over the Z-basis 1,tau,...,tau^{d-1}
    of Z[tau], using tau^d = -1 (valid: 2d is a power of two for every d used)."""
    n, mod, p, e = A
    assert mod == 2 * d and (2 * d) & (2 * d - 1) == 0, "Phi_{2d}=x^d+1 needs 2d a power of 2"
    c = [0] * d
    for j in range(n):
        if p[j] == j:
            k = e[j] % (2 * d)
            if k < d: c[k] += 1
            else:     c[k - d] -= 1
    return c

def weyl_builder(d, m):
    mod = 2 * d
    X = (d, mod, tuple((j + 1) % d for j in range(d)), (0,) * d)
    Z = (d, mod, tuple(range(d)), tuple((2 * j) % mod for j in range(d)))
    def T1(a, b):
        return m_mul(m_pow(X, a % d), m_pow(Z, b % d))
    def W(v):
        v = [int(x) % d for x in v]
        M = T1(v[0], v[1])
        for i in range(1, m):
            M = m_kron(M, T1(v[2 * i], v[2 * i + 1]))
        q = sum(v[2 * i] * v[2 * i + 1] for i in range(m))
        return m_phase(M, (-q) % mod)
    return W

def eig_omega_set(A, d):
    """Exact eigenphase set {j : omega^j in spec(A)} for a monomial A with A^d = I.
    Per permutation cycle of length L and phase exponent E, the eigenvalues are the
    j in Z_d with 2 j L == E (mod 2d); asserts exactly L solutions per cycle."""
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
        sols = [j for j in range(d) if (2 * j * L - E) % mod == 0]
        assert len(sols) == L, "eigenvalue count mismatch on a cycle"
        js.update(sols)
    return sorted(js)

# ----------------------------------------------------------------------------------
# PM block (two qubits, Hilbert dim 4): full exact re-derivation.
# ----------------------------------------------------------------------------------

_PM = None
def pm_certify():
    global _PM
    if _PM is not None: return _PM
    d = 2
    W = weyl_builder(d, 2)
    obs = dict(XI=(1,0,0,0), IX=(0,0,1,0), XX=(1,0,1,0),
               IZ=(0,0,0,1), ZI=(0,1,0,0), ZZ=(0,1,0,1),
               XZ=(1,0,0,1), ZX=(0,1,1,0), YY=(1,1,1,1))
    names = list(obs)
    fam = [['XI','IX','XX'], ['IZ','ZI','ZZ'], ['XZ','ZX','YY'],
           ['XI','IZ','XZ'], ['IX','ZI','ZX'], ['XX','ZZ','YY']]
    M = {nm: W(obs[nm]) for nm in names}
    # each observable squares to I (exactly)
    for nm in names:
        assert m_scalar(m_mul(M[nm], M[nm])) == 0, nm
    # commute/anticommute structure: each operator commutes with exactly its 4
    # row/column partners and anticommutes with the remaining 4
    partners = {nm: set() for nm in names}
    for C in fam:
        for a in C:
            partners[a].update(x for x in C if x != a)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            AB, BA = m_mul(M[a], M[b]), m_mul(M[b], M[a])
            if AB == BA:
                assert b in partners[a], (a, b, "commute but not partners")
            else:
                assert AB == m_phase(BA, 2), (a, b, "neither commute nor anticommute")
                assert b not in partners[a], (a, b, "partners but anticommute")
    # context products: rows +I,+I,+I, columns +I,+I,-I  (tau=i, tau^2=-1)
    signs = []
    for C in fam:
        P = m_id(4, 4)
        for nm in C: P = m_mul(P, M[nm])
        s = m_scalar(P)
        assert s in (0, 2), (C, s)
        signs.append(+1 if s == 0 else -1)
    assert signs == [1, 1, 1, 1, 1, -1], signs
    # six-sign product = -1 (the d=2 obstruction, value d/2 = 1)
    prod = 1
    for s in signs: prod *= s
    assert prod == -1
    # quantum value: the SIGNED sum of context-product operators is 6*I exactly,
    # so S(rho) = 6 for EVERY state; and |<+-I>| = 1 caps each term, so 6 = max.
    v_Q = Fraction(6)
    # v_mixed from exact traces: Tr(context product)/4 = sign
    v_mixed = Fraction(0)
    wit_sign = [1, 1, 1, 1, 1, -1]        # witness S = R1+R2+R3+C1+C2-C3
    for k, C in enumerate(fam):
        P = m_id(4, 4)
        for nm in C: P = m_mul(P, M[nm])
        c = m_trace_coeffs(P, 2)          # basis 1, tau=i ; Tr = c[0] + c[1] i
        assert c[1] == 0
        v_mixed += Fraction(wit_sign[k] * c[0], 4)
    assert v_mixed == 6
    # deterministic bound: brute force over ALL 512 sign assignments
    best = -10; attain = 0; histo = Counter()
    for bits in itertools.product((1, -1), repeat=9):
        g = dict(zip(names, bits))
        vals = []
        for C in fam:
            r = 1
            for nm in C: r *= g[nm]
            vals.append(r)
        Sdet = vals[0] + vals[1] + vals[2] + vals[3] + vals[4] - vals[5]
        histo[Sdet] += 1
        if Sdet > best: best, attain = Sdet, 1
        elif Sdet == best: attain += 1
    assert best == 4 and histo[6] == 0 and histo[5] == 0
    _PM = dict(v_Q=v_Q, bound=Fraction(4), v_mixed=v_mixed, n_attain=attain,
               signs=signs, histo=dict(sorted(histo.items())))
    return _PM

# ----------------------------------------------------------------------------------
# Weyl cocycle certificates cert4 / cert8 / cert16: exact re-verification.
# ----------------------------------------------------------------------------------

def cert_verify(d, items, expect_value):
    """items: list of (ctx list-of-labels, lam). Verifies pairwise commutation,
    scalar context products in mu_d (omega powers), the multiplicity condition
    lambda^T A == 0 mod d, and the certificate value  sum lam*s == expect (mod d)."""
    W = weyl_builder(d, 2)
    mod = 2 * d
    mult = Counter(); total = 0
    svals = []
    for ctx, lam in items:
        Ws = [W(v) for v in ctx]
        for i in range(len(Ws)):
            for j in range(i + 1, len(Ws)):
                assert m_mul(Ws[i], Ws[j]) == m_mul(Ws[j], Ws[i]), ("noncommuting", ctx)
        P = m_id(d * d, mod)
        for A in Ws: P = m_mul(P, A)
        e = m_scalar(P)
        assert e is not None and e % 2 == 0, ("context product not an omega scalar", ctx)
        s = (e // 2) % d
        svals.append(s)
        for v in ctx: mult[tuple(v)] += lam
        total = (total + lam * s) % d
    assert all(c % d == 0 for c in mult.values()), "multiplicity condition fails"
    assert total == expect_value % d, (total, expect_value)
    return svals

_CERTS = None
def certs_certify():
    global _CERTS
    if _CERTS is not None: return _CERTS
    out = {}
    c4 = json.load(open("cert4_min.json"))
    it4 = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c4["items"]]
    s4 = cert_verify(4, it4, int(c4["value"]))
    out["cert4"] = dict(d=4, contexts=len(it4),
                        nobs=len({v for C, _ in it4 for v in C}),
                        value=int(c4["value"]), svals=s4)
    c6 = json.load(open("cert6_min.json"))
    it6 = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c6["items"]]
    s6 = cert_verify(6, it6, int(c6["value"]))
    out["cert6"] = dict(d=6, contexts=len(it6),
                        nobs=len({v for C, _ in it6 for v in C}),
                        value=int(c6["value"]), svals=s6)
    c8 = json.load(open("cert8_min.json"))
    it8 = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c8["items"]]
    s8 = cert_verify(8, it8, int(c8["value"]))
    for s, it in zip(s8, c8["items"]):        # cross-check stored s labels
        assert s == int(it["s"]) % 8
    out["cert8"] = dict(d=8, contexts=len(it8),
                        nobs=len({v for C, _ in it8 for v in C}),
                        value=int(c8["value"]), svals=s8)
    ctxs = [[tuple(v) for v in C] for C in json.load(open("fiber16_ctxs.json"))]
    lam = np.load("cert16_lambda.npy")
    it16 = [(ctxs[i], int(lam[i]) % 16) for i in range(len(ctxs)) if int(lam[i]) % 16]
    s16 = cert_verify(16, it16, 8)
    out["cert16"] = dict(d=16, contexts=len(it16),
                         nobs=len({v for C, _ in it16 for v in C}),
                         value=8, svals=s16)
    _CERTS = out
    return out

# ----------------------------------------------------------------------------------
# d=4 census block: exact vertex rebuild + facet re-verification + exact
# maximally-mixed moment vector.
# ----------------------------------------------------------------------------------

RE_IM = {0: (1, 0), 1: (0, -1), 2: (-1, 0), 3: (0, 1)}   # exp(-i*pi/2*k)

_CENSUS = None
def census_certify():
    global _CENSUS
    if _CENSUS is not None: return _CENSUS
    d = 4
    W = weyl_builder(d, 2)
    fam = [[tuple(v) for v in it["ctx"]] for it in json.load(open("cert4_min.json"))["items"]]
    obs = sorted({t for C in fam for t in C}); oi = {t: k for k, t in enumerate(obs)}
    # exact context phases s(C): product = omega^{s} I
    S = []
    for C in fam:
        P = m_id(16, 8)
        for v in C: P = m_mul(P, W(v))
        e = m_scalar(P)
        assert e is not None and e % 2 == 0
        S.append((e // 2) % 4)
    CTX = fam[1:6]                                        # DROP = 0 (deleted context)
    # exact spectra (as omega-exponent sets), and W(v)^4 = I for every observable
    spec = {v: eig_omega_set(W(v), 4) for v in obs}
    # deterministic assignments: exhaustive over Z_4^9 with the context and
    # spectral-support constraints (exact integer arithmetic)
    A = np.zeros((5, 9), dtype=np.int64)
    for r, C in enumerate(CTX):
        for v in C: A[r, oi[v]] += 1
    rhs = np.array([S[i] for i in range(6) if i != 0], dtype=np.int64)
    grid = np.array(list(itertools.product(range(4), repeat=9)), dtype=np.int64)
    ok = ((grid @ A.T) % 4 == rhs % 4).all(axis=1)
    for v in obs:
        ok &= np.isin(grid[:, oi[v]], spec[v])
    L = grid[ok]
    assert len(L) == 64, len(L)
    # vertex moment vectors in the 150 character coordinates, exact integers
    V150 = []
    for row in L:
        vec = []
        for C in CTX:
            j1, j2 = int(row[oi[C[0]]]), int(row[oi[C[1]]])
            for a in range(4):
                for b in range(4):
                    if (a, b) == (0, 0): continue
                    re, im = RE_IM[(a * j1 + b * j2) % 4]
                    vec += [re, im]
        V150.append(vec)
    V150 = np.array(V150, dtype=np.int64)
    assert V150.shape == (64, 150) and set(np.unique(V150)) <= {-1, 0, 1}
    # exact maximally-mixed moment vector: char (a,b) of context (v1,v2) is
    # Tr(W1^{-a} W2^{-b})/16 -- computed exactly; nonzero only on scalar words.
    y_mixed = []
    for C in CTX:
        W1, W2 = W(C[0]), W(C[1])
        iW1, iW2 = m_inv(W1), m_inv(W2)
        for a in range(4):
            for b in range(4):
                if (a, b) == (0, 0): continue
                op = m_mul(m_pow(iW1, a), m_pow(iW2, b))
                e = m_scalar(op)
                if e is None:
                    assert m_trace_coeffs(op, 4) == [0, 0, 0, 0], "nonscalar word with trace != 0"
                    y_mixed += [Fraction(0), Fraction(0)]
                else:
                    assert e % 2 == 0, "scalar context word with odd tau exponent"
                    re, im = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[(e // 2) % 4]
                    y_mixed += [Fraction(re), Fraction(im)]
    assert all(f.denominator == 1 for f in y_mixed)
    y_mixed = np.array([int(f) for f in y_mixed], dtype=np.int64)
    # facet caches (read-only) and full exact re-verification
    dd = np.load("d4_facet_classes.npz")
    rows, full, P = dd["rows"].astype(np.int64), dd["full"].astype(np.int64), dd["P"].astype(np.int64)
    Y = V150[:, P]
    assert rows.shape == (61, 37) and full.shape == (23256, 34)
    # 61 class representatives: cB + cA.y >= 0 on all 64 vertices, min 0, tight counts
    tight_ok = 0
    for r in rows:
        cB, cA, tight, orbit = int(r[0]), r[1:34], int(r[34]), int(r[36])
        f = cA @ Y.T + cB
        assert f.min() == 0 and (f >= 0).all()
        assert int((f == 0).sum()) == tight
        tight_ok += 1
    assert tight_ok == 61 and int(rows[:, 36].sum()) == 23256
    bound_counts = Counter(int(b) for b in rows[:, 0])
    assert set(bound_counts) <= {1, 2, 3, 4}
    # all 23,256 facets: valid and supporting
    fv = full[:, :33] @ Y.T + full[:, 33][:, None]
    assert fv.min() == 0 and (fv >= 0).all() and (fv.min(axis=1) == 0).all()
    # tier-2 sub-orbit: exact {0,+-1} lifts with integer bounds {6,7}
    t2 = np.load("d4_tier2_orbit_data.npz")
    enc, B = t2["enc"].astype(np.int64), t2["B"].astype(np.int64)
    assert (enc % 4 == 0).all()
    lam = enc // 4
    assert set(np.unique(lam)) <= {-1, 0, 1}
    t2v = lam @ V150.T
    assert (t2v.max(axis=1) == B).all() and set(np.unique(B)) == {6, 7}
    t2_counts = Counter(int(b) for b in B)
    # mixed state inside the polytope: EVERY facet satisfied at y_mixed => CF=0
    fm = full[:, :33] @ y_mixed[P] + full[:, 33]
    assert (fm >= 0).all() and fm.min() > 0, "mixed state must be strictly inside"
    m0_class = rows[:, 1:34] @ y_mixed[P] + rows[:, 0]        # per-class mixed margin
    m0_t2 = B - lam @ y_mixed                                  # tier-2 mixed margin
    assert (m0_class > 0).all() and (m0_t2 > 0).all()
    _CENSUS = dict(S=S, nvert=64, rows=rows, bound_counts=dict(sorted(bound_counts.items())),
                   t2_counts=dict(sorted(t2_counts.items())), n_t2=len(B),
                   y_mixed_nonzero=int((y_mixed != 0).sum()),
                   m0_class=m0_class, m0_t2=m0_t2, cB=rows[:, 0].copy())
    return _CENSUS

# ----------------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------------

def stage_inventory():
    print("=" * 78)
    print("V58 STAGE inventory - state-independent-contextuality witness inventory")
    print("  (every 'recomputed here' row is re-derived in exact arithmetic in this run)")
    print("=" * 78)
    pm = pm_certify()
    ce = certs_certify()
    cs = census_certify()
    print("dim | witness | type | quantum value | deterministic bound | pinned | certified by")
    print("-" * 78)
    print("  4 (2 qubits, Weyl d=2 m=2) | Peres-Mermin S=R1+R2+R3+C1+C2-C3 | "
          "SIC operator witness")
    print(f"    | v_Q = {pm['v_Q']} (EVERY state: signed context products are +I exactly)")
    print(f"    | bound = {pm['bound']} (exhaustive: all 512 sign assignments; "
          f"{pm['n_attain']} attain 4; none reach 5 or 6; distribution {pm['histo']})")
    print("    | pinned: papers/paperB.tex (Hardware section: 'noncontextual bound 4 and")
    print("    |   quantum value 6'); hardware/README.md | certified: RECOMPUTED HERE +")
    print("    |   pm_gauge_invariance.py (V10), pm_local_system.py (V54)")
    print("    | calibration point: ibm_fez holonomy job S = 4.6125 +- 0.0173 -- a")
    print("    |   CALIBRATION POINT, not a result (QC_BRIDGE.md M3 charter).")
    print("-" * 78)
    for k in ("cert4", "cert6", "cert8", "cert16"):
        c = ce[k]
        print(f"{c['d']*c['d']:>3} (Weyl d={c['d']} m=2) | {k}: {c['contexts']} contexts, "
              f"{c['nobs']} observables | Weyl-COCYCLE certificate (state-independent)")
        print(f"    | cocycle value S = {c['value']} = d/2 (omega-exponent; recomputed here")
        print("    |   exactly: commutation, scalar products, multiplicity mod d, value)")
        if k == "cert4":
            print("    | deterministic bound: 4 - DERIVED IN THIS SCRIPT (stage cert4bound):")
            print("    |   paperB's cos-functional S=sum_C cos(2pi(s_hat_C - s(C))/d) on the")
            print("    |   six cert4 contexts has classical max 4 (exhaustive, exact) vs")
            print("    |   quantum value 6 -> a calibrated SIC operator witness at d=4.")
        elif k == "cert6":
            print("    | deterministic bound: 9/2 ambient / 4 spectra-constrained - DERIVED")
            print("    |   IN THIS SCRIPT (stage cert6): full exhaustions (6^9 and 2^9), all")
            print("    |   exact rational/integer arithmetic; quantum value 6 every state;")
            print("    |   the last even rung <= 8, closed 2026-08-08. Also proved there:")
            print("    |   NO closed-triple certificate exists at d=6, m=1 (single qudit).")
        elif k == "cert8":
            print("    | deterministic bound: 88 + sqrt2/2 EXACT - DERIVED IN THIS SCRIPT")
            print("    |   (stage towerbounds): congruence-DP upper bound in Q(sqrt2) +")
            print("    |   pinned spectra-respecting attaining assignment; quantum value 89")
            print("    |   every state -> calibrated SIC witness, gap 1 - sqrt2/2.")
        else:
            print("    | deterministic bound: OPEN inside an EXACT sandwich - DERIVED IN")
            print("    |   THIS SCRIPT (stage towerbounds): 359 <= classical max <=")
            print("    |   357 + 6cos(pi/8) (quantum 363 every state); the lower end 359")
            print("    |   is attained by V60's spectra-respecting degree-2 attainer")
            print("    |   (re-verified here) on BOTH assignment spaces; the DP cap")
            print("    |   362 + cos(pi/8) is valid but provably NOT attained. The exact")
            print("    |   maximum is not certified and is labeled OPEN, not papered over.")
        src = {"cert4": "cert4_min.json", "cert6": "cert6_min.json",
               "cert8": "cert8_min.json (verify_cert8.py)",
               "cert16": "fiber16_ctxs.json + cert16_lambda.npy (verify_cert16.py)"}[k]
        print(f"    | pinned: {src} | certified: RECOMPUTED HERE (exact monomial algebra)")
    print("-" * 78)
    print(" 16 (Weyl d=4 m=2) | d=4 facet census: 61 classes / 23,256 facets | "
          "STATE-DEPENDENT facets")
    print("    | these witness contextuality OF STATES (CF(rho)>0 <=> facet violated,")
    print("    |   V43 classifier theorem); they are NOT state-independent witnesses.")
    print(f"    | deterministic bounds (33 faithful coords, integer-primitive): "
          f"{cs['bound_counts']} (bound: #classes)")
    print(f"    | tier-2 sub-orbit: {cs['n_t2']} exact {{0,+-1}}-lifts in 150 character")
    print(f"    |   coords with integer bounds {cs['t2_counts']} (bound: #facets) --")
    print("    |   ALL re-verified here on the 64 exactly-rebuilt vertices (max = bound).")
    print("    | quantum value: NOT PINNED per class - no exact quantum maximum of any")
    print("    |   facet functional is certified in this repository (V48 records are")
    print("    |   float LP arbitration, not exact certificates).")
    print("    | pinned: d4_facet_classes.npz, d4_tier2_orbit_data.npz | certified:")
    print("    |   RECOMPUTED HERE (vertices, validity, tightness, orbit total 23,256)")
    print("-" * 78)
    print("d=4,6,8,10,12 (single qudit) | KS circle cores | KS-COLORABILITY obstruction")
    print("    | quantum value / deterministic bound: N/A - a colorability obstruction is")
    print("    |   not an inequality; it has no noise parameter and no operator form here.")
    print("    | pinned: rigidity/branch_d{6,8,10,12}flexcert.py caches + the d=4 M9 core")
    print("    | certified: CITED - V57 nonrigid_ks_tower.py (SAT/CaDiCaL uncolorability +")
    print("    |   criticality re-checks). NOT re-run in this script (external SAT dep).")
    print("-" * 78)
    print("d=10, 12 (Weyl, m=2) | operator witness with deterministic bound: NONE.")
    print("    | What exists instead: paperB Thm 'attain' asserts value-d/2 attainment at")
    print("    |   every even d (ROZF lower-bound construction, cited, not instantiated");
    print("    |   here). d=6 GRADUATED from this list 2026-08-08: stage cert6 pins the")
    print("    |   canonical certificate + exact bounds (V45's in-script random-seed")
    print("    |   families superseded by cert6_min.json).")
    print("    | Honest verdict: at d=10 and d=12 the program possesses NO operator")
    print("    |   witness with a deterministic classical bound today. Stated, not")
    print("    |   papered over.")
    print("-" * 78)
    print("paperB/paperC on d/2 holonomy values as witnesses: paperB frames the value d/2")
    print("  as a 'structural fingerprint' with a state-independent measurement protocol")
    print("  (the cos-functional) whose classical bound is asserted to exist for even d;")
    print("  it is computed at d=2 (PM: 4 vs 6) and, in this script's cert4bound stage,")
    print("  at d=4 (cert4: 4 vs 6). paperC's d/2 appears as the class value and the")
    print("  ghost rotation (gamma - s* = d/2); both are exact algebraic invariants,")
    print("  benchmarkable through the d=2 and (now) d=4 operator witnesses above.")
    print("V58 inventory PASS")

def stage_margins():
    print("=" * 78)
    print("V58 STAGE margins - exact robustness margins (all Fractions)")
    print("=" * 78)
    pm = pm_certify()
    v_Q, bound, v_mix = pm["v_Q"], pm["bound"], pm["v_mixed"]
    print("[PM operator witness, two qubits]")
    print(f"  v_Q = {v_Q}, bound = {bound}, v_mixed = {v_mix} (computed: signed sum of")
    print("    exact traces Tr(+-I)/4; NOT assumed 0).")
    print("  state-depolarizing threshold eps* = (v_Q - bound)/(v_Q - v_mixed):")
    print(f"    denominator v_Q - v_mixed = {v_Q - v_mix} -> eps* UNDEFINED. A state-")
    print("    independent witness is degraded by NO amount of state depolarization;")
    print("    quoting a finite state-noise threshold here would be dishonest.")
    print("  measurement-noise model (the one that binds, per paperB: 'only measurement")
    print("    imperfection enters'): uniform context-correlator visibility eta,")
    print("    S(eta) = 6*eta. Exact threshold:")
    print(f"    eta* = bound/v_Q = {bound/v_Q},  tolerated effective noise eps* = "
          f"{1 - bound/v_Q} exactly.")
    S = Fraction("4.6125"); SE = Fraction("0.0173")
    eps_eff = 1 - S / 6
    print("[ibm_fez calibration point - benchmarking frame]")
    print(f"  measured S = 4.6125 = {S} (exact rational on the pinned decimal), "
          f"SE = {SE} (shot noise)")
    print(f"  eps_eff = (v_Q - S)/(v_Q - v_rand) = 1 - S/6 = {eps_eff} = {float(eps_eff)}")
    print("    (v_rand = 0 is the RANDOM-OUTCOME endpoint of the visibility model, not")
    print("     a state value - the mixed STATE gives 6, see above)")
    print(f"  margin to threshold: 1/3 - {eps_eff} = {Fraction(1,3) - eps_eff} "
          f"(~{float(Fraction(1,3) - eps_eff):.4f})")
    print(f"  fraction of quantum-classical gap retained: (S-4)/(6-4) = {(S-4)/2}")
    print(f"  shot-noise band on eps_eff: [{1-(S+SE)/6}, {1-(S-SE)/6}]")
    print("  CAVEATS (hardware/README.md + COMPATIBILITY.md, attached in full spirit):")
    print("   - This sigma-level is shot-noise-only under the implemented witness model;")
    print("     it is NOT a loophole-free contextuality certification. Calibration drift,")
    print("     gate/model systematics, measurement disturbance, inconsistent marginals,")
    print("     look-elsewhere/backend selection are NOT included.")
    print("   - Nondisturbance/compatibility is UNTESTED: the stored artifacts contain no")
    print("     per-observable marginals (COMPATIBILITY.md par.4).")
    print("   - The pinned pm_S = 4.6125 is NOT independently reproducible from its own")
    print("     stored counts (empty pub metadata; naive recomputation 4.5662, gap +0.0463")
    print("     ~ 2.7x SE; COMPATIBILITY.md par.3b). eps_eff above is exact arithmetic on")
    print("     a pinned but not re-derivable input. Calibration point, never a result.")
    cs = census_certify()
    print("[d=4 census facets - state-dependent margins, exact]")
    print(f"  maximally mixed moment vector: computed exactly (monomial traces);")
    print(f"    {cs['y_mixed_nonzero']} of 150 coordinates nonzero (torsion characters -")
    print("    scalar Weyl words; 'v_mixed = 0' would have been WRONG coordinate-wise).")
    print("  CF(maximally mixed) = 0 CERTIFIED: all 23,256 facets satisfied strictly at")
    print("    y_mixed (complete H-representation, V43 => membership is a theorem).")
    m0c = Counter((int(cb), int(m0)) for cb, m0 in zip(cs["cB"], cs["m0_class"]))
    print("  per-class mixed-state margin M0 = cB + cA.y_mixed (exact integers):")
    print(f"    (cB, M0): #classes = {dict(sorted(m0c.items()))}")
    print("  tier-2 {0,+-1} lifts: mixed-state margin M0 = B - lam.y_mixed:")
    t2ctr = Counter((int(b), int(m)) for b, m in zip(
        np.load("d4_tier2_orbit_data.npz")["B"].astype(np.int64), cs["m0_t2"]))
    print(f"    (B, M0): #facets = {dict(sorted(t2ctr.items()))}")
    print("  depolarizing threshold for a violating state rho with exact violation V>0:")
    print("    eps*(rho) = V / (V + M0)   (moments are linear in rho; mixing endpoint")
    print("    is the exact y_mixed above). M0 is the certified denominator datum.")
    print("  NOT CERTIFIED (named states): no exact quantum-state facet violation V is")
    print("    pinned in the repository (V48's violating states are float LP records).")
    print("    Exact eps*(rho) for named states needs a Z[zeta_8] state-moment layer -")
    print("    stage-2 work, listed in arxiv/moonshots/QUDIT_BENCH.md, not claimed here.")
    print("V58 margins PASS")

_C4B = None
def cert4bound_certify():
    """cert4 cos-functional: calibrated state-independent inequality at d=4, m=2.
    CLAIM. Let C_1..C_6 be the cert4 contexts (cert4_min.json; each a triple of
      pairwise-commuting Weyl observables on (C^4)^{x2}, product = omega^{s(C)} I,
      s = (0,2,2,0,2,0), omega = i). paperB's noncontextual functional
        S(g) = sum_C cos(2*pi*(s_hat_C(g) - s(C))/4),
        s_hat_C(g) = sum_{v in C} g(v) mod 4   (g assigns an omega-exponent
        outcome to each of the 9 observables),
      satisfies: (a) quantum value v_Q = 6 for EVERY state (each context correlator
      Re<omega^{-s(C)} prod_C> equals 1 identically - the product IS the scalar,
      re-verified here as an operator identity; and 6 is the maximum since each
      term is Re of a unitary's expectation, <= 1); (b) deterministic bound 4:
      max S(g) = 4 over ALL 4^9 = 262,144 assignments g in Z_4^9 (9,216 attain)
      AND over the 32,768 spectra-constrained assignments g(v) in spec(W(v))
      (1,664 attain) - identical bound on both spaces, so the KS spectral
      constraint is not load-bearing; (c) S(g) is always even, with value
      distribution (ambient) {-4:9216, -2:61440, 0:120832, 2:61440, 4:9216};
      no assignment reaches 5 or 6. Strict gap v_Q - bound = 2.
    PROOF. Exact throughout: at d=4 the functional's values cos(2*pi*k/4) are the
      INTEGERS {1, 0, -1, 0} for k = 0..3, so the decision path is pure integer
      arithmetic (a fortiori exact in Q(zeta_8); floats appear nowhere). Operator
      facts by the exact monomial algebra above. Analytic cap, re-derived
      independently by the exhaustion: for ANY g in Z_4^9 the multiplicity
      identity gives sum_C lam_C s_hat_C = sum_v (lam^T A)_v g(v) == 0 mod 4,
      hence sum_C lam_C (s_hat_C - s(C)) == -2 == 2 mod 4 with every lam_C odd
      (lam = 1,3,3,1,3,1); so either some delta_C is odd - then an even number
      >= 2 are odd, contributing >= 2 zero terms - or all delta_C are even with
      an odd count of delta_C = 2, contributing a -1 term; either way S <= 4.
      The exhaustion (exact int64 linear algebra) certifies attainment and the
      full distribution.
    EXPECTED. bound = 4, v_Q = v_mixed = 6, eta* = 2/3, eps* = 1/3."""
    global _C4B
    if _C4B is not None: return _C4B
    d = 4
    W = weyl_builder(d, 2)
    c4 = json.load(open("cert4_min.json"))
    items = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c4["items"]]
    svals = cert_verify(4, items, int(c4["value"]))     # full certificate re-check
    fam = [C for C, _ in items]; lams = [l for _, l in items]
    obs = sorted({v for C in fam for v in C}); oi = {v: k for k, v in enumerate(obs)}
    assert len(fam) == 6 and len(obs) == 9
    assert all(l % 2 == 1 for l in lams), "analytic cap needs every lam odd"
    # (a) operator identity: every context product IS omega^{s(C)} I, so the
    # context correlator is 1 for EVERY state; each term <= 1 caps v_Q at 6.
    for C, s in zip(fam, svals):
        P = m_id(16, 8)
        for v in C: P = m_mul(P, W(v))
        assert m_scalar(P) == (2 * s) % 8
    # exact spectra (omega-exponent sets; also asserts W(v)^4 = I)
    spec = {v: eig_omega_set(W(v), 4) for v in obs}
    # (b) exhaustion, exact int64: S(g) = sum_C COS[(s_hat_C - s_C) mod 4]
    COS = np.array([1, 0, -1, 0], dtype=np.int64)   # cos(2 pi k / 4), exact
    Actx = np.zeros((6, 9), dtype=np.int64)
    for r, C in enumerate(fam):
        for v in C: Actx[r, oi[v]] += 1
    grid = np.array(list(itertools.product(range(4), repeat=9)), dtype=np.int64)
    delta = (grid @ Actx.T - np.array(svals, dtype=np.int64)) % 4
    Sg = COS[delta].sum(axis=1)
    ok = np.ones(len(grid), dtype=bool)
    for v in obs:
        ok &= np.isin(grid[:, oi[v]], spec[v])
    assert int(ok.sum()) == 32768, "spectra-constrained space size"
    h_amb = Counter(int(x) for x in Sg)
    h_spc = Counter(int(x) for x in Sg[ok])
    assert Sg.max() == 4 and Sg[ok].max() == 4, "deterministic bound"
    assert h_amb[5] == 0 and h_amb[6] == 0
    assert (Sg % 2 == 0).all(), "parity of the value distribution"
    assert h_amb == {-4: 9216, -2: 61440, 0: 120832, 2: 61440, 4: 9216}
    assert h_spc == {-4: 1664, -2: 7680, 0: 14080, 2: 7680, 4: 1664}
    v_Q = Fraction(6); bound = Fraction(4); v_mixed = Fraction(6)
    _C4B = dict(v_Q=v_Q, bound=bound, v_mixed=v_mixed, svals=svals, lams=lams,
                n_amb=len(grid), n_spc=int(ok.sum()),
                att_amb=h_amb[4], att_spc=h_spc[4],
                h_amb=dict(sorted(h_amb.items())), h_spc=dict(sorted(h_spc.items())),
                eta=bound / v_Q, eps=1 - bound / v_Q)
    return _C4B

def stage_cert4bound():
    print("=" * 78)
    print("V58 STAGE cert4bound - calibrated inequality from the cert4 Weyl certificate")
    print("=" * 78)
    c = cert4bound_certify()
    print("[functional] paperB cos-functional on the six cert4 contexts (d=4, m=2,")
    print("  Hilbert dim 16): S(g) = sum_C cos(2pi(s_hat_C - s(C))/4), s_hat_C = sum of")
    print(f"  assigned omega-exponents in C mod 4; exact context phases s = {c['svals']}")
    print(f"  (products = omega^s I, re-verified as operator identities), lam = {c['lams']}.")
    print("  At d=4 all functional values are INTEGERS (cos(2pi k/4) in {1,0,-1}):")
    print("  the entire decision path is exact integer arithmetic, floats nowhere.")
    print(f"[quantum]   v_Q = {c['v_Q']} for EVERY state incl. maximally mixed (each context")
    print("  correlator is identically 1 - scalar operator identity; each term <= 1, so")
    print(f"  6 is the quantum maximum). v_mixed = {c['v_mixed']} = v_Q.")
    print(f"[classical] bound = {c['bound']} by EXHAUSTION: ambient Z_4^9 ({c['n_amb']} assignments,")
    print(f"  {c['att_amb']} attain 4, none reach 5 or 6, distribution {c['h_amb']});")
    print(f"  spectra-constrained ({c['n_spc']} assignments with g(v) in spec(W(v)),")
    print(f"  {c['att_spc']} attain 4, distribution {c['h_spc']}).")
    print("  Same bound on both spaces -> the KS spectral constraint is not load-bearing.")
    print("  Analytic cross-check (from the certificate itself): sum_C lam_C s_hat_C == 0")
    print("  mod 4 for ANY assignment, so sum lam_C delta_C == 2 mod 4 with all lam odd;")
    print("  hence >= 2 zero terms or >= 1 minus-one term -> S <= 4. Exhaustion agrees.")
    print(f"[gap]       v_Q - bound = {c['v_Q'] - c['bound']} > 0: STRICT quantum-classical gap - the")
    print("  program's first operator-witness bound above d=2 (stage-2 item 1 of")
    print("  QUDIT_BENCH.md, now closed).")
    print("[margins - V58 conventions, all Fractions]")
    print(f"  state-depolarizing threshold eps* = (v_Q - bound)/(v_Q - v_mixed): denominator")
    print(f"  {c['v_Q'] - c['v_mixed']} -> UNDEFINED, exactly as PM: state noise never degrades a")
    print("  state-independent witness; the binding model is measurement noise.")
    print(f"  uniform context-correlator visibility S(eta) = 6*eta: threshold eta* =")
    print(f"  bound/v_Q = {c['eta']}, tolerated effective noise eps* = {c['eps']} exactly -")
    print("  the SAME constants as PM (6, 4, 2/3, 1/3), now at d=4.")
    print("  calibration point: NONE - no d=4 hardware run exists in this repository;")
    print("  no number is invented for one.")
    print("[protocol caveat - paperB, applies verbatim] a single joint measurement of a")
    print("  context returns omega^{s(C)} identically (algebraic identity) and certifies")
    print("  nothing; the bound is operational only under physically separate (sequential/")
    print("  ancilla) readout of the three observables, where the ledger stage's")
    print("  assumptions (A1)-(A4) apply unchanged.")
    print("V58 cert4bound PASS")

# ----------------------------------------------------------------------------------
# cert6: canonical d=6 certificate + calibrated bounds + m=1 absence proof.
# ----------------------------------------------------------------------------------

# Pinned spectra-respecting assignment in Z_6^35 solving ALL 56 closed commuting
# triples at d=6, m=1 (sorted-label order over the 35 nonzero labels of Z_6^2,
# one base-6 digit each).  Found offline by CRT (GF(2) x GF(3) Gaussian
# elimination) + coset search; NOTHING about how it was found is load-bearing:
# it is fully re-verified below in exact arithmetic.
_G6M1_GLOBAL = "00000043340050323033003040040023320"
# Pinned ambient assignment in Z_6^9 attaining the cert6 classical max 9/2
# (sorted-observable order, one base-6 digit each); re-verified below.
_G6_ATTAIN = "001400000"

_C6 = None
def cert6_certify():
    """cert6: the canonical d=6 Weyl certificate (last even rung <= 8), its exact
    calibrated witness bounds, and the proof that m=1 admits no certificate.
    CLAIM.
      (i) FAMILY (cert6_min.json).  The six contexts obtained by TRIPLING the
        Peres-Mermin labels (v = 3p in Z_6^4, p the nine PM Weyl labels; rows
        R1,R2,R3 then columns C1,C2,C3) are closed commuting triples of d=6
        Weyl observables on (C^6)^{x2} (Hilbert dim 36): pairwise commutation
        and product = omega^{s(C)} I with s = (0,0,0,0,0,3) hold as exact
        operator identities (omega = e^{i pi/3}); every observable satisfies
        W(v)^2 = I exactly, with exact spectrum {0,3} (omega-exponents, i.e.
        eigenvalues +-1).  The weights lam = (1,1,1,5,5,5) satisfy the
        multiplicity identity lam^T A == 0 (mod 6) -- indeed the INTEGER
        identity (1,1,1,-1,-1,-1) A = 0 (rows minus columns; each observable
        lies in exactly one row and one column context) -- and lam.s = 15 == 3
        = d/2 (mod 6): an odd-carry certificate of value 3, verified by
        cert_verify from the pinned JSON.  MINIMALITY: deleting any one context
        leaves NO certificate on the remaining five (exhaustion over all 6^5
        weight vectors, for each of the 6 deletions); since a certificate on a
        proper subfamily extends by zeros, no proper subfamily certifies.
      (ii) CALIBRATED WITNESS.  For the cos-functional S(g) = sum_C
        cos(2pi(s_hat_C - s(C))/6):  v_Q = 6 on EVERY state (each context
        correlator is a scalar operator identity, so also v_mixed = 6).  At d=6
        the deficit costs 1 - cos(2pi delta/6) are the RATIONALS
        {0, 1/2, 3/2, 2, 3/2, 1/2} and 2*S(g) is an integer: the entire
        decision path is exact integer/Fraction arithmetic.  Classical maxima:
        - ambient Z_6^9: EXACTLY 9/2, by exhaustion over all 6^9 = 10,077,696
          assignments (51,840 attain; none reach 5, 11/2 or 6; the full 2S
          histogram is pinned and symmetric).  9/2 equals the DP cap 6 - K_6,
          K_6 = 3/2 from lam's own forced congruence sum lam_C delta_C == 3
          (mod 6) -- cap ATTAINED; the pinned _G6_ATTAIN is re-verified
          (deficits (0,5,0,0,1,1), congruence instance 3, exact cost 3/2).
          FINDING: the mod-2-only weights (3,3,3,3,3,3) are ALSO a value-3
          certificate, but their DP cap 6 - 1/2 = 11/2 is valid yet NOT
          attained -- at d == 2 (mod 4) the calibration cap depends on lam
          beyond lam mod 2 (the mod-3 component of lam is load-bearing),
          although the certificate VALUE does not (paperB: only lam mod 2
          carries value).
        - spectra-constrained (g(v) in the exact spectrum {0,3}): EXACTLY 4,
          by exhaustion over all 2^9 = 512 assignments; 96 attain; S-histogram
          {-4:96, 0:320, 4:96} -- Peres-Mermin's own histogram.  Unlike d=4
          and d=8, the KS spectral constraint IS load-bearing at d=6, and it
          restores the PM constants (6 vs 4).
        Margins: v_mixed = v_Q -> state-depolarizing threshold UNDEFINED (as
        PM/cert4/cert8); visibility model S(eta) = 6 eta: ambient eta* = 3/4,
        eps* = 1/4; spectra-constrained eta* = 2/3, eps* = 1/3.
      (iii) m=1 ABSENCE.  At d=6, m=1 there are exactly 56 closed commuting
        triples (as multisets) over the 35 nonzero labels of Z_6^2; the
        enumeration is complete because commutation is EQUIVALENT to the
        vanishing of the symplectic form mod 6, verified operator-by-operator
        on all 595 label pairs.  The pinned assignment _G6M1_GLOBAL satisfies
        A g == s (mod 6) for ALL 56 contexts AND respects every observable's
        exact spectrum.  Hence every left-kernel pairing vanishes
        (u.s = u.(A g) = (u A).g == 0 mod 6) on every subfamily, and the
        cos-functional classical max equals n_C on every closed-triple family:
        NO certificate and NO witness exists at d=6, m=1.  m=2 is the true
        minimum, and 36 = dim is not reducible to 6 by this route.
    PROOF.  Operator facts in the exact monomial algebra (exponents mod 12;
      scalars via m_scalar, spectra via eig_omega_set -- no trace or cyclotomic
      reduction is needed, so d=6 fits although 2d = 12 is not a power of two).
      Certificate re-checked from the JSON by cert_verify; bounds by the
      exhaustions above on exact integers (2S in Z); DP caps by
      _dp_congruence_min on Fractions; minimality by exhaustion.  Deterministic;
      no float anywhere on a decision path.
    EXPECTED.  s = (0,0,0,0,0,3); ambient bound 9/2 (gap 3/2, eps* = 1/4);
      spectra-constrained bound 4 (gap 2, eps* = 1/3); DP caps 9/2 (tight) and
      11/2 (loose, not attained); m=1: 56 triples, pinned global solution
      verified; stage prints 'V58 cert6 PASS'."""
    global _C6
    if _C6 is not None: return _C6
    d = 6
    ce = certs_certify()                       # includes cert_verify on cert6
    c6 = json.load(open("cert6_min.json"))
    items = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c6["items"]]
    fam = [C for C, _ in items]; lams = [l for _, l in items]
    svals = ce["cert6"]["svals"]
    assert len(fam) == 6 and svals == [0, 0, 0, 0, 0, 3]
    assert lams == [1, 1, 1, 5, 5, 5] and all(l % 2 == 1 for l in lams)
    obs = sorted({v for C in fam for v in C}); oi = {v: k for k, v in enumerate(obs)}
    assert len(obs) == 9
    W = weyl_builder(d, 2)
    for v in obs:                              # exact involutions, spectrum {0,3}
        assert set(v) <= {0, 3}, "labels are 3x PM labels"
        assert m_scalar(m_mul(W(v), W(v))) == 0, (v, "W^2 != I")
        assert eig_omega_set(W(v), d) == [0, 3], (v, "spectrum")
    A = np.zeros((6, 9), dtype=np.int64)
    for r, C in enumerate(fam):
        for v in C: A[r, oi[v]] += 1
    lam = np.array(lams, dtype=np.int64)
    sv = np.array(svals, dtype=np.int64)
    assert not ((lam @ A) % d).any()
    assert (np.array([1, 1, 1, -1, -1, -1]) @ A == 0).all(), "integer kernel identity"
    # ---- (i) minimality: drop any context -> no certificate on the rest --------
    U5 = np.array(list(itertools.product(range(d), repeat=5)), dtype=np.int64)
    for drop in range(6):
        keep = [i for i in range(6) if i != drop]
        ker = U5[((U5 @ A[keep]) % d == 0).all(axis=1)]
        assert not ((ker @ sv[keep]) % d == 3).any(), ("prunable", drop)
    # ---- (ii) DP caps (Fractions) ----------------------------------------------
    cost6 = [Fraction(0), Fraction(1, 2), Fraction(3, 2), Fraction(2),
             Fraction(3, 2), Fraction(1, 2)]
    K6 = _dp_congruence_min(d, cost6, lams, d // 2)
    assert K6 == Fraction(3, 2)
    K6_mod2 = _dp_congruence_min(d, cost6, [3] * 6, d // 2)
    assert K6_mod2 == Fraction(1, 2)          # cap 11/2: valid but NOT attained
    bound_amb = Fraction(6) - K6              # 9/2
    # ---- (ii) ambient exhaustion over Z_6^9, exact integers (2S in Z) ----------
    TWO = np.array([2, 1, -1, -2, -1, 1], dtype=np.int16)   # 2 cos(2 pi k/6)
    idxs = [np.where(A[r] > 0)[0] for r in range(6)]
    assert all(len(ix) == 3 for ix in idxs)
    pre = np.array(list(itertools.product(range(d), repeat=6)), dtype=np.int8)
    hist = Counter()
    for tail in itertools.product(range(d), repeat=3):
        g = np.empty((len(pre), 9), dtype=np.int8)
        g[:, :6] = pre; g[:, 6:] = np.array(tail, dtype=np.int8)
        S2 = np.zeros(len(pre), dtype=np.int16)
        for r in range(6):
            i0, i1, i2 = idxs[r]
            S2 += TWO[(g[:, i0].astype(np.int16) + g[:, i1] + g[:, i2]
                       - int(sv[r])) % d]
        for uu, cc in zip(*np.unique(S2, return_counts=True)):
            hist[int(uu)] += int(cc)
    assert sum(hist.values()) == 6 ** 9
    assert max(hist) == 9 and hist[9] == 51840, "ambient max 2S = 9, count"
    assert 10 not in hist and 11 not in hist and 12 not in hist
    assert hist == {k: hist[-k] for k in hist}, "2S histogram is symmetric"
    assert Fraction(max(hist), 2) == bound_amb, "DP cap with lam is TIGHT"
    g_at = np.array([int(ch) for ch in _G6_ATTAIN], dtype=np.int64)
    dlt = (A @ g_at - sv) % d
    assert list(dlt) == [0, 5, 0, 0, 1, 1]
    assert int((lam * dlt).sum()) % d == d // 2      # forced congruence, instance
    assert sum(cost6[int(x)] for x in dlt) == K6
    # ---- (ii) spectra-constrained exhaustion (g(v) in {0,3}) -------------------
    G2 = np.array(list(itertools.product((0, 3), repeat=9)), dtype=np.int64)
    S2c = TWO[(G2 @ A.T - sv) % d].sum(axis=1)
    hc = Counter(int(x) for x in S2c)
    assert hc == {-8: 96, 0: 320, 8: 96}, "PM's own histogram"
    bound_spec = Fraction(int(S2c.max()), 2)
    assert bound_spec == 4
    # ---- (iii) m=1 absence ------------------------------------------------------
    W1 = weyl_builder(d, 1)
    labels1 = [v for v in itertools.product(range(d), repeat=2) if any(v)]
    l1 = {v: i for i, v in enumerate(labels1)}
    def sym1(u, v): return (u[0] * v[1] - u[1] * v[0]) % d
    for i, u in enumerate(labels1):            # commutation <=> symplectic == 0
        for v in labels1[i + 1:]:
            comm = m_mul(W1(u), W1(v)) == m_mul(W1(v), W1(u))
            assert comm == (sym1(u, v) == 0), (u, v)
    trips = set()
    for u in labels1:
        for v in labels1:
            if sym1(u, v): continue
            w = ((-(u[0] + v[0])) % d, (-(u[1] + v[1])) % d)
            if any(w):
                trips.add(tuple(sorted((u, v, w))))
    trips = sorted(trips)
    assert len(trips) == 56
    A1 = np.zeros((56, 35), dtype=np.int64); s1 = np.zeros(56, dtype=np.int64)
    for r, T in enumerate(trips):
        P = m_id(d, 2 * d)
        for v in T:
            P = m_mul(P, W1(v)); A1[r, l1[v]] += 1
        e = m_scalar(P)
        assert e is not None and e % 2 == 0, ("m=1 product not an omega scalar", T)
        s1[r] = (e // 2) % d
    g1 = np.array([int(ch) for ch in _G6M1_GLOBAL], dtype=np.int64)
    assert len(g1) == 35 and (g1 < d).all()
    assert not ((A1 @ g1 - s1) % d).any(), "pinned global m=1 solution"
    for v in labels1:
        assert int(g1[l1[v]]) in set(eig_omega_set(W1(v), d)), ("spectrum", v)
    _C6 = dict(svals=svals, lams=lams, v_Q=Fraction(6), v_mixed=Fraction(6),
               bound_amb=bound_amb, K6=K6, K6_mod2=K6_mod2,
               n_att_amb=hist[9], hist_amb=dict(sorted(hist.items())),
               bound_spec=bound_spec, n_att_spec=hc[8],
               hist_spec=dict(sorted(hc.items())),
               eps_amb=1 - bound_amb / 6, eps_spec=1 - bound_spec / 6,
               n_trips_m1=len(trips), n_labels_m1=len(labels1))
    return _C6

def stage_cert6():
    print("=" * 78)
    print("V58 STAGE cert6 - canonical d=6 certificate, exact calibration, m=1 absence")
    print("=" * 78)
    c = cert6_certify()
    print("[family] cert6_min.json: the PM x3 closed-triple family at d=6, m=2 (Hilbert")
    print("  dim 36): six contexts (PM rows R1..R3, columns C1..C3 with labels tripled,")
    print(f"  v = 3p in Z_6^4), 9 observables; exact phases s = {c['svals']} (products")
    print("  = omega^s I re-verified as operator identities; every observable W^2 = I")
    print(f"  with exact spectrum {{0,3}}). Certificate lam = {c['lams']}: lam^T A == 0")
    print("  (mod 6) via the INTEGER identity (1,1,1,-1,-1,-1) A = 0 (rows - columns),")
    print("  and lam.s = 15 == 3 = d/2 (mod 6) - odd-carry certificate, value 3.")
    print("  MINIMAL: deleting any one context leaves no certificate (6 x 6^5 weight")
    print("  vectors exhausted) - no proper subfamily certifies.")
    print(f"[quantum] v_Q = {c['v_Q']} on EVERY state incl. maximally mixed (each context")
    print(f"  correlator is identically 1 - scalar identity); v_mixed = {c['v_mixed']} = v_Q.")
    print("[classical - all exact: costs 1-cos(2pi k/6) in {0,1/2,3/2,2}, 2S in Z]")
    print(f"  ambient Z_6^9: bound = {c['bound_amb']} by EXHAUSTION over all 6^9 = 10,077,696")
    print(f"  assignments ({c['n_att_amb']} attain; none reach 5, 11/2 or 6; symmetric 2S")
    print(f"  histogram, pinned). Equals the DP cap 6 - K_6, K_6 = {c['K6']} from lam's")
    print("  forced congruence sum lam_C delta_C == 3 (mod 6) -> cap ATTAINED (pinned")
    print("  assignment _G6_ATTAIN re-verified: deficits (0,5,0,0,1,1), cost 3/2).")
    print(f"  FINDING: the mod-2-only weights (3,3,3,3,3,3) also certify value 3, but")
    print(f"  their DP cap 6 - {c['K6_mod2']} = 11/2 is valid yet NOT attained: at d == 2 (mod 4)")
    print("  the calibration cap depends on lam beyond lam mod 2 (the mod-3 component")
    print("  is load-bearing), although the certificate value does not.")
    print(f"  spectra-constrained (g(v) in {{0,3}}): bound = {c['bound_spec']} by exhaustion over all")
    print(f"  2^9 = 512 assignments ({c['n_att_spec']} attain; S-histogram {c['hist_spec']}")
    print("  in 2S units = PM's own {-4:96, 0:320, 4:96}). Unlike d=4 and d=8, the KS")
    print("  spectral constraint IS load-bearing at d=6; it restores the PM constants.")
    print(f"[margins] gaps: ambient {c['v_Q'] - c['bound_amb']}, spectra-constrained {c['v_Q'] - c['bound_spec']}. State-")
    print("  depolarizing threshold UNDEFINED (v_mixed = v_Q, as PM/cert4/cert8).")
    print(f"  Visibility S(eta) = 6 eta: ambient eta* = {c['bound_amb'] / 6}, eps* = {c['eps_amb']};")
    print(f"  spectra-constrained eta* = {c['bound_spec'] / 6}, eps* = {c['eps_spec']}.")
    print("  calibration point: NONE - no d=6 hardware run exists; none invented.")
    print(f"[m=1 absence] at d=6, m=1: exactly {c['n_trips_m1']} closed commuting triples over the")
    print(f"  {c['n_labels_m1']} nonzero labels (enumeration complete: commutation <=> symplectic")
    print("  form == 0 mod 6, verified on all 595 pairs). The pinned assignment")
    print("  _G6M1_GLOBAL solves A g == s (mod 6) on ALL of them AND respects every")
    print("  exact spectrum -> every kernel pairing vanishes on every subfamily: NO")
    print("  certificate and NO cos-functional witness exists at m=1. The m=2 family")
    print("  above is the true minimum for the d=6 rung.")
    print("[protocol caveat - as cert4bound] the bound is operational only under")
    print("  physically separate readout of a context's observables; ledger stage")
    print("  assumptions (A1)-(A4) apply unchanged.")
    print("V58 cert6 PASS")

# ----------------------------------------------------------------------------------
# towerbounds support 1: exact real-cyclotomic subfields Q(cos(2pi/d)), d = 8, 16.
# ----------------------------------------------------------------------------------

class _RealCyc:
    """Exact arithmetic in K = Q(g), g = cos(2*pi/d).  d=8: g = sqrt2/2, minimal
    polynomial x^2 - 1/2;  d=16: g = cos(pi/8), minimal polynomial x^4 - x^2 + 1/8
    (both monic-scaled, irreducible: deg = phi(2d)/2... deg 2 resp. 4 = [Q(cos):Q]),
    so the coefficient representation is FAITHFUL and equality is coefficient
    identity.  Elements are Fraction-coefficient polynomials in g of degree < deg;
    multiplication is reduced by the pinned rule for g^deg.  The SIGN of a nonzero
    element is decided exactly: g is enclosed in a rational isolating interval
    [lo, hi] (minimal-polynomial sign change at the endpoints is asserted; the
    other real roots lie outside), the element is evaluated by rational interval
    arithmetic, and the interval is bisected -- with exact minimal-polynomial signs
    -- until the sign resolves; termination is guaranteed since a nonzero element
    of a faithfully represented field is a nonzero real.  NO float enters any
    decision path; floats appear only in .dec() decimal rendering."""
    def __init__(self, name, red, pcoeffs, lo, hi):
        self.name = name
        self.n = len(red)
        self.red = tuple(Fraction(c) for c in red)      # g^n = sum red[i] g^i
        self.p = tuple(Fraction(c) for c in pcoeffs)    # minimal polynomial, monic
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
        if self._psign(mid) < 0:
            self.lo = mid
        else:
            self.hi = mid
    def el(self, *coeffs):
        c = [Fraction(x) for x in coeffs] + [Fraction(0)] * (self.n - len(coeffs))
        return _RCElem(self, tuple(c[:self.n]))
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
        if all(x == 0 for x in c):
            return 0
        for _ in range(500):
            a, b = self._bounds(c)
            if a > 0:
                return 1
            if b < 0:
                return -1
            self._refine()
        raise RuntimeError("sign undecided for a nonzero element (cannot happen)")
    def enclose(self, c, eps):
        while True:
            a, b = self._bounds(c)
            if b - a < eps:
                return a, b
            self._refine()

class _RCElem:
    __slots__ = ("F", "c")
    def __init__(self, F, c):
        self.F, self.c = F, c
    def __add__(self, o):
        return _RCElem(self.F, tuple(a + b for a, b in zip(self.c, o.c)))
    def __sub__(self, o):
        return _RCElem(self.F, tuple(a - b for a, b in zip(self.c, o.c)))
    def __mul__(self, o):
        F = self.F; n = F.n
        prod = [Fraction(0)] * (2 * n - 1)
        for i, a in enumerate(self.c):
            if a == 0:
                continue
            for j, b in enumerate(o.c):
                if b:
                    prod[i + j] += a * b
        out = [Fraction(0)] * n
        for k, ck in enumerate(prod):
            if ck:
                row = F.pows[k]
                for i in range(n):
                    out[i] += ck * row[i]
        return _RCElem(F, tuple(out))
    def __eq__(self, o):
        return self.c == o.c
    def __lt__(self, o):
        return self.F.sign(tuple(a - b for a, b in zip(self.c, o.c))) < 0
    def __le__(self, o):
        return not (o < self)
    def __hash__(self):
        return hash(self.c)
    def dec(self, digits=12):
        a, b = self.F.enclose(self.c, Fraction(1, 10 ** (digits + 2)))
        return float((a + b) / 2)

def _rc_costs(F, d):
    """cos(2*pi*k/d) = T_k(g) (Chebyshev, exact recurrence in the field) and the
    deficit costs 1 - cos(2*pi*k/d); self-checked: T_{d-k} = T_k, T_{d/2} = -1,
    sum_k T_k = 0 (real part of the vanishing sum of all d-th roots of unity)."""
    g = F.gen(); one = F.el(1)
    T = [one, g]
    for _ in range(2, d):
        T.append(F.el(2) * g * T[-1] - T[-2])
    for k in range(1, d):
        assert T[k] == T[(d - k) % d] or k == (d - k) % d
        assert T[k] == T[d - k]
    assert T[d // 2] == F.el(-1)
    tot = F.el(0)
    for k in range(d):
        tot = tot + T[k]
    assert tot == F.el(0)
    return T, [one - T[k] for k in range(d)]

# ----------------------------------------------------------------------------------
# towerbounds support 2: congruence DP, Smith solver mod 2^k (helper only),
# verified left-kernel generators.
# ----------------------------------------------------------------------------------

def _dp_congruence_min(d, cost, lams, target):
    """Exact min of sum_C cost[delta_C] over ALL deficit vectors delta in Z_d^n
    with sum_C lam_C*delta_C == target (mod d).  Min-plus DP over residue classes
    mod d; every comparison is exact (Fraction or _RCElem).  This minimizes over a
    SUPERSET of the deficit vectors realizable by assignments, hence
    n_C - result is a valid upper bound on the classical value S(g) for every g."""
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
            if v0 is None:
                continue
            for r1 in range(d):
                c1 = t[r1]
                if c1 is None:
                    continue
                r = (r0 + r1) % d
                v = v0 + c1
                if nd[r] is None or v < nd[r]:
                    nd[r] = v
        dp = nd
    return dp[target % d]

def _smith_mod_pow2(A, mod):
    """U A V = D (diagonal 2^{v_i}) over Z_mod, mod a power of two; local-ring
    Smith reduction with minimal-2-adic-valuation pivoting, deterministic.  Used
    ONLY to produce candidate objects (kernel vectors); every produced object is
    re-verified directly by the caller, so this routine's correctness is NOT
    load-bearing for any certified claim."""
    m, n = A.shape
    k = mod.bit_length() - 1
    valtab = np.array([k if x == 0 else (x & -x).bit_length() - 1
                       for x in range(mod)], dtype=np.int64)
    Ac = A.astype(np.int64) % mod
    U = np.eye(m, dtype=np.int64); V = np.eye(n, dtype=np.int64)
    r = 0; diag = []
    while r < min(m, n):
        sub = Ac[r:, r:]
        if not sub.any():
            break
        vals = valtab[sub]
        i, j = np.unravel_index(int(np.argmin(vals)), vals.shape)
        v = int(vals[i, j]); i += r; j += r
        Ac[[r, i]] = Ac[[i, r]]; U[[r, i]] = U[[i, r]]
        Ac[:, [r, j]] = Ac[:, [j, r]]; V[:, [r, j]] = V[:, [j, r]]
        uinv = pow(int(Ac[r, r]) >> v, -1, mod)
        Ac[r] = (Ac[r] * uinv) % mod; U[r] = (U[r] * uinv) % mod
        f = Ac[:, r] >> v; f[r] = 0
        Ac = (Ac - np.outer(f, Ac[r])) % mod
        U = (U - np.outer(f, U[r])) % mod
        f2 = Ac[r] >> v; f2[r] = 0
        V = (V - np.outer(V[:, r], f2)) % mod
        Ac[r] = 0; Ac[r, r] = (1 << v) % mod
        diag.append(v); r += 1
    return U, V, diag, r

def _left_kernel_gens(A, mod):
    """Generators t of {t : t A == 0 (mod mod)} via Smith; EVERY returned row is
    re-verified here by direct multiplication, so downstream infeasibility
    certificates depend only on that direct check (not on Smith correctness).
    Completeness of the generating set is NOT load-bearing anywhere below."""
    m, n = A.shape
    k = mod.bit_length() - 1
    U, V, diag, r = _smith_mod_pow2(A, mod)
    gens = [(U[i] * (1 << (k - v))) % mod for i, v in enumerate(diag) if v > 0]
    gens += [U[i] % mod for i in range(r, m)]
    G = np.array([g for g in gens if g.any()], dtype=np.int64)
    assert not ((G @ A) % mod).any(), "left-kernel generator fails t A == 0"
    return G

def _gf2_rank(M):
    """Exact GF(2) rank by Gaussian elimination (numpy uint8 xor).  A square
    integer matrix is a unit mod 2^k iff its determinant is odd iff it has full
    GF(2) rank -- used to certify the Smith transforms U, V as invertible."""
    M = (M % 2).astype(np.uint8).copy()
    n, m = M.shape
    r = 0
    for c in range(m):
        piv = None
        for i in range(r, n):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        rows = np.nonzero(M[:, c])[0]
        rows = rows[rows != r]
        M[rows] ^= M[r]
        r += 1
        if r == n:
            break
    return r

# Pinned attaining assignments (omega-exponent per observable, sorted-observable
# order, one hex digit each).  Found by deterministic offline search (Smith
# particular solution + kernel-coset repair at d=8; simulated annealing at d=16);
# NOTHING about how they were found is load-bearing: each is fully re-verified
# below in exact arithmetic.
_G8_ATTAIN_HEX = ("4632420335776536661625267511305066211216100727454446046610147160"
                  "470344200121257432052475466065617604")
_G16_ATTAIN_HEX = (
    "a3a3a5b124b6544444bd3e23d454c64d1f751500b81ccaad1a2d7b317529fe3eb88a077eb13b"
    "ebf69be5e0119f6ea72b20dd4b56aca8b7de0177bf8c68b9c2528c2821f760ceeeb9bd6ad596"
    "5a6d9ba27acfec212d92477fc86c36faea9736449362d9d9598f43c31ce8676366c399a4c46b"
    "d2d89c04d66808f66463aa2309bbe9063d5c5dcfccb9b0406999629946bde60b46770ddece16"
    "5348cb8866648ea0fc49c3730c2ee69e6a4a99d9652404403328ff7a7")

_TWB = None
def towerbounds_certify():
    """Calibrated-witness tower for the cos-functional S(g) = sum_C cos(2pi(s_hat_C
    - s(C))/d) on the certificate contexts at d = 2 (PM), 4 (cert4), 8 (cert8),
    16 (cert16); everything decided in exact arithmetic (integers, Fraction,
    Q(sqrt2), Q(cos(pi/8))).
    CLAIM.
      (i) GENERALIZED CAP.  Each certificate carries weights lam_C with (a) the
        multiplicity identity sum_C lam_C * mult_C(v) == 0 (mod d) for every
        observable v -- equivalently lam^T A == 0 for the incidence matrix A --
        and (b) sum_C lam_C s(C) == d/2 (mod d).  Hence for EVERY assignment
        g in Z_d^{n_obs} (ambient; a fortiori spectra-constrained) the deficits
        delta_C = s_hat_C - s(C) mod d obey the forced congruence
            sum_C lam_C delta_C == -d/2 == d/2 (mod d),
        and S(g) = n_C - sum_C (1 - cos(2pi delta_C/d)) <= n_C - K_d, where
        K_d = min sum cost over the congruence class (exact min-plus DP over
        residues mod d; a relaxation, since it ranges over ALL congruent deficit
        vectors, so the bound direction is sound).  Values: K_2 = K_4 = 2
        (reproducing the PM bound 4 = 6-2 and the cert4 bound 4 = 6-2 EXACTLY as
        certified independently by exhaustion in pm_certify/cert4bound_certify),
        K_8 = 1 - sqrt2/2, K_16 = 1 - cos(pi/8).
      (ii) cert8 (89 contexts, 100 observables, Hilbert dim 64): the cap is
        ATTAINED: the pinned assignment _G8_ATTAIN_HEX has exactly one deficit,
        delta = 1 on a lam == 4 (mod 8) context, satisfies the congruence, AND
        respects every observable's exact spectrum; so
            classical max = 88 + sqrt2/2 (ambient AND spectra-constrained),
        v_Q = 89 on every state, gap = 1 - sqrt2/2, eps* = (1 - sqrt2/2)/89.
      (iii) cert16 (363 contexts, 361 observables, Hilbert dim 256): the cap
        363 - K_16 = 362 + cos(pi/8) is a valid upper bound but PROVABLY NOT
        attained; kernel-certified exclusion (below) gives the refined bound
            classical max <= 357 + 6 cos(pi/8)  ~ 362.5433,
        and V60's pinned degree-2 attainer _G16_DEG_ATTAIN_HEX (imported
        read-only from contextuality_degree.py; V60 is not modified) is fully
        re-verified here -- exactly two deficits, both delta = 8 = d/2, on
        contexts 16 and 68, forced congruence instance, and ALL 361 values in
        the exact spectra -- giving
            classical max >= 363 - 2(1 - cos pi) = 359  EXACTLY,
        on BOTH the ambient and the spectra-constrained spaces.  This
        supersedes the ambient-only pinned _G16_ATTAIN_HEX (67 deficits, all
        +-1, S = 296 + 67 cos(pi/8) ~ 357.8999, violating 15 exact spectra),
        which is still re-verified.  Exact sandwich
            359 <= classical max <= 357 + 6 cos(pi/8);
        the exact classical max is OPEN (labeled so).  Also certified: the
        syndrome group Z_16^363 / Im(A) of the coset minimum-weight problem
        has order EXACTLY 2^144 = 16^36 (structure Z_2^4 x Z_16^35), via a
        directly verified Smith identity U A V = D with U, V units mod 16
        (full GF(2) rank) -- the exact size of the search space that keeps
        the maximum open.
    PROOF.
      Field: _RealCyc represents Q(cos(2pi/d)) faithfully (irreducible minimal
        polynomials x^2 - 1/2, x^4 - x^2 + 1/8); signs by exact interval
        bisection; cos values by the Chebyshev recurrence with pinned
        self-checks.  No float on any decision path.
      Cap: lam^T A == 0 (mod d) and lam.s == d/2 (mod d) are re-verified here
        directly from the certificate data; the congruence for arbitrary g is
        then the linear identity lam.(A g) = (lam^T A).g == 0.  The DP is exact.
      cert8 attainment: decode the hex, recompute all deficits, the congruence,
        the exact cost, equality S = 89 - K_8, and membership of every value in
        the observable's exact eigenphase set (eig_omega_set).
      cert16 exclusion: rows t of a verified left-kernel family (39 Smith
        generators + lam itself, each re-checked t A == 0 (mod 16)) certify a
        deficit vector delta UNREALIZABLE whenever (t.(s + delta)) != 0 (mod 16)
        -- elementary: A g = s + delta would force t.(s + delta) = (t A).g = 0.
        COMPLETENESS LEMMA: with c_k = 1 - cos(2pi k/16), any deficit vector of
        cost < 6c_1 has all deficits in {+-1, +-2} with at most one +-2 (exact
        field inequalities 0 < c_1, 3c_1 < c_2, c_2 < 4c_1, 6c_1 < c_3 <= c_k
        (3 <= k <= 13), c_2 = c_14, plus 2c_2 > 6c_1 from 3c_1 < c_2), so the
        cost levels below 6c_1 are exactly {c_1, 2c_1, 3c_1, c_2, 4c_1,
        c_2 + c_1, 5c_1, c_2 + 2c_1}; ALL patterns at each level are enumerated
        (singles, pairs, triples, quadruples and single+quadruple by
        meet-in-the-middle on kernel-residual signatures) and every one fails
        the kernel test => every realizable deficit vector costs >= 6c_1.
        Soundness needs only the direct t A == 0 checks, not kernel
        completeness or Smith correctness.
      cert16 lower end: decode each hex, recompute deficits/congruence, exact
        costs (67(1 - cos(pi/8)) resp. 2(1 - cos pi) = 4), S values 296 +
        67 cos(pi/8) < 359 <= the refined bound (exact field comparisons);
        spectra membership of the degree attainer checked entry by entry.
      cert16 syndrome group: U A V = D re-multiplied and compared entry by
        entry mod 16; U, V certified units by full GF(2) rank; the order
        2^{4*363 - sum(4 - v_i)} then follows from |Im A| = |Im D|.
      Cross-checks (floats, NEVER decisions): random-assignment sampling stays
        below the bounds; decimal renderings agree with numpy cosines.
    EXPECTED.  K_2 = K_4 = 2; bound8 = 88 + sqrt2/2 ~ 88.7071067812 attained;
      cert16 sandwich [359, 357 + 6cos(pi/8)] ~ [359, 362.5433] (lower end
      integer, attained spectra-respectingly via V60's degree attainer), cap
      362 + cos(pi/8) not attained; syndrome-group order 2^144 = 16^36;
      stage prints 'V58 towerbounds PASS'."""
    global _TWB
    if _TWB is not None:
        return _TWB
    pm = pm_certify()
    c4b = cert4bound_certify()
    ce = certs_certify()
    # ---- fields and exact cost tables -------------------------------------------
    F8 = _RealCyc("Q(sqrt2)", [Fraction(1, 2), 0], [Fraction(-1, 2), 0, 1],
                  Fraction(7, 10), Fraction(3, 4))
    F16 = _RealCyc("Q(cos(pi/8))", [Fraction(-1, 8), 0, 1, 0],
                   [Fraction(1, 8), 0, -1, 0, 1], Fraction(9, 10), Fraction(19, 20))
    COS8, COST8 = _rc_costs(F8, 8)
    COS16, COST16 = _rc_costs(F16, 16)
    assert COS8[1] == F8.gen() and COS16[1] == F16.gen()
    # ---- (i) the cap at d = 2 and d = 4 reproduces the exhaustive bounds --------
    K2 = _dp_congruence_min(2, [Fraction(0), Fraction(2)], [1] * 6, 1)
    assert K2 == 2 and Fraction(6) - K2 == pm["bound"]
    cost4 = [Fraction(1) - Fraction(c) for c in (1, 0, -1, 0)]
    K4 = _dp_congruence_min(4, cost4, c4b["lams"], 2)
    assert K4 == 2 and Fraction(6) - K4 == c4b["bound"]
    # ---- cert8: data, forced congruence, cap, attainment ------------------------
    d = 8
    c8 = json.load(open("cert8_min.json"))
    it8 = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c8["items"]]
    s8 = np.array(ce["cert8"]["svals"], dtype=np.int64) % d
    lam8 = np.array([l for _, l in it8], dtype=np.int64) % d
    obs8 = sorted({v for C, _ in it8 for v in C})
    oi8 = {v: k for k, v in enumerate(obs8)}
    A8 = np.zeros((len(it8), len(obs8)), dtype=np.int64)
    for r, (C, _) in enumerate(it8):
        for v in C:
            A8[r, oi8[v]] += 1
    A8 %= d
    assert not ((lam8 @ A8) % d).any(), "lam^T A == 0 (mod 8) [multiplicity identity]"
    assert int((lam8 * s8).sum()) % d == d // 2, "lam.s == 4 (mod 8)"
    assert (lam8 % d != 0).all()
    K8 = _dp_congruence_min(d, COST8, [int(x) for x in lam8], d // 2)
    assert K8 == F8.el(1) - F8.gen(), "K_8 = 1 - sqrt2/2"
    bound8 = F8.el(89) - K8                       # 88 + sqrt2/2
    assert bound8 == F8.el(88) + F8.gen()
    g8 = np.array([int(ch, 16) for ch in _G8_ATTAIN_HEX], dtype=np.int64)
    assert len(g8) == len(obs8) and (g8 < d).all()
    d8v = (A8 @ g8 - s8) % d
    nz8 = np.nonzero(d8v)[0]
    assert len(nz8) == 1 and int(d8v[nz8[0]]) == 1 and int(lam8[nz8[0]]) % d == 4
    assert int((lam8 * d8v).sum()) % d == d // 2   # forced congruence, instance check
    S8att = F8.el(0)
    for x in d8v:
        S8att = S8att + COS8[int(x)]
    assert S8att == bound8, "attainment: S(g8) = 88 + sqrt2/2 exactly"
    W8 = weyl_builder(d, 2)
    spec8 = {v: set(eig_omega_set(W8(v), d)) for v in obs8}
    assert all(int(g8[oi8[v]]) in spec8[v] for v in obs8), "g8 respects exact spectra"
    eps8 = _RCElem(F8, tuple(c / 89 for c in (F8.el(1) - F8.gen()).c))
    # float cross-check (NOT a decision path): random assignments stay below bound
    rng = np.random.default_rng(58)
    Sf8 = np.cos(2 * np.pi * ((rng.integers(0, d, size=(20000, len(obs8))) @ A8.T
                               - s8) % d) / d).sum(axis=1)
    assert Sf8.max() <= bound8.dec() + 1e-6
    # ---- cert16: data, forced congruence, cap ----------------------------------
    D = 16
    ctxs = [[tuple(v) for v in C] for C in json.load(open("fiber16_ctxs.json"))]
    lamv = np.load("cert16_lambda.npy")
    it16 = [(ctxs[i], int(lamv[i]) % D) for i in range(len(ctxs)) if int(lamv[i]) % D]
    nC = len(it16)
    s16 = np.array(ce["cert16"]["svals"], dtype=np.int64) % D
    lam16 = np.array([l for _, l in it16], dtype=np.int64) % D
    obs16 = sorted({v for C, _ in it16 for v in C})
    oi16 = {v: k for k, v in enumerate(obs16)}
    A16 = np.zeros((nC, len(obs16)), dtype=np.int64)
    for r, (C, _) in enumerate(it16):
        for v in C:
            A16[r, oi16[v]] += 1
    A16 %= D
    assert nC == 363 and len(obs16) == 361
    assert not ((lam16 @ A16) % D).any(), "lam^T A == 0 (mod 16)"
    assert int((lam16 * s16).sum()) % D == D // 2, "lam.s == 8 (mod 16)"
    K16 = _dp_congruence_min(D, COST16, [int(x) for x in lam16], D // 2)
    assert K16 == F16.el(1) - F16.gen(), "K_16 = 1 - cos(pi/8)"
    cap16 = F16.el(363) - K16                     # 362 + cos(pi/8)
    # ---- cert16: completeness-lemma inequalities (exact field signs) ------------
    c1, c2, c3 = COST16[1], COST16[2], COST16[3]
    zero16 = F16.el(0)
    three_c1 = c1 + c1 + c1
    four_c1 = three_c1 + c1
    six_c1 = four_c1 + c1 + c1
    assert zero16 < c1 and three_c1 < c2 and c2 < four_c1 and six_c1 < c3
    assert six_c1 < c2 + c2                       # follows from 3c1 < c2; asserted
    for k in range(3, 14):
        assert c3 <= COST16[k]
    assert COST16[14] == c2 and COST16[15] == c1
    # ---- cert16: verified kernel rows and exclusion of all levels < 6c1 ---------
    Kg = _left_kernel_gens(A16, D)                # each row re-verified t A == 0
    assert Kg.shape[0] == 39
    Kr = np.vstack([Kg, lam16[None, :]]) % D      # lam adjoined (also verified)
    assert not ((Kr @ A16) % D).any()
    Ks = (Kr @ s16) % D
    nR = Kr.shape[0]
    # residual of a candidate deficit pattern: rows of Ks + Kr.delta; realizable
    # => all zero.  Meet-in-the-middle machinery on byte signatures:
    sing = []; smeta = []
    for i in range(nC):
        col = Kr[:, i] % D
        for e in (1, D - 1):
            sing.append((e * col) % D); smeta.append((i, e))
    sing = np.array(sing, dtype=np.int64)
    nS = len(smeta)
    def _by(vs):
        return np.ascontiguousarray(vs.astype(np.uint8)).tobytes()
    # level c1 and level c2 (singles, deficit +-1 / +-2)
    n_l1 = sum(1 for a in range(nS)
               if not ((Ks + sing[a]) % D).any())
    n_lc2 = sum(1 for a in range(nS)
                if not ((Ks + 2 * sing[a]) % D).any())
    # pairs of +-1 on distinct contexts (i < j)
    pairs_v = []; pairs_m = []
    for a in range(nS):
        i, _ = smeta[a]
        for b in range(a + 1, nS):
            j, _ = smeta[b]
            if j > i:
                pairs_v.append((sing[a] + sing[b]) % D); pairs_m.append((a, b))
    pairs_v = np.array(pairs_v, dtype=np.int64)
    n_l2 = int((np.abs((Ks[None, :] + pairs_v) % D).sum(axis=1) == 0).sum())
    byvec = {}
    for x in range(len(pairs_m)):
        byvec.setdefault(_by(pairs_v[x]), []).append(x)
    # triples of +-1: pair + single lookup (complete: any i<j<k splits as
    # {i,j} + {k})
    sdict = {}
    for a in range(nS):
        sdict.setdefault(_by(sing[a]), []).append(a)
    n_l3 = 0
    for x in range(len(pairs_m)):
        need = _by((-Ks - pairs_v[x]) % D)
        for a in sdict.get(need, []):
            if smeta[a][0] > max(smeta[pairs_m[x][0]][0], smeta[pairs_m[x][1]][0]):
                n_l3 += 1
    # quadruples of +-1: pair + pair (complete: i<j<k<l splits as {i,j}+{k,l})
    n_l4 = 0
    for x in range(len(pairs_m)):
        need = _by((-Ks - pairs_v[x]) % D)
        jmax = smeta[pairs_m[x][1]][0]
        for y in byvec.get(need, []):
            if smeta[pairs_m[y][0]][0] > jmax:
                n_l4 += 1
    # c2 + c1: one +-2 and one +-1 on distinct contexts
    n_l21 = 0
    for a in range(nS):
        base = (Ks + 2 * sing[a]) % D
        for b in sdict.get(_by((-base) % D), []):
            if smeta[b][0] != smeta[a][0]:
                n_l21 += 1
    # c2 + 2c1: one +-2 and a +-1 pair on distinct contexts
    n_l22 = 0
    for a in range(nS):
        base = (Ks + 2 * sing[a]) % D
        for y in byvec.get(_by((-base) % D), []):
            if smeta[a][0] not in (smeta[pairs_m[y][0]][0], smeta[pairs_m[y][1]][0]):
                n_l22 += 1
    # 5 x (+-1): single + (pair + pair), complete since every 5-set splits so;
    # raw vector matches counted (a superset of genuine patterns) -- must be 0.
    Pu = np.ascontiguousarray(pairs_v.astype(np.uint8))
    Pvoid = Pu.view("V%d" % nR).ravel()
    order = np.argsort(Pvoid)
    Psort = Pvoid[order]
    n_l5 = 0
    for a in range(nS):
        W = ((-Ks - sing[a])[None, :] - pairs_v) % D
        Wv = np.ascontiguousarray(W.astype(np.uint8)).view("V%d" % nR).ravel()
        pos = np.clip(np.searchsorted(Psort, Wv), 0, len(Psort) - 1)
        n_l5 += int((Psort[pos] == Wv).sum())
    excl = dict(l1=n_l1, l2=n_l2, l3=n_l3, lc2=n_lc2, l4=n_l4,
                l21=n_l21, l5=n_l5, l22=n_l22)
    assert all(v == 0 for v in excl.values()), ("exclusion levels not empty", excl)
    ub16 = F16.el(363) - six_c1                   # 357 + 6 cos(pi/8)
    assert ub16 == F16.el(357, 6)
    # ---- cert16: pinned attained assignment (ambient) ---------------------------
    g16 = np.array([int(ch, 16) for ch in _G16_ATTAIN_HEX], dtype=np.int64)
    assert len(g16) == len(obs16) and (g16 < D).all()
    d16v = (A16 @ g16 - s16) % D
    assert set(int(x) for x in np.unique(d16v)) <= {0, 1, 15}
    n_att = int((d16v != 0).sum())
    assert n_att == 67
    assert int((lam16 * d16v).sum()) % D == D // 2
    S16att = F16.el(0)
    for x in d16v:
        S16att = S16att + COS16[int(x)]
    assert S16att == F16.el(296, 67), "S(g16) = 296 + 67 cos(pi/8) exactly"
    assert S16att < ub16 and F16.el(0) < S16att
    W16 = weyl_builder(D, 2)
    spec16 = {v: set(eig_omega_set(W16(v), D)) for v in obs16}
    n_specviol = sum(1 for v in obs16 if int(g16[oi16[v]]) not in spec16[v])
    assert n_specviol == 15          # pinned; superseded by the V60 attainer below
    # ---- cert16: improved lower end via V60's pinned degree-2 attainer ----------
    # contextuality_degree.py (V60) proves deg(cert16) = 2 with spectra-
    # respecting attainers; its pinned hex is imported READ-ONLY (V60 is not
    # modified) and fully re-verified here in exact arithmetic.
    from contextuality_degree import _G16_DEG_ATTAIN_HEX
    g16d = np.array([int(ch, 16) for ch in _G16_DEG_ATTAIN_HEX], dtype=np.int64)
    assert len(g16d) == len(obs16) and (g16d < D).all()
    d16d = (A16 @ g16d - s16) % D
    nzd = np.nonzero(d16d)[0]
    assert [(int(i), int(d16d[i])) for i in nzd] == [(16, 8), (68, 8)], \
        "V60 degree attainer: exactly two deficits, both delta = 8 = d/2"
    assert int((lam16 * d16d).sum()) % D == D // 2     # forced congruence, instance
    assert all(int(g16d[oi16[v]]) in spec16[v] for v in obs16), \
        "V60 degree attainer respects ALL 361 exact spectra"
    S16deg = F16.el(0)
    for x in d16d:
        S16deg = S16deg + COS16[int(x)]
    assert S16deg == F16.el(359), "S = 363 - 2(1 - cos pi) = 359 exactly"
    assert S16att < S16deg, "359 improves 296 + 67cos(pi/8) (exact field check)"
    assert S16deg < ub16, "sandwich stays consistent: 359 < 357 + 6cos(pi/8)"
    # ---- cert16: exact syndrome-group order (why the maximum stays OPEN) --------
    # The coset minimum-weight problem lives in Z_16^363 / Im(A).  Certified:
    # U A V = D (diagonal 2^{v_i}) with U, V units mod 16 (full GF(2) rank
    # <=> odd determinant <=> invertible mod 16), each entry of U A V compared
    # to D directly, so |Im A| = |Im D| = prod 2^{4-v_i} and the syndrome
    # group has order 2^{4*363 - sum(4-v_i)} EXACTLY.  Smith correctness is
    # not assumed: the identity is re-multiplied and checked entry by entry.
    Us, Vs, diag16, rank16 = _smith_mod_pow2(A16.copy(), D)
    Dm16 = (Us @ A16 @ Vs) % D
    for i in range(nC):
        row_expect = np.zeros(len(obs16), dtype=np.int64)
        if i < rank16:
            row_expect[i] = (1 << diag16[i]) % D
        assert (Dm16[i] == row_expect).all(), "U A V = D fails at row %d" % i
    assert _gf2_rank(Us) == nC and _gf2_rank(Vs) == len(obs16), "U, V units mod 16"
    assert rank16 == 328 and sorted(Counter(diag16).items()) == [(0, 324), (1, 4)]
    syn_log2 = 4 * nC - (4 * rank16 - sum(diag16))
    assert syn_log2 == 144                        # |Z_16^363 / Im A| = 2^144 = 16^36
    rng = np.random.default_rng(1658)
    Sf16 = np.cos(2 * np.pi * ((rng.integers(0, D, size=(4000, len(obs16))) @ A16.T
                                - s16) % D) / D).sum(axis=1)
    assert Sf16.max() <= ub16.dec() + 1e-6
    # ---- assemble ---------------------------------------------------------------
    eps16_lo = _RCElem(F16, tuple(c / 363 for c in six_c1.c))
    eps16_hi = Fraction(4, 363)                   # 1 - 359/363, exact rational
    _TWB = dict(
        K2=K2, K4=K4,
        K8=K8, bound8=bound8, eps8=eps8, n8=len(it8), spec8_ok=True,
        cap16=cap16, ub16=ub16, lb16=S16att, lb16_deg=S16deg, K16=K16, n16=nC,
        excl=excl, n_kernel_rows=nR, n_att16=n_att, n_specviol16=n_specviol,
        syn_log2=syn_log2, syn_rank=rank16, syn_diag=dict(Counter(diag16)),
        eps16_lo=eps16_lo, eps16_hi=eps16_hi,
        rand8_max=float(Sf8.max()), rand16_max=float(Sf16.max()))
    return _TWB

def stage_towerbounds():
    print("=" * 78)
    print("V58 STAGE towerbounds - calibrated-witness tower for the certificate")
    print("  cos-functionals at d = 2, 4, 8, 16 (exact real-cyclotomic arithmetic)")
    print("=" * 78)
    t = towerbounds_certify()
    print("[generalized cap] each certificate's weights lam satisfy lam^T A == 0")
    print("  (mod d) (multiplicity identity, re-verified from the data) and")
    print("  lam.s == d/2 (mod d); hence EVERY assignment's deficits delta obey the")
    print("  forced congruence sum lam_C delta_C == d/2 (mod d), and")
    print("    S(g) <= n_C - K_d,   K_d = exact min-plus DP over the congruence")
    print("  class of the total deficit cost sum (1 - cos(2pi delta/d)).  The DP")
    print("  ranges over a SUPERSET of realizable deficit vectors (upper-bound")
    print("  direction sound); tightness needs an attaining assignment.")
    print("  Deficit costs live in Q(sqrt2) (d=8) / Q(cos(pi/8)) (d=16): compared")
    print("  EXACTLY (faithful coefficient representation + interval bisection with")
    print("  rational endpoints); floats appear only in decimal rendering.")
    print("-" * 78)
    print("rung | n_C | v_Q (every state) | classical bound | attained | eps* = 1 - bound/v_Q")
    print("-" * 78)
    print(f"d=2  PM     |   6 | 6 | 4 = 6 - K_2, K_2 = {t['K2']} | YES (exhaustive, 512) | 1/3")
    print(f"d=4  cert4  |   6 | 6 | 4 = 6 - K_4, K_4 = {t['K4']} | YES (exhaustive, 4^9) | 1/3")
    print("       (both reproduce the independently certified exhaustive bounds -")
    print("        the DP cap is TIGHT at d = 2, 4; cross-check, not new content)")
    print(f"d=8  cert8  |  89 | 89 | 88 + sqrt2/2 = {t['bound8'].dec():.12f} EXACT | YES | "
          f"(1-sqrt2/2)/89")
    print(f"       eps* = {t['eps8'].dec():.12f}; gap = 1 - sqrt2/2 = {t['K8'].dec():.12f}")
    print("       attainment: pinned assignment (_G8_ATTAIN_HEX) re-verified: single")
    print("       deficit delta=1 on a lam==4 context, congruence holds, exact cost")
    print("       1 - sqrt2/2, AND all 100 values lie in the exact spectra ->")
    print("       classical max = 88 + sqrt2/2 on BOTH the ambient Z_8^100 and the")
    print("       spectra-constrained space.  v_mixed = v_Q = 89 (scalar operator")
    print(f"       identities).  Float cross-check: 20,000 random assignments, max "
          f"S = {t['rand8_max']:.4f}.")
    print(f"d=16 cert16 | 363 | 363 | OPEN, exact sandwich | lower end attained | in "
          f"[{t['eps16_lo'].dec():.7f}, {float(t['eps16_hi']):.7f}]")
    print(f"       cap (DP): 362 + cos(pi/8) = {t['cap16'].dec():.12f} - valid but NOT")
    print("       attained: all 110 cost-optimal deficit patterns carry a kernel")
    print("       infeasibility certificate (a verified row t, tA==0, t.(s+delta)!=0).")
    print(f"       refined upper bound: 357 + 6cos(pi/8) = {t['ub16'].dec():.12f} -")
    print(f"       kernel-certified exclusion of ALL {sum(1 for _ in t['excl'])} cost levels below")
    print("       6(1 - cos(pi/8)) (completeness lemma via exact field inequalities;")
    print(f"       candidate counts surviving the kernel test: {t['excl']} - all 0;")
    print(f"       {t['n_kernel_rows']} verified kernel rows).")
    print(f"       attained lower bound: 359 = 363 - 2(1 - cos pi) EXACT (an integer) -")
    print("       V60's pinned degree-2 attainer (_G16_DEG_ATTAIN_HEX, imported")
    print("       read-only from contextuality_degree.py), re-verified here: two")
    print("       deficits delta = 8 = d/2 on contexts 16 and 68, forced congruence,")
    print("       and ALL 361 values in the exact spectra -> the sandwich")
    print("           359 <= classical max <= 357 + 6cos(pi/8)")
    print("       holds with its lower end ATTAINED on BOTH the ambient and the")
    print("       spectra-constrained spaces.  (The earlier pinned _G16_ATTAIN_HEX,")
    print(f"       {t['n_att16']} deficits all +-1, S = 296 + 67cos(pi/8) = "
          f"{t['lb16'].dec():.6f},")
    print(f"       violating {t['n_specviol16']} of 361 exact spectra, is still re-verified but is")
    print("       superseded: 296 + 67cos(pi/8) < 359, exact field comparison.)")
    print("       v_mixed = v_Q = 363.")
    print(f"       syndrome group of the coset problem: |Z_16^363 / Im A| = 2^{t['syn_log2']}")
    print("       = 16^36 EXACTLY (structure Z_2^4 x Z_16^35; Smith identity U A V = D")
    print(f"       re-multiplied entry by entry, U and V certified units mod 16 by full")
    print(f"       GF(2) rank; rank {t['syn_rank']}, valuation counts {t['syn_diag']}) - the exact")
    print("       size of the search space that keeps the maximum OPEN.")
    print(f"       Float cross-check: 4,000 random assignments, max S = {t['rand16_max']:.4f}.")
    print("-" * 78)
    print("[honesty] What is NOT claimed: an exact classical maximum at d=16 (OPEN")
    print("  inside the sandwich above -- its lower end 359 IS attained, spectra-")
    print("  respectingly, via V60's degree attainer, but the exact value is not);")
    print("  any hardware calibration point at d = 4, 8, 16 (none exists; none")
    print("  invented).  The d=8 witness constants are fully certified: quantum 89")
    print("  (every state), classical 88 + sqrt2/2, gap 1 - sqrt2/2 ~ 0.2929,")
    print("  visibility threshold eta* = bound/v_Q, eps* ~ 0.00329 - a thin but")
    print("  strict and EXACT quantum-classical separation, stated as-is.")
    print("[protocol caveat - as cert4bound] the bound is operational only under")
    print("  physically separate readout of a context's observables; ledger stage")
    print("  assumptions (A1)-(A4) apply unchanged.")
    print("V58 towerbounds PASS")

def stage_ledger():
    print("=" * 78)
    print("V58 STAGE ledger - compatibility-assumption ledger (sequential benchmarks)")
    print("=" * 78)
    print("A sequential-measurement contextuality BENCHMARK assumes:")
    print(" (A1) COMPATIBILITY of context partners: the three observables of a context,")
    print("      as implemented, are jointly measurable (ideal: commuting projective")
    print("      measurements realized by the sequential Hadamard-test readout).")
    print(" (A2) NONDISTURBANCE: earlier measurements in the sequence do not alter the")
    print("      statistics of later ones beyond the Lueders update (no signaling in time).")
    print(" (A3) CONTEXT-INDEPENDENT IMPLEMENTATION: a shared observable is realized by")
    print("      the same operation in both contexts containing it.")
    print(" (A4) Stationarity/iid across shots and no drift within a job.")
    print("What breaks them: sequential crosstalk and readout backaction (A1/A2), context-")
    print("  dependent transpilation or qubit re-selection (A3), calibration drift (A4).")
    print("The COST when they fail: S > 4 no longer certifies contextuality - a disturbing")
    print("  device can inflate the classical bound to 4 + Delta (contextuality-by-default")
    print("  / Kujala-Dzhafarov style); Delta is NOT computable from our stored data")
    print("  because no per-observable marginals were persisted. What survives without")
    print("  (A1)-(A3) is only the benchmarking reading: S is a figure of merit for how")
    print("  well the device implements the ideal witness model - which is exactly the")
    print("  frame this suite adopts (QC_BRIDGE.md M3: benchmarking, never a test).")
    print("Loophole-aware precedents (the bar we do NOT meet and do not claim to meet):")
    print("  - Um et al., Phys. Rev. Applied 13, 034077 (2020): sequential contextuality")
    print("    on a trapped ion with the compatibility/disturbance budget quantified and")
    print("    fed into the certified-randomness analysis.")
    print("  - Wang et al., Sci. Adv. 8, eabk1660 (2022): loophole-aware (detection +")
    print("    compatibility) Kochen-Specker contextuality test on trapped ions.")
    print("  (Citations as pinned in QC_BRIDGE.md; author lists to be re-verified against")
    print("   the journal record at write-up, per the house J23/J24 rule.)")
    print("Our own data's status (hardware/COMPATIBILITY.md - the ledger's local rows):")
    print("  - Nondisturbance UNTESTED: neither stored artifact contains per-observable")
    print("    marginals; the diagnostic 'same observable's marginal across its two")
    print("    contexts' is NOT COMPUTABLE from existing files (par.4).")
    print("  - Order-reversal, repeatability, disturbance-corrected bound: require NEW")
    print("    experiments (par.5). None performed.")
    print("  - Between-device homogeneity FAILS: chi^2 = 265.2 on 2 dof, Birge ratio 11.5;")
    print("    the defensible combined significance is ~7 sigma, not the shot-noise 80.")
    print("  - The fez holonomy pm_S = 4.6125 is not reproducible from its stored counts")
    print("    (empty metadata; par.3b).")
    print("Ledger verdict: every number this suite attaches to hardware is CONDITIONAL on")
    print("  (A1)-(A4), the assumptions are untested on our own data, and the suite's")
    print("  claims are framed so that they survive that fact (benchmarking constants,")
    print("  not certification).")
    print("V58 ledger PASS")

def stage_report():
    print("=" * 78)
    print("V58 STAGE report - honest scope")
    print("=" * 78)
    print("WHAT THIS SUITE IS:")
    print("  - Exact-arithmetic benchmarking constants: the PM deterministic bound 4 and")
    print("    quantum value 6 re-proved by exhaustion + exact operator algebra; exact")
    print("    visibility threshold 1/3; exact eps_eff = 37/160 for the fez calibration")
    print("    point; the complete d=4 facet catalogue re-verified (61 classes, 23,256")
    print("    facets, tier-2 {0,+-1} lifts with bounds {6,7}) with exact mixed-state")
    print("    margins - facet-COMPLETE robustness data, which per the M3 literature")
    print("    scout nobody in the literature ships.")
    print("  - A cocycle-certificate tower (cert4/cert8/cert16, values d/2) re-verified")
    print("    in float-free arithmetic; for cert4 the stage cert4bound derives the")
    print("    calibrated inequality exactly (quantum 6 every state, classical bound 4")
    print("    by full 4^9 exhaustion, eps* = 1/3) - the first operator-witness bound")
    print("    above d=2 in the program; and stage towerbounds extends the tower:")
    print("    cert8's classical maximum 88 + sqrt2/2 EXACT (quantum 89, attained,")
    print("    spectra-respecting), cert16 sandwiched EXACTLY in")
    print("    [359, 357 + 6cos(pi/8)] -- the lower end attained spectra-")
    print("    respectingly via V60's degree-2 attainer -- exact maximum OPEN.")
    print("WHAT THIS SUITE IS NOT:")
    print("  - NOT self-testing: our own V57 shows the program's KS cores are NON-RIGID")
    print("    at every rung d=4..12, so configuration self-testing claims from these")
    print("    sets would be false, not merely unproved.")
    print("  - NOT a loophole-free contextuality test: nondisturbance is untested on our")
    print("    data (see ledger stage).")
    print("  - NOT device certification in the Xu-Saha-Bharti-Cabello sense (PRL 132,")
    print("    140201): their criterion requires rigid KS sets; ours are not.")
    print("  - NOT a foundational test of quantum mechanics, and the ibm_fez S = 4.6125")
    print("    is a calibration point for the benchmarking pipeline, never a result.")
    print("  - No operator witness with a deterministic bound exists in this program at")
    print("    d = 10, 12 today (d = 8 has one via cert8/towerbounds, and d = 6 via")
    print("    stage cert6 as of 2026-08-08); the gap list and stage-2 candidates are")
    print("    in arxiv/moonshots/QUDIT_BENCH.md.")
    print("V58 report PASS")

STAGES = dict(inventory=stage_inventory, margins=stage_margins,
              cert4bound=stage_cert4bound, cert6=stage_cert6,
              towerbounds=stage_towerbounds,
              ledger=stage_ledger, report=stage_report)

def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "all":
        for name in ("inventory", "margins", "cert4bound", "cert6", "towerbounds",
                     "ledger", "report"):
            STAGES[name]()
        print("V58 PASS")
    elif arg in STAGES:
        STAGES[arg]()
        print("V58 PASS")
    else:
        print(f"usage: python3 qudit_bench.py [{'|'.join(STAGES)}|all]"); sys.exit(2)

if __name__ == "__main__":
    main()
