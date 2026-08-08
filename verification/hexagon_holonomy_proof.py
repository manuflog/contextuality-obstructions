#!/usr/bin/env python3
# V59 - HEXAGON HOLONOMY LAW: PROOF. Closes open problem A2 of
# arxiv/RESEARCH_DIRECTIONS.md; upgrades V54 (pm_local_system.py) Parts E/G from
# "float-verified law" to "proved theorem". Expected final line: 'V59 PASS' (~5 s).
#
# EPISTEMIC STATUS: PROOF.
#   Every step is either pure algebra (distributivity, cyclicity of the trace, the
#   rank-1 chain identity Tr(P_0...P_5) = prod <r_i,r_{i+1}>) or a finite identity
#   machine-checked HERE in exact integer / Fraction arithmetic -- there is not a
#   single float in this file. Independently of the step proof, the theorem's full
#   finite quantifier range (all 12 labeled context hexagons x all 4^6 ray
#   selections) is ALSO verified exhaustively in exact arithmetic, so the result
#   stands on two independent legs. NOT proved here: the abstract generalization
#   beyond the Peres-24/PM configuration -- the proof visibly uses only the four
#   structural inputs (K1)-(K4) below, so it transfers to any magic-square-type
#   family with prod eps_C = -1, but only the PM instance is instantiated/checked.
#
# THEOREM (hexagon holonomy law; V54 Part E/G, RESEARCH_DIRECTIONS A2).
#   Peres 24-ray configuration: the 24 joint eigenrays of the six PM contexts
#   (V44 PMC labels, weyl convention W(v) = tau^{-q} X^{a1}Z^{b1} (x) X^{a2}Z^{b2}).
#   Let C_0..C_5 be ANY labeled 6-cycle of the six contexts in the context graph
#   K_{3,3} (12 labeled hexagons = 6 undirected x 2 directions), with edge-shared
#   observables t_i = shared(C_i, C_{i+1 mod 6}) and antipodal-shared observables
#   s_j = shared(C_j, C_{j+3}), j = 0,1,2 (together all 9 PM observables). Let
#   r_0..r_5 be any transversal (one ray per context) with consecutive rays
#   NON-orthogonal, and define the (gauge-invariant, real) hexagon holonomy
#       h6 = sign( prod_{i=0..5} <r_i, r_{i+1 mod 6}> ).
#   With D_j = +1 if r_j, r_{j+3} non-orthogonal ("diagonal present"), -1 if
#   orthogonal ("missing"):
#    (i)   [parity]   D_0 D_1 D_2 = prod_C eps_C = -1: the number of missing
#          diagonals is odd (1 or 3);
#    (ii)  [master formula]  Tr(P_0 P_1 ... P_5) = (1 + D_0 + D_1 + D_2)/16,
#          hence h6 = -1 on CHORDLESS transversals (all three diagonals missing)
#          and h6 = +1 otherwise (exactly one missing);
#    (iii) [4-cycle law]  Tr(P_j P_{j+1} P_{j+2} P_{j+3}) = (1 + D_j)/8: every
#          4-cycle through a present diagonal carries holonomy +1.
#   Transversals per labeled hexagon: exactly 64 (bijective with the shared-sign
#   vectors c in {+-1}^6); chordless ones: exactly 16 per labeled hexagon,
#   192 labeled total = 96 undirected x 2 directions -- and h6 = -1 on all 192.
#
# THE -1 IS THE V44 ODD CARRY (the pinned attack route, landed):
#   eps_C = i^{gamma(u,v)} = (-1)^{kappa_C} where gamma is the Weyl cocycle on the
#   context's labels and kappa_C = gamma/2 its commutator carry; sum_C kappa_C is
#   ODD (= prod eps_C = -1), the same odd carry that V44
#   (solvability_equivalence.py, (a)<=>(c)) identifies with AvN unsolvability.
#   Step (ii) reduces the chordless hexagon holonomy to exactly this sign:
#       h6(chordless) = prod_C eps_C = (-1)^{sum_C kappa_C} = -1.
#
# STRUCTURAL INPUTS (all machine-checked in Part 1):
#   (K1) each context is a commuting triple of real +-1-involutions with
#        T U M = eps_C I, eps = (+,+,+,+,+,-), prod eps_C = -1 (odd carry);
#   (K2) two distinct PM observables commute iff they share a context;
#        non-commuting pairs anticommute;
#   (K3) label arithmetic: the third observable of a context is the F_2^4 sum of
#        the other two;
#   (K4) block lemma: for rays r in C, r' in C' with shared observable t:
#        <r,r'> = 0 iff their t-eigenvalues differ; if equal, 2<r,r'>^2 = |r|^2|r'|^2
#        (|<u,u'>| = 1/sqrt2 for unit vectors -- the MUB block structure).
#        (Analytic reason for the nonzero half: the two non-shared generators
#        restricted to the shared t-eigenplane anticommute by (K2), and two
#        anticommuting involutions on a 2-plane are traceless there, so their
#        eigenbases are mutually unbiased.)
#
# PROOF (steps S1-S6; the check certifying each step is named in Part 2/3):
#   S1 (stabilizer factorization). Writing the context C_i on the generator pair
#      (t_{i-1}, t_i) [(K3): its third observable is s_{i mod 3} up to sign], the
#      ray projector is P_i = (I + c_{i-1} t_{i-1})(I + c_i t_i)/4, where c_i is
#      the common t_i-eigenvalue of r_i and r_{i+1} (common by (K4), since they
#      are non-orthogonal). Hence P_i = Q_{i-1} Q_i with Q_i = (I + c_i t_i)/2.
#      [check: 'S1 factorization' -- n * (I+c't')(I+ct) == 4 v v^T exactly]
#   S2 (telescope). prod_i P_i = Q_5 (Q_0 Q_1 Q_2 Q_3 Q_4 Q_5); by cyclicity of
#      the trace and Q_5^2 = Q_5: Tr(prod P_i) = Tr(Q_0 ... Q_5). [algebra;
#      certified numerically-exactly by the S6 chain check on every transversal]
#   S3 (kernel lemma). Expand prod_i (I + c_i t_i) by distributivity (order
#      preserved). A subset S of {t_0..t_5} contributes a nonzero trace only if
#      its label sum vanishes in F_2^4. Exactly FOUR subsets do:
#        {} , R_0 = {5,0,2,3}, R_1 = {0,1,3,4}, R_2 = {1,2,4,5}
#      (R_j: label(s_j) = t_{j-1}+t_j = t_{j+2}+t_{j+3} by (K3) applied to C_j
#      and C_{j+3}). No others: by (K2) the t's commute at hexagon distance 1 and
#      anticommute at distance 2,3, which forces the six labels to span all of
#      F_2^4 (e.g. t_2 in span(t_5,t_0,t_1) contradicts the symplectic pattern),
#      so the relation space has dimension 6-4 = 2 = <R_0, R_1> (R_2 = R_0+R_1).
#      [check: 'S3 kernel lemma' -- exhaustive over all 64 subsets, per hexagon]
#   S4 (context signs => master formula). Ordered products over the surviving
#      subsets: reordering costs (-1)^2 = +1 by (K2) (in R_0, t_5 hops over t_2
#      and t_3, both anticommuting), and then by (K1)
#        prod_{R_j} t = (t_{j-1} t_j)(t_{j+2} t_{j+3}) = (eps_j s_j)(eps_{j+3} s_j)
#                     = eps_j eps_{j+3} I .
#      Taking traces of the expansion of Tr prod_i Q_i:
#        Tr(Q_0...Q_5) = (1/16)(1 + D_0 + D_1 + D_2),
#        D_j := eps_j eps_{j+3} c_{j-1} c_j c_{j+2} c_{j+3},
#      and D_j = +1 iff the s_j-eigenvalues of r_j (= eps_j c_{j-1} c_j) and of
#      r_{j+3} (= eps_{j+3} c_{j+2} c_{j+3}) agree iff (K4) the diagonal is
#      present. [checks: 'S4 subset traces' (all 64 ordered subset products per
#      hexagon), 'S4 master formula' (all 64 sign vectors c per hexagon),
#      'diagonal indicator' (per transversal, eigenvalue form == graph form)]
#   S5 (parity). D_0 D_1 D_2 = prod_{i=0..5} eps_i (each c_i appears exactly
#      twice) = prod_C eps_C = -1. Hence 1 + sum_j D_j is +2 (one missing
#      diagonal) or -2 (three missing = chordless); the value +4 is excluded.
#      [check: per-transversal 'parity' + the (K1) product]
#   S6 (chain identity). Tr(P_0...P_5) = prod_i <r_i, r_{i+1}> (rank-1 chain),
#      so h6 = sign(1 + sum_j D_j): chordless => h6 = -1, else +1. The values
#      -+1/8 also reconfirm |<r_i,r_{i+1}>| = 1/sqrt2 (K4). The same expansion
#      over the 5-index window {j-1..j+3} (surviving subsets {} and R_j only)
#      gives (iii): Tr(P_j..P_{j+3}) = (1+D_j)/8, i.e. holonomy +1 through any
#      present diagonal. [checks: 'S6 chain+master on transversals' (all 768),
#      'S6 window kernel' + '4-cycle law' (all 768 x 3)]
#   QED.
#
# Relation to V54: Part E/G's scan tables are exactly the D-pattern census; the
# transversal parity theorem of V54 Part B specializes to (i) here (this file
# re-derives it for hexagons from (K1)+(K4) alone). Relation to V44: (K1)'s
# prod eps_C = -1 is the odd-carry instance; V44's theorem makes it equivalent
# to AvN unsolvability -- so the hexagon law is the AvN class made holonomy.
import sys, itertools
from fractions import Fraction
from math import gcd

OK = True
def check(name, cond):
    global OK
    print(("  PASS " if cond else "  FAIL ") + name)
    OK = OK and bool(cond)

# ---------- exact integer matrix helpers (no floats anywhere) ----------
def mm(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(m)) for j in range(p))
                 for i in range(n))
def madd(A, B):
    return tuple(tuple(A[i][j]+B[i][j] for j in range(len(A[0]))) for i in range(len(A)))
def smul(s, A):
    return tuple(tuple(s*A[i][j] for j in range(len(A[0]))) for i in range(len(A)))
def kron(A, B):
    n, m = len(A), len(B)
    return tuple(tuple(A[i][j]*B[k][l] for j in range(n) for l in range(m))
                 for i in range(n) for k in range(m))
def eye(n): return tuple(tuple(1 if i == j else 0 for j in range(n)) for i in range(n))
def tr(A): return sum(A[i][i] for i in range(len(A)))
def matvec(A, v): return tuple(sum(A[i][j]*v[j] for j in range(len(v))) for i in range(len(A)))
def outer(v): return tuple(tuple(a*b for b in v) for a in v)

I2, X2, Z2 = eye(2), ((0, 1), (1, 0)), ((1, 0), (0, -1))
def site(a, b):
    M = X2 if a else I2
    return mm(M, Z2) if b else M
def qform(v): return v[0]*v[1] + v[2]*v[3]
def W(v):
    q = qform(v)
    assert q % 2 == 0, "non-real PM label"      # all 9 PM labels have even q
    return smul(-1 if q % 4 == 2 else 1, kron(site(v[0], v[1]), site(v[2], v[3])))

# PM contexts, V44 PMC per-site layout (a1,b1,a2,b2); rows R1..R3, columns K1..K3.
PMC = [[(1,0,0,0),(0,0,1,0),(1,0,1,0)],   # R1: X1, X2, X1X2
       [(0,0,0,1),(0,1,0,0),(0,1,0,1)],   # R2: Z2, Z1, Z1Z2
       [(1,0,0,1),(0,1,1,0),(1,1,1,1)],   # R3: X1Z2, Z1X2, Y1Y2
       [(1,0,0,0),(0,0,0,1),(1,0,0,1)],   # K1: X1, Z2, X1Z2
       [(0,0,1,0),(0,1,0,0),(0,1,1,0)],   # K2: X2, Z1, Z1X2
       [(1,0,1,0),(0,1,0,1),(1,1,1,1)]]   # K3: X1X2, Z1Z2, Y1Y2
CNAME = ["R1", "R2", "R3", "K1", "K2", "K3"]
LABELS = sorted({t for C in PMC for t in C})
OPS = {t: W(t) for t in LABELS}
OBS2CTX = {t: [c for c in range(6) if t in PMC[c]] for t in LABELS}
I4 = eye(4)

def part1():
    print("== Part 1: exact configuration + structural inputs (K1)-(K4) + V44 carry ==")
    # (K1) contexts: real symmetric involutions, commuting, T U M = eps I
    ok = all(OPS[t] == tuple(zip(*OPS[t])) and mm(OPS[t], OPS[t]) == I4 for t in LABELS)
    check("all 9 PM operators are integer, symmetric, squares = I (exact)", ok)
    global EPS
    EPS = []
    ok = True
    for C in PMC:
        T, U, M = (OPS[t] for t in C)
        ok &= mm(T, U) == mm(U, T) and mm(T, M) == mm(M, T) and mm(U, M) == mm(M, U)
        P = mm(mm(T, U), M)
        e = P[0][0]
        ok &= P == smul(e, I4) and e in (1, -1)
        EPS.append(e)
    check(f"(K1) each context commutes and T U M = eps I; eps = {EPS} (R:+++ K:++-)",
          ok and EPS == [1, 1, 1, 1, 1, -1])
    # V44 carry bridge: eps_C from pure label arithmetic (Weyl cocycle), no matrices
    def beta(u, v): return u[1]*v[0] + u[3]*v[2]          # sum_s b_s a'_s
    def gamma(u, v):                                       # W(u)W(v)=i^gamma W(u^v)
        w = tuple((u[k]+v[k]) % 2 for k in range(4))
        return (qform(w) - qform(u) - qform(v) + 2*beta(u, v)) % 4
    ok = True; kappas = []
    for c, C in enumerate(PMC):
        u, v, w = C
        ok &= tuple((u[k]+v[k]) % 2 for k in range(4)) == w   # (K3) instance
        g = gamma(u, v)
        ok &= g % 2 == 0
        kappa = (g // 2) % 2
        kappas.append(kappa)
        ok &= (-1)**kappa == EPS[c]
        ok &= mm(OPS[u], OPS[v]) == smul((-1)**kappa, OPS[w])  # cocycle == matrices
    check(f"(K3)+V44 bridge: third label = F2-sum; eps_C = (-1)^kappa_C with kappa "
          f"the Weyl-cocycle carry, kappas = {kappas}", ok)
    check(f"ODD CARRY: sum kappa_C = {sum(kappas)} odd  <=>  prod eps_C = -1 "
          "(the V44/AvN class)", sum(kappas) % 2 == 1 and
          EPS[0]*EPS[1]*EPS[2]*EPS[3]*EPS[4]*EPS[5] == -1)
    # (K2) commute iff share a context; else anticommute
    ok = True
    for t, u in itertools.combinations(LABELS, 2):
        A, B = OPS[t], OPS[u]
        com = mm(A, B) == mm(B, A)
        acm = mm(A, B) == smul(-1, mm(B, A))
        share = bool(set(OBS2CTX[t]) & set(OBS2CTX[u]))
        ok &= (com != acm) and (com == share)
    check("(K2) two distinct PM observables commute iff they share a context; "
          "non-commuting pairs anticommute (all 36 pairs, exact)", ok)
    # the 24 rays: primitive integer joint eigenvectors
    global RAYS, EIG, NRM, DOT
    RAYS, EIG, NRM = [], [], []
    ok = True
    for c, C in enumerate(PMC):
        T, U, M = (OPS[t] for t in C)
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            P = mm(madd(I4, smul(a, T)), madd(I4, smul(b, U)))   # = 4 * projector
            col = next(j for j in range(4) if any(P[i][j] for i in range(4)))
            v = [P[i][col] for i in range(4)]
            g = 0
            for x in v: g = gcd(g, abs(x))
            v = tuple(x // g for x in v)
            m = EPS[c]*a*b
            ok &= matvec(T, v) == tuple(a*x for x in v)
            ok &= matvec(U, v) == tuple(b*x for x in v)
            ok &= matvec(M, v) == tuple(m*x for x in v)
            RAYS.append(v); EIG.append({C[0]: a, C[1]: b, C[2]: m})
            NRM.append(sum(x*x for x in v))
    check("24 exact primitive integer rays; joint eigenvalue triples a*b*m = eps_C", ok)
    from collections import Counter
    cnt = Counter(NRM)
    check(f"Peres census by primitive norm^2: {cnt[1]} x e_i, {cnt[2]} x (e_i+-e_j), "
          f"{cnt[4]} x (+-1,+-1,+-1,+-1)", cnt[1] == 4 and cnt[2] == 12 and cnt[4] == 8)
    DOT = [[sum(x*y for x, y in zip(RAYS[i], RAYS[j])) for j in range(24)]
           for i in range(24)]
    check("24 rays pairwise non-proportional (strict Cauchy-Schwarz, exact)",
          all(DOT[i][j]**2 < NRM[i]*NRM[j] for i in range(24) for j in range(i+1, 24)))
    # (K4) block lemma, both directions, exact
    ok = True
    npairs = 0
    for ci, cj in itertools.combinations(range(6), 2):
        sh = set(PMC[ci]) & set(PMC[cj])
        if not sh: continue
        ok &= len(sh) == 1
        t = next(iter(sh)); npairs += 1
        for a in range(4):
            for b in range(4):
                i, j = 4*ci + a, 4*cj + b
                if EIG[i][t] == EIG[j][t]:
                    ok &= DOT[i][j] != 0 and 2*DOT[i][j]**2 == NRM[i]*NRM[j]
                else:
                    ok &= DOT[i][j] == 0
    check(f"(K4) block lemma on all {npairs} sharing context pairs x 16 ray pairs: "
          "orthogonal <=> shared eigenvalues differ; else 2<r,r'>^2 = |r|^2|r'|^2 "
          "(MUB blocks), exact", ok and npairs == 9)

def hex_structure(H):
    """edge-shared observables t[0..5], diagonal-shared s[0..2] of labeled hexagon H."""
    t = [next(iter(set(PMC[H[i]]) & set(PMC[H[(i+1) % 6]]))) for i in range(6)]
    s = [next(iter(set(PMC[H[j]]) & set(PMC[H[j+3]]))) for j in range(3)]
    return t, s

RSETS = [frozenset({5, 0, 2, 3}), frozenset({0, 1, 3, 4}), frozenset({1, 2, 4, 5})]

def part2():
    print("== Part 2: per-hexagon proof steps S1, S3, S4 (12 labeled hexagons) ==")
    global HEXES
    HEXES = [[0, cp[0], rp[0], cp[1], rp[1], cp[2]]
             for rp in itertools.permutations([1, 2])
             for cp in itertools.permutations([3, 4, 5])]
    check(f"{len(HEXES)} labeled context hexagons (root R1, alternating), "
          "= 6 undirected 6-cycles of K_{3,3} x 2 directions", len(HEXES) == 12)
    ok_str = ok_pat = ok_ker = ok_tra = ok_mas = ok_fac = ok_win = True
    for H in HEXES:
        t, s = hex_structure(H)
        # hexagon structure: 6 + 3 = 9 distinct observables; context = {t_{i-1},t_i,s_i%3}
        ok_str &= len(set(t) | set(s)) == 9
        for i in range(6):
            ok_str &= set(PMC[H[i]]) == {t[(i-1) % 6], t[i], s[i % 3]}
        # (K2) pattern on the t's: distance 1 commute, distance 2,3 anticommute
        for i, j in itertools.combinations(range(6), 2):
            dist = min((j-i) % 6, (i-j) % 6)
            A, B = OPS[t[i]], OPS[t[j]]
            if dist == 1: ok_pat &= mm(A, B) == mm(B, A)
            else:         ok_pat &= mm(A, B) == smul(-1, mm(B, A))
        # S3 kernel lemma: subsets of {t_0..t_5} with zero F2^4 label sum
        zero = []
        for r in range(7):
            for S in itertools.combinations(range(6), r):
                acc = (0, 0, 0, 0)
                for i in S:
                    acc = tuple((acc[k] + t[i][k]) % 2 for k in range(4))
                if acc == (0, 0, 0, 0): zero.append(frozenset(S))
        ok_ker &= sorted(zero, key=sorted) == sorted([frozenset()] + RSETS, key=sorted)
        # S4 ordered subset traces: 0 except {} -> 4 and R_j -> 4 eps_j eps_{j+3}
        for r in range(7):
            for S in itertools.combinations(range(6), r):
                M = I4
                for i in S: M = mm(M, OPS[t[i]])
                fs = frozenset(S)
                if fs == frozenset(): ok_tra &= tr(M) == 4
                elif fs in RSETS:
                    j = RSETS.index(fs)
                    ok_tra &= M == smul(EPS[H[j]]*EPS[H[j+3]], I4)
                else: ok_tra &= tr(M) == 0
        # S4 master formula, belt-and-braces: all 64 sign vectors c
        for c in itertools.product((1, -1), repeat=6):
            M = I4
            for i in range(6): M = mm(M, madd(I4, smul(c[i], OPS[t[i]])))
            D = [EPS[H[j]]*EPS[H[j+3]]*c[(j-1) % 6]*c[j]*c[(j+2) % 6]*c[(j+3) % 6]
                 for j in range(3)]
            ok_mas &= tr(M) == 4*(1 + D[0] + D[1] + D[2])
        # S1 stabilizer factorization: n*(I+c't_{i-1})(I+c t_i) == 4 v v^T
        for i in range(6):
            for ca, cb in itertools.product((1, -1), repeat=2):
                ks = [4*H[i]+k for k in range(4)
                      if EIG[4*H[i]+k][t[(i-1) % 6]] == ca and EIG[4*H[i]+k][t[i]] == cb]
                ok_fac &= len(ks) == 1
                k = ks[0]
                L = mm(madd(I4, smul(ca, OPS[t[(i-1) % 6]])), madd(I4, smul(cb, OPS[t[i]])))
                ok_fac &= smul(NRM[k], L) == smul(4, outer(RAYS[k]))
        # S6 window kernel lemma (for the 4-cycle law): subsets of the 5-index
        # window {j-1..j+3} (window order) with zero label sum: {} and R_j only;
        # window-ordered traces 0 except {} -> 4, R_j -> 4 eps_j eps_{j+3}
        for j in range(3):
            win = [(j-1) % 6, j, j+1, j+2, j+3]
            for r in range(6):
                for Sw in itertools.combinations(range(5), r):
                    S = [win[x] for x in Sw]
                    acc = (0, 0, 0, 0)
                    M = I4
                    for i in S:
                        acc = tuple((acc[k] + t[i][k]) % 2 for k in range(4))
                        M = mm(M, OPS[t[i]])
                    if frozenset(S) == frozenset(): ok_win &= tr(M) == 4
                    elif frozenset(S) == RSETS[j]:
                        ok_win &= M == smul(EPS[H[j]]*EPS[H[j+3]], I4)
                    else:
                        ok_win &= (acc != (0, 0, 0, 0)) and tr(M) == 0
    check("hexagon structure: 6 edge + 3 diagonal shared observables = all 9; "
          "context at position i = {t_{i-1}, t_i, s_{i mod 3}}", ok_str)
    check("(K2) on hexagon edges: t's commute at distance 1, anticommute at "
          "distance 2 and 3 (exact, all 12 hexagons)", ok_pat)
    check("S3 KERNEL LEMMA: zero-label-sum subsets of {t_0..t_5} are exactly "
          "{}, R_0={5,0,2,3}, R_1={0,1,3,4}, R_2={1,2,4,5} (64 subsets x 12)", ok_ker)
    check("S4 SUBSET TRACES: ordered products give Tr = 0 off-kernel; {} -> 4; "
          "R_j -> 4 eps_j eps_{j+3} exactly", ok_tra)
    check("S4 MASTER FORMULA: Tr prod_i (I + c_i t_i) = 4(1 + D_0 + D_1 + D_2) "
          "for ALL 64 sign vectors c, all 12 hexagons (exact)", ok_mas)
    check("S1 FACTORIZATION: for every context position and sign pair, the unique "
          "ray with those (t_{i-1}, t_i)-eigenvalues satisfies "
          "n (I + c't')(I + c t) = 4 v v^T exactly", ok_fac)
    check("S6 WINDOW KERNEL (4-cycle law input): over each 5-index window only "
          "{} and R_j survive, with the same traces", ok_win)

def part3():
    print("== Part 3: the theorem on its full quantifier range (exhaustive, exact) ==")
    n_trans = n_chordless = n_onemiss = 0
    ok_bij = ok_diag = ok_par = ok_law = ok_chain = ok_c4 = True
    chordless_keys = set()
    for H in HEXES:
        t, s = hex_structure(H)
        cvecs = set()
        n_hex = 0
        for T in itertools.product(range(4), repeat=6):
            r = [4*H[i] + T[i] for i in range(6)]
            if any(DOT[r[i]][r[(i+1) % 6]] == 0 for i in range(6)): continue
            n_hex += 1
            # shared-sign vector c (block lemma instance: equal shared eigenvalues)
            c = []
            for i in range(6):
                ci = EIG[r[i]][t[i]]
                ok_bij &= EIG[r[(i+1) % 6]][t[i]] == ci
                c.append(ci)
            cvecs.add(tuple(c))
            # diagonal indicators: eigenvalue form == graph form
            D = []
            for j in range(3):
                Dj = EPS[H[j]]*EPS[H[j+3]]*c[(j-1) % 6]*c[j]*c[(j+2) % 6]*c[(j+3) % 6]
                ok_diag &= Dj == (1 if DOT[r[j]][r[j+3]] != 0 else -1)
                D.append(Dj)
            ok_par &= D[0]*D[1]*D[2] == -1               # (i) parity
            # h6 and the law
            hprod = 1
            for i in range(6): hprod *= DOT[r[i]][r[(i+1) % 6]]
            h6 = 1 if hprod > 0 else -1
            ok_law &= h6 == (1 if 1 + sum(D) > 0 else -1)
            if sum(D) == -3:
                n_chordless += 1
                ok_law &= h6 == -1
                chordless_keys.add(frozenset(r))
            else:
                n_onemiss += 1
                ok_law &= sum(D) == 1 and h6 == 1
            # S2+S6 chain + master formula, exact rational, this transversal
            M = outer(RAYS[r[0]])
            for i in range(1, 6): M = mm(M, outer(RAYS[r[i]]))
            trM = tr(M)
            ok_chain &= trM == hprod                      # rank-1 chain identity
            nprod = 1
            for i in range(6): nprod *= NRM[r[i]]
            ok_chain &= Fraction(trM, nprod) == Fraction(1 + sum(D), 16)
            # (iii) 4-cycle law through each diagonal
            for j in range(3):
                M4 = outer(RAYS[r[j]])
                for i in (j+1, j+2, j+3): M4 = mm(M4, outer(RAYS[r[i]]))
                n4 = NRM[r[j]]*NRM[r[j+1]]*NRM[r[j+2]]*NRM[r[j+3]]
                ok_c4 &= Fraction(tr(M4), n4) == Fraction(1 + D[j], 8)
                if D[j] == 1:
                    ch = (DOT[r[j]][r[j+1]]*DOT[r[j+1]][r[j+2]]
                          * DOT[r[j+2]][r[j+3]]*DOT[r[j+3]][r[j]])
                    ok_c4 &= ch > 0                       # holonomy +1
        ok_bij &= n_hex == 64 and len(cvecs) == 64
        n_trans += n_hex
    check(f"transversal parametrization: every labeled hexagon has exactly 64 "
          f"transversals, bijective with c in {{+-1}}^6 (total {n_trans})",
          ok_bij and n_trans == 768)
    check("diagonal indicator: eigenvalue form D_j == graph form (present/missing), "
          "every transversal", ok_diag)
    check("(i) PARITY: D_0 D_1 D_2 = -1 on every transversal (odd missing count)",
          ok_par)
    check("S2+S6 CHAIN + MASTER: Tr(P_0...P_5) == prod <r_i,r_{i+1}> == "
          "(1 + sum D_j)/16 exactly (Fractions) on all 768 transversals", ok_chain)
    check(f"(ii) HEXAGON HOLONOMY LAW: h6 = -1 on ALL {n_chordless} chordless "
          f"transversals; h6 = +1 on ALL {n_onemiss} one-missing transversals",
          ok_law and n_chordless == 192 and n_onemiss == 576)
    check(f"counts: 16 chordless per labeled hexagon; 192 labeled = "
          f"{len(chordless_keys)} undirected x 2 directions",
          n_chordless == 192 and len(chordless_keys) == 96)
    check("(iii) 4-CYCLE LAW: Tr(P_j..P_{j+3}) == (1 + D_j)/8 exactly; every "
          "4-cycle through a present diagonal carries holonomy +1 (768 x 3)", ok_c4)

if __name__ == "__main__":
    part1(); part2(); part3()
    print("V59 " + ("PASS" if OK else "FAIL"))
    sys.exit(0 if OK else 1)
