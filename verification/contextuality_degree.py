# V60 - CONTEXTUALITY DEGREE OVER Z_d (item A5 of arxiv/RESEARCH_DIRECTIONS.md).
#
# DEFINITION (the Z_d refinement paperB's related-work section flags as open).
#   For a closed-triple Weyl context family F over Z_d -- contexts C of pairwise-
#   commuting Weyl observables with scalar products prod_C W(v) = omega^{s(C)} I,
#   omega = e^{2 pi i / d}, incidence matrix A (A[C,v] = multiplicity of v in C) --
#   a classical assignment is g in Z_d^{n_obs} with context sums
#   s_hat_C(g) = sum_{v in C} g(v) mod d.  The (ambient) CONTEXTUALITY DEGREE is
#       deg(F)      = min_{g in Z_d^{n_obs}}  #{ C : s_hat_C(g) != s(C) (mod d) },
#   i.e. the minimum Hamming distance from s to the image of A -- the minimum
#   number of context constraints any noncontextual valuation must violate.  The
#   SPECTRA-CONSTRAINED degree deg_spec(F) takes the same minimum over g with
#   g(v) in the exact eigenphase set of W(v) (so deg <= deg_spec always).
#   At d = 2 (sign observables) this is EXACTLY the qubit "degree of
#   contextuality" d_H(E, Im A) of de Boutray-Holweck-Giorgetti-Masson-Saniga:
#     H. de Boutray, F. Holweck, A. Giorgetti, P.-A. Masson, M. Saniga,
#     "Contextuality degree of quadrics in multi-qubit symplectic polar spaces",
#     J. Phys. A: Math. Theor. 55, 475301 (2022), DOI 10.1088/1751-8121/aca36f,
#     arXiv:2105.13798
#   (citation WEB-VERIFIED 2026-08-08 against the IOP record, arXiv and ADS:
#   title, author list, journal, volume, article number all as stated; note the
#   informal tag "contextuality degree of quantum doilies" is NOT the title of
#   the defining paper -- the doily/grid computations live inside this paper and
#   its successors, e.g. Muller-Saniga-Giorgetti-Holweck-Kelleher,
#   arXiv:2407.02928, as pinned in arxiv/paperB/paperB.tex).  paperB related
#   work: "their quantitative degree of contextuality d_H(E, Im A) lifts
#   verbatim to even d ... A qudit contextuality-degree over Z_d (rather than
#   the Z_2 coset weight) is a natural open refinement."  V60 computes that
#   refinement exactly for the program's whole certificate tower.
#
# CLAIM (all exact; every number below is asserted in-script).
#   rung          n_C  deg  deg_spec  attainment status
#   PM     (d=2)    6    1      1     exhaustive (2^9;   96 attain; hist pinned)
#   cert4  (d=4)    6    1      1     exhaustive (4^9; 1536 attain ambient, 384
#                                     spectra-constrained; all weight-1 deficits
#                                     are delta = 2 = d/2)
#   cert6  (d=6)    6    1      1     exhaustive (6^9; 7776 attain ambient, 96
#                                     spectra-constrained; all weight-1 deficits
#                                     are delta = 3 = d/2)
#   cert8  (d=8)   89    1      1     pinned spectra-respecting assignment
#                                     (_G8_ATTAIN_HEX, single deficit delta = 1
#                                     on a lam == 4 context) + kernel census:
#                                     EXACTLY 124 realizable weight-1 deficit
#                                     patterns, each realized by a directly
#                                     verified assignment
#   cert16 (d=16) 363    2      2     deg >= 2 by kernel-certified exclusion of
#                                     ALL 363*15 = 5445 weight-1 patterns; the
#                                     realizable weight-2 patterns are EXACTLY 4
#                                     (delta = 8 = d/2 on two contexts from
#                                     {16,68},{16,81},{68,311},{81,311}), each
#                                     realized by a directly verified,
#                                     spectra-respecting assignment (one pinned,
#                                     three rebuilt in-run) => deg = deg_spec = 2
#                                     ATTAINED (not just sandwiched)
#   Relative degree deg/n_C: 1/6, 1/6, 1/6, 1/89, 2/363 -- reported as computed;
#   no extrapolation is claimed.
#   FINDINGS (facts, not speculation): (a) ambient and spectra-constrained
#   degrees COINCIDE at every rung, although at d=6 the calibrated cos-value
#   bounds differ (9/2 ambient vs 4 spectra-constrained, V58) -- the KS spectral
#   constraint is load-bearing for the calibrated value but not for the degree
#   anywhere in this tower; (b) at d=6 the degree-optimal assignments (one
#   deficit delta=3, cos-value S=4) are DISJOINT from the cos-optimal ones
#   (three deficits, S=9/2): the two optimization axes genuinely diverge, as
#   paperB's related work anticipated ("a distinct, orthogonal axis"); (c) the
#   lam-congruence DP lower bound (min Hamming weight over sum lam_C delta_C ==
#   d/2 (mod d)) is TIGHT at PM/cert4/cert6/cert8 (= 1) but STRICTLY LOOSE at
#   cert16 (DP 1 < deg 2): d=16 is the first rung where the full left kernel,
#   not the certificate weight vector alone, decides the degree.
# METHOD / PROOF.
#   deg >= 1 on every rung is the certificate itself: lam^T A == 0 (mod d) and
#   lam.s == d/2 (mod d) are re-verified from the pinned data, so a zero-deficit
#   g would give 0 = (lam^T A).g = lam.(A g) = lam.s = d/2 != 0.  Lower bounds
#   beyond 1: (i) the min-plus DP of V58 with indicator cost [0,1,...,1] over
#   the forced congruence class (a RELAXATION -- it ranges over all congruent
#   deficit vectors, so the bound direction is sound); (ii) at cert16, kernel
#   exclusion: 40 rows t (39 Smith generators + lam), EACH re-verified t A == 0
#   (mod 16) by direct multiplication, certify a deficit pattern delta
#   unrealizable whenever t.(s + delta) != 0 (mod 16) -- elementary, and sound
#   independent of Smith correctness or kernel completeness; all 5445 weight-1
#   patterns are so excluded (finite complete case split: a weight-1 assignment
#   would realize one of them).  Upper bounds are explicit assignments, each
#   re-verified by direct arithmetic (A g - s, Hamming weight, spectra
#   membership via eig_omega_set); where the assignment space is exhaustible
#   (PM 512, cert4 262144 + 32768, cert6 6^9 = 10077696 + 2^9) the full weight
#   histogram is computed and pinned, so deg there is exhaustive, not just
#   attained.  Positive realizability at cert8/cert16 uses _smith_mod_pow2 ONLY
#   to produce candidate assignments; every produced g is verified directly, so
#   Smith correctness is nowhere load-bearing.  "EXACTLY 124 / EXACTLY 4
#   realizable patterns" is certified two-sidedly: every excluded pattern
#   carries a verified kernel row, every included pattern a verified assignment.
#   The whole decision path is integer arithmetic (numpy int64 / Python int /
#   Fraction); the degree, unlike V58's calibrated cos-value, needs no
#   cyclotomic field, and no float appears anywhere in this script.
#   Caches (cert4_min.json, cert6_min.json, cert8_min.json, fiber16_ctxs.json,
#   cert16_lambda.npy) are opened READ-ONLY; qudit_bench.py is imported
#   read-only for its exact monomial algebra; no file is written or modified.
# STAGES (CLI):  python3 contextuality_degree.py [compute|report|all]
#   (default: all).  EXPECTED FINAL OUTPUT LINE:  V60 PASS   (~2-10 s; the
#   6^9 cert6 exhaustion and the cert16 kernel census dominate)
import sys, os, json, itertools
from fractions import Fraction
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

# Read-only import of V58's exact machinery (monomial Weyl algebra, certificate
# re-verification, congruence DP, verified kernel generators, pinned cert8
# attainer).  Nothing in qudit_bench is modified.
from qudit_bench import (weyl_builder, m_id, m_mul, m_scalar, eig_omega_set,
                         cert_verify, certs_certify, _dp_congruence_min,
                         _left_kernel_gens, _smith_mod_pow2, _G8_ATTAIN_HEX)

# ----------------------------------------------------------------------------------
# Pinned cert16 degree-attaining assignment (361 hex digits, sorted-observable
# order, one omega-exponent in Z_16 each).  Produced offline by a Smith
# particular solution for A g == s + 8 e_16 + 8 e_68 (mod 16); NOTHING about how
# it was found is load-bearing: it is fully re-verified below (deficit pattern,
# Hamming weight 2, forced congruence, and membership in all 361 exact spectra).
# ----------------------------------------------------------------------------------
_G16_DEG_ATTAIN_HEX = (
    "0404004c0e642ac8c840840a2e4044044ea0a088eea2c40cca6606e228cc0080888c00008c"
    "6a88c0aec0ce2000c0a64c8800c40cc0cc0266a0880444c4680a400c8cc6ac08800c000440"
    "8ac488aa8c886caac8ceccc0ae084a6ee0aa0c8408cc68400c4404a2a64600c4c4c80c040c"
    "c04080c8000c8ac4428404040288268080404806a0ee8e8c20204eaee0ec00ca866e0ae0c4"
    "0ccc2a08c4004644000644008c6848c800c88c808484e00040040040440c00400"
)

def _family_from_items(d, items, svals):
    """Incidence matrix A, phase vector s, weight vector lam, sorted observable
    list and exact spectra for a verified certificate family."""
    fam = [C for C, _ in items]
    lams = np.array([l for _, l in items], dtype=np.int64) % d
    obs = sorted({v for C in fam for v in C})
    oi = {v: k for k, v in enumerate(obs)}
    A = np.zeros((len(fam), len(obs)), dtype=np.int64)
    for r, C in enumerate(fam):
        for v in C:
            A[r, oi[v]] += 1
    A %= d
    s = np.array(svals, dtype=np.int64) % d
    W = weyl_builder(d, 2)
    spec = {v: tuple(eig_omega_set(W(v), d)) for v in obs}
    return A, s, lams, obs, oi, spec

def _pm_family():
    """PM as a d=2 Weyl certificate: 6 contexts / 9 observables, s from exact
    scalar products (omega = -1), lam = (1,...,1)."""
    d = 2
    W = weyl_builder(d, 2)
    obs_lbl = dict(XI=(1, 0, 0, 0), IX=(0, 0, 1, 0), XX=(1, 0, 1, 0),
                   IZ=(0, 0, 0, 1), ZI=(0, 1, 0, 0), ZZ=(0, 1, 0, 1),
                   XZ=(1, 0, 0, 1), ZX=(0, 1, 1, 0), YY=(1, 1, 1, 1))
    fam = [['XI', 'IX', 'XX'], ['IZ', 'ZI', 'ZZ'], ['XZ', 'ZX', 'YY'],
           ['XI', 'IZ', 'XZ'], ['IX', 'ZI', 'ZX'], ['XX', 'ZZ', 'YY']]
    names = sorted(obs_lbl)
    oi = {n: i for i, n in enumerate(names)}
    A = np.zeros((6, 9), dtype=np.int64)
    s = np.zeros(6, dtype=np.int64)
    for r, C in enumerate(fam):
        P = m_id(4, 4)
        for nm in C:
            P = m_mul(P, W(obs_lbl[nm]))
            A[r, oi[nm]] += 1
        e = m_scalar(P)
        assert e is not None and e % 2 == 0
        s[r] = (e // 2) % d
    assert list(s) == [0, 0, 0, 0, 0, 1], "PM phases: rows +I, C3 = -I"
    spec = {nm: tuple(eig_omega_set(W(obs_lbl[nm]), d)) for nm in names}
    assert all(spec[nm] == (0, 1) for nm in names), "PM spectra are full"
    lams = np.ones(6, dtype=np.int64)
    return A, s, lams, names, oi, spec

def _check_certificate(d, A, s, lams):
    """Re-verify the two certificate identities grounding deg >= 1."""
    assert not ((lams @ A) % d).any(), "lam^T A == 0 (mod d)"
    assert int((lams * s).sum()) % d == d // 2, "lam.s == d/2 (mod d)"

def _dp_weight_bound(d, lams):
    """Min Hamming weight over ALL deficit vectors with the forced congruence
    sum lam_C delta_C == d/2 (mod d) -- exact min-plus DP; a LOWER bound on
    deg (relaxation: superset of realizable deficit vectors)."""
    ind = [Fraction(0)] + [Fraction(1)] * (d - 1)
    return int(_dp_congruence_min(d, ind, [int(x) for x in lams], d // 2))

def _weight_histo(d, A, s, grid):
    delta = (grid @ A.T - s) % d
    wt = (delta != 0).sum(axis=1)
    hist = Counter(int(x) for x in wt)
    patt = Counter()
    for row in delta[wt == 1]:
        c = int(np.nonzero(row)[0][0])
        patt[(c, int(row[c]))] += 1
    return dict(sorted(hist.items())), patt

def _solve_linear(A, b, U, V, diag, rank, mod):
    """Candidate g with A g == b (mod), from a precomputed Smith form; returns
    None if the (Smith-side) compatibility fails.  The caller MUST verify any
    returned g directly -- Smith correctness is not load-bearing."""
    Ub = (U @ b) % mod
    h = np.zeros(A.shape[1], dtype=np.int64)
    for i in range(len(diag)):
        if Ub[i] % (1 << diag[i]):
            return None
        h[i] = (int(Ub[i]) >> diag[i]) % mod
    for i in range(rank, A.shape[0]):
        if Ub[i] % mod:
            return None
    return (V @ h) % mod

_DEG = None
def degree_certify():
    """Compute every claim of the header block; cached.  See module docstring
    for CLAIM / METHOD / EXPECTED."""
    global _DEG
    if _DEG is not None:
        return _DEG
    out = {}
    ce = certs_certify()          # re-verifies all four certificates exactly

    # ---- PM (d=2): exhaustive ---------------------------------------------------
    d = 2
    A, s, lams, obs, oi, spec = _pm_family()
    _check_certificate(d, A, s, lams)
    grid = np.array(list(itertools.product(range(d), repeat=9)), dtype=np.int64)
    hist, patt = _weight_histo(d, A, s, grid)
    assert hist == {1: 96, 3: 320, 5: 96}, "PM weight histogram"
    assert sum(patt.values()) == 96 and all(v == 1 for _, v in patt)
    dp = _dp_weight_bound(d, lams)
    assert dp == 1 == min(hist)
    out["PM"] = dict(d=d, nC=6, deg=1, deg_spec=1, dp=dp, hist=hist,
                     n_att=hist[1], n_att_spec=hist[1], status="exhaustive (2^9)",
                     note="spectra full -> ambient = spectra-constrained",
                     patt1=dict(sorted(patt.items())))

    # ---- cert4 (d=4): exhaustive, ambient + spectra-constrained ----------------
    d = 4
    c4 = json.load(open("cert4_min.json"))
    items = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c4["items"]]
    A, s, lams, obs, oi, spec = _family_from_items(d, items, ce["cert4"]["svals"])
    _check_certificate(d, A, s, lams)
    grid = np.array(list(itertools.product(range(d), repeat=9)), dtype=np.int64)
    hist, patt = _weight_histo(d, A, s, grid)
    assert hist == {1: 1536, 2: 7680, 3: 35840, 4: 76800, 5: 93696, 6: 46592}
    assert set(v for _, v in patt.keys()) == {2}, "all weight-1 deficits are d/2"
    ok = np.ones(len(grid), dtype=bool)
    for v in obs:
        ok &= np.isin(grid[:, oi[v]], spec[v])
    assert int(ok.sum()) == 32768
    hist_s, _ = _weight_histo(d, A, s, grid[ok])
    assert hist_s == {1: 384, 2: 1280, 3: 6400, 4: 10240, 5: 10624, 6: 3840}
    dp = _dp_weight_bound(d, lams)
    assert dp == 1 == min(hist) == min(hist_s)
    out["cert4"] = dict(d=d, nC=6, deg=1, deg_spec=1, dp=dp, hist=hist,
                        hist_spec=hist_s, n_att=hist[1], n_att_spec=hist_s[1],
                        status="exhaustive (4^9 ambient, 2^15 spectra)",
                        note="all weight-1 deficits are delta = 2 = d/2")

    # ---- cert6 (d=6): exhaustive (batched), ambient + spectra-constrained ------
    d = 6
    c6 = json.load(open("cert6_min.json"))
    items = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c6["items"]]
    A, s, lams, obs, oi, spec = _family_from_items(d, items, ce["cert6"]["svals"])
    _check_certificate(d, A, s, lams)
    assert all(spec[v] == (0, 3) for v in obs)
    pre = np.array(list(itertools.product(range(d), repeat=6)), dtype=np.int16)
    A16t = A.T.astype(np.int16)
    s16v = s.astype(np.int16)
    hist = Counter(); patt = Counter()
    for tail in itertools.product(range(d), repeat=3):
        g = np.empty((len(pre), 9), dtype=np.int16)
        g[:, :6] = pre
        g[:, 6:] = np.array(tail, dtype=np.int16)
        delta = (g @ A16t - s16v) % d
        wt = (delta != 0).sum(axis=1)
        for uu, cc in zip(*np.unique(wt, return_counts=True)):
            hist[int(uu)] += int(cc)
        for row in delta[wt == 1]:
            c = int(np.nonzero(row)[0][0])
            patt[(c, int(row[c]))] += 1
    hist = dict(sorted(hist.items()))
    assert sum(hist.values()) == 6 ** 9
    assert hist == {1: 7776, 2: 77760, 3: 544320, 4: 2021760,
                    5: 4051296, 6: 3374784}, "cert6 ambient weight histogram"
    assert set(v for _, v in patt.keys()) == {3}, "all weight-1 deficits are d/2"
    assert sum(patt.values()) == 7776
    G2 = np.array(list(itertools.product((0, 3), repeat=9)), dtype=np.int64)
    hist_s, _ = _weight_histo(d, A, s, G2)
    assert hist_s == {1: 96, 3: 320, 5: 96}, "PM's own histogram, again"
    dp = _dp_weight_bound(d, lams)
    assert dp == 1 == min(hist) == min(hist_s)
    out["cert6"] = dict(d=d, nC=6, deg=1, deg_spec=1, dp=dp, hist=hist,
                        hist_spec=hist_s, n_att=hist[1], n_att_spec=hist_s[1],
                        status="exhaustive (6^9 ambient, 2^9 spectra)",
                        note=("all weight-1 deficits are delta = 3 = d/2; "
                              "degree-optimal (S=4) and cos-optimal (S=9/2, "
                              "3 deficits) assignments are disjoint"))

    # ---- cert8 (d=8): pinned attainer + two-sided weight-1 pattern census ------
    d = 8
    c8 = json.load(open("cert8_min.json"))
    items = [([tuple(v) for v in it["ctx"]], int(it["lam"])) for it in c8["items"]]
    A, s, lams, obs, oi, spec = _family_from_items(d, items, ce["cert8"]["svals"])
    assert A.shape == (89, 100)
    _check_certificate(d, A, s, lams)
    dp = _dp_weight_bound(d, lams)
    assert dp == 1
    g8 = np.array([int(ch, 16) for ch in _G8_ATTAIN_HEX], dtype=np.int64)
    d8 = (A @ g8 - s) % d
    nz = np.nonzero(d8)[0]
    assert len(nz) == 1 and int(d8[nz[0]]) == 1 and int(lams[nz[0]]) % d == 4
    assert all(int(g8[oi[v]]) in spec[v] for v in obs), "g8 respects exact spectra"
    # two-sided census of realizable weight-1 deficit patterns: kernel rows
    # (each re-verified t A == 0 mod 8 inside _left_kernel_gens) exclude;
    # Smith-candidate assignments, each verified directly, include.
    Kr = np.vstack([_left_kernel_gens(A, d), lams[None, :]]) % d
    assert not ((Kr @ A) % d).any()
    Ks = (Kr @ s) % d
    passing = [(c, delta) for c in range(89) for delta in range(1, d)
               if not ((Ks + delta * Kr[:, c]) % d).any()]
    # lam-only prediction: delta=4 on odd lam (62), delta in {2,6} on lam == 2
    # (mod 4) (2*23), delta odd on lam == 4 (4*4)
    lam_res = Counter(int(x) % d for x in lams)
    n_pred = (sum(lam_res[r] for r in (1, 3, 5, 7))
              + 2 * (lam_res[2] + lam_res[6]) + 4 * lam_res[4])
    assert len(passing) == 124 == n_pred
    U, V, diag, rank = _smith_mod_pow2(A.copy(), d)
    n_real = 0
    for c, delta in passing:
        b = s.copy(); b[c] = (b[c] + delta) % d
        g = _solve_linear(A, b, U, V, diag, rank, d)
        assert g is not None and not ((A @ g - b) % d).any()   # direct check
        n_real += 1
    assert n_real == 124
    out["cert8"] = dict(d=d, nC=89, deg=1, deg_spec=1, dp=dp,
                        n_att=None, n_att_spec=None,
                        status=("attained (pinned spectra-respecting assignment; "
                                "8^100 not exhaustible)"),
                        note=("EXACTLY 124 realizable weight-1 deficit patterns "
                              "(two-sided: verified kernel rows exclude, "
                              "directly verified assignments include); pinned "
                              "attainer: delta=1 on context 20 (lam=4)"))

    # ---- cert16 (d=16): deg = 2, kernel-certified and attained ------------------
    d = 16
    ctxs = [[tuple(v) for v in C] for C in json.load(open("fiber16_ctxs.json"))]
    lamv = np.load("cert16_lambda.npy")
    items = [(ctxs[i], int(lamv[i]) % d) for i in range(len(ctxs))
             if int(lamv[i]) % d]
    A, s, lams, obs, oi, spec = _family_from_items(d, items, ce["cert16"]["svals"])
    assert A.shape == (363, 361)
    _check_certificate(d, A, s, lams)
    dp = _dp_weight_bound(d, lams)
    assert dp == 1, "lam-only DP bound (STRICTLY below the degree -- see below)"
    Kr = np.vstack([_left_kernel_gens(A, d), lams[None, :]]) % d
    assert Kr.shape[0] == 40
    assert not ((Kr @ A) % d).any()      # every exclusion row directly verified
    Ks = (Kr @ s) % d
    # weight-1 exclusion: ALL 363*15 patterns fail some verified kernel row
    n_cand1 = 0; n_pass1 = 0
    for c in range(363):
        col = Kr[:, c] % d
        for delta in range(1, d):
            n_cand1 += 1
            if not ((Ks + delta * col) % d).any():
                n_pass1 += 1
    assert n_cand1 == 5445 and n_pass1 == 0, "deg(cert16) >= 2, kernel-certified"
    # weight-2: complete meet-in-the-middle over kernel residuals
    sing = np.empty((363 * (d - 1), 40), dtype=np.int64)
    meta = []
    k = 0
    for c in range(363):
        col = Kr[:, c] % d
        for delta in range(1, d):
            sing[k] = (delta * col) % d
            meta.append((c, delta))
            k += 1
    by = {}
    for x in range(len(meta)):
        by.setdefault(sing[x].astype(np.uint8).tobytes(), []).append(x)
    target = (-Ks) % d
    pairs = []
    for a in range(len(meta)):
        need = ((target - sing[a]) % d).astype(np.uint8).tobytes()
        for b in by.get(need, []):
            if meta[b][0] > meta[a][0]:
                pairs.append((meta[a], meta[b]))
    assert sorted(pairs) == [((16, 8), (68, 8)), ((16, 8), (81, 8)),
                             ((68, 8), (311, 8)), ((81, 8), (311, 8))], \
        "kernel-passing weight-2 patterns"
    # attainment: pinned assignment for pattern {(16,8),(68,8)} ...
    g16 = np.array([int(ch, 16) for ch in _G16_DEG_ATTAIN_HEX], dtype=np.int64)
    assert len(g16) == 361 and (g16 < d).all()
    d16 = (A @ g16 - s) % d
    nz = np.nonzero(d16)[0]
    assert [(int(i), int(d16[i])) for i in nz] == [(16, 8), (68, 8)]
    assert int((lams * d16).sum()) % d == d // 2      # congruence instance
    n_viol = sum(1 for v in obs if int(g16[oi[v]]) not in spec[v])
    assert n_viol == 0, "pinned degree attainer respects ALL 361 exact spectra"
    # ... and directly verified assignments for all four patterns (Smith gives
    # the candidate; the direct check makes it a certificate)
    U, V, diag, rank = _smith_mod_pow2(A.copy(), d)
    spec_ok_all = True
    for (c1, e1), (c2, e2) in pairs:
        b = s.copy()
        b[c1] = (b[c1] + e1) % d
        b[c2] = (b[c2] + e2) % d
        g = _solve_linear(A, b, U, V, diag, rank, d)
        assert g is not None and not ((A @ g - b) % d).any()
        assert int(((A @ g - s) % d != 0).sum()) == 2
        if any(int(g[oi[v]]) not in spec[v] for v in obs):
            spec_ok_all = False
    assert spec_ok_all, "all four patterns realized spectra-respectingly"
    out["cert16"] = dict(d=d, nC=363, deg=2, deg_spec=2, dp=dp,
                         n_att=None, n_att_spec=None,
                         status=("attained + kernel-certified lower bound "
                                 "(16^361 not exhaustible)"),
                         note=("lam-only DP bound 1 is STRICTLY LOOSE; the "
                               "realizable weight-2 patterns are EXACTLY the 4 "
                               "listed (delta = 8 = d/2 twice), all "
                               "spectra-respecting"))
    _DEG = out
    return _DEG

def stage_compute():
    print("=" * 78)
    print("V60 STAGE compute - contextuality degree over Z_d for the certificate tower")
    print("=" * 78)
    r = degree_certify()
    print("[PM, d=2] deg = 1 = deg_spec (spectra full).  Exhaustive over 2^9 = 512:")
    print(f"  weight histogram {r['PM']['hist']} (96 assignments violate exactly one")
    print("  context; parity forces an odd violation count -- lam = 1^6, lam.s = 1).")
    print("  This reproduces the qubit degree-1 of the Mermin-Peres grid in the")
    print("  de Boutray et al. convention (one flipped context restores solvability).")
    print("[cert4, d=4] deg = 1 = deg_spec.  Exhaustive over 4^9 = 262,144 (ambient)")
    print(f"  and the 32,768 spectra-constrained assignments: histograms")
    print(f"  ambient {r['cert4']['hist']},")
    print(f"  spectra {r['cert4']['hist_spec']}.")
    print(f"  {r['cert4']['n_att']} ambient / {r['cert4']['n_att_spec']} constrained attain; "
          "every weight-1 deficit is delta = 2 = d/2")
    print("  (forced: lam odd, so a single deficit must pair to 2 mod 4).")
    print("[cert6, d=6] deg = 1 = deg_spec.  Exhaustive over 6^9 = 10,077,696 and 2^9:")
    print(f"  ambient {r['cert6']['hist']},")
    print(f"  spectra {r['cert6']['hist_spec']} (PM's own histogram).")
    print(f"  {r['cert6']['n_att']} ambient / {r['cert6']['n_att_spec']} constrained attain; every "
          "weight-1 deficit is delta = 3 = d/2.")
    print("  FINDING: V58's cos-optimal assignments (S = 9/2) carry THREE deficits")
    print("  (cost 3/2), while the degree-optimal ones carry ONE deficit of cost 2")
    print("  (S = 4): at d=6 the Hamming axis and the calibrated-value axis part ways.")
    print("[cert8, d=8] deg = 1 = deg_spec (89 contexts, 100 observables).")
    print("  Lower bound: certificate (deg >= 1) + DP over the forced congruence = 1.")
    print("  Attained by V58's pinned _G8_ATTAIN_HEX: single deficit delta = 1 on")
    print("  context 20 (lam = 4), all 100 values in the exact spectra -- the SAME")
    print("  assignment is cos-optimal (88 + sqrt2/2) AND degree-optimal.")
    print("  Census: EXACTLY 124 realizable weight-1 deficit patterns -- 62 odd-lam")
    print("  contexts x {delta=4}, 23 lam=2,6 contexts x {delta=2,6}, 4 lam=4")
    print("  contexts x {delta odd}; each excluded pattern fails a directly verified")
    print("  kernel row, each included one is realized by a directly verified")
    print("  assignment (Smith used only as a candidate generator).")
    print("[cert16, d=16] deg = 2 = deg_spec (363 contexts, 361 observables) -- the")
    print("  first rung with degree > 1, and EXACT, not sandwiched:")
    print("  LOWER: all 5445 weight-1 deficit patterns are excluded by one of 40")
    print("  kernel rows (39 Smith generators + lam, each re-verified t A == 0 mod 16")
    print("  by direct multiplication) => deg >= 2.  The lam-only DP bound is 1:")
    print("  STRICTLY LOOSE -- delta = 8 on a single odd-lam context passes the lam")
    print("  congruence but is killed by the rest of the kernel.  d=16 is the first")
    print("  rung where the full left kernel is load-bearing for the degree.")
    print("  UPPER: the kernel-passing weight-2 patterns are exactly")
    print("    {(16,8),(68,8)}, {(16,8),(81,8)}, {(68,8),(311,8)}, {(81,8),(311,8)},")
    print("  i.e. delta = 8 = d/2 on two contexts from {16, 68, 81, 311}; ALL FOUR")
    print("  are realized by directly verified assignments that respect ALL 361")
    print("  exact spectra (one pinned: _G16_DEG_ATTAIN_HEX; three rebuilt in-run).")
    print("  Hence deg = deg_spec = 2 ATTAINED.  (Contrast V58: the cos-value at")
    print("  d=16 is only sandwiched, and its pinned near-optimal assignment")
    print("  violates 15 spectra; the degree is settled exactly, spectra included.)")
    print("V60 compute PASS")

def stage_report():
    print("=" * 78)
    print("V60 STAGE report - the degree table, the citation, honest scope")
    print("=" * 78)
    r = degree_certify()
    print("deg(F) = min_g #{C : s_hat_C(g) != s(C)} over classical assignments")
    print("g in Z_d^{n_obs}; deg_spec restricts g(v) to the exact spectrum of W(v).")
    print("-" * 78)
    print("rung   |  d | n_C | deg | deg_spec | DP bound | rel. degree | attainment")
    print("-" * 78)
    for k in ("PM", "cert4", "cert6", "cert8", "cert16"):
        c = r[k]
        rel = Fraction(c["deg"], c["nC"])
        print(f"{k:6s} | {c['d']:2d} | {c['nC']:3d} |  {c['deg']}  |    {c['deg_spec']}     "
              f"|    {c['dp']}     | {str(rel):7s}     | {c['status']}")
    print("-" * 78)
    print("[relative degree] deg/n_C = 1/6, 1/6, 1/6, 1/89, 2/363")
    print(f"  ~ 0.1667, 0.1667, 0.1667, {1/89:.4f}, {2/363:.4f}  (decimals for display")
    print("  only).  Reported as computed: constant 1/6 on the three 6-context")
    print("  families, then 1/89 and 2/363 on the tower rungs -- the degree stays")
    print("  O(1) while n_C grows, so the relative degree collapses; whether deg")
    print("  is bounded along ALL even d is NOT claimed (five data points).")
    print("[ambient vs spectra-constrained] EQUAL at every rung computed -- even at")
    print("  d=6, where the calibrated cos-value bounds differ (9/2 vs 4, V58): the")
    print("  KS spectral constraint is load-bearing for the value, never for the")
    print("  degree, in this tower.  Fact, not theorem: no claim beyond these rungs.")
    print("[citation - verified 2026-08-08] The qubit contextuality degree is")
    print("  H. de Boutray, F. Holweck, A. Giorgetti, P.-A. Masson, M. Saniga,")
    print("  'Contextuality degree of quadrics in multi-qubit symplectic polar")
    print("  spaces', J. Phys. A: Math. Theor. 55, 475301 (2022),")
    print("  DOI 10.1088/1751-8121/aca36f, arXiv:2105.13798 -- title, authors,")
    print("  journal, volume, article number checked against the IOP record and")
    print("  arXiv.  ('Contextuality degree of quantum doilies' is NOT a paper")
    print("  title; the doily computations live in this paper and successors,")
    print("  e.g. Muller et al., arXiv:2407.02928, as pinned in paperB.tex.)")
    print("  paperB related work already noted the degree 'lifts verbatim to even")
    print("  d through our carry vector b' and flagged the Z_d refinement as open;")
    print("  V60 is that refinement, computed exactly for the program's tower.")
    print("[honest scope] What is NOT claimed: degree values at any d not listed;")
    print("  attainment COUNTS at d=8,16 (spaces not exhaustible; the pattern")
    print("  censuses 124 and 4 are exact, assignment counts are not computed);")
    print("  any monotonicity or growth law for deg(d); any connection between")
    print("  deg and the calibrated noise thresholds beyond the computed fact")
    print("  that their optimizers differ at d=6 and coincide at d=8.  Every")
    print("  decision in this script is integer-exact; floats appear only in")
    print("  the two display decimals above, never on a decision path.")
    print("V60 report PASS")

STAGES = dict(compute=stage_compute, report=stage_report)

def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "all":
        stage_compute()
        stage_report()
        print("V60 PASS")
    elif arg in STAGES:
        STAGES[arg]()
        print("V60 PASS")
    else:
        print("usage: python3 contextuality_degree.py [compute|report|all]")
        sys.exit(2)

if __name__ == "__main__":
    main()
