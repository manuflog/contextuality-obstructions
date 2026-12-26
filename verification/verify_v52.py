"""Exact check of two facts about compressed coordinates at even d >= 4 (Python standard library only).

W(v) = tau^{-(a1 b1 + a2 b2)} X^{a1} Z^{b1} (x) X^{a2} Z^{b2}, tau = exp(i pi / d), v = (a1, b1, a2, b2).
Operators are stored as a permutation with phases in Z_{2d}, so no floating point is used.

Family A (8 contexts, 13 observables): quantum behaviours do not lie in aff L(F).
    W(g) and W(-g) are both observables. Every noncontextual assignment has lambda_g + lambda_{-g} = 0,
    while W(g) W(-g) = omega^{d/2} I.
Family B (the certified d = 4 square with its first context deleted, 5 contexts, 9 observables; this is
the facet-census family): c(rho) in conv L(F) does not imply CF = 0.
    rho = P/4, P the projector on W(0220) = W(2002) = 1. Then tr rho W(v)^k = 0 for every observable v and
    every non-scalar power, which is the mean over all of L(F), so c(rho) lies in conv L(F). But rho fixes
    the three characters W(0020)W(2100)^2, W(2000)W(0021)^2 and W(2020)W(0101)^2, each measured in one
    context, to values that no assignment in L(F) has, so CF(rho) = 1.
"""
import itertools
from collections import Counter

D = 4
A = [("0020", "2000", "2020"), ("0021", "2000", "2023"), ("0021", "2100", "2323"), ("0101", "2020", "2323"),
     ("0101", "2023", "2320"), ("0020", "0002", "0022"), ("2100", "0002", "2302"), ("0022", "2302", "2120")]
B = [("0020", "2100", "2320"), ("0021", "2000", "2023"), ("0021", "2100", "2323"), ("0101", "2020", "2323"),
     ("0101", "2023", "2320")]
G = ("0220", "2002")


def lab(s):
    return tuple(int(c) for c in s)


def weyl(v):
    a1, b1, a2, b2 = v
    return {(x, y): (((x + a1) % D, (y + a2) % D), (2 * (b1 * x + b2 * y) - a1 * b1 - a2 * b2) % (2 * D))
            for x in range(D) for y in range(D)}


def mul(P, Q):
    return {k: (P[m][0], (e + P[m][1]) % (2 * D)) for k, (m, e) in Q.items()}


def power(P, n):
    R = {k: (k, 0) for k in P}
    for _ in range(n):
        R = mul(P, R)
    return R


def scalar(P):
    """Return e with P = tau^e I; fail if P is not a scalar."""
    e = {e for e, in ((e,) for k, (m, e) in P.items() if m == k)}
    assert len(e) == 1 and all(m == k for k, (m, _) in P.items())
    return e.pop()


def times(k, v):
    return tuple(k * x % D for x in v)


def spectrum(v):
    """Exponents j with omega^j an eigenvalue: W(v)^r is the first scalar power, tau^e; then r j = e/2 mod D."""
    r = next(n for n in range(1, D + 1) if not any(times(n, v)))
    e = scalar(power(weyl(v), r))
    assert e % 2 == 0
    return [j for j in range(D) if (r * j - e // 2) % D == 0]


def assignments(F):
    F = [tuple(map(lab, C)) for C in F]
    obs = sorted({v for C in F for v in C})
    spec = {v: spectrum(v) for v in obs}
    sols = [{}]
    for u, v, w in F:
        assert len({u, v, w}) == 3 and all(any(t) for t in (u, v, w))
        assert all((x + y + z) % D == 0 for x, y, z in zip(u, v, w))
        for p, q in itertools.combinations((u, v, w), 2):
            assert mul(weyl(p), weyl(q)) == mul(weyl(q), weyl(p))
        e = scalar(mul(mul(weyl(u), weyl(v)), weyl(w)))
        assert e % 2 == 0
        sols = [{**s, u: x, v: y, w: (e // 2 - x - y) % D} for s in sols
                for x in ([s[u]] if u in s else spec[u]) for y in ([s[v]] if v in s else spec[v])
                if (e // 2 - x - y) % D in ([s[w]] if w in s else spec[w])]
    return F, obs, sols


def stabilizer(g, h):
    """Operators (g-power times h-power) fixing the state, keyed by label: {label: operator equal to 1 on rho}."""
    return {tuple((m * x + n * y) % D for x, y in zip(g, h)): mul(power(weyl(g), m), power(weyl(h), n))
            for m in range(D) for n in range(D)}


def expectation(P, v, stab):
    """tr(rho P) for P proportional to W(v): exponent of tau, or None when the expectation is 0."""
    if v not in stab:
        return None
    Q = stab[v]
    diff = {(P[k][1] - Q[k][1]) % (2 * D) for k in P}
    assert len(diff) == 1 and all(P[k][0] == Q[k][0] for k in P)
    return diff.pop()


def family_a():
    _, obs, L = assignments(A)
    g, h = lab("2320"), lab("2120")
    assert g in obs and h in obs and h == times(D - 1, g)
    on_l = {(s[g] + s[h]) % D for s in L}
    op = scalar(mul(weyl(g), weyl(h)))
    assert on_l == {0} and op == D
    print(f"A: {len(A)} contexts, {len(obs)} observables, |L| = {len(L)}; "
          f"lambda_g + lambda_-g = 0 on L, W(g)W(-g) = -I: quantum not in aff L")


def family_b():
    F, obs, L = assignments(B)
    g, h = map(lab, G)
    assert mul(weyl(g), weyl(h)) == mul(weyl(h), weyl(g))
    for v in (g, h):  # order 2, square exactly I, so the eigenvalue 1 occurs and the group acts consistently
        assert scalar(power(weyl(v), 2)) == 0
    stab = stabilizer(g, h)
    assert len(stab) == 4
    for v in obs:
        for k in range(1, D):
            e = expectation(power(weyl(v), k), times(k, v), stab)
            count = Counter(k * s[v] % D for s in L)
            if not any(times(k, v)):
                assert set(count) == {e // 2} and e % 2 == 0
            else:  # expectation 0; k lambda_v is uniform on a coset of a nontrivial subgroup, so its mean is 0
                step = D // len(count)
                assert e is None and len(count) > 1 and len(set(count.values())) == 1
                assert len({x % step for x in count}) == 1
    T, used = L, []
    for u, v, _ in F:
        for a, b in itertools.product(range(D), repeat=2):
            label = tuple((a * x + b * y) % D for x, y in zip(u, v))
            if any(label) and label in stab:
                e = expectation(mul(power(weyl(u), a), power(weyl(v), b)), label, stab)
                assert e % 2 == 0
                T = [s for s in T if (a * s[u] + b * s[v]) % D == e // 2]
                used.append((a, u, b, v, e // 2))
    assert not T
    print(f"B: {len(B)} contexts, {len(obs)} observables, |L| = {len(L)}; "
          f"c(rho) = mean of L (all powers), CF(rho) = 1")
    for a, u, b, v, e in used:
        print(f"   rho fixes {a}*lambda{u} + {b}*lambda{v} = {e} mod {D}")


if __name__ == "__main__":
    family_a()
    family_b()
    print("PASS")
