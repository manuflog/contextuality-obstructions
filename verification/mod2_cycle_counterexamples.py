# Counterexamples that fix the domain of the odd-Q criterion (2026-12-22).
#
# [1] For d > 2 a mod-2 cycle with odd Q does NOT certify contextuality. Two families of 8 closed
#     commuting triples, at d=4 and d=8: every observable lies in exactly two contexts, the
#     all-ones cycle has odd Q, and an explicit Z_d assignment satisfies every context.
# [2] A fiber can be contextual over a noncontextual base (d=4 -> 8). Six fiber contexts with
#     weights +-1 form a Z_8-cycle of value 4; the three base contexts have an assignment. Hence
#     the value group of a fiber is not contained in twice the value group of its base.
# [3] On the cycle in [2] the former closed form floor(SM/2) xor floor(K/2) gives 0 although Q is
#     odd. The exact identity is 2d Q = P_u + d SM + d^2 X.
#
# Phases are read off explicit operator matrices (weyl.build). Data: mod2_false_positives.json.
# Expect: "mod2_cycle_counterexamples PASS".
import contextlib
import io
import itertools
import json

import numpy as np

from weyl import build
with contextlib.redirect_stdout(io.StringIO()):
    from criterion import carry_data, sympinv, zd_contextual
    from arf_global import symp

DATA = json.load(open("mod2_false_positives.json"))


def phases(fam, d):
    W = build(d, 2)[4]
    out = []
    for C in fam:
        ops = [W(np.array(v)) for v in C]
        assert all(np.allclose(a @ b, b @ a) for a, b in itertools.combinations(ops, 2))
        P = np.linalg.multi_dot(ops)
        assert np.allclose(P, P[0, 0] * np.eye(d * d))
        s = int(round(np.angle(P[0, 0]) / (2 * np.pi / d))) % d
        assert np.isclose(P[0, 0], np.exp(2j * np.pi * s / d))
        out.append(s)
    return out


def triples(x):
    return [[tuple(v) for v in C] for C in x]


def satisfied(fam, table, d):
    f = {tuple(v): a for v, a in table}
    return all((sum(f[v] for v in C) - s) % d == 0 for C, s in zip(fam, phases(fam, d)))


for name in ("d4", "d8"):
    e = DATA[name]
    d, fam = e["d"], triples(e["contexts"])
    ones = np.ones(len(fam), dtype=int)
    A, b = carry_data(fam, d)
    assert not (ones @ A % 2).any(), "all-ones must be a mod-2 cycle"
    assert sympinv(fam, ones, d) == int(ones @ b) % 2 == 1, "Q must be odd"
    assert satisfied(fam, e["assignment"], d), "the assignment must satisfy every context"
    assert not zd_contextual(fam, d), "no Z_d-cycle may have odd Q"
    print(f"[1] d={d}: {len(fam)} contexts, mod-2 cycle with odd Q, explicit assignment: noncontextual")

e = DATA["fiber_square"]
d, base, fib = e["d_base"], triples(e["base"]), triples(e["fiber"])
D, lam = 2 * d, np.array(e["weights"])
assert satisfied(base, e["base_assignment"], d) and not zd_contextual(base, d)
reduced = {tuple(sorted(tuple(a % d for a in v) for v in C)) for C in fib}
assert reduced <= {tuple(sorted(C)) for C in base}, "fiber contexts must reduce into the base"
mult = {}
for C, l in zip(fib, lam):
    for v in C:
        mult[v] = mult.get(v, 0) + int(l)
assert all(m % D == 0 for m in mult.values()), "weights must form a Z_{2d}-cycle"
value = int(lam @ np.array(phases(fib, D))) % D
assert value == d and zd_contextual(fib, D)
print(f"[2] base d={d} noncontextual, fiber square at d={D} has value {value}: contextual")

ms = [v for C in fib for v in C]
u = [tuple(a % d for a in v) for v in ms]
x = [tuple(a // d for a in v) for v in ms]
pairs = list(itertools.combinations(range(len(ms)), 2))
M = [int(symp(u[i], x[j]) + symp(x[i], u[j])) for i, j in pairs]
Pu = sum(int(symp(u[i], u[j])) for i, j in pairs)
Xx = sum(int(symp(x[i], x[j])) for i, j in pairs)
K = sum(m % 2 for m in M)
G = (sum(M) // 2 + K // 2) % 2
Q, rem = divmod(Pu + d * sum(M) + d * d * Xx, D)
assert rem == 0 and Q % 2 == sympinv(fib, lam, D) == 1 and G == 0
print(f"[3] SM={sum(M)}, K={K}: former formula gives {G}; P_u={Pu}, X={Xx}: Q={Q}, odd")
print("mod2_cycle_counterexamples PASS")
