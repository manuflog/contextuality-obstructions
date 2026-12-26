# The same counterexample construction at d = 4, 6, 8, from random Weyl magic squares (two qudits).
# Checked with the repository's class Fam and star_check ([P6]).  Usage: python3 v52_counter_d.py <path to verification/>
import sys, itertools, json, numpy as np
sys.path.insert(0,sys.argv[1] if len(sys.argv)>1 else '.')
import paired_classification_theorem as pct
def rand_square(rng,d):
    sf=lambda a,b: pct.sform(a,b,d)
    for _ in range(40000):
        o={}
        for k in ((0,0),(0,1),(1,0),(1,1)): o[k]=tuple(int(x) for x in rng.integers(0,d,4))
        if any(sf(o[a],o[b]) for a,b in [((0,0),(0,1)),((1,0),(1,1)),((0,0),(1,0)),((0,1),(1,1))]): continue
        if (sf(o[(0,0)],o[(1,1)])+sf(o[(0,1)],o[(1,0)]))%d: continue
        ng=lambda *vs: tuple(int(-sum(x))%d for x in zip(*vs))
        for i in range(2):
            o[(i,2)]=ng(o[(i,0)],o[(i,1)]); o[(2,i)]=ng(o[(0,i)],o[(1,i)])
        o[(2,2)]=tuple(int(sum(x))%d for x in zip(o[(0,0)],o[(0,1)],o[(1,0)],o[(1,1)]))
        vals=list(o.values())
        if any(not any(v) for v in vals) or len(set(vals))!=9: continue
        return [[o[(i,0)],o[(i,1)],o[(i,2)]] for i in range(3)]+[[o[(0,j)],o[(1,j)],o[(2,j)]] for j in range(3)]
def build(d,rng):
    neg=lambda *vs: tuple(int(-sum(x))%d for x in zip(*vs))
    while True:
        CTX=rand_square(rng,d)
        try: F0=pct.Fam(d,CTX,'sq',cap=100)
        except Exception: continue
        if sum(F0.S)%d!=d//2 or F0.L: continue          # anomalous square: no assignment
        labels={v for C in CTX for v in C}
        for k in range(6):
            rest=[C for i,C in enumerate(CTX) if i!=k]
            for g1,g2,g3 in itertools.permutations(CTX[k]):
                if not any((2*x)%d for x in g3): continue
                for p in itertools.product((0,d//2),repeat=4):
                    if not any(p) or pct.sform(p,g1,d) or pct.sform(p,g2,d): continue
                    q,q2=neg(g1,p),neg(g2,p); z=neg(q,q2); new=[p,q,q2,z]
                    if len(set(new))<4 or set(new)&labels or not all(any(x) for x in new): continue
                    fam=rest+[[g1,p,q],[g2,p,q2],[q,q2,z]]
                    try: F=pct.Fam(d,fam,'c',cap=20000)
                    except Exception: continue
                    if F.L: return fam,F
out={}
for d in (4,6,8):
    rng=np.random.default_rng(d)
    fam,F=build(d,rng); ok,bad,nt,ncl=pct.star_check(F)
    print('d =',d,'observables',len(F.obs),'contexts',len(fam),'|L| =',len(F.L),'  [P6] phase coherence:', 'PASS' if ok else 'FAIL',bad)
    out[d]=fam
json.dump({str(d):f for d,f in out.items()},open('v52_counterexamples_d468.json','w'))
