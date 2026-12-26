"""Referee check of the leaf lemma example (two qutrits, W(v)=W(-v)^* identified). Own code, exact over F_3.
Phases: W(v)=tau^{ab}X^aZ^b with W(u)W(v)=W(u+v) for commuting u,v (verified on matrices below), so L^J is linear."""
import os
HERE=os.path.dirname(os.path.abspath(__file__))
import json, itertools, random, sys
import numpy as np
neg=lambda v: tuple(-x%3 for x in v)
add=lambda u,v: tuple((a+b)%3 for a,b in zip(u,v))
rep=lambda v: min(v,neg(v))
symp=lambda u,v:(u[0]*v[1]-u[1]*v[0]+u[2]*v[3]-u[3]*v[2])%3
F0=[tuple(map(tuple,C)) for C in json.load(open(os.path.join(HERE,'leaf_family.json')))]
# matrices
w=np.exp(2j*np.pi/3); X=np.roll(np.eye(3),1,axis=0); Z=np.diag([1,w,w*w]); P=np.linalg.matrix_power
def W1(a,b): return w**(2*a*b*1 %3)*P(X,a)@P(Z,b)
W=lambda v: np.kron(W1(v[0],v[1]),W1(v[2],v[3]))
V=list(itertools.product(range(3),repeat=4))
def phases_ok():
    for u in V:
        for v in V:
            if symp(u,v)==0 and not np.allclose(W(u)@W(v),W(add(u,v))): return False
    return True
def rref(rows,n):
    R=[]; 
    for r in rows:
        r=[x%3 for x in r]
        for p,q in R:
            if r[p]: c=r[p]; r=[(a-c*b)%3 for a,b in zip(r,q)]
        p=next((i for i in range(n) if r[i]),None)
        if p is None: continue
        c=r[p]; r=[a*c%3 for a in r]     # c^-1=c in F_3
        R=[(pp,[(a-q[p]*b)%3 for a,b in zip(q,r)]) for pp,q in R]+[(p,r)]
    return R
def inspan(R,r):
    r=[x%3 for x in r]
    for p,q in R:
        if r[p]: c=r[p]; r=[(a-c*b)%3 for a,b in zip(r,q)]
    return not any(r)
def analyse(F):
    obs=sorted({rep(x) for C in F for x in C}); ix={o:i for i,o in enumerate(obs)}; n=len(obs)
    def vec(x):
        r=[0]*n; r[ix[rep(x)]]=1 if rep(x)==x else 2; return r
    comb=lambda *t:[sum(c*a for c,a in zip([k for k,_ in t],col))%3 for col in zip(*[q for _,q in t])]
    R=rref([comb((1,vec(C[0])),(1,vec(C[1])),(1,vec(C[2]))) for C in F],n)
    unt=set(); unc=set()
    for C in F:
        for i in range(3):
            for j in range(3):
                g=tuple((i*a+j*b)%3 for a,b in zip(C[0],C[1]))
                if not any(g): continue
                if rep(g) not in ix: unc.add(rep(g)); continue
                if not inspan(R,comb((i,vec(C[0])),(j,vec(C[1])),(2,vec(g)))): unt.add((frozenset(map(rep,C)),rep(g)))
    return dict(contexts=len(F),obs=n,dimL=n-len(R),uncovered=sorted(unc),untied=sorted({g for _,g in unt}),npairs=len(unt))
key=lambda C: frozenset(map(rep,C))
def leaves(F):
    out=[]
    for i,C in enumerate(F):
        rest=F[:i]+F[i+1:]; S=key(C)&frozenset().union(*map(key,rest)) if rest else frozenset()
        if not rest or any(S<=key(D) for D in rest): out.append(i)
    return out
def reduce_(F,rng):
    F=list(F); 
    while F:
        a=analyse(F)
        if not a['untied'] and not a['uncovered']: return True,F
        l=leaves(F)
        if not l: return False,F
        F.pop(rng.choice(l))
    return True,F
def core(F,rng):
    F=list(F)
    while F and leaves(F): F.pop(rng.choice(leaves(F)))
    return F
if __name__=='__main__':
    print('W(u)W(v)=W(u+v) for commuting:',phases_ok())
    bad=[C for C in F0 if any(add(add(C[0],C[1]),C[2])) or symp(C[0],C[1]) or key(C)==0 or len(key(C))<3]
    print('bad triples:',bad)
    D=list({key(C):C for C in F0}.values())
    print('listed',len(F0),'distinct as sets of observables',len(D))
    pl={frozenset(tuple((i*a+j*b)%3 for a,b in zip(C[0],C[1])) for i in range(3) for j in range(3)) for C in F0}
    print('planes',len(pl)); print(analyse(F0)); print(analyse(D))
    for s in range(5):
        c=core(D,random.Random(s)); a=analyse(c); print('core',a['contexts'],'obs',a['obs'],'dimL',a['dimL'],'untied',a['untied'],'uncovered',a['uncovered'])
    # Exact: rho=(I-P)/8 has tr(rho W(g))=-1/8 for g!=0, so sum_o Re c = -obs/8 on the core.
    # On L^J, 2*sum_o Re omega^lambda(o) = 2*#(lambda=0) - #(lambda!=0); a larger minimum than -obs/4 proves rho contextual.
    c=core(D,random.Random(0)); obs=sorted({rep(x) for C in c for x in C}); a=analyse(c)
    chars={tuple(symp(k,o) for o in obs) for k in V}
    assert len(chars)==3**a['dimL'] and all((l[obs.index(rep(x))]*(1 if rep(x)==x else 2)-symp(k,x))%3==0 for k in V for l in [tuple(symp(k,o) for o in obs)] for C in c for x in C)
    m=min(2*l.count(0)-(len(l)-l.count(0)) for l in chars)
    print('core: L^J = characters:',len(chars),' least 2*sum Re =',m,' state:',-len(obs)/4,' contextual:',4*m>-len(obs)); assert 4*m>-len(obs)
    # smaller example: delete contexts while: covered, untied, some leaf sequence ends in a tied family
    best=None
    for s in range(int(sys.argv[1]) if len(sys.argv)>1 else 60):
        rng=random.Random(s); F=list(D); rng.shuffle(F); i=0
        while i<len(F):
            G=F[:i]+F[i+1:]; a=analyse(G)
            if a['untied'] and not a['uncovered'] and reduce_(G,rng)[0] : F=G
            else: i+=1
        if best is None or len(F)<len(best): best=F
    print('smallest found',analyse(best)); ok,t=reduce_(best,random.Random(0)); print('reduces to',analyse(t) if t else 'empty'); 
    for C in best: print(C)
    json.dump(best,open(os.path.join(HERE,'small_leaf_family.json'),'w'))
