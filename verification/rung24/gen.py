"""Contexts from explicit matrices: 15 two-qubit Pauli lines; all level-4 commuting triples with product a phase, reducing mod 2 onto them.
T(a,b)=tau^{ab}X^aZ^b per qudit, d=4, tau=e^{i pi/4}; phase read off the matrix product (no formula)."""
import numpy as np, itertools
def ops(d):
    w=np.exp(2j*np.pi/d); t=np.exp(1j*np.pi/d); X=np.roll(np.eye(d),1,0).astype(complex); Z=np.diag(w**np.arange(d))
    T1={(a,b):t**(a*b)*np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(d) for b in range(d)}
    return {(a,b,c,e):np.kron(T1[a,b],T1[c,e]) for a in range(d) for b in range(d) for c in range(d) for e in range(d)}
def triples(d,ok=lambda v:any(v)):
    T=ops(d); V=[v for v in T if ok(v)]; w=np.exp(2j*np.pi/d); out=[]
    for u,v in itertools.combinations(V,2):
        x=tuple((-a-b)%d for a,b in zip(u,v))
        if not(ok(x) and v<x): continue
        if not np.allclose(T[u]@T[v],T[v]@T[u]): continue
        P=T[u]@T[v]@T[x]; k=np.angle(P[0,0])*d/(2*np.pi); s=round(k)%d
        assert np.allclose(P,w**s*np.eye(d*d)); 
        assert all(np.allclose(np.linalg.matrix_power(T[q],d),np.eye(d*d)) for q in (u,v,x)); out.append((u,v,x,s))
    return out
L=triples(2); assert len(L)==15
idx={frozenset(l[:3]):i for i,l in enumerate(L)}
F=[c for c in triples(4,lambda v:any(q%2 for q in v)) if len({tuple(q%2 for q in v) for v in c[:3]})==3]
cnt=[0]*15; ob={}
with open('ctx.txt','w') as f:
    for l in L: f.write(' '.join(str(int(''.join(map(str,v)),2)) for v in l[:3])+' %d\n'%l[3])
    f.write('%d\n'%len(F))
    for c in F:
        i=idx[frozenset(tuple(q%2 for q in v) for v in c[:3])]; cnt[i]+=1
        f.write('%d %d %d %d %d\n'%(i,*[ob.setdefault(v,len(ob)) for v in c[:3]],c[3]))
print(cnt,len(ob)); import json; json.dump([l[:3] for l in L],open('L.json','w'))
