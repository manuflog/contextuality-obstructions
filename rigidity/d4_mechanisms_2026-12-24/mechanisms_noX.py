# M11a / M12a: enumerate all maximal colourable subsets P of the 40 pure rays; test P + all X rays
import sys;nm=sys.argv[1];sys.argv=['x'];exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'gen4.py')).read().split("if __name__")[0])
import cmath,time,random
x={'M11a':1+.77j,'M12a':.5+.5*cmath.exp(.7j),'M13a':1+2**.5*cmath.exp(.7j),'M11b':-1+.77j}[nm]
W,X=words(complex(x));N=X/np.linalg.norm(X,axis=1)[:,None];G=abs(N.conj()@N.T)<1e-9;np.fill_diagonal(G,0)
pure=[i for i,w in enumerate(W) if not(any(a>=3 for a in w) and any(0<a<3 for a in w))];XR=[i for i in range(len(W)) if i not in set(pure)]
s1,n1=crit(X[pure],None,G[np.ix_(pure,pure)]);s2,n2=crit(X,None,G)
t0=time.time();cnt=0;bad=[];sizes={}
while time.time()-t0<50:
    if not s1.solve():print('enumeration COMPLETE');break
    m=s1.get_model();P={k for k in range(n1) if m[n1+k]>0}
    for k in random.sample(range(n1),n1):
        if k not in P and s1.solve(assumptions=[n1+q+1 for q in P|{k}]):
            P|={q for q in range(n1) if s1.get_model()[n1+q]>0}|{k}
    s1.add_clause([n1+k+1 for k in range(n1) if k not in P]);cnt+=1;sizes[len(P)]=sizes.get(len(P),0)+1
    if not s2.solve(assumptions=[n2+pure[k]+1 for k in P]+[n2+v+1 for v in XR]):bad.append(P)
print(nm,'maximal colourable pure sets',cnt,sizes,'with X uncolourable',len(bad),f'{time.time()-t0:.0f}s')
if bad:
    best=None
    for tr in range(30):
        P=random.choice(bad);S=set([pure[k] for k in P]+XR);o=list(S);random.shuffle(o);o.sort(key=lambda v:v in set(XR) and random.random()<.5)
        for v in o:
            if v in S:
                if s2.solve(assumptions=[n2+u+1 for u in S if u!=v])==False:S={a-n2-1 for a in s2.get_core()}
        S=sorted(S);r=(len(S),sum(v in set(XR) for v in S),flex(X[S]))
        if best is None or r[0]<best[0]:best=r;BS=S
        if tr<6:print('  critical',r)
    print('best',best,[''.join('01-xX'[a] for a in W[v]) for v in BS])
