# Independent check of Paper C Thm thm:pair at d=2: CF(F,rho)=0  <=>  c(rho) in conv L(F)
import numpy as np, itertools, scipy.optimize as so
rng=np.random.default_rng(7)
I=np.eye(2);X=np.array([[0,1],[1,0]]);Z=np.diag([1,-1]);Y=1j*X@Z*(-1)  # Y = -i XZ? use standard
Y=np.array([[0,-1j],[1j,0]])
P={0:I,1:X,2:Y,3:Z}
def pauli(lbl):
    M=np.array([[1]])
    for k in lbl: M=np.kron(M,P[k])
    return M
def sym(a,b):  # commute?
    return sum((x!=0 and y!=0 and x!=y) for x,y in zip(a,b))%2==0
def prod(a,b):
    A,B=pauli(a),pauli(b); C=A@B
    for lbl in itertools.product(range(4),repeat=len(a)):
        Pm=pauli(lbl); s=np.trace(Pm.conj().T@C)/len(C)
        if abs(abs(s)-1)<1e-9: return lbl, int(round(s.real))
def family(n,k):
    labels=[l for l in itertools.product(range(4),repeat=n) if any(l)]
    ctxs=set()
    while len(ctxs)<k:
        a,b=[labels[i] for i in rng.choice(len(labels),2,replace=False)]
        if sym(a,b):
            w,e=prod(a,b); ctxs.add((tuple(sorted([a,b,w])),))
    out=[]
    for (tri,) in ctxs:
        a,b,w=tri; w2,e=prod(a,b); assert w2==w; out.append((a,b,w,e))
    return out
def check(n,k,nstates):
    F=family(n,k); O=sorted({x for c in F for x in c[:3]}); idx={o:i for i,o in enumerate(O)}
    if len(O)>13: return None
    allλ=np.array(list(itertools.product([1,-1],repeat=len(O))))
    L=np.array([l for l in allλ if all(l[idx[a]]*l[idx[b]]*l[idx[w]]==e for a,b,w,e in F)])
    res=[]
    for _ in range(nstates):
        G=rng.normal(size=(2**n,2**n))+1j*rng.normal(size=(2**n,2**n)); rho=G@G.conj().T; rho/=np.trace(rho)
        if rng.random()<0.5:
            v=np.linalg.eigh(pauli(F[0][0])+pauli(F[0][1]))[1][:,-1]; rho=np.outer(v,v.conj())
        p=rng.uniform(0.2,1); rho=p*rho+(1-p)*np.eye(2**n)/2**n
        c=np.array([np.trace(rho@pauli(o)).real for o in O])
        # empirical model rows: for each context and each outcome s in {±1}^3 prob
        rows=[];rhs=[]
        for a,b,w,e in F:
            Pa,Pb,Pw=pauli(a),pauli(b),pauli(w)
            for s in itertools.product([1,-1],repeat=3):
                proj=(np.eye(2**n)+s[0]*Pa)@(np.eye(2**n)+s[1]*Pb)@(np.eye(2**n)+s[2]*Pw)/8
                rhs.append(np.trace(rho@proj).real)
                rows.append([(l[idx[a]]==s[0])*(l[idx[b]]==s[1])*(l[idx[w]]==s[2]) for l in allλ])
        A=np.array(rows,float); A=np.vstack([A,np.ones(len(allλ))]); bvec=np.array(rhs+[1.0])
        nc=so.linprog(np.zeros(len(allλ)),A_eq=A,b_eq=bvec,bounds=(0,None),method='highs').status==0
        if len(L):
            A2=np.vstack([L.T,np.ones(len(L))]); hull=so.linprog(np.zeros(len(L)),A_eq=A2,b_eq=np.append(c,1),bounds=(0,None),method='highs').status==0
        else: hull=False
        res.append((nc,hull))
    return res,len(O),len(L)
tot=agree=0; sizes=[]
for n,k in [(2,3),(2,4),(2,5),(2,6),(3,3),(3,4),(3,5)]*6:
    r=check(n,k,12)
    if r is None: continue
    rr,no,nl=r; sizes.append((n,k,no,nl))
    for a,b in rr: tot+=1; agree+=(a==b)
nc_pos=0
print('families',len(sizes),'states',tot,'agree',agree)
print('sample sizes',sizes[:10])
# Targeted: Peres-Mermin square (AvN) and PM minus each context, plus random Bell-type states
PMrows=[((1,0),(0,1),(1,1)),((0,3),(3,0),(3,3)),((1,3),(3,1),(2,2))]
PMcols=[((1,0),(0,3),(1,3)),((0,1),(3,0),(3,1)),((1,1),(3,3),(2,2))]
def fam_from(tris):
    out=[]
    for a,b,w in tris:
        w2,e=prod(a,b); assert w2==w; out.append((a,b,w,e))
    return out
PM=fam_from(PMrows+PMcols)
import types
stats={}
for drop in [None]+list(range(6)):
    Fx=[c for i,c in enumerate(PM) if i!=drop]
    family=lambda n,k,Fx=Fx: Fx
    r=check(2,0,60)
    rr,no,nl=r
    stats[drop]=(no,nl,sum(a==b for a,b in rr),len(rr),sum(1 for a,b in rr if not a))
print('PM targeted (drop, |O|, |L|, agree, total, #contextual):',stats)
