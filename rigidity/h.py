import sympy as sp, numpy as np, itertools
# own construction: rays as Laurent data in w, conj w=1/w ; exact momentum
w,r=sp.symbols('w',nonzero=True),sp.sqrt(2)
def rays(a,b,c):
    S=(1,-1);R={}
    for i in range(3): R['A',i]=tuple(int(k==i) for k in range(3))
    for e in S:
        R['D1',e]=(0,1,e*b/a);R['D2',e]=(1,0,e*a*c/2);R['D3',e]=(1,e*b/c,0)
        R['H12',e]=(1,e*a,0);R['H21',e]=(1,e*a/2,0);R['H13',e]=(1,0,e*b);R['H31',e]=(1,0,e*b/2);R['H23',e]=(0,1,e*c);R['H32',e]=(0,1,e*c/2)
        for t in S:
            R['F1',e,t]=(1,e*a/2,t*b/2);R['F2',e,t]=(1,e*a,e*t*a*c/2);R['F3',e,t]=(1,e*t*b/c,e*b)
    return R
if __name__=="__main__":
    R=rays(r*w,r/w,r*w); C={k:tuple(sp.simplify(sp.sympify(x).subs(w,1/w)) for x in v) for k,v in R.items()}
    K=list(R); print(len(K))
    ip={(i,j):sp.simplify(sum(C[i][k]*R[j][k] for k in range(3))) for i,j in itertools.combinations(K,2)}
    print('identically orthogonal',sum(v==0 for v in ip.values()))
    ex=set()
    for v in ip.values():
        if v!=0:
            for s in sp.roots(sp.numer(sp.together(v)),w) if v.has(w) else []:
                if abs(abs(complex(s))-1)<1e-12: ex.add(s)
    print('phases with extra orthogonality',ex)
    mu=sp.zeros(3)
    byt={}
    for k in K:
        v=sp.Matrix(R[k]);c=sp.Matrix([C[k]]);n=sp.simplify((c*v)[0]);P=v*c/n;dP=P.applyfunc(lambda x:sp.I*w*sp.diff(x,w))
        m=P*dP-dP*P;mu+=m; byt[k[0]]=byt.get(k[0],sp.zeros(3))+m
    print('mu total',mu.applyfunc(sp.simplify)); 
    for t in byt: print(t,byt[t].applyfunc(sp.simplify).tolist())
    # numerical holonomy with arbitrary weights
    from scipy.linalg import expm
    G=[]
    for i in range(3):
        for j in range(i+1,3):
            E=np.zeros((3,3),complex);E[i,j]=1;E[j,i]=-1;G.append(E);E=np.zeros((3,3),complex);E[i,j]=E[j,i]=1j;G.append(E)
    G+= [np.diag([1j,-1j,0]),np.diag([0,1j,-1j])]
    def P(phi):
        z=np.exp(1j*phi/3);q=rays(2**.5*z,2**.5/z,2**.5*z);V=np.array([q[k] for k in K],complex);V/=np.linalg.norm(V,axis=1)[:,None];return np.einsum('ja,jb->jab',V,V.conj())
    def hol(W,N=1500):
        g=np.eye(3,dtype=complex);h=2*np.pi/N
        for s in range(N):
            f=(s+.5)*h;p=P(f);dp=(P(f+1e-5)-P(f-1e-5))/2e-5
            B=np.array([X@p-p@X for X in G]) # a,j,3,3
            M=np.einsum('ajxy,bjyx,j->ab',B,B,W).real;y=-np.einsum('ajxy,jyx,j->a',B,dp,W).real
            x=np.linalg.solve(M,y);g=g@expm(h*sum(c*X for c,X in zip(x,G)))   # p~=g p g^-1
        e=np.angle(np.linalg.eigvals(g@np.diag([1,np.exp(2j*np.pi/3),np.exp(-2j*np.pi/3)])));e=np.sort((e-e[0])%(2*np.pi));return e/(2*np.pi)
    one=np.ones(33);print('uniform',hol(one))
    print('without H12 pair',hol(np.array([0. if k[0]=='H12' else 1. for k in K])))
    print('without one ray F1++',hol(np.array([0. if k==('F1',1,1) else 1. for k in K])))
    print('without D,H orbits (invariant subset F+A)',hol(np.array([1. if k[0][0] in 'AF' else 0. for k in K])))
    rng=np.random.default_rng(1);print('random weights',hol(rng.random(33)))
