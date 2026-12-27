import numpy as np, itertools
def flex(V,E,tol=1e-9,full=False):
    """V: n x d complex rays; E: list of edges. returns flex_C, and (rank J, dim ker, triv rank)"""
    V=np.array(V,complex); n,d=V.shape
    rows=[]
    def var(i,vec):  # real row for real-linear functional w -> Re sum conj(vec) . w_i ; variables (Re w, Im w)
        r=np.zeros(2*n*d); r[2*i*d:2*i*d+d]=vec.real; r[2*i*d+d:2*i*d+2*d]=vec.imag; return r
    for i,j in E:
        # <w_i,v_j>+<v_i,w_j> = conj(w_i).v_j + conj(v_i).w_j ; real and imaginary parts
        # Re: Re(conj(w_i).v_j) = w_i.re*v_j.re + w_i.im*v_j.im ; 
        rows.append(var(i,V[j])+var(j,V[i]))
        # Im(conj(w_i).v_j) = w_i.re*v_j.im - w_i.im*v_j.re ; Im(conj(v_i).w_j)= v_i.re*w_j.im - v_i.im*w_j.re
        r=np.zeros(2*n*d)
        r[2*i*d:2*i*d+d]+=V[j].imag; r[2*i*d+d:2*i*d+2*d]+=-V[j].real
        r[2*j*d:2*j*d+d]+=-V[i].imag; r[2*j*d+d:2*j*d+2*d]+=V[i].real
        rows.append(r)
    for i in range(n): rows.append(var(i,V[i]))
    J=np.array(rows); sv=np.linalg.svd(J,compute_uv=False); rank=int((sv>tol*sv[0]).sum())
    # trivial: phases + u(d)
    T=[]
    for i in range(n):
        w=np.zeros((n,d),complex); w[i]=1j*V[i]; T.append(np.concatenate([np.concatenate([x.real,x.imag]) for x in w]))
    for a in range(d):
        for b in range(d):
            for kind in (0,1):
                A=np.zeros((d,d),complex)
                if a==b:
                    if kind: continue
                    A[a,a]=1j
                elif a<b:
                    if kind==0: A[a,b]=1;A[b,a]=-1
                    else: A[a,b]=1j;A[b,a]=1j
                else: continue
                w=V@A.T; T.append(np.concatenate([np.concatenate([x.real,x.imag]) for x in w]))
    T=np.array(T); assert np.abs(J@T.T).max()<1e-8
    st=np.linalg.svd(T,compute_uv=False); tr=int((st>tol*st[0]).sum())
    ker=2*n*d-rank
    return (ker-tr,rank,ker,tr)
def graph(V,tol=1e-9):
    V=np.array(V,complex); n=len(V)
    return [(i,j) for i in range(n) for j in range(i+1,n) if abs(np.vdot(V[i],V[j]))<tol]
def rand_cycle(n,d,rng):
    # generic faithful realization of C_n in C^d: sequentially choose v_k orth to v_{k-1}; last orth to v_{n-2} and v_0
    V=[rng.normal(size=d)+1j*rng.normal(size=d)]
    for k in range(1,n):
        x=rng.normal(size=d)+1j*rng.normal(size=d)
        cons=[V[k-1]]+([V[0]] if k==n-1 else [])
        Q,_=np.linalg.qr(np.array(cons).T)
        x=x-Q@(Q.conj().T@x); V.append(x/np.linalg.norm(x))
    return np.array(V)
if __name__=="__main__":
    rng=np.random.default_rng(0)
    for n,d in [(5,3),(6,3),(7,3),(8,3),(12,3),(5,4),(6,4),(7,4),(5,5),(6,5),(7,5),(6,6),(8,6),(9,7)]:
        V=rand_cycle(n,d,rng); E=[(i,(i+1)%n) for i in range(n)]
        G=graph(V); assert sorted(tuple(sorted(e)) for e in E)==sorted(G),'not faithful'
        f=flex(V,E); print(n,d,'flex',f[0],'law',2*(d-2)*n-(d*d-1),'OK' if f[0]==2*(d-2)*n-(d*d-1) else 'MISMATCH', 'span',np.linalg.matrix_rank(V))
    # C4 in d=4
    V=rand_cycle(4,4,rng); print('C4 d=4',flex(V,[(i,(i+1)%4) for i in range(4)]))
    # Yu-Oh
    z=[(1,0,0),(0,1,0),(0,0,1)]; y=[(0,1,1),(0,1,-1),(1,0,1),(1,0,-1),(1,1,0),(1,-1,0)]; h=[(1,1,1),(-1,1,1),(1,-1,1),(1,1,-1)]
    YO=np.array(z+y+h,float); YO/=np.linalg.norm(YO,axis=1)[:,None]
    E=graph(YO); print('YuOh',len(E),flex(YO,E))
    Y12=np.delete(YO,9,axis=0); E=graph(Y12); print('YuOh-h0',len(E),flex(Y12,E))
    # alpha and chi_f of Y12
    n=12; adj=np.zeros((n,n),bool)
    for i,j in E: adj[i,j]=adj[j,i]=True
    ind=[S for r in range(1,7) for S in itertools.combinations(range(n),r) if not any(adj[a,b] for a,b in itertools.combinations(S,2))]
    print('alpha',max(len(S) for S in ind))
    from scipy.optimize import linprog
    A=np.zeros((n,len(ind)))
    for k,S in enumerate(ind): A[list(S),k]=1
    res=linprog(np.ones(len(ind)),A_ub=-A,b_ub=-np.ones(n),bounds=(0,None)); print('chi_f',res.fun)
