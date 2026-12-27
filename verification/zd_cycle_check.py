"""Z_d-cycle check for closed-triple Weyl families (two qudits), independent of criterion.py.
Convention: W(v)=tau^{-q(v)} X^a1 Z^b1 (x) X^a2 Z^b2, tau=e^{i pi/d}, <u,v>=sum(u_b v_a - u_a v_b).
For every Z_d left-kernel vector u (u^T A = 0 mod d): checks u.s = (d/2)(u.b) mod d, reports
contextuality (some u.s != 0) and whether a mod-2 cycle has odd u.b (the mod-2 test).
Usage: python3 zd_cycle_check.py paperB_certs.json"""
import numpy as np, itertools, json, sys
def weyl(d):
    X=np.roll(np.eye(d),1,0); Z=np.diag(np.exp(2j*np.pi*np.arange(d)/d)); tau=np.exp(1j*np.pi/d)
    P=lambda a,b: np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b)
    return lambda v: tau**(-(v[0]*v[1]+v[2]*v[3]))*np.kron(P(v[0],v[1]),P(v[2],v[3]))
def pair(u,v): return u[1]*v[0]-u[0]*v[1]+u[3]*v[2]-u[2]*v[3]
def analyse(fam,d):
    W=weyl(d); obs=sorted({t for C in fam for t in C}); oi={t:i for i,t in enumerate(obs)}; R=len(fam)
    A=np.zeros((R,len(obs)),np.int64); s=np.zeros(R,np.int64); b=np.zeros(R,np.int64)
    for r,C in enumerate(fam):
        M=np.eye(d*d,dtype=complex)
        for t in C: M=M@W(t)
        c=M[0,0]; assert np.allclose(M,c*np.eye(d*d)), 'context does not multiply to a scalar'
        s[r]=round(np.angle(c)/(2*np.pi/d))%d
        b[r]=sum(pair(C[i],C[j])//d for i in range(len(C)) for j in range(i+1,len(C)))%2
        for t in C: A[r,oi[t]]+=1
    ctx=False; ident=True
    for start in range(0,d**R,1<<20):
        idx=np.arange(start,min(d**R,start+(1<<20)),dtype=np.int64)
        y=np.stack([(idx//d**(R-1-j))%d for j in range(R)],1)
        K=y[((y@A)%d==0).all(1)]
        ctx|=bool(((K@s)%d!=0).any()); ident&=bool(((K@s)%d==((d//2)*((K@b)%2))).all())
    Y2=np.array(list(itertools.product(range(2),repeat=R)),dtype=np.int64)
    K2=Y2[((Y2@(A%2))%2==0).all(1)]
    return dict(contextual_over_Zd=ctx, identity_us_eq_half_d_ub=ident, mod2_test_fires=bool(((K2@b)%2==1).any()))
if __name__=='__main__':
    D=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'paperB_certs.json'))
    for k,d in [('mod2_false_positive_d4',4),('mod2_false_positive_d8',8)]:
        print(k, analyse([[tuple(v) for v in C] for C in D[k]['contexts']],d))
