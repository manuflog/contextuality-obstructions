# Second program for the Weyl certificates record (Remark 2.3): pool at d=32, d=8/32 attainment, d=16 witnesses.
# Written by the long-computation reviewer, 24 Dec 2026. Run from anywhere; reads files from this folder.
import json,itertools,random,sys,time
import numpy as np
from math import gcd,cos,pi
from collections import Counter
import os
V=RS=QC=os.path.dirname(os.path.abspath(__file__))+os.sep   # repo verification/ folder
def act(v,d,st):            # st=(j1,j2,phase in tau units); tau^{-ab} X^a Z^b
    j,k,p=st;a,b,c,e=v
    p=(p+2*b*j+2*e*k-a*b-c*e)%(2*d)
    return (j+a)%d,(k+c)%d,p
def scalar(word,d):
    j,k=np.meshgrid(np.arange(d),np.arange(d),indexing='ij');st=(j,k,0*j)
    for v in reversed(word):st=act(v,d,st)
    assert (st[0]==j).all() and (st[1]==k).all() and len(np.unique(st[2]))==1
    p=int(st[2][0,0]);return p
def ctxs(p,d):
    p=scalar(p,d);assert p%2==0;return p//2%d
def spec(v,d):
    n=next(n for n in range(1,d+1) if all(n*x%d==0 for x in v));p=scalar([v]*n,d)  # W^n=tau^p
    # eigenvalues omega^j with n*2j=p mod 2d
    return n,p,[j for j in range(d) if (2*n*j-p)%(2*d)==0]
def comm(C,d):
    return all((u[1]*w[0]-u[0]*w[1]+u[3]*w[2]-u[2]*w[3])%d==0 for u,w in itertools.combinations(C,2))
def setup(C,lam,d):
    obs=sorted({v for c in C for v in c});ix={v:i for i,v in enumerate(obs)}
    A=np.zeros((len(C),len(obs)),int)
    for r,c in enumerate(C):
        assert comm(c,d) and all(sum(x)%d==0 for x in zip(*c))
        for v in c:A[r,ix[v]]+=1
    s=np.array([ctxs(c,d) for c in C]);lam=np.array(lam)
    assert ((lam@A)%d==0).all();val=int(lam@s)%d
    print('d',d,'contexts',len(C),'obs',len(obs),'value',val);assert val==d//2
    return A,s,lam,obs
def cap(lam,d):
    cost=[1-cos(2*pi*k/d) for k in range(d)];best={0:(0.,())}
    for i,l in enumerate(lam):
        nb={}
        for r,(c,t) in best.items():
            for k in range(d):
                q=(r+int(l)*k)%d;x=c+cost[k]
                if q not in nb or x<nb[q][0]-1e-13:nb[q]=(x,t+((i,k),) if k else t)
        best=nb
    return best[d//2]
def solve(A,b,d):   # A x=b mod d=2^k; pivot of least valuation, full pivoting
    M=np.hstack([A,b[:,None]])%d;m=A.shape[1];rows=list(range(len(M)));cols=list(range(m));piv=[]
    while rows and cols:
        S=M[np.ix_(rows,cols)];v=np.where(S==0,d,S&-S);i,j=np.unravel_index(v.argmin(),v.shape);q=int(v[i,j])
        if q==d:break
        r,c=rows.pop(i),cols.pop(j);M[r]=M[r]*pow(int(M[r,c])//q,-1,d)%d
        if rows:M[rows]=(M[rows]-(M[rows,c]//q)[:,None]*M[r])%d
        piv.append((r,c,q))
    if any(M[r,m] for r in rows):return None
    x=np.zeros(m,int)
    for r,c,q in reversed(piv):
        t=(M[r,m]-M[r,:m]@x+M[r,c]*x[c])%d
        if t%q:return None    # other free choices not tried here
        x[c]=t//q
    return x
if __name__=='__main__':
    for d,f in((8,V+'cert8_min.json'),(32,RS+'cert32_min.json')):
        it=json.load(open(f))['items'];C=[tuple(tuple(x%d for x in v) for v in i['ctx']) for i in it]
        A,s,lam,obs=setup(C,[i['lam'] for i in it],d);K,pat=cap(lam,d);n=len(C)
        print(' cap',n-K,'pattern',pat[:20],'lam at pattern',[int(lam[i]) for i,_ in pat][:16])
        E=[];e=[]
        for j,v in enumerate(obs):
            N,p,_=spec(v,d);assert p%2==0;r=np.zeros(len(obs),int);r[j]=N;E.append(r);e.append(p//2)
        rnd=random.Random(1);found=None
        for tr in range(20000):
            dl=np.zeros(n,int)
            if d==8:
                w=[i for i in range(n) if lam[i]%8==4];dl[w[tr%len(w)]]=1 if tr<len(w) else -1
            else:
                for i in rnd.sample(range(n),16):dl[i]=1 if lam[i]%32==1 else -1
            if (lam@dl)%d!=d//2:continue
            g=solve(np.vstack([A,E]),np.r_[s+dl,e],d)
            if g is not None:found=g;break
        if found is None:print(' no attaining assignment found');continue
        D=(A@found-s)%d;print(' attained after',tr+1,'tries: score',np.cos(2*pi*D/d).sum(),Counter(D.tolist()),'spectra ok',all(found[j]%d in spec(v,d)[2] for j,v in enumerate(obs)))
    print(' targets',88+2**.5/2,16+16*cos(pi/16))
    F=json.load(open(V+'fiber16_ctxs.json'));l=np.load(V+'cert16_lambda.npy');nz=np.nonzero(l%16)[0]
    C=[tuple(tuple(int(x)%16 for x in v) for v in F[i]) for i in nz];A,s,lam,obs=setup(C,l[nz],16);np.savez(os.path.join(V,'w16.npz'),A=A,s=s)
    c=cos(pi/8);print(' targets',335+28*c,322+39*c+2*c*c,356+7*c)
    for k,h in json.load(open(QC+'d16_witnesses.json')).items():
        g=np.array([int(x,16) for x in h]);D=(A@g-s)%16
        print(' ',k,'score',np.cos(2*pi*D/16).sum(),dict(Counter(D.tolist())),'spectral violations',sum(int(g[j]) not in spec(v,16)[2] for j,v in enumerate(obs)))
    # pool at 32
    pool=set();odd=0;ob=set();per=Counter();xs=[tuple(16*b for b in t) for t in itertools.product((0,1),repeat=4)]
    for c in C:
        m=0;pre=[tuple(tuple(v[i]+x[i] for i in range(4)) for x in xs) for v in c[:-1]]
        for h in itertools.product(*pre):
            last=tuple(-sum(z)%32 for z in zip(*h))
            assert all((a-b)%16==0 for a,b in zip(last,c[-1]))
            w=h+(last,)
            if comm(w,32):
                m+=1;pool.add(tuple(sorted(w)));ob.update(w);odd+=ctxs(w,32)%2
        per[len(c),m]+=1
    print('pool',len(pool),'obs',len(ob),'odd phases',odd,'lifts per context',dict(per))
    it=json.load(open(RS+'cert32_min.json'))['items'];print('certificate contexts in pool',sum(tuple(sorted(tuple(x%32 for x in v) for v in i['ctx'])) in pool for i in it),'integer kernel',)
