"""cert16 upper bound: which cheapest deficit patterns are realizable? A deficit vector delta is realizable iff t.(s+delta)=0 mod 16 for every left-kernel row t of A.
Meet in the middle on a 64-bit linear hash (16 random kernel combinations, 4 bits each). A miss is exact; a hit would need a check."""
import json,numpy as np,time,sys; t0=time.time(); R=sys.argv[1]
def scal(c,d,sg=-1):
    e=0;b=[0,0]
    for v in c:
        for i in (0,1): e+=sg*v[2*i]*v[2*i+1]+2*b[i]*v[2*i]; b[i]+=v[2*i+1]
    return (e//2)%d
F=json.load(open(R+'fiber16_ctxs.json')); l=np.load(R+'cert16_lambda.npy')%16; C=[F[i] for i in np.nonzero(l)[0]]; lam=l[l!=0].astype(np.int64)
V=sorted({tuple(v) for c in C for v in c}); ix={v:i for i,v in enumerate(V)}; n=len(C); A=np.zeros((n,len(V)),np.int64)
for r,c in enumerate(C):
    for v in c: A[r,ix[tuple(v)]]+=1
s=np.array([scal(c,16) for c in C])
# left kernel mod 16 by row reduction of [A|I]; rows with zero A-part (times the power of 2 that kills the pivot) generate it
M=np.hstack([A,np.eye(n,dtype=np.int64)])%16; m=len(V); rows=list(range(n)); cols=list(range(m)); ker=[]
while rows:
    S=M[np.ix_(rows,cols)]; val=np.where(S==0,16,S&-S); i,j=np.unravel_index(val.argmin(),val.shape); q=int(val[i,j])
    if q==16: break
    r,c=rows[i],cols[j]; M[r]=M[r]*pow(int(M[r,c])//q,-1,16)%16
    f=M[rows,c]//q; f[i]=0; M[rows]=(M[rows]-f[:,None]*M[r])%16
    ker.append(M[r]*(16//q)%16) if q>1 else None   # (16/q)*row still has A-part divisible by 16 (q divides the whole remaining row)
    rows.remove(r); cols.remove(c)
ker+= [M[r] for r in rows]; T=np.array(ker)[:,m:]; assert ((T@A)%16==0).all(); assert np.all(np.array(ker)[:,:m]%16==0)
print('kernel generators',len(T),'s realizable?',((T@s)%16==0).all())
rng=np.random.default_rng(7); H=(rng.integers(0,16,(16,len(T)))@T)%16
pack=lambda x:sum((x[k].astype(np.uint64)&np.uint64(15))<<np.uint64(4*k) for k in range(16)); m7=np.uint64(0x7777777777777777); m8=np.uint64(0x8888888888888888)
add=lambda a,b:((a&m7)+(b&m7))^((a^b)&m8)
U=np.hstack([H,-H])%16; h1=pack(U); h2=pack(2*U%16); tgt=pack((-(H@s)%16)[:,None])[0]; neg=lambda a:add(~a,np.uint64(0x1111111111111111))
N=2*n; z=np.uint64(0); one=np.r_[h1,z]; i,j=np.triu_indices(N+1); pair=np.unique(add(one[i],one[j]))   # sums of 0,1,2 units (also double units)
def hits(x):
    p=np.searchsorted(pair,x); p[p==len(pair)]=0; return int((pair[p]==x).sum())
def need(a): return add(np.broadcast_to(tgt,a.shape).copy(),neg(a))
if len(sys.argv)>2:   # positive control: plant a target made of k units
    k=int(sys.argv[2]); q=rng.integers(0,2*n,k); tgt=pack((U[:,q].sum(1)%16)[:,None])[0]; print('CONTROL: planted',k,'units')
print('0-2 units:',hits(np.array([tgt])),' up to 4:',hits(need(pair)))
print('one +-2 and up to 2 units:',hits(need(h2)),' and up to 3:',hits(need(add(h2[:,None],one[None,:]).ravel())),' and up to 4:','skipped')
print('two +-2 and up to 2 units:',hits(need(add(h2[:,None],h2[None,:]).ravel())))
# triples a<=b<=c of units including zeros
tri=np.concatenate([add(h1[a:,None][:0].ravel(),z) if 0 else add(add(np.full(N-a,h1[a]),h1[a:])[:,None],one[None,a:]).ravel() if 0 else add(h1[a],np.unique(add(one[a:][np.triu_indices(N+1-a)[0]],one[a:][np.triu_indices(N+1-a)[1]]))) for a in range(0)]) if 0 else None
c5=0; keep=[]
for a in range(N):
    x=add(np.full(len(pair),h1[a]),pair); c5+=hits(need(x)); keep.append(x[x>=0]) if 0 else None
print('up to 5 units:',c5,round(time.time()-t0,1),'s',flush=True)
# exactly six: triples i<=j<=k
iu=i[(i<N)&(j<N)]; ju=j[(i<N)&(j<N)]; ps=add(h1[iu],h1[ju]); parts=[add(ps[iu>=a],np.full((iu>=a).sum(),h1[a])) for a in range(N)]; tr=np.concatenate(parts); del parts; tr.sort(); print('triples',len(tr),round(time.time()-t0,1),flush=True)
o=need(tr); o.sort(); k=0; hit=0; step=1<<22
for a in range(0,len(o),step): y=o[a:a+step]; p=np.searchsorted(tr,y); p[p==len(tr)]=0; hit+=int((tr[p]==y).sum())
c=1-np.cos(np.pi/8*np.arange(9)); print('six units:',hit,round(time.time()-t0,1),'s'); print('scores: 6 units',363-6*c[1],' one 2 + 3 units',363-c[2]-3*c[1],' 7 units',363-7*c[1],' two 2s',363-2*c[2],' one 3 + ',363-c[3])
