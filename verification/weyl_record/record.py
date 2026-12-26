"""Independent re-check for the technical record. Integers mod d; own solver and own dynamic program (floats only to compare cosine costs)."""
from lib16 import *
from itertools import product
def solve(A,b,p):                      # A g = b mod p=2^n ; returns g or None
    A=[[x%p for x in r]+[y%p] for r,y in zip(A,b)]; n=len(A[0])-1; v=lambda x:p if x==0 else (x&-x); rows=list(range(len(A))); piv=[]; cols=set(range(n)); M=np.array(A,dtype=np.int64)
    while rows and cols:
        cl=sorted(cols); S=M[np.ix_(rows,cl)]; val=np.where(S==0,p,S&-S); i,j=np.unravel_index(val.argmin(),val.shape)
        if S[i,j]==0: break
        r,c=rows[i],cl[j]; q=int(val[i,j]); u=int(M[r,c])//q; M[r]=M[r]*pow(u,-1,p)%p     # pivot q; all other entries divisible by q
        for t in rows:
            if t!=r and M[t,c]: M[t]=(M[t]-(int(M[t,c])//q)*M[r])%p
        rows.remove(r); cols.remove(c); piv.append((r,c,q))
    if any(M[r,n]%p for r in rows): return None
    g=np.zeros(n,dtype=np.int64)
    for r,c,q in reversed(piv):
        y=int((M[r,n]-M[r,:n]@g+M[r,c]*g[c])%p)
        if y%q: return None
        g[c]=y//q
    return g
def cap(lam,d):                        # min total cost of deficits with sum lam*delta = d/2 mod d
    c=1-np.cos(2*np.pi*np.arange(d)/d); D=np.full(d,np.inf); D[0]=0
    for l in lam:
        E=np.full(d,np.inf)
        for x in range(d): E=np.minimum(E,np.roll(D,l*x%d)+c[x])
        D=E
    return D[d//2]
J=lambda f:json.load(open(R+f)); sg=-1
def fam(n,d):
    if n=='cert16': F=J('fiber16_ctxs.json'); l=np.load(R+'cert16_lambda.npy'); nz=np.nonzero(l%16)[0]; C=[F[i] for i in nz]; lam=[int(l[i])%16 for i in nz]
    else: z=J(n+'_min.json')['items']; C=[i['ctx'] for i in z]; lam=[i['lam']%d for i in z]
    V=sorted({tuple(v) for c in C for v in c}); ix={v:i for i,v in enumerate(V)}; A=np.zeros((len(C),len(V)),int)
    for r,c in enumerate(C):
        for v in c: A[r,ix[tuple(v)]]+=1
    return C,lam,V,A,[scal(c,d,sg) for c in C]
for n,d in (('cert8',8),('cert16',16),('cert32',32)):
    C,lam,V,A,s=fam(n,d); K=cap(lam,d); print(n,len(C),len(V),'cap',len(C)-K,'solvable without deficits:',solve(A,s,d) is not None)
    if n=='cert8':
        for i,l in enumerate(lam):
            if l==4:
                b=list(s); b[i]+=1; g=solve(A,b,8)
                if g is not None:
                    dv=(A@g-np.array(s))%8; print(' single unit deficit attained, S =',np.cos(2*np.pi*dv/8).sum(),'target',88+2**.5/2); break
    if n=='cert32':
        rng=np.random.default_rng(0); ok=0
        for t in range(300):
            I=rng.permutation(32)[:16]; b=np.array(s)
            for i in I: b[i]+=1 if lam[i]==1 else -1
            g=solve(A,b,32)
            if g is not None:
                dv=(A@g-np.array(s))%32; ok+=1; best=np.cos(2*np.pi*dv/32).sum()
                bad=sum(int(g[j]) not in spec(V[j],32,sg) for j in range(len(V))); m=min(bad,m) if ok>1 else bad
        print(' sixteen unit deficits: solvable',ok,'of 300; S =',best if ok else None,'target',16+16*np.cos(np.pi/16),'fewest spectral violations',m if ok else None)
# d=16 scores are lift independent: shift assignment by sum ab
F,lam,V,A,s=fam('cert16',16); sp=[scal(c,16,1) for c in F]
for name,w in json.load(open(sys.argv[2])).items():
    g=np.array([int(x,16) for x in w]); h=np.array([x+v[0]*v[1]+v[2]*v[3] for x,v in zip(g,V)])%16
    print('d=16',name,[float(np.cos(2*np.pi*((A@q-np.array(t))%16)/16).sum()) for q,t in ((g,s),(h,sp))],'violations',[sum(int(q[j]) not in spec(V[j],16,z) for j in range(len(V))) for q,z in ((g,-1),(h,1))])
# even scaling certifies nothing in either lift
for n,d in (('cert4',4),('cert8',8),('cert16',16),('cert32',32)):
    C,_,V,A,_=fam(n,d)
    for k in (2,4):
        D=k*d; s=[scal([[k*x for x in v] for v in c],D,-1) for c in C]; g=np.array([-k*k*(v[0]*v[1]+v[2]*v[3]) for v in V])%D
        print(n,'x',k,'phases',sorted(set(s))[:6],'solved by g=-k^2 ab:',((A@g-np.array(s))%D==0).all())
# one qudit: all closed commuting triples and quadruples
for d in (2,4,6,8,10,12):
    L=[v for v in product(range(d),repeat=2) if v!=(0,0)]; ix={v:i for i,v in enumerate(L)}; rows=[]; b=[]
    for i,u in enumerate(L):
        for v in L[i:]:
            w=((-u[0]-v[0])%d,(-u[1]-v[1])%d)
            if comm(u,v,d) and w!=(0,0) and L.index(w)>=ix[v]: r=[0]*len(L); r[ix[u]]+=1; r[ix[v]]+=1; r[ix[w]]+=1; rows.append(r); b.append(scal([u,v,w],d,1))
            elif comm(u,v,d) and w==(0,0): r=[0]*len(L); r[ix[u]]+=1; r[ix[v]]+=1; rows.append(r); b.append(scal([u,v],d,1))
    p=d&-d; q=d//p; g=solve(rows,[p//2 if x else 0 for x in b],p)     # 2-part; odd part: s=0 or d/2 so take multiples of q
    if g is not None: G=q*np.array(g)%d; print('one qudit d',d,len(rows),'contexts; global assignment',((np.array(rows)@G-np.array(b))%d==0).all())
    else: print('one qudit d',d,len(rows),'contexts; NO assignment')

# caps from weights that only share the value class
f=lambda l,d:6-cap(l,d)
print('d=6 parity cap',f([3]*6,6),5.5,' true',f([1,1,1,5,5,5],6),4.5); print('d=10',f([5]*6,10),5+np.cos(np.pi/5),' true',f([1,1,1,9,9,9],10),(9+5*5**.5)/4); print('d=12',f([3,9,9,3,9,3],12),4+3**.5,' true',f([1,11,11,1,11,1],12),3*3**.5); print('d=20 true',f([1,19,19,1,19,1],20),2*np.cos(np.pi/10)+4*np.cos(np.pi/5))
# cert8, cert32 maxima with exact spectra imposed: the spectrum condition n_v g(v) = c_v is linear
for n,d in (('cert8',8),('cert32',32)):
    C,lam,V,A,s=fam(n,d); X=[]; Y=[]
    for j,v in enumerate(V):
        S=sorted(spec(v,d,-1)); nn=len(S); o=d//nn if nn<d else 1; order=nn; r=[0]*len(V); r[j]=order; X.append(r); Y.append(order*S[0]%d); assert all(order*x%d==Y[-1] for x in S) and sum(order*x%d==Y[-1] for x in range(d))==nn
    T=np.vstack([A,X]); ok=[]
    if n=='cert8': tries=[(i,e) for i,l in enumerate(lam) if l==4 for e in (1,-1)]
    else: tries=range(20)
    rng=np.random.default_rng(1)
    for t in tries:
        b=np.array(s)
        if n=='cert8': b[t[0]]+=t[1]
        else:
            for i in rng.permutation(32)[:16]: b[i]+=1 if lam[i]==1 else -1
        g=solve(T,list(b)+Y,d)
        if g is not None: dv=(A@g-np.array(s))%d; ok.append((float(np.cos(2*np.pi*dv/d).sum()),sum(int(g[j]) not in spec(V[j],d,-1) for j in range(len(V)))))
    print(n,'spectra imposed: solvable',len(ok),'of',len(tries),ok[:1])
