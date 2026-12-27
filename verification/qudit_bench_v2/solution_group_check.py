"""Finite check of the 15-context family F_d.
(a) Weyl operators satisfy it with signs in {0,d/2}; (b) every Weyl family at d=2^n k is satisfied at 2^n
(random contexts, any m); (c) Todd-Coxeter on the solution group for small d: K central, K^(d/2)=J."""
import sys, random
def sym(u,v): return sum(u[i]*v[i+1]-u[i+1]*v[i] for i in range(0,len(u),2))
def phase(C,N):   # tau_N exponent of the ordered product of W_N(integer lift v); None if not closed/commuting
    A=[0]*len(C[0]); e=0
    for v in C:
        for i in range(0,len(v),2): e+=v[i]*v[i+1]+2*A[i+1]*v[i]
        A=[x+y for x,y in zip(A,v)]
    if any(x%N for x in A) or any(sym(u,v)%N for u in C for v in C): return None
    return e%(2*N)
def fam(d):
    h=d//2
    L=dict(X1=(1,0,0,0),Z1=(0,1,0,0),X2=(0,0,1,0),Z2=(0,0,0,1),Y1=(1,1,0,0),Y2=(0,0,1,1),P=(1,0,0,1),Q=(0,1,1,0),
      R=(1,1,1,1),XX=(1,0,1,0),E2=(1,1,1,0),F2=(1,1,0,1),B=(0,1,0,1),E=(1,0,1,1),F=(0,1,1,1),H1=(h,0,0,0),H2=(0,0,h,0),A=(h,0,h,0),
      M1=(h,0,0,1),M2=(0,1,h,0),T=(h,1,h,1))
    # each context: list of factors whose product equals the last label
    C=[('X1','Z2','P'),('Z1','X2','Q'),('P','Q','R'),('Y1','Y2','R'),('X1','X2','XX'),('Z1','Z2','B'),
       ('X1','Y2','E'),('Z1','Y2','F'),('X2','Y1','E2'),('Z2','Y1','F2'),('X1',)*h+('H1',),('X2',)*h+('H2',),
       ('H1','H2','A'),('H1','Z2','M1'),('H2','Z1','M2'),('M1','M2','T'),('A','B','T')]
    return L,C
def signs(d):
    L,C=fam(d); out=[]
    for c in C:
        w=[L[x] for x in c[:-1]]+[tuple((-a)%d for a in L[c[-1]])]
        p=phase(w,d); assert p in (0,d),(d,c,p)
        # W(-v mod d) vs W(v)^-1
        q=phase([L[c[-1]],w[-1]],d); assert q in (0,d); out.append((p+q)//d%2)
    return out
if "-ab" in sys.argv: sys.argv.remove("-ab")
for d in range(2,130,2): signs(d)
print("(a) F_d valid for all even d<=128; number of contexts",len(fam(4)[1]),"observables",len(fam(4)[0]), "signs d=4",signs(4),"d=8",signs(8))
random.seed(1); n=0
for _ in range(400000):
    k=random.choice([3,5,7,9]); N=random.choice([2,4,8]); d=N*k; m=random.choice([1,2,3])
    u=[random.randrange(d) for _ in range(2*m)]; v=[random.randrange(d) for _ in range(2*m)]
    if random.random()<.7:   # make commuting by scaling
        s=sym(u,v)%d
        import math
        v=[x*(d//math.gcd(s,d))%d for x in v]
    w=[(-a-b)%d for a,b in zip(u,v)]
    p=phase([u,v,w],d)
    if p is None: continue
    q=phase([u,v,w],N); assert q is not None and p%d==0 and q%N==0 and p//d==q//N; n+=1
print("(b) reduction d=2^n k -> 2^n checked on",n,"random closed contexts")
# (c) Todd-Coxeter (HLT) with trivial subgroup
def tc(ng,rels,maxc):
    inv=lambda g:g^1
    T=[[-1]*(2*ng)]; par=[0]
    def find(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    def merge(a,b):
        st=[(a,b)]
        while st:
            a,b=st.pop(); a,b=find(a),find(b)
            if a==b: continue
            if a>b:a,b=b,a
            par[b]=a
            for g in range(2*ng):
                t=T[b][g]
                if t<0: continue
                t=find(t); 
                if T[a][g]<0: T[a][g]=t
                else: st.append((T[a][g],t))
                a2=find(a)
                if T[t][g^1]<0: T[t][g^1]=a2
                else: st.append((T[t][g^1],a2))
    def new(c,g):
        T.append([-1]*(2*ng)); par.append(len(par)); n=len(T)-1
        T[c][g]=n; T[n][g^1]=c
        if n>maxc: raise MemoryError
        return n
    i=0
    while i<len(T):
        for r in rels:
            if find(i)!=i: break
            f=i; a=0; b=i; z=len(r)-1
            while True:
                f=find(f); b=find(b)
                while a<=z and T[f][r[a]]>=0: f=find(T[f][r[a]]); a+=1
                if a>z: 
                    merge(f,b); break
                while z>=a and T[b][r[z]^1]>=0: b=find(T[b][r[z]^1]); z-=1
                if z<a: merge(f,b); break
                if a==z:
                    T[f][r[a]]=b
                    if T[b][r[a]^1]<0: T[b][r[a]^1]=f
                    else: merge(T[b][r[a]^1],f)
                    break
                f=new(f,r[a]); a+=1
        if find(i)==i:
            for g in range(2*ng):
                if T[i][g]<0: new(i,g)
        i+=1
    live=[i for i in range(len(T)) if find(i)==i]; idx={c:j for j,c in enumerate(live)}
    return [[idx[find(T[c][g])] for g in range(2*ng)] for c in live]
def group(d,maxc=3000000):
    L,C=fam(d); sg=signs(d)
    # eliminate defined labels: generators X1 Z1 X2 Z2 Y1 Y2 J
    G={n:i for i,n in enumerate(['X1','Z1','X2','Z2','Y1','Y2','J'])}
    g=lambda n:[2*G[n]]; inv=lambda w:[x^1 for x in reversed(w)]; J=g('J')
    val={n:g(n) for n in G}; rels=[]
    com=lambda a,b:a+b+inv(a)+inv(b)
    for c,s in zip(C,sg):
        fs=c[:-1]; w=sum((val[x] for x in fs),[])+(J if s else [])
        ds=list(dict.fromkeys(fs))
        rels+=[com(val[a],val[b]) for i,a in enumerate(ds) for b in ds[:i]]
        if c[-1] in val: rels.append(w+inv(val[c[-1]]))
        else: val[c[-1]]=w
    rels+=[com(J,g(n)) for n in G if n!='J']+[J+J]
    rels+=[val[n]*d for n in L]
    T=tc(len(G),rels,maxc)
    act=lambda w,x:[x:=T[x][y] for y in w][-1]
    K=com(g('X1'),g('Z1'))
    n=len(T); eq=lambda a,b:all(act(a,x)==act(b,x) for x in range(n))
    cen=all(eq(K+g(z),g(z)+K) for z in G); h=eq(K*(d//2),J)
    o=1
    while not eq(K*o,J+J): o+=1
    print(f"(c) d={d}: |solution group|={n}, K central={cen}, K^(d/2)=J: {h}, order K={o}, J nontrivial={not eq(J,J+J)}",flush=True)
for d in map(int,sys.argv[1:]): group(d)
