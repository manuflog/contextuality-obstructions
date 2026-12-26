import json, random
import os; D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'d4_cores_sample.json')
cores=json.load(open(D))['M9']
P=[2**61-1, 2**31-1]
def rank_mod(M,p):
    M=[r[:] for r in M]; rk=0; cols=len(M[0]) if M else 0
    for c in range(cols):
        piv=next((i for i in range(rk,len(M)) if M[i][c]%p),None)
        if piv is None: continue
        M[rk],M[piv]=M[piv],M[rk]; inv=pow(M[rk][c],-1,p)
        M[rk]=[x*inv%p for x in M[rk]]
        for i in range(len(M)):
            if i!=rk and M[i][c]%p:
                f=M[i][c]; M[i]=[(a-f*b)%p for a,b in zip(M[i],M[rk])]
        rk+=1
    return rk
# x = 2i : entries are Gaussian integers a+bi -> pairs
def val(s):
    return {'0':(0,0),'1':(5,0),'-1':(-5,0),'X':(3,4),'-X':(-3,-4)}[s]
for c in cores:
    V=[[val(s) for s in r] for r in c['rays']]; n=len(V)
    def herm(u,v): # sum conj(u)v
        re=sum(a*e+b*f for (a,b),(e,f) in zip(u,v)); im=sum(a*f-b*e for (a,b),(e,f) in zip(u,v)); return re,im
    E=[(i,j) for i in range(n) for j in range(i+1,n) if herm(V[i],V[j])==(0,0)]
    # unknowns w_i = (re 4, im 4) -> 8n ; equation <w_i,v_j> + <v_i,w_j> = 0, complex -> 2 real
    rows=[]
    for i,j in E:
        r1=[0]*(8*n); r2=[0]*(8*n)
        # <w_i,v_j> = sum conj(w)v : w=(p+iq), v=(e+if): conj(w)v = (p e + q f) + i(p f - q e)
        for k in range(4):
            e,f=V[j][k]
            r1[8*i+k]+=e; r1[8*i+4+k]+=f; r2[8*i+k]+=f; r2[8*i+4+k]+=-e
            a,b=V[i][k] # <v_i,w_j>= conj(v)w = (a p + b q) + i(a q - b p)
            r1[8*j+k]+=a; r1[8*j+4+k]+=b; r2[8*j+k]+=-b; r2[8*j+4+k]+=a
        rows+= [r1,r2]
    # trivial motions: w_i = c v_i (c complex) and w_i = A v_i, A in u(4)
    T=[]
    for i in range(n):
        for (cr,ci) in ((1,0),(0,1)):
            t=[0]*(8*n)
            for k in range(4):
                a,b=V[i][k]; t[8*i+k]=cr*a-ci*b; t[8*i+4+k]=cr*b+ci*a
            T.append(t)
    basis=[]
    for p in range(4):
        for q in range(4):
            if p==q: basis.append(('d',p,q))
            elif p<q: basis.append(('s',p,q)); basis.append(('a',p,q))
    for typ,p,q in basis:
        # A anti-Hermitian: 'd': i E_pp ; 's': E_pq - E_qp ; 'a': i(E_pq+E_qp)
        t=[0]*(8*n)
        for i in range(n):
            def add(row,col,cr,ci): # A[row,col] = cr+i ci, contributes A[row,col]*v[col] to w[row]
                a,b=V[i][col]; t[8*i+row]+=cr*a-ci*b; t[8*i+4+row]+=cr*b+ci*a
            if typ=='d': add(p,p,0,1)
            elif typ=='s': add(p,q,1,0); add(q,p,-1,0)
            else: add(p,q,0,1); add(q,p,0,1)
        T.append(t)
    out=[]
    for pr in P:
        rJ=rank_mod(rows,pr); rT=rank_mod(T,pr); rJT=rank_mod(rows+[], pr)
        out.append((8*n-rJ)-rT)
    print(n,len(E),'stored',c['flex'][0],'mod-p flex',out)
