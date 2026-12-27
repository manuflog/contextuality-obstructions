import os,sys; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
exec(open(os.path.join(HERE,'detlib.py')).read())
def dpoly(i,c):
    R={};I={}
    for kk,mc in fam[i][c].items():
        e=kk[0]; a,b=int(mc[0]),int(mc[1])
        for part,val in ((0,a),(1,b)):
            if e==0: rr=[0,0,0]; ii=[0,0,0]
            else: rr=[0,-2*val,0]; ii=[e*val,0,-e*val]
            R[part]=[x+y for x,y in zip(R.get(part,[0,0,0]),rr)]; I[part]=[x+y for x,y in zip(I.get(part,[0,0,0]),ii)]
    z=[0,0,0]; return [R.get(0,z),R.get(1,z)],[I.get(0,z),I.get(1,z)]
zero=lambda:[[0,0,0],[0,0,0]]
def addto(e,src,sgn=1):
    for p in range(2):
        for k in range(3): e[p][k]+=sgn*src[p][k]
WP=[]
for i in range(1,V):
    t_=[zero() for _ in range(n)]
    for c in range(d): Pi,Qi=CP[i][c]; addto(t_[idx(i,c,0)],Qi,-1); addto(t_[idx(i,c,1)],Pi)
    WP.append(t_)
for a in range(d):
    t_=[zero() for _ in range(n)]
    for i in range(V): Pi,Qi=CP[i][a]; addto(t_[idx(i,a,0)],Qi,-1); addto(t_[idx(i,a,1)],Pi)
    WP.append(t_)
for a in range(d):
    for b in range(a+1,d):
        t_=[zero() for _ in range(n)]; s_=[zero() for _ in range(n)]
        for i in range(V):
            Pa,Qa=CP[i][a]; Pb,Qb=CP[i][b]
            addto(t_[idx(i,a,0)],Pb); addto(t_[idx(i,a,1)],Qb); addto(t_[idx(i,b,0)],Pa,-1); addto(t_[idx(i,b,1)],Qa,-1)
            addto(s_[idx(i,a,0)],Qb,-1); addto(s_[idx(i,a,1)],Pb); addto(s_[idx(i,b,0)],Qa,-1); addto(s_[idx(i,b,1)],Pa)
        WP+=[t_,s_]
w=[zero() for _ in range(n)]
for i in range(V):
    for c in range(d): Ri,Ii=dpoly(i,c); addto(w[idx(i,c,0)],Ri); addto(w[idx(i,c,1)],Ii)
WP.append(w)
tt=0.37; th=2*math.atan(tt)
Wf=np.array([[ (sum(e[0][k]*tt**k for k in range(3))+math.sqrt(2)*sum(e[1][k]*tt**k for k in range(3)))/(1+tt*tt) for e in row] for row in WP])
assert np.max(np.abs(Wf-W(th)))<1e-12, np.max(np.abs(Wf-W(th)))

W0=W(1.1); cols=pivots(W0,42)
sub=[[WP[r][c] for c in cols] for r in range(42)]
exact_det(sub,42,'NpolyW.txt')
