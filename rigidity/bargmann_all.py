import sys, itertools, numpy as np
sys.path.insert(0,'.')
import peres_penrose as PP
from peres_penrose import SLICE, L_herm, L_mul, L_conj
from mpmath import mp, mpf, sqrt as msqrt, polyroots, mpc
mp.dps=50
R2=msqrt(2)
def coeffs(L):
    # L: {(e,): (a,b)} -> dict e -> mp value a+b sqrt2
    return {e[0]: mpf(int(c[0]) if not hasattr(c[0],'numerator') else c[0].numerator)/ (1 if not hasattr(c[0],'denominator') else c[0].denominator) + (mpf(c[1].numerator)/c[1].denominator if hasattr(c[1],'numerator') else mpf(c[1]))*R2 for e,c in L.items()}
def winding_and_mindist(L):
    c=coeffs(L)
    lo,hi=min(c),max(c)
    poly=[c.get(e,0) for e in range(hi,lo-1,-1)]  # highest first, Q(z)=z^{-lo}B
    # strip trailing zeros not needed: lo is min exponent so last coeff nonzero
    if hi==lo: return -0+lo*0, mpf('inf'), 0  # monomial c*z^lo -> winding lo
    roots=polyroots(poly,maxsteps=200,extraprec=200)
    inside=sum(1 for r in roots if abs(r)<1)
    md=min(abs(abs(r)-1) for r in roots)
    return inside+lo, md, len(roots)
n=len(SLICE)
H={}
for a in range(n):
    for b in range(n):
        if a!=b: H[(a,b)]=L_herm(SLICE[a],SLICE[b])
W={}; MD={}
for a,b in itertools.combinations(range(n),2):
    L=H[(a,b)]
    if not L: continue
    c=coeffs(L); lo,hi=min(c),max(c)
    if lo==hi: W[(a,b)]=lo; MD[(a,b)]=mpf('inf'); continue
    w,md,_=winding_and_mindist(L); W[(a,b)]=w; MD[(a,b)]=md
print('rays',n,'nonzero pairs',len(W))
nz=sorted(MD.values())[:8]; print('smallest root distances from |z|=1 among pairs:',[mp.nstr(x,5) for x in nz])
vanish_on_circle=[p for p in MD if MD[p]<mpf('1e-30')]
print('pairs whose inner product vanishes somewhere on the circle (not identically):',len(vanish_on_circle))
tri=0; nonzero=[]; undefined=0
for i,j,k in itertools.combinations(range(n),3):
    ps=[(i,j),(j,k),(i,k)]
    if any(p not in W for p in ps): continue
    tri+=1
    if any(p in vanish_on_circle for p in ps): undefined+=1; continue
    w=W[(i,j)]+W[(j,k)]-W[(i,k)]
    if w!=0: nonzero.append(((i,j,k),w))
print('eligible triples (no pair identically orthogonal):',tri,' with B vanishing somewhere on circle:',undefined,' nonzero winding:',len(nonzero))
print(nonzero[:10])
# independent check: direct argument principle on B for a sample of triples
rng=np.random.default_rng(1)
import cmath
ths=np.linspace(0,2*np.pi,20001)
def Bval(i,j,k,z):
    return PP.L_eval_c(H[(i,j)],[z])*PP.L_eval_c(H[(j,k)],[z])*PP.L_eval_c(H[(k,i)],[z])
alltri=[t for t in itertools.combinations(range(n),3) if all(p in W for p in [(t[0],t[1]),(t[1],t[2]),(t[0],t[2])])]
bad=0
for idx in rng.choice(len(alltri),300,replace=False):
    i,j,k=alltri[idx]
    vals=np.array([Bval(i,j,k,cmath.exp(1j*t)) for t in ths])
    ang=np.unwrap(np.angle(vals)); wn=round((ang[-1]-ang[0])/(2*np.pi))
    exp=W[(i,j)]+W[(j,k)]-W[(i,k)]
    if wn!=exp: bad+=1
print('argument-principle cross-check on 300 random triples: mismatches',bad)

# --- exact certification by a dominant term (Rouche): if |c_m| > sum_{e!=m}|c_e|, winding(B)=m
from fractions import Fraction as Fr
import math
def qabs_gt_sum(c, others):
    # c and others are Z[sqrt2] pairs (a,b) real numbers a+b*sqrt2; decide |c| > sum |o| exactly
    def sgn(x):  # sign of a+b*sqrt2
        a,b=Fr(x[0]),Fr(x[1])
        if b==0: return (a>0)-(a<0)
        if a==0: return (b>0)-(b<0)
        if a>0 and b>0: return 1
        if a<0 and b<0: return -1
        # a and b opposite signs: compare a^2 vs 2b^2
        s = (a*a>2*b*b)-(a*a<2*b*b)
        return s if a>0 else -s
    def ab(x): return x if sgn(x)>=0 else (-Fr(x[0]),-Fr(x[1]))
    tot=(Fr(0),Fr(0))
    for o in others:
        oa=ab(o); tot=(tot[0]+oa[0],tot[1]+oa[1])
    ca=ab(c)
    return sgn((ca[0]-tot[0],ca[1]-tot[1]))>0
cert=0; fail=[]
for (a,b),w in W.items():
    L=H[(a,b)]
    items={e[0]:c for e,c in L.items()}
    ok=False
    for m,c in items.items():
        if qabs_gt_sum(c,[v for e,v in items.items() if e!=m]):
            ok = (m==w); break
    if ok: cert+=1
    else: fail.append((a,b))
print('pairs with winding certified exactly by a dominant term:',cert,'of',len(W),' uncertified:',len(fail))
from collections import Counter
print('winding distribution over the 3472 triples:',sorted(Counter(W[(i,j)]+W[(j,k)]-W[(i,k)] for i,j,k in alltri).items()))
print('paper triples:',[(t,W[(t[0],t[1])]+W[(t[1],t[2])]-W[(t[0],t[2])]) for t in [(0,5,7),(3,17,18),(11,13,22)]])
