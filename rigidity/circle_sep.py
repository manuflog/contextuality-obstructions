import json,sys
from fractions import Fraction as Fr
from itertools import combinations
sys.path.insert(0,'.')
import sympy as sp
def ent(sym):
    # returns (int, xcoef): value = int + xcoef*X
    return {'0':(0,0),'1':(1,0),'-1':(-1,0),'X':(0,1),'-X':(0,-1)}[sym]
def pair_poly(u,v):
    a=b=bb=0  # a + b X + bb Xbar
    for su,sv in zip(u,v):
        iu,xu=ent(su); iv,xv=ent(sv)
        # conj(u)=iu + xu Xbar ; v = iv + xv X
        a+=iu*iv + xu*xv     # Xbar*X = 1
        b+=iu*xv
        bb+=xu*iv
    # |z|^2 = a^2+b^2+bb^2 + 2a(b+bb)c + 2 b bb (2c^2-1)
    return (a*a+b*b+bb*bb-2*b*bb, 2*a*(b+bb), 4*b*bb)  # coeffs of 1, c, c^2
def norm(u):
    return sum(ent(s)[0]**2+ent(s)[1]**2 for s in u)
c=sp.symbols('c')
def analyse(name,syms):
    V=len(syms); ns=[norm(u) for u in syms]
    terms=[]
    for i,j in combinations(range(V),2):
        p0,p1,p2=pair_poly(syms[i],syms[j])
        if p1==0 and p2==0: continue  # constant entries don't help monotonicity
        den=ns[i]*ns[j]
        terms.append((Fr(p0,den),Fr(p1,den),Fr(p2,den)))
    out={}
    for k in (1,2,3):
        f=sum((sp.Rational(t[0].numerator,t[0].denominator)+sp.Rational(t[1].numerator,t[1].denominator)*c+sp.Rational(t[2].numerator,t[2].denominator)*c**2)**k for t in terms)
        f=sp.expand(f)
        df=sp.Poly(sp.diff(f,c),c)
        if df.is_zero: out[k]='constant'; continue
        roots=[r for r in sp.real_roots(df) if -1<r<1]
        out[k]=('monotone on (-1,1)' if not roots else f'critical points in (-1,1): {[sp.N(r,6) for r in roots]}')
        if not roots:
            print(name,'V',V,'varying pairs',len(terms),'k',k,out[k],' f(-1)=',sp.N(f.subs(c,-1),12),' f(1)=',sp.N(f.subs(c,1),12)); return k
    print(name,'V',V,'varying pairs',len(terms),out); return None
# tower cores
for f in ['d6galois_core_final.cache.json','d8galois_core_final.cache.json','d10_core_final.cache.json','d12_core_final.cache.json','d6flex_core_final.cache.json']:
    d=json.load(open(f)); analyse(f,d['core_syms'])
# M9
import branch_d4flex as b
done=json.load(open('d4flex_M9_done.cache.json')); g=b.stable_graph('M9',verbose=False)
analyse('M9 d=4 core',[g['rays'][i] for i in done])
