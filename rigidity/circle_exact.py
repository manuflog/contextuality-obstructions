import json,sys
import os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
exec(open(os.path.join(HERE,'circle_sep.py')).read().split('# tower cores')[0])
c2=sp.symbols('c2')
def sums(syms,K):
    V=len(syms); ns=[norm(u) for u in syms]; terms=[]
    for i,j in combinations(range(V),2):
        p=pair_poly(syms[i],syms[j])
        if p[1]==0 and p[2]==0: continue
        den=ns[i]*ns[j]; terms.append([sp.Rational(x,den) for x in p])
    return [sp.Poly(sp.expand(sum((t[0]+t[1]*c+t[2]*c**2)**k for t in terms)),c) for k in range(1,K+1)]
def report(name,syms):
    if name=='d6flex':
        P=sums(syms,4)
        D=[sp.Poly(sp.cancel((p.as_expr()-p.as_expr().subs(c,c2))/(c-c2)),c,c2) for p in P[1:]]
        # common zeros of D2,D3,D4 (P1 const)
        R1=sp.Poly(sp.resultant(D[0].as_expr(),D[1].as_expr(),c2),c)
        R2=sp.Poly(sp.resultant(D[0].as_expr(),D[2].as_expr(),c2),c)
        g=sp.gcd(R1,R2)
        print(name,'gcd of resultants degree',g.degree(),'real roots in [-1,1]:',[sp.N(r,8) for r in sp.real_roots(g) if -1<=r<=1] if g.degree()>0 else [])
    else:
        P=sums(syms,3)
        a,b,_=P[0].all_coeffs(); c0=-b/(2*a)
        Q2=sp.Poly(sp.cancel((P[1].as_expr()-P[1].as_expr().subs(c,2*c0-c))/(c-c0)),c)
        Q3=sp.Poly(sp.cancel((P[2].as_expr()-P[2].as_expr().subs(c,2*c0-c))/(c-c0)),c)
        g=sp.gcd(Q2,Q3)
        print(name,'c0=',c0,' gcd degree',g.degree(), 'roots in range:',[sp.N(r,8) for r in sp.real_roots(g) if -1<=r<=1 and -1<=2*c0-r<=1] if g.degree()>0 else [])
R=HERE+'/'
for n,f in [('d6galois','d6galois_core_final.cache.json'),('d8','d8galois_core_final.cache.json'),('d10','d10_core_final.cache.json'),('d12','d12_core_final.cache.json'),('d6flex','d6flex_core_final.cache.json')]:
    report(n,json.load(open(R+f))['core_syms'])
import branch_d4flex as b
done=json.load(open(R+'d4flex_M9_done.cache.json')); g=b.stable_graph('M9',verbose=False)
report('M9',[g['rays'][i] for i in done])
