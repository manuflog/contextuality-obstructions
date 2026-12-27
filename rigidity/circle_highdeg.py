# Higher-degree ring points of the Peres-Penrose circle: alphabet {0,±1,±z^2,±z^-2,±x,±xbar}, x=sqrt2 z, |z|=1
import sympy as sp
X=sp.symbols('X')
def mp(e): return sp.minimal_polynomial(e,X)
def check(z):
    x=sp.sqrt(2)*z; ents=[z**2,1/z**2,x,2/x]
    polys=[sp.Poly(mp(sp.nsimplify(sp.expand_complex(e))),X) for e in ents]
    integral=all(p.is_monic and all(c.is_integer for c in p.all_coeffs()) for p in polys)
    return integral, polys[2].degree(), polys[2].as_expr()
print('theta = k*pi/n, gcd(k,2n)=1 representative k=1 (and k=3 for n=4):')
for n in range(1,13):
    th=sp.pi/n
    z=sp.exp(sp.I*th)
    ok,deg,m=check(z)
    print(f'n={n:2d} theta=pi/{n}: integral={ok} deg[Q(x):Q]={deg} minpoly(x)={m}')
# non-torsion unit: root of Salem quartic on the unit circle
t=sp.symbols('t'); S=t**4-t**3-t**2-t+1
rts=[r for r in sp.Poly(S,t).nroots(n=30) if abs(abs(r)-1)<1e-20]
print('Salem quartic unimodular roots',rts)
u=sp.CRootOf(S,[i for i,r in enumerate(sp.Poly(S,t).all_roots()) if abs(abs(complex(sp.N(r)))-1)<1e-12][0])
# x^2=2u => minpoly of x: Res_u(S(u), x^2-2u)
mx=sp.factor_list(sp.resultant(S.subs(t,X**2/2)*16,1,X) if False else sp.expand(16*S.subs(t,X**2/2)),X)
print('minpoly of x for Salem point (factors of 16 S(X^2/2)):',mx)
th=sp.N(sp.arg(complex(rts[0]))/2,20); print('theta =',th,'rad; theta/pi =',sp.N(th/sp.pi,20))
# non-unit example: e^{i theta}=(3+4i)/5
z=(3+4*sp.I)/5; print('(3+4i)/5:',check(z)[0])
# d=7 point z^2=(-3+sqrt(-7))/4
u7=(-3+sp.sqrt(-7))/4; print('d=7 z^2 minpoly',mp(u7))
