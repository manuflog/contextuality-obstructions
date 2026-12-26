# Exact worst-case error budget for the "almost orthogonal vectors" step, all pairs g!=g'.
# Units of eta. Letters: X1,Z1,X2,Z2. Base costs on psi (hand-derived): context swap 4; X^2 Z:26 ; X Z^2:258.
import itertools
L=['X1','Z1','X2','Z2']
def word(g): return [L[i] for i in range(4) for _ in range(g[i])]
def sq_past(sq,letters_left,r):
    """move the square of letter sq leftwards past the list letters_left (rightmost first); r letters stand to its right"""
    cost=0; ll=list(letters_left); i=0
    while i<len(ll):
        a=ll[i]
        if a==sq: i+=1; r+=1; continue
        if a[1]!=sq[1]: cost+=(4+2*(r+1))+(4+2*r); i+=1; r+=1; continue
        # same qudit, other letter
        one=258 if sq[0]=='Z' else 26           # Z^2 past X:258 ; X^2 past Z:26
        if i+1<len(ll) and ll[i+1]==a:
            # past a^2 : sq is two letters. a=X: X^2 Z twice; a=Z: Z^2 X twice (258)
            two=(26 if a[0]=='X' else 258); best=min(two+2*(r+1)+two+2*r, one+2*r+one+2*(r+1))
            cost+=best; i+=2; r+=2
        else: cost+=one+2*r; i+=1; r+=1
    return cost
odd=0
for g in itertools.product(range(4),repeat=4):
    w=word(g)[::-1]
    for c in ('Z1','Z2'): odd=max(odd,sq_past(c,w,0))
print('odd case, c=Z_i^2: through one word <=',odd,' overlap <=',(4+2*odd+54)/2)
worst=(0,)
for g in itertools.product(range(4),repeat=4):
    for h in itertools.product(range(4),repeat=4):
        if g>=h or any((a-b)%2 for a,b in zip(g,h)): continue
        tot=0
        com=[min(a,b) for a,b in zip(g,h)]
        for u in (g,h):
            cur=list(u); 
            # pull squares in order X1,Z1,X2,Z2; those already pulled are gone from the word
            for i in range(4):
                if u[i]>com[i]:
                    cur[i]-=2; left=[L[k] for k in range(i+1) for _ in range(cur[k])][::-1]
                    # place the square just left of the remaining equal letters
                    r=sum(cur[i:]); 
                    tot+=sq_past(L[i],[x for x in left if x!=L[i]],r)
        mv=2*sum(com)
        if tot+mv>worst[0]: worst=(tot+mv,tot,mv,g,h)
print('even case: pull+move worst',worst,' overlap <=',worst[0]+161)
from math import sqrt
for C in (1000,1100,1200):
    eta=12*sqrt(1e-12); print(C,256**2*(1-24*eta)**2/(256+256*255*(C*eta)**2),'needs >225')
