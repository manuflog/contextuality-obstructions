# Rounds needed to reject "loss probability >= q0" at false-positive rate 1e-3 with 95% success, white noise eps on the ideal d=4 strategy.
from scipy.stats import binom
q0=0.0019957  # as printed in the paper (rounded down)
for eps in (0.0005,0.001,0.002):
    q=11/16*eps; k=0
    while True:
        lo,hi=1,10**7                      # least n with P(Bin(n,q0)<=k)<=1e-3
        while lo<hi:
            m=(lo+hi)//2
            if binom.cdf(k,m,q0)<=1e-3: hi=m
            else: lo=m+1
        if binom.cdf(k,lo,q)>=.95: break
        k+=1
    print(f'noise {eps:.2%}: rounds {lo}, allowed losses {k}, success {binom.cdf(k,lo,q):.4f}')
from math import log
print('no loss allowed, perfect device:',log(1000)/q0,' against proven gap:',log(1000)/1e-12)
