"""One exercise, with exact enumeration and a stable calculation of tail probabilities."""
from math import comb, sqrt, erfc, log, exp
from itertools import product
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def check(left,right,tol=1e-11):
    np.testing.assert_allclose(left,right,rtol=0,atol=tol)

x,z,a,b,u=np.array([[1,1,-1,-1],[1,1,-1,1],[1,-1,1,-1],[1,1,1,1],[1,-1,-1,1]])
keys=np.array(list(product([-1,1],repeat=4)))
scores=keys@x/2
check(np.unique(scores,return_counts=True)[1],[1,4,6,4,1])
check([scores.mean(),scores.var()],[0,1])
check(np.stack([z,a,b,u])@x/2,[1,0,0,0])
check(np.stack([x,a,b,u])@x/2,[2,0,0,0])
max3=np.array([max(w) for w in product(scores,repeat=3)])
check([sum(max3>1),sum(max3>=1)],[721,2765])
for gap in [1,2,4]:
    print('gap, top probability, loss for a:',gap,1/(1+3*exp(-gap)),log(exp(gap)+3))
check([1/(1+3*exp(-j)) for j in [1,2,4]],[.4754,.7112,.9479],.00005)
for d in [4,8,64]:
    h,other,axis=np.tile([x,z,a],(1,d//4))
    G=np.outer(axis,h)/d
    check([h@other/d,h@other/sqrt(d),h@h/d],[.5,sqrt(d)/2,1])
    check(abs(.2*G),.2/d)
    check(-.2*(axis@G)@np.stack([h,other,axis]).T/d,[-.2,-.1,0])
    check(2*(h@h)/d,2)
delta_B=-.2*np.outer(a,x)/4
check(keys@delta_B.T@a/4,-.2*(keys@x/4))
p_sign=sum(comb(64,j) for j in range(49,65))/2**64
p_normal=.5*erfc(4/sqrt(2))
def exceed(p,m):
    return -np.expm1(m*np.log1p(-p))
check([exceed(p,32768) for p in [p_sign,p_normal]],[.32913783598,.64577383547],1e-9)
print('P(>1), P(>=1) for 3 distractors:',(max3>1).mean(),(max3>=1).mean())
print('32K: ',exceed(p_sign,32768),exceed(p_normal,32768))
fig,(l,r)=plt.subplots(1,2,figsize=(9.6,3.23),layout='constrained')
blue,orange='#005a9f','#c44e28'
J=np.arange(38,55)
l.bar(J,[comb(64,int(j))/2**64 for j in J],color=[blue if j<49 else orange for j in J])
l.axvline(48,ls='--',color='black',lw=1)
l.set(yscale='log',title='64 signs: tie at 48 matches',xlabel='Number of matches',ylabel='Probability mass',xticks=[38,42,46,48,50,54])
l.text(49.1,1e-3,'Strict win',color=orange)
m=2**np.linspace(0,15,301)
for p,c,t in [(p_normal,blue,'Gaussian'),(p_sign,orange,'Random signs')]:
    y=exceed(p,m)
    r.plot(np.log2(m),100*y,color=c,lw=2,label=t)
    r.scatter(15,100*y[-1],color=c,s=18)
    r.text(14.8,100*y[-1]+3,f'{100*y[-1]:.2f}%',ha='right',color=c)
r.set(xticks=[0,4,7,10,12,15],xticklabels=['1','16','128','1K','4K','32K'],xlabel='Independent distractors',ylabel='Strict win probability (%)',ylim=(0,78),title='Does any distractor beat the target?')
r.legend(frameon=False,loc='upper left')
for ax in [l,r]:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.15,axis='y')
fig.savefig(Path(__file__).resolve().parents[1]/'figures/competition.png',dpi=220)
