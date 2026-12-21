"""Run after extraction. Deterministic numerical checks and four equation-based figures."""
import numpy as np
from math import log, sqrt, erf, ceil, exp
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/"figures"
count=0
def eq(x,y,tol=1e-10):
    global count
    np.testing.assert_allclose(x,y,rtol=0,atol=tol);count+=1
def panel():
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.0),layout="constrained")
    for a in axs:
        a.spines[['top','right']].set_visible(False)
        a.set_prop_cycle(color=['#005a9f','#c44e28','#06826e'])
        a.grid(alpha=.17)
    return axs
def finish(key):
    for a in plt.gcf().axes:a.legend(fontsize=8.6,frameon=False)
    plt.savefig(out/(key+'.png'),dpi=220);plt.close()
eq([.9+.75*2-.25*9,.9*(.9+.75*2)-.25*9],[.15,-.09])
W=np.diag([4.,2.]);v=np.ones(2)/sqrt(2)
u=W.T@(W@v);u/=np.linalg.norm(u)
bound=np.sqrt(np.linalg.norm(W.T@W))
eq([np.linalg.norm(W@v),np.linalg.norm(W@u),bound],[sqrt(10),sqrt(260/17),272**.25])
eq([12/sqrt(10),12/bound],[3.795,2.955],.0005)
def H(p,n):return -p*np.log(p)-(1-p)*np.log((1-p)/(n-1))
n=np.unique(np.geomspace(4,4096,180).round())
lo=np.ones_like(n)*.5;hi=np.ones_like(n)*(1-1e-12)
for _ in range(60):
    mid=(lo+hi)/2
    mask=H(mid,n)>H(.5,4)
    lo=np.where(mask,mid,lo);hi=np.where(mask,hi,mid)
eq(H(mid,n),H(.5,4));eq([H(.5,4),H(.5,16)],[1.242,2.047],.0005)
a,b=panel()
for p,label in [(3/(3+n-1),'Fixed gap'),(.5*np.ones_like(n),'Fixed top probability'),(mid,'Fixed entropy')]:
    a.semilogx(n,p,label=label,lw=2)
    b.semilogx(n,H(p,n),label=label,lw=2)
a.set(title='Probability of the top key',xlabel='Number of keys')
b.set(title='Entropy (nats)',xlabel='Number of keys')
finish('lengthlab')
p=np.array([3,1,1,1])/6;values=np.array([1,2,-3,4])
for k in [2,4]:
    q=np.repeat(p/k,k)
    eq(q@np.repeat(values,k),p@values)
    eq(-q@np.log(q),-p@np.log(p)+log(k))
Phi=lambda z:.5*(1+erf(z/sqrt(2)))
eq([100*(1-Phi(4)**m) for m in [128,4096,32768]],[.404578,12.166522,64.577384],1e-6)
eq(ceil(8*log(32768/.01)),121)
a,b=panel();d=2.**np.arange(2,11)
E=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,1,1,1],[1,-1,-1,1]])
for dim in d.astype(int):
    table=np.tile(E,(1,dim//4))
    eq(table@table[0],[dim,0,0,0])
for score,name,style in [(np.sqrt(d),'Divide by sqrt(d)','o-'),(2*np.ones_like(d),'Multiply by 2/d','s--')]:
    a.semilogx(d,1/(1+3*np.exp(-score)),style,label=name,ms=4)
    b.semilogx(d,np.logaddexp(score,log(3)),style,label=name,ms=4)
a.set(title='Probability of repeating the last token',xlabel='Width')
b.set(title='Loss for another token',xlabel='Width')
eq([1/(1+3*exp(-2)),log(exp(2)+3)],[.7112,2.341],.0005)
finish('tyinglab')
t=np.arange(1,301);m=.1*.9**(t-1)
u=0;history=[]
for j in m:
    u=.999*u-.1*np.sign(j);history.append(u)
eq(history,-(1-.999**t)/.01)
a,b=panel();a.semilogy(t,m,label='Momentum');a.semilogy(t,np.sign(m),label='Sign')
a.set(title='One impulse, then zero gradients',xlabel='Step')
b.plot(t,history,label='Sign momentum',lw=2)
b.plot(t,-.1*np.convolve(m,.999**(t-1))[:len(t)],ls='--',label='Linear momentum')
b.set(title='Parameter displacement',xlabel='Step')
finish('rareword')
eq([sqrt(2*(1-x/sqrt(1+x*x))) for x in [3,30]],[.32036,.03332],.00005)
def sg(r):return r/(1+r)
def sign(r):return np.array([erf(sqrt(z/2)) for z in r])
r=np.array([1,4,16,64])/16
eq(sg(r),[.0588,.2,.5,.8],.00005)
eq(sign(r),[.1974,.3829,.6827,.9545],.00005)
eq(np.sqrt(sg(r)),[.2425,.4472,.7071,.8944],.00005)
a,b=panel();r=np.geomspace(.001,100,300)
for fun,name in [(sg,'SGD'),(sign,'Sign')]:
    a.semilogx(r,fun(r),label=name,lw=2)
    b.semilogx(r,fun(4*r)/fun(r),label=name,lw=2)
a.set(title='Optimal step / large-batch limit',xlabel='Batch size / critical size')
b.set(title='LR multiplier for a 4x batch',xlabel='Original batch / critical size')
finish('batchlaw')
print(count,'checks passed')
