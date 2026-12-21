"""Run with python scripts/checks.py. All numerical experiments use float64."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(2026)
ds=[16,64,256,1024,4096]
colors=["#0064a2","#c45229"]
fig,ax=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
for d in ds:
    w0=np.repeat(rng.normal(size=(64,d//2)),2,axis=1)
    a=np.tile([1.,-1.],d//2)
    for j,p in enumerate([1.,.5]):
        w=w0.copy()
        f=[];move=[];ntk=[]
        for step in range(21):
            h=np.tanh(w)
            out=(h*a).sum(1)/d**p
            f.append(out.mean())
            move.append(np.sqrt(((h-np.tanh(w0))**2).mean(1)).mean())
            ntk.append(((1-h*h)**2).mean())
            if step<20:
                w-=.5*d**(p-1)*(out-.6)[:,None]*a*(1-h*h)
        print(d,p,'f1 f20 shift20 K0 K20',*(round(v,6) for v in [f[1],f[-1],move[-1],ntk[0],ntk[-1]]))
        if d==4096:
            for k,y in [(0,f),(2,ntk)]:
                ax[k].plot(range(21),y,color=colors[j],ls=['-','--'][j],lw=2.4,label=['feature','lazy'][j])
        ax[1].loglog(d,move[-1],'o',color=colors[j])
        if d==16: old=[None,None] if j==0 else old
        else: ax[1].loglog([d//4,d],[old[j],move[-1]],color=colors[j],ls=['-','--'][j])
        old[j]=move[-1]
ax[0].axhline(.6,ls=':',color='gray')
for k,t in enumerate(['Prediction at width 4096','Feature RMS shift at step 20','Effective kernel at width 4096']):
    ax[k].set_title(t,size=12);ax[k].grid(alpha=.2)
    ax[k].set_xlabel('Width' if k==1 else 'Step')
    ax[k].spines[['top','right']].set_visible(False)
ax[0].legend(frameon=False)
fig.savefig(root/'figures/toy.png',dpi=240)
x=np.array([1,1,-1,-1]);z=np.array([1,1,-1,1])
W=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
H=np.maximum(0,W@np.stack([x,z],1))
assert np.allclose(H.T@H/4,[[1,.5],[.5,.75]])
for d in [16,128,2048]:
    u,v=rng.normal(size=(2,500,d))
    print("inner product SD",d,np.std((u*(.6*u+.8*v)).mean(1)),(1.36/d)**.5)
D=128
for m,n in [(D,D),(4*D,D),(D,4*D)]:
    delta=rng.choice([-1.,1.],m);x=rng.choice([-1.,1.],n)
    G=np.outer(delta,x);O=G/np.sqrt(m*n)
    assert np.allclose(np.sqrt(m/n)*O@x,delta)
print("OK")
