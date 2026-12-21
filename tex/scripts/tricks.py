"""Reproduce the extra worked examples and their figures."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]/'figures'
def panel():
    f,axes=plt.subplots(1,2,figsize=(9.4,2.94),layout='constrained')
    for a in axes:
        a.spines[['top','right']].set_visible(False)
        a.set_prop_cycle(color=['#005a9f','#c44e28','#06826e'])
        a.grid(alpha=.16)
    return axes
def finish(key):
    for a in plt.gcf().axes:
        a.legend(frameon=False,fontsize=8.5)
    plt.savefig(root/(key+'.png'),dpi=220);plt.close()
def eq(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)
def p(x):return (3*x-x**3)/2
def g(x):return (7*x-4*x**3)/3
t=2/(1+g(np.sqrt(7/12)))
def q(x):return t*g(x)
x=np.linspace(0,1,1001);a,b=panel()
for ax in (a,b):
    ax.axvspan(.5,1,color='#005a9f',alpha=.06)
    ax.set_xlabel('Normalized singular value')
a.plot(x,p(x),label='Standard cubic');a.plot(x,q(x),label='Interval cubic')
a.axhline(1,color='gray',ls=':',lw=.8);a.set_title('First step')
b.plot(x,1-p(p(x)),label='Standard twice')
b.plot(x,1-p(q(x)),label='Interval, then standard')
b.set_title('Absolute error after two steps')
assert np.max(abs(1-p(q(x[x>=.5]))))<.0115
v=np.array([.01,.5,1])
print(np.stack([v,p(v),q(v),p(p(v)),p(q(v))],1).round(4))
finish('poly')
rng=np.random.default_rng(42)
for shape in [(4,16),(16,4)]:
    X=rng.normal(size=shape)
    eq((X@X.T)@X,X@(X.T@X))
s=np.array([6,2,.5]);z=np.arange(3)
fig,ax=plt.subplots(figsize=(8.5,2.1),layout='constrained')
for offset,v,label,color in [(-1,s,'Original','#005a9f'),(0,s/2,'Uniform shrinkage','#c44e28'),(1,np.minimum(s,3),'Spectral projection','#06826e')]:
    ax.bar(z+.24*offset,v,width=.24,label=label,color=color)
ax.set_xticks(z,['First','Second','Third']);ax.set_ylabel('Singular value')
ax.spines[['top','right']].set_visible(False)
eq([sum((s/2)**2),sum((np.minimum(s,3)-s)**2)],[10.0625,9])
finish('spectrim')
A=np.diag([10,1]);eq([np.linalg.norm(A@B,2) for B in [A,A[::-1,::-1]]],[100,10])
assert 108-np.log(1024)>100 and 104-np.log(1024)<100
a,b=panel();r=2.**np.linspace(-4,4,201)
for s,label in [(np.sqrt(r),'Spectral budget'),(np.maximum(1,np.sqrt(r)),'Isotropic budget')]:
    a.plot(r,s,lw=2,label=label)
a.set(xscale='log',xlabel='Output / input dimension',title='Shape multiplier')
r=r[r<=1]
b.plot(r,np.sqrt(r),label='Spectral: random input')
b.plot(r,r*0+1,'--',label='Spectral: worst = isotropic: random')
b.plot(r,1/np.sqrt(r),label='Isotropic: worst input')
b.set(xscale='log',xlabel='Output / input dimension',title='RMS response')
finish('shapeprobe')
M=np.array([[3.,4.],[3.,4.]])
U,s,V=np.linalg.svd(M,full_matrices=False)
O=U[:,:1]@V[:1,:]
eq(np.sqrt(np.mean(O**2,axis=1)),[.5,.5])
eq(np.sqrt(np.mean((M*np.sqrt(2)/5)**2,axis=1)),[1.,1.])
eq(np.sqrt(np.mean((np.array([[1,1,1,1],[2,0,0,0]])*[2,0,0,0])**2,axis=1)),[1.,2.])
def weights(x):
    return np.array([a*np.prod(x[i+1:]*(-1)+1) for i,a in enumerate(x)])
for vals,end in [([.2,.1],.08),([.1,.2],-.12)]:
    v=np.array(vals);eq(weights(v)@[1,-1],end);eq(np.prod(1-v),.72)
a,b=panel();x=np.linspace(.04,.22,9)
for v,name in [(x,'Increasing'),(x[::-1],'Decreasing')]:
    a.plot(range(1,10),v,'o-',label=name)
    b.plot(range(1,10),weights(v),'o-',label=name)
    eq(weights(v).sum()+np.prod(1-v),1)
a.set(xlabel='Step',title='Shrinkage per step')
b.set(xlabel='Step',title='Contribution weight at step 9')
print('Half-life',np.log(.5)/np.log1p(-3e-5));finish('history')
print('Additional checks passed')
h=np.array([0.,0.,2.,0.]); k=np.array([1.,0.,1.,1.])
eq(np.corrcoef(h,k)[0,1],1/3)
eq(h@k/(np.linalg.norm(h)*np.linalg.norm(k)),1/np.sqrt(3))
for d in [4,8]:
    u=np.tile([1.,1.,-1.,-1.],d//4)
    E=np.stack([.1*u,-.1*u])
    eq(np.sqrt(np.mean(E*E,axis=1)),[.1,.1])
    z=E@u/(d/4)
    eq(z[0]-z[1],.8)
    eq(np.logaddexp(*z)-z[0],.3711006659477777)
print('Normalization and readout checks passed')
