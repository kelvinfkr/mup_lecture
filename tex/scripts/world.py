"""Numerical checks for the seven worked examples. Run with Python and NumPy."""
import numpy as np
from itertools import product
check=np.testing.assert_allclose
M=np.diag([100.,1.])
check([np.sum(M*U) for U in [np.eye(2),M/100]],[101,100.01])
for offset in [0,1000]:
    m,Z=-np.inf,0.
    for s in np.array([0,0,0,1])+offset:
        old,m=m,max(m,s)
        Z=Z*np.exp(old-m)+np.exp(s-m)
    check(1/Z,1/(1+3/np.e))
p=1/(1+3*np.exp(-np.array([1.,4.])))
check(p+(1-p),[1,1])
check(2*p-1,[-.0493,.8958],atol=.00005)
u,v=np.array([[2,2,0,0],[0,2,2,0]])
check((u@v)/(np.linalg.norm(u)*np.linalg.norm(v)),.5)
r0=r1=np.ones(2)
for _ in range(2):
    r0,r1=r1,(1-np.array([1.5,.5])/2)*r1+(r1-r0)/4
check(r1,[-.125,.5])
for n in [1,2,16]:
    x,z,a=np.tile([[1,1,-1,-1],[1,1,-1,1],[1,-1,1,-1]],(1,n))
    for w,k in [(x,[1,.5,0]),(a,[0,-.5,1])]:
        U=np.outer(x,w)/len(x)
        check(np.linalg.norm(U,2),1)
        check(U@np.array([x,z,a]).T,np.outer(x,k))
for p in [.1,.25,.5,.9]:
    loss=0
    for s,t in product([0,1],repeat=2):
        h=(s-t)*x
        y=np.maximum(np.stack([x,-x])@h/len(x),0)
        loss+=p**(s+t)*(1-p)**(2-s-t)*np.sum((y-[s,t])**2)
    check(loss,2*p*p)
print("All seven examples passed.")
