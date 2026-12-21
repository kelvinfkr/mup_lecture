"""Run with python scripts/verify.py. Independent finite-difference and numeric checks."""
import numpy as np
from math import sqrt, tanh, exp, log, pi, sin, acos
from transfer import Plan, wsd
count=0
def check(actual,reference,tol=1e-10):
    global count
    np.testing.assert_allclose(actual,reference,atol=tol,rtol=0)
    count+=1

# AdamW, frozen denominator, cubic Newton-Schulz and entropy effective rank
check((.9*2-2)/(1+.9)/2,-1/19)
check([sqrt((1-b)/(1+b)) for b in [0,.5,.9,.95,.99]],[1,.5774,.2294,.1601,.0709],.00005)
check([sqrt((1+.9*r)/(19*(1-.9*r))) for r in [0,.8,-.8]],[.229,.569,.093],.0005)
a=1-3e-5
check(sqrt((3e-4)**2/(1-a*a)/19*(1+a*.9)/(1-a*.9)),.03872,5e-6)
check([a**10000,(1-3e-5*12.8)**10000],[.7408,.0215],.00005)
s=np.array([100.,1.])/sqrt(10001)
for q in [.0150,.0225,.0337,.0506,.0758]:
    s=(3*s-s**3)/2
    check(s[-1],q,5e-5)
check(np.linalg.norm(s)/2,.5014,.00005)
check(exp(-.9*log(.9)-.1*log(.1)),1.384,.0005)
for t in [1,83/88]:
    u=1.9-.9*t
    check([.09*t+.1*u,.05*(.95*t*t+u*u)],[.19,.0975])
R=np.array([[0,-1],[1,0]])
check(sum(.99**(3-i)*np.linalg.matrix_power(R,i) for i in range(4)),(.99**2-1)*(.99*np.eye(2)+R))
# Attention: exact two-token probabilities, derivatives, entropy and clipping.
for i,row in enumerate([[.6698,.2212,.6343],[.9442,.0527,.2153],[.9983,.00172,.0127],[.999988,.0000122,.000150]],1):
    gap=i*i/sqrt(2)
    p=1/(1+exp(-gap))
    digits=[[4,4,4],[4,4,4],[4,5,4],[6,7,6]][i-1]
    check([round(v,n) for v,n in zip([p,p*(1-p),-p*log(p)-(1-p)*log(1-p)],digits)],row)
check(.4/(.8+sqrt(.8**2+.008)),.2492,.00005)
check([.5*.5*300+.25*100,.5*.5*300+.5*100,440/4],[100,125,110])
# Shared inputs, Gram matrices, ReLU recursion, modes.
h=np.array([1.,1.,-1.,-1.]);hp=np.array([1.,1.,-1.,1.])
W=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
H=np.maximum(W@np.stack([h,hp],axis=1),0)
check(H.T@H/4,[[1,.5],[.5,.75]])
c=0
for value in [.3183,.4937]:
    th=acos(c); c=(sin(th)+(pi-th)*c)/pi
    check(c,value,.00005)
K=np.array([[1,.5],[.5,1.]])
err=np.array([2,0])
for target in [[1,-.5],[.625,-.5]]:
    err=err@(np.eye(2)-K/2)
    check(err,target)
v=0.
for y in [[.4621,.1447,.6185],[.6116,.0754,.3918]]:
    v+=.5*(1-tanh(v))*(1-tanh(v)**2)
    f=tanh(v)
    check([f,.5*(1-f)**2,(1-f*f)**2],y,.00005)
# No analytic gradients used for the three-layer update below.
def output(A,B,C):return C@B@A
for d in [4,8]:
    for aligned in [False,True]:
        A=np.tile(h,d//4); B=np.eye(d)
        a=A if aligned else np.tile([1.,-1.,1.,-1.],d//4)
        C=a/d; y=0. if aligned else -1.
        args=[A,B,C]
        def loss():return .5*(output(*args)-y)**2
        new=[]
        for j,lr in enumerate([.2*d,.2,.2/d]):
            X=args[j]; grad=np.empty_like(X)
            for ix in np.ndindex(X.shape):
                old=X[ix]; eps=1e-5
                X[ix]=old+eps; plus=loss()
                X[ix]=old-eps; minus=loss()
                X[ix]=old; grad[ix]=(plus-minus)/(2*eps)
            new.append(X-lr*grad)
            single=args.copy();single[j]=new[-1]
            check(.5*(output(*single)-y)**2,.32,1e-9)
        check(output(*new),.512 if aligned else -.6,1e-9)
        check(C@(new[1]-B)@np.tile(hp,d//4),-.1,1e-9)
        check(np.abs(new[1]-B),.2/d,1e-9)
        G=np.outer(a,A)/d
        U,s,V=np.linalg.svd(G,full_matrices=False)
        O=U[:,s>1e-10]@V[s>1e-10]
        check(np.sign(G)@A/d,O@A)
# Explicit multiplier vs direct storage, including Adam moments and decay
for step,g in enumerate([1.,-.7,.05],1):
    if step==1:
        direct=np.array([.1,.8]); m=np.zeros(2); v=np.zeros(2)
    r=np.array([1.,8.]);lr=3.75e-5*r
    m=.9*m+.1*g/r;v=.95*v+.05*(g/r)**2
    direct=(1-lr*.8/r)*direct-lr*(m/(1-.9**step))/(np.sqrt(v/(1-.95**step))+1e-8/r)
    check(direct[0],direct[1]/8)
for L,sd in [(12,4.313),(48,12.681),(192,45.007)]:
    check(sqrt(L+.05*L*(L-1)),sd,.0005)
schedule=np.array([wsd(t) for t in range(1,10001)])
check(schedule.sum(),8500)
for d,L,nh,res,lr,wd,read,rwd in [
    (512,12,8,1,.0003,.1,.0003,.1),(4096,12,64,1,.000106066017,.28284271247,.0000375,.8),
    (512,48,8,.25,.0003,.1,.0003,.1),(4096,48,64,.25,.000106066017,.28284271247,.0000375,.8)]:
    plan=Plan(d,L);groups=plan.groups()
    check([plan.heads(),plan.residual()],[nh,res])
    check(groups['hidden'][:2],[lr,wd])
    check(groups['readout'][:2],[read,rwd])
    check(groups['input'],[.0003,.1,1.])
    check(groups['hidden'][2],sqrt(512/d))
    check(groups['readout'][2],512/d)
    for name in ['hidden','input','readout']:
        l,w,_=groups[name]
        check(np.prod(1-schedule*l*w),.7749137082127041)
        l,w,_=plan.groups('inverse_width')[name]
        check(l*w,3e-5*512/d)
    for m,n,expected in [(d,d,.00135764502),(4*d,d,.00135764502),(d,4*d,.00543058008)]:
        check(groups['hidden'][0]*.2*sqrt(max(m,n))*sqrt(n/m),expected,1e-9)
check(Plan(4096,48,.5).groups()['hidden'][:2],[.00005303300859,.56568542495])
check(Plan(4096,48,output_wd=0).groups()['readout'][1],0)
check(Plan(4096,48,hidden_lr=.0006,hidden_wd=.05).groups()['hidden'][0],.0006/sqrt(8))
print(count,'numeric checks passed')
