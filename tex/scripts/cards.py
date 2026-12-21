"""Independent checks of the two-card calculations in the handout."""
import numpy as np
test=np.testing.assert_allclose
for d in (4,8,16,512):
 x,z,a=np.tile([[1.,1,-1,-1],[1.,1,-1,1],[1.,-1,1,-1]],(1,d//4))
 A=np.stack([x,z],axis=1);B=np.eye(d);C=a/d;K=A.T@A/d
 test(K,[[1,.5],[.5,1]]);test(C@A,[0,-.5])
 GA=np.outer(C,[1.,0]);GB=np.outer(C,x);GC=x
 for f,v in [(C@(A-.2*d*GA),-.5),(C@(B-.2*GB)@A,-.6),((C-.2/d*GC)@A,-.6)]:test(f,[-.2,v])
 test(((C-.2/d*GC)@(B-.2*GB)@(A-.2*d*GA))[0],-.6)
 if d<=16:
  U,S,V=np.linalg.svd(GB,full_matrices=False);O=U[:,S>1e-10]@V[S>1e-10]
  for D,lr in [(GB,.2),(np.sign(GB),.2/d),(O,.2),(.2*np.sqrt(d)*O,1/np.sqrt(d))]:
   test(C@(B-lr*D)@A,[-.2,-.6])
 for p in [.5,1]:
  t=np.tanh(A);f=a@t/d**p
  J=(a[:,None]*(1-t*t)/d**p).T[:,:,None]*A.T[:,None,:]
  J=J.reshape(2,-1);b=1-np.tanh(1.)**2
  test(d**(2*p-2)*J@J.T,b*b*K)
  delta=-.2*d**(2*p-2)*J[0].reshape(d,d)
  df=a@np.tanh((B+delta)@A)/d**p-f
  test(delta@A,-.2*b*d**(p-1)*np.outer(a,K[0]))
  if d==4:test(df,[-.03529,-.01750] if p==.5 else [-.03534,-.01736],atol=5e-6)
print('All card, tangent kernel, learning rate and update checks passed.')
