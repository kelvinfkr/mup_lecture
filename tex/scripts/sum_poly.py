"""CPU NumPy; set OPENBLAS_NUM_THREADS=1."""
from train_geometry import grad,tr,root
import numpy as np
from concurrent.futures import ProcessPoolExecutor
pairs=[(3,4),(3,6),(4,5),(4,8),(6,7),(6,12),(2,6),(4,6),(6,6)]
P=np.array([.6,.3,.1,.03]); S=12;B=128;T=3000
steps=np.array([0,30,100,300,800,1500,3000])
def run(job):
 d,n,seed=job
 r=np.random.default_rng(seed)
 W=np.tile(r.normal(size=(1,d,n))*.35*np.sqrt(5/n),(3*len(P),1,1))
 b=np.zeros((len(W),1,n));M=V=0
 def snap():return np.concatenate([W,b],1).reshape(3,len(P),d+1,n)
 hist=[snap()];r=np.random.default_rng(10000+seed)
 for t in range(1,T+1):
  X=r.random((1,B,n))*(r.random((1,B,n))<P[:,None,None])
  X=X/np.maximum(X.sum(-1,keepdims=True),1e-12)
  g=grad(W,b,np.tile(X,(3,1,1)))
  M=.9*M+.1*g;V=.999*V+.001*g*g
  U=(M/(1-.9**t))/(np.sqrt(V/(1-.999**t))+1e-8)
  u,s,v=np.linalg.svd(M[4:,:d],full_matrices=False)
  O=(u*(s>1e-12*s[:,:1])[:,None,:])@v
  U[4:8,:d]=O[:4]*np.sqrt(n)*.2
  U[8:,:d]=O[4:]*np.linalg.norm(U[8:,:d],axis=(1,2),keepdims=True)/np.sqrt(d)
  lr=.02*(.1+.9*np.cos(t/T*np.pi/2)**2)
  W-=lr*U[:,:d];b-=lr*U[:,d:]
  if t in steps:hist.append(snap())
 return np.stack(hist)
def train(pair):
 d,n=pair
 path=root/'data'/f"sum{d}_{n}.npz"
 with ProcessPoolExecutor(7) as pool:A=np.stack(list(pool.map(run,[(d,n,i) for i in range(S)])))
 np.savez_compressed(path,A=A,P=P,steps=steps)
 print(pair,flush=True)
if __name__=='__main__':
 for pair in pairs[:6:2]:train(pair)
