"""Run from any directory. NumPy float64, no ML framework or GPU required."""
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parents[1]
P=np.array([1.,.85,.75,.70,.65,.60,.55,.50,.40,.30,.25,.20,.15,.10,.05,.02])
S,T,B=32,3000,128
steps=np.array([0,1,10,30,60,100,200,400,800,1500,2200,3000])
def tr(x):return x.swapaxes(-1,-2)
def grad(W,b,X):
 H=X@tr(W);Y=np.maximum(0,H@W+b);D=(Y-X)*(Y>0)
 return np.concatenate([tr(H)@D+tr(D@tr(W))@X,D.sum(1,keepdims=True)],1)*2/X.shape[1]
def run(seed):
 r=np.random.default_rng(seed)
 W=np.tile(r.normal(size=(1,2,5))*.35,(len(P),1,1));b=np.zeros((len(P),1,5));M=V=0
 frames=[np.concatenate([W,b],1)]
 for t in range(1,T+1):
  X=np.ones_like(r.random((1,B,5)))*(r.random((1,B,5))<P[:,None,None])
  g=grad(W,b,X)
  M=.9*M+.1*g;V=.999*V+.001*g*g
  U=.02*(.1+.9*np.cos(t/T*np.pi/2)**2)*(M/(1-.9**t))/(np.sqrt(V/(1-.999**t))+1e-8)
  W-=U[:,:2];b-=U[:,2:]
  if t in steps: frames.append(np.concatenate([W,b],1))
 return np.array(frames)
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool: A=np.stack(list(pool.map(run,range(S))))
 np.savez_compressed(root/'data/binary.npz',A=A,P=P,steps=steps)
