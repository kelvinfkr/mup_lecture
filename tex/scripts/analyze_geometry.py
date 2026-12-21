from train_geometry import *
import csv
z=np.load(root/'data/geometry.npz')
A=z['A']
def geometry(w,cut=.5,tol=10,cv=.1):
 L=np.linalg.norm(w,axis=0);q=L>cut;m=sum(q)
 if m<2:return 0,m,360,1
 a=np.sort(np.degrees(np.arctan2(*w[:,q])))
 gap=max(abs(np.diff(np.r_[a,a[0]+360])-360/m))
 c=L[q].std()/L[q].mean()
 return int(m if m>=3 and gap<=tol and c<=cv else 0),m,gap,c
def counts(**kw):
 return np.array([[geometry(w,**kw)[0] for w in row] for row in A[:,-1,:,:2]])
K=counts()
def stats():
 for i,p in enumerate(P):
  print(p,*[(K[:,i]==k).sum() for k in [3,4,5,0]])
 for opt in [{},{'cut':.4},{'cut':.6},{'tol':5},{'tol':15}]:
  print(opt,[(counts(**opt)==k).sum() for k in [3,4,5]])
 for i in range(S):
  if 3 in K[i]:print(i,''.join(map(str,K[i])))
if __name__=='__main__': stats()
