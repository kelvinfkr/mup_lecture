from train_poly import *
import csv
def data(d,n):return np.load(root/'data'/f'p{d}_{n}.npz')['A']
def geom(w):
 d,n=w.shape
 l=np.linalg.norm(w,axis=0);u=w/np.maximum(l,1e-15)
 C=u.T@u
 if n==d+1:err=abs(C-(np.eye(n)*(1+1/d)-1/d)).max()
 elif n==2*d:
  J=np.argmin(C,axis=0)
  err=abs(C-np.eye(n)+np.eye(n)[J]).max() if np.all(J[J]==np.arange(n)) else 2.
 else:err=np.nan
 return C,err,l.min(),l.std()/l.mean()
def passgeo(w,tol=.1):
 _,e,l,c=geom(w)
 return e<=tol and l>.5 and c<=.1
def counts(d,n,tol=.1):
 A=data(d,n)[:,-1,:,:,:-1]
 return np.array([passgeo(w,tol) for w in A.reshape(-1,d,n)]).reshape(S,3,4).sum(0)
def analyze():
 with open(root/'data/poly.csv','w',newline='') as f:
  wr=csv.writer(f);wr.writerow(['d','n','seed','opt','p','match','err','min_norm','CV','active','loss_per_feature','rank','max_positive_cosine'])
  for d,n in pairs:
   A=data(d,n)[:,-1]
   rng=np.random.default_rng(20261221+n)
   U=rng.random((16384,n));R=rng.random(U.shape)
   for j,p in enumerate(P):
    X=U*(R<p)
    for s in range(S):
     for k,name in enumerate(['Adam','Muon','Matched']):
      a=A[s,k,j];w=a[:-1];b=a[-1]
      l=np.linalg.norm(w,axis=0);C,e,lmin,cv=geom(w)
      act=l>.5;Z=C[act][:,act];np.fill_diagonal(Z,0)
      loss=np.mean((np.maximum(0,(X@w.T)@w+b)-X)**2)
      eig=np.linalg.eigvalsh(w@w.T)
      wr.writerow([d,n,s,name,p,int(passgeo(w)) if np.isfinite(e) else '',e,lmin,cv,act.sum(),loss,eig.sum()**2/(eig@eig),Z.max(initial=0)])
if __name__=='__main__':
 for d,n in pairs[:6]: print(d,n,counts(d,n).tolist())
 analyze()
