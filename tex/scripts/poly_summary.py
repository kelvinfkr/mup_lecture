from analyze_poly import *
def extra(name,d,n):
 z=np.load(root/'data'/f'{name}{d}_{n}.npz')
 return z['A']
def counts2(a,d,n,tol=.10):
 return np.array([passgeo(w,tol) for w in a[:,-1,:,:,:-1].reshape(-1,d,n)]).reshape(S,3,4).sum(0)
def summary():
 rows=list(csv.DictReader(open(root/'data/poly.csv')))
 for d,n in pairs:
  print(d,n)
  if n==d+1:print('SUM',counts2(extra('sum',d,n),d,n))
  for p in ([.6,.3,.1] if (d,n)==(3,6) else [.1]):
   for key in ['loss_per_feature','rank','max_positive_cosine']:
    print(p,key,np.round([np.median([float(r[key]) for r in rows if int(r['d'])==d and int(r['n'])==n and float(r['p'])==p and r['opt']==o]) for o in ['Adam','Muon','Matched']],6))
 a=extra('sum',3,4)[0,-1,0,0];print('Sum',a.round(3), (a[:3].T@a[:3]).round(3))
 for i in range(4):
  scores=np.array([[float(r['loss_per_feature']) for r in rows if r['d']=='3' and r['n']=='6' and float(r['p'])==P[i] and r['opt']==o] for o in ['Adam','Muon','Matched']])
  print(P[i],(scores<scores[0]).sum(1))
if __name__=='__main__':summary()
