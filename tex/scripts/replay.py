"""Replay seed zero. Exports the real weight coordinates at every step."""
from pathlib import Path
import json,csv,base64,numpy as np
root=Path(__file__).resolve().parents[1]
q=np.load(root/'data/feature_seed0.npz')
d=512;X=q['X'];Z=q['Z'][820:861];y=.8*np.tanh(2*X[:,0]);a=np.repeat([1.,-1.],256)
w0=q['weights'][0,0];w=[w0.copy(),w0.copy()]
def H(x,w):return np.tanh(x@w.T)
def K(x):return (x@X.T)*((1-H(x,w0)**2)@(1-H(X,w0)**2).T/d)
k=K(X);kz=K(Z);b=np.zeros(64);curves=[];wh=[]
for t in range(201):
 row=[kz@b];wh.append(np.array(w))
 if t in q['steps']:np.testing.assert_allclose(w,q['weights'][:,list(q['steps']).index(t)],atol=1e-10)
 b-=(k@b-y)/64
 for j,p in enumerate([.5,1.]):
  h=H(X,w[j]);row.append(H(Z,w[j])@a/d**p)
  e=h@a/d**p-y
  w[j]-=d**(p-1)*a[:,None]*(((1-h*h)*e[:,None]).T@X)/64
 curves.append(row)
np.testing.assert_allclose(row,q['pred'][:,820:861],atol=1e-11)
g=np.load(root/'data/geometry.npz')
table=np.zeros((4,6,10,3,4))
for r in csv.DictReader(open(root/'data/gpu_all.csv')):
 i=['Adam SP','Adam muP','Muon SP','Muon muP'].index(r['method'])
 table[i,int(np.log2(int(r['d'])//32)),int(np.log2(float(r['lr'])))+11,int(r['seed'])]=[float(r[n]) for n in ('validation','test','acute','out_I')]
assert abs(np.array(wh)).max()<3.27
data=dict(w=base64.b64encode(np.round(np.array(wh)*10000).astype('<i2').tobytes()).decode(),curves=np.round(curves,7).tolist(),geo=g['A'][:,:,:,:2].round(5).tolist(),prob=g['P'].tolist(),times=g['steps'].tolist(),scan=table.mean(3).tolist())
(root/'data/replay.json').write_text(json.dumps(data,separators=(',',':')))
(root/'Scale-Classroom.html').write_text((root/'scripts/classroom.src').read_text().replace('__DATA__',(root/'data/replay.json').read_text()))
