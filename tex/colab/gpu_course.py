"""Batched PyTorch lab, standalone for Google Colab CLI or notebook."""
from pathlib import Path
import os,math,time,csv,zipfile,json
import numpy as np
import torch as t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
device='cuda' if t.cuda.is_available() else 'cpu'
if device=='cpu': t.set_num_threads(2)
mode=os.getenv('LAB_MODE','class' if device=='cuda' else 'smoke')
# widths, feature count, batch, steps, replicates, log2 base rates
profiles={'smoke':([8,16],6,32,12,1,[-6,-4,-2]),
 'seminar':([32,64,128,256],64,128,240,3,list(range(-10,-1))),
 'class':([32,64,128,256,512,1024],64,128,400,3,list(range(-11,-1))),
 'demo':([32,128,512],64,128,120,2,[-10,-8,-6,-4,-2]),
 'check1024':([32,1024],64,128,6,1,[-7,-4])}
W,n,b,T,S,exps=profiles[mode]
out=Path('course_'+mode);out.mkdir(exist_ok=True)
names=['Adam SP','Adam muP','Muon SP','Muon muP']
p=.30
def tr(w):return w.transpose(-1,-2)
def sample(r,N):
 return t.rand((N,n),generator=r,device=device)*(t.rand((N,n),generator=r,device=device)<p)
def fwd(x,w):
 h=(x@tr(w[0])).tanh();z=(h@tr(w[1])).tanh()
 return h,z,z@tr(w[2])
def grad(x,w):
 h,z,y=fwd(x,w);g=2*(y-x)/(x.shape[-2]*n)
 dz=(g@w[2])*(1-z.square());dh=(dz@w[1])*(1-h.square())
 return [tr(dh)@x,tr(dz)@h,tr(g)@z]
def ns(a):
 X=a/(t.linalg.matrix_norm(a,keepdim=True)+1e-7)
 for _ in range(5):
  C=X@tr(X);X=3.4445*X+(-4.775*C+2.0315*(C@C))@X
 return X
def run(d,s,k):
 mo=k>=2;mu=k%2;r=d/W[0];K=len(exps)
 gen=lambda i:t.Generator(device=device).manual_seed(i)
 g=gen(s);rng=gen(10000+s)
 def rand(a,b,std):return (t.randn(a,b,device=device,generator=g)*std).expand(K,a,b).clone()
 w=[rand(d,n,n**-.5),rand(d,d,d**-.5),rand(n,d,d**-.5/(math.sqrt(r) if mu else 1))]
 m=[0.]*3;v=[0.]*3
 factors=[1,.2*math.sqrt(W[0] if mu else d) if mo else (1/r if mu else 1),1/r if mu else 1]
 eta=t.tensor([2.**e for e in exps],device=device)[:,None,None]
 def step(G,i,update=False):
  result=[]
  for j,a in enumerate(G):
   M=.9*m[j]+.1*a;V=.999*v[j]+.001*a.square()
   z=ns(M) if j==1 and mo else M/(1-.9**i)/((V/(1-.999**i)).sqrt()+1e-8)
   result.append(w[j]-lr*factors[j]*z)
   if update:m[j],v[j]=M,V
  return result
 for i in range(1,T+1):
  lr=eta*(.1+.9*math.cos(math.pi*i/(2*T))**2)
  w=step(grad(sample(rng,b),w),i,True)
  if i%100==0:print('step',d,s,k,i,flush=True)
 def test(seed):
  u=gen(seed);v=0
  for _ in range(16):
   x=sample(u,256);v=v+(fwd(x,w)[2]-x).square().mean((1,2))/16
  return v
 E=t.eye(n,device=device);h,z,y=fwd(E,w);u=t.nn.functional.normalize(z,dim=-1);C=u@tr(u)
 N=min(n,12);null=fwd(E,step([t.zeros_like(a) for a in w],T+1))
 res=[]
 for j in range(N):
  z1=fwd(E,step(grad(E[j:j+1],w),T+1))
  res.append(t.stack([(z1[i]-null[i]).square().mean(-1).sqrt() for i in [1,2]],dim=1))
 R=t.stack(res,dim=2)
 mask=~t.eye(n,dtype=t.bool,device=device)
 other=R[:,:,mask[:N]].square().mean(-1).sqrt();own=R[:,:,~mask[:N]].square().mean(-1).sqrt()
 ang=t.rad2deg(C[:,mask].abs().clamp(0,1).acos()).mean(-1)
 values=t.cat([test(40000)[:,None],test(50000)[:,None],ang[:,None],own,other,other/own.clamp_min(1e-20)],dim=1)
 return values.cpu().numpy(),C.cpu().numpy(),R.cpu().numpy()
def main():
 t0=time.time();record=[]
 config=dict(device=device,gpu=t.cuda.get_device_name() if device=='cuda' else None,torch=str(t.__version__),mode=mode,widths=W,features=n,batch=b,steps=T,seeds=S,log2lr=exps,prob=p)
 print(config,flush=True);(out/'config.json').write_text(json.dumps(config,indent=2))
 for d in W:
  for s in range(S):
   for k in range(4):
    path=out/f'd{d}_seed{s}_m{k}.npz'
    if not path.exists():
     a,c,r=run(d,s,k)
     np.savez_compressed(path,values=a,cosine=c,probe=r)
    else:a=np.load(path)['values']
    record.append(a)
    print(d,s,names[k],round(time.time()-t0,1),'s',flush=True)
 Z=np.array(record).reshape(len(W),S,4,len(exps),9)
 keys=['validation','test','acute','hidden_self','out_self','hidden_other','out_other','hidden_I','out_I']
 with open(out/'all.csv','w',newline='') as f:
  wr=csv.writer(f);wr.writerow(['d','seed','method','lr',*keys])
  for i,s,k,j in np.ndindex(Z.shape[:-1]):wr.writerow([W[i],s,names[k],2.**exps[j],*Z[i,s,k,j]])
 V=Z.mean(1);scores=np.where(np.isfinite(V[:,:, :,0]),V[:,:,:,0],np.inf)
 if not np.isfinite(scores.min(-1)).all():raise ValueError("No finite validation rate for at least one group")
 J=scores.argmin(-1)
 R=np.stack([V[:,k,J[0,k]] for k in range(4)],1)
 Q=np.stack([V[np.arange(len(W)),k,J[:,k]] for k in range(4)],1)
 with open(out/'compare.csv','w',newline='') as f:
  wr=csv.writer(f);wr.writerow(['d','method','base_lr','best_lr','ratio',*['transfer_'+key for key in keys],*['retuned_'+key for key in keys]])
  for i,k in np.ndindex(J.shape):wr.writerow([W[i],names[k],2.**exps[J[0,k]],2.**exps[J[i,k]],R[i,k,1]/Q[i,k,1],*R[i,k],*Q[i,k]])
 fig,axs=plt.subplots(2,3,figsize=(13,7))
 for ax,title,vals in zip(axs.flat,['Best log2 LR','Test MSE','Transfer / retuned','Acute angle','Hidden interference','Output interference'],[np.array(exps)[J],R[:,:,1],R[:,:,1]/Q[:,:,1],R[:,:,2],R[:,:,7],R[:,:,8]]):
  for k in range(4):ax.plot(range(len(W)),vals[:,k],'-o',label=names[k])
  if title in ['Test MSE','Transfer / retuned']:ax.set_yscale('log')
  ax.set(xticks=range(len(W)),xticklabels=W,title=title);ax.grid(alpha=.2)
 axs[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'summary.png',dpi=160);plt.close()
 fig,axs=plt.subplots(2,2,figsize=(11,7))
 for k,ax in enumerate(axs.flat):
  for i,d in enumerate(W):ax.semilogy(exps,scores[i,k],'-o',label=str(d))
  ax.set(title=names[k],xlabel='log2 learning rate');ax.grid(alpha=.25)
 axs[0,0].legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(out/'scan.png',dpi=160);plt.close()
 with zipfile.ZipFile('course_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for q in out.iterdir():z.write(q,q.name)
 print('Saved course_results.zip',flush=True)
if __name__=='__main__':main()
