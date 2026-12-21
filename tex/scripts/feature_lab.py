"""Self-contained paired feature experiment, NumPy + matplotlib. No GPU needed."""
from pathlib import Path
import numpy as np,csv
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
for q in ['figures','data']:(root/q).mkdir(exist_ok=True)
d=512;T=200;eta=1.;seeds=range(12);snap=[0,1,10,50,200]
def grid(u):
 return np.stack(np.meshgrid(u,u),-1).reshape(-1,2)
X=grid(np.linspace(-1,1,8));xv=np.linspace(-.99,.99,41);Z=grid(xv)
def target(x):return .8*np.tanh(2*x[:,0])
y=target(X);yt=target(Z)
a=np.repeat([1.,-1.],d//2)
def H(x,w):return np.tanh(x@w.T)
def kernel(x,z,w):return (x@z.T)*((1-H(x,w)**2)@(1-H(z,w)**2).T/d)
def rms(v):return np.sqrt(np.mean(v*v))
def run(seed):
 r=np.random.default_rng(seed);w0=np.tile(.2*r.normal(size=(d//2,2)),(2,1))
 K=kernel(X,X,w0);H0=H(X,w0);alpha=np.zeros(len(X))
 w=[w0.copy(),w0.copy()];res=[];pred=[];hist=[[],[]];kx=[];out=[]
 for t in range(T+1):
  f=K@alpha;err=f-y
  losses=[rms(err)]
  if t in snap:
   pred=[kernel(Z,X,w0)@alpha];kx=[K];out=[f]
   res.append([seed,t,'NTK',losses[0],rms(pred[0]-yt),np.nan,0,np.nan])
  if t<T:alpha-=eta*err/len(X)
  for j,p in enumerate([.5,1.]):
   h=H(X,w[j]);f=h@a/d**p;e=f-y;losses.append(rms(e))
   if t in snap:
    hist[j].append(w[j].copy());kt=kernel(X,X,w[j]);kx.append(kt);out.append(f)
    pred.append(H(Z,w[j])@a/d**p)
    res.append([seed,t,['lazy','feature'][j],rms(e),rms(pred[-1]-yt),rms(h-H0),np.linalg.norm(kt-K)/np.linalg.norm(K),np.mean(np.abs(w[j][:,0])>np.abs(w[j][:,1]))])
   if t<T:w[j]-=eta*d**(p-1)*a[:,None]*(((1-h*h)*e[:,None]).T@X)/len(X)
  if t in snap and t==0:assert np.max(abs(np.array(out)))<1e-12 and np.allclose(kx,K)
 return res,np.array(hist),np.array(pred),np.array(kx)
rows=[]
for seed in seeds:
 data,h,pred,ks=run(seed);rows+=data
 if seed==0:wh,F,Ks=h,pred,ks
with open(root/'data/feature_learning.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['seed','step','model','train_rmse','test_rmse','activation_rms_change','relative_kernel_change','share_axis1']);wr.writerows(rows)
for t in snap:
 for tag in ['NTK','lazy','feature']:
  vals=np.array([row[3:] for row in rows if row[1]==t and row[2]==tag]);print(t,tag,vals.mean(0).round(5))
np.savez_compressed(root/'data/feature_seed0.npz',weights=wh,pred=F,kernels=Ks,X=X,Z=Z,steps=snap)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a7bac6','axes.titleweight':'bold','text.color':'#163651'})
def save(name):
 plt.tight_layout();plt.savefig(root/'figures'/(name+'.png'),dpi=230,bbox_inches='tight');plt.close()
colors=['#2067a1','#dc612d']
fig,axs=plt.subplots(2,4,figsize=(10,5.3),sharex=True,sharey=True)
for j in range(2):
 for l,i in enumerate([0,2,3,4]):
  ax=axs[j,l];w=wh[j,i]
  for s,c in zip([1,-1],colors):
   u=w[a==s];ax.scatter(*u.T,s=5,alpha=.48,color=c,edgecolors='none')
  ax.axvline(0,c='#a9bcc5',lw=.6);ax.axhline(0,c='#a9bcc5',lw=.6)
  ax.set(xlim=(-2.6,2.6),ylim=(-2.6,2.6),aspect='equal',xticks=[-2,0,2],yticks=[-2,0,2])
  if j==0:ax.set_title(f'Step {snap[i]}')
  if l==0:ax.set_ylabel(['p = 1/2      $w_2$','p = 1          $w_2$'][j])
  if j==1:ax.set_xlabel('$w_1$')
print('max coord',abs(wh).max())
save('feature_cloud')
fig,axs=plt.subplots(1,4,figsize=(10,2.8))
for ax,z,title in zip(axs,[yt,*F],['Target','Frozen NTK','p = 1/2','p = 1']):
 ax.imshow(z.reshape(len(xv),-1),origin='lower',extent=(-1.01475,1.01475,-1.01475,1.01475),cmap='RdBu_r',vmin=-1,vmax=1)
 ax.set(title=title,xticks=[-1,0,1],yticks=[-1,0,1],xlabel='$x_1$')
axs[0].set_ylabel('$x_2$')
save('feature_fields')
fig,axs=plt.subplots(1,2,figsize=(9.6,3.35))
for z,name,c,lin in zip([yt,*F],['Target','Frozen NTK','p = 1/2','p = 1'],['#343638','#de6732','#3568aa','#008275'],['-',':','--','-.']):
 axs[0].plot(xv,z.reshape(len(xv),-1)[20],lin,c=c,lw=2.4,label=name)
axs[0].legend(frameon=False,fontsize=9);axs[0].set(xlabel='$x_1$  ($x_2=0$)',ylabel='Prediction')
for tag,c,lin in zip(['NTK','lazy','feature'],['#de6732','#3568aa','#008275'],[':','--','-.']):
 vals=np.array([row[3:] for row in rows if row[2]==tag]).reshape(len(seeds),len(snap),5)
 axs[1].plot(range(len(snap)),vals[:,:,3].mean(0),lin,marker='o',color=c,lw=2)
axs[1].set(xticks=range(len(snap)),xticklabels=snap,xlabel='Step',ylabel='Relative NTK change')
for ax in axs:ax.grid(alpha=.2)
save('feature_slice')
# Paired neurons, together with the same tangent-kernel row.
fig,axs=plt.subplots(1,3,figsize=(10,3.15))
for ax,w,lab in zip(axs,[wh[0,0],wh[0,-1],wh[1,-1]],['Initial','p = 1/2','p = 1']):
 u=H(Z,w)[:,4].reshape(len(xv),-1)
 ax.imshow(u,cmap='RdBu_r',vmin=-1,vmax=1,origin='lower',extent=(-1.01475,1.01475,-1.01475,1.01475))
 ax.set(title=lab,xlabel='$x_1$',xticks=[-1,0,1],yticks=[-1,0,1])
 ax.contour(xv,xv,u,[0],colors='black',linewidths=1.1)
axs[0].set_ylabel('$x_2$')
print('neuron 4',wh[:,[0,-1],4])
save('feature_one')
# Verify the weighted Jacobian, first-step prediction and the sign symmetry.
for p in [.5,1.]:
 w=wh[0,0];J=((1-H(X,w)**2)[:,:,None]*a[None,:,None]*X[:,None,:]).reshape(len(X),-1)/d**p
 np.testing.assert_allclose(d**(2*p-1)*J@J.T,Ks[0],atol=1e-12)
 np.testing.assert_allclose(H(X,w)@a/d**p,0,atol=1e-12)
 x=np.array([[1.,1.],[1.,-1.]])
 w1=np.outer(a,[.6,0])*d**(p-1)
 np.testing.assert_allclose(H(x,w1)@a/d**p,d**(1-p)*np.tanh(.6*d**(p-1)))
print('Jacobian and hand checks passed.')
