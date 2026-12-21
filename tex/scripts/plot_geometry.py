from analyze_geometry import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from itertools import product
colors=['#007a74','#295a9e','#e07531','#8a4798','#bc324c']
grey='#c3cbd4'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a8b3bf','axes.titleweight':'bold','text.color':'#173454','axes.labelcolor':'#173454'})
def save(n):
 plt.tight_layout();plt.savefig(root/'figures'/('learn'+str(n)+'.png'),dpi=215,bbox_inches='tight');plt.close()
def draw(ax,w):
 ax.set(xlim=(-1.32,1.32),ylim=(-1.32,1.32),aspect='equal')
 ax.add_patch(Circle((0,0),1,fill=False,color=grey,ls='--',lw=1))
 ax.axhline(0,c='#dce4ed',lw=.6);ax.axvline(0,c='#dce4ed',lw=.6)
 for v,c in zip(w.T,colors):
  ax.plot([0,v[0]],[0,v[1]],c=c,lw=1.9);ax.scatter(*v,c=c,s=23,zorder=4,edgecolor='white',lw=.5)
 ax.axis('off')
ids=[5,9,13]
fig,axs=plt.subplots(1,4,figsize=(10,2.5))
for ax,i in zip(axs,[0]+ids):
 draw(ax,A[1,-1,i,:2]);ax.set_title(f'p = {P[i]:.2f}')
save(1)
fig,axs=plt.subplots(3,5,figsize=(10,6.0))
for row,i in enumerate(ids):
 for j,t in enumerate([0,3,6,8,11]):
  ax=axs[row,j];draw(ax,A[1,t,i,:2])
  if not row:ax.set_title(f't = {steps[t]}')
  if not j:ax.text(-.03,.5,f'p = {P[i]:.1f}',rotation=90,ha='right',va='center',transform=ax.transAxes,weight='bold')
save(2)
AB=np.load(root/'data/binary.npz')['A']
def table(R):return np.array([[geometry(w)[0] for w in row] for row in R[:,-1,:,:2]])
fig,axs=plt.subplots(2,1,figsize=(10,4.8),sharex=True)
with open(root/'data/geometry.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['input','seed','p','polygon_or_0','active','max_angle_error','norm_cv'])
 for ax,R,name in zip(axs,[A,AB],['Uniform amplitude','Binary amplitude']):
  for i in range(S):
   for j,p in enumerate(P):wr.writerow([name,i,p,*geometry(R[i,-1,j,:2])])
  base=np.zeros(len(P));D=table(R)
  for k,c,lab in zip([3,4,5,0],[colors[0],colors[1],colors[2],grey],['Triangle','Square','Pentagon','Other']):
   y=(D==k).sum(0);ax.bar(range(len(P)),y,bottom=base,color=c,width=.84,label=lab)
   for i,v in enumerate(y):
    if v>=4:ax.text(i,base[i]+v/2,str(v),ha='center',va='center',color='white' if k else '#173454',fontsize=10)
   base+=y
  ax.set(yticks=[0,16,32],ylim=(0,33),ylabel='Runs');ax.set_title(name,loc='left',fontsize=11)
axs[0].legend(loc='lower right',bbox_to_anchor=(1,1),ncol=4,frameon=False,fontsize=10)
axs[1].set_xticks(range(len(P)),[f'{p:g}' for p in P]);axs[1].set_xlabel('Activation probability p    (dense to sparse)')
save(3)
def evaluate(X,a):
 w=a[:2];y=np.maximum(0,X@w.T@w+a[2])
 return np.mean(((y-X)**2).sum(1))
rng=np.random.default_rng(2026)
X=rng.random((65536,5))*(rng.random((65536,5))<.6)
scores=np.array([[evaluate(X,a) for a in row[:,5]] for row in A])
np.savetxt(root/'data/loss_p60.csv',scores,delimiter=',',header=','.join(map(str,steps)))
fig,axs=plt.subplots(1,2,figsize=(9.5,3.2))
for k,c,name in zip([3,4,0],[colors[0],colors[1],'#86929f'],['Triangle','Square','Other']):
 v=scores[K[:,5]==k];print(name,np.median(v[:,-1]),v[:,-1].min(),v[:,-1].max())
 axs[0].plot(steps[1:],np.median(v[:,1:],axis=0),'-o',ms=4,color=c,label=name)
 axs[1].scatter(np.where(K[:,5]==k)[0],v[:,-1],s=33,color=c)
axs[0].set(xscale='log',xlabel='Step',ylabel='Validation loss');axs[0].legend(frameon=False,fontsize=9)
axs[1].set(xlabel='Seed',ylabel='Loss at step 3000')
for ax in axs:ax.grid(alpha=.2)
save(4)
fig,axs=plt.subplots(1,2,figsize=(9.5,3.2))
p=np.linspace(0,1,200)
axs[0].plot(p,3*(p/3-p*p/4),c=colors[2],label='Keep 2 + means')
axs[0].plot(p,p/3+5*p*p/12,c=colors[1],label='Two opposite pairs + mean')
axs[0].axvline(4/7,ls=':',c='gray');axs[0].set(xlabel='p',ylabel='Expected loss');axs[0].legend(frameon=False,fontsize=9)
q=np.linspace(0,1,201);w=A[1,-1,13,:2];b=A[1,-1,13,2];G=w.T@w
print('Gram row',G[0],b)
for j,c,lab in [(0,colors[0],'Feature 1'),(2,colors[2],'Neighbor 3'),(4,colors[1],'Neighbor 5')]:
 axs[1].plot(q,np.maximum(0,G[0,j]*q+b[j]),c=c,label=lab,lw=2)
axs[1].plot(q,q,ls=':',c='gray');axs[1].set(xlabel='Input amplitude of feature 1',ylabel='Readout');axs[1].legend(frameon=False,fontsize=9)
for ax in axs:ax.grid(alpha=.2)
save(5)
fig,axs=plt.subplots(1,3,figsize=(10,3.6))
for ax,i in zip(axs,ids):
 w=A[1,-1,i,:2];g=w.T@w
 ax.imshow(g,cmap='RdBu_r',vmin=-1.3,vmax=1.3)
 for j,k in product(range(5),repeat=2):
  ax.text(k,j,('%0.2f'%g[j,k]) if abs(g[j,k])>=.005 else '0',ha='center',va='center',fontsize=9,color='white' if abs(g[j,k])>.72 else '#1a3048')
 ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6));ax.set_title(f'p = {P[i]:.2f}')
save(6)
# Central finite differences on a nondegenerate batch
X=rng.random((1,23,5));Z=rng.normal(size=(1,3,5));g=grad(Z[:,:2],Z[:,2:],X)
for j,k in product(range(3),range(5)):
 d=np.zeros_like(Z);d[0,j,k]=1e-6
 np.testing.assert_allclose((evaluate(X[0],(Z+d)[0])-evaluate(X[0],(Z-d)[0]))/2e-6,g[0,j,k],atol=1e-7)
