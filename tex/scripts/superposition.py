"""Exact enumeration over binary inputs and analytic figures; no training."""
from pathlib import Path
from itertools import product
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/'figures'
blue,orange,teal,gray='#16548b','#d45526','#00867c','#65798c'
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b5bfca','text.color':'#163957','axes.titleweight':'bold'})
def save(n):
 plt.tight_layout();plt.savefig(out/('sp'+str(n)+'.png'),dpi=225,bbox_inches='tight');plt.close()
def polygon(n):
 t=np.arange(n)*2*np.pi/n
 return np.stack([np.cos(t),np.sin(t)],axis=0)
def draw(ax,n,active):
 W=polygon(n)
 ax.axis('off');ax.set_aspect('equal');ax.set_xlim(-1.38,1.38);ax.set_ylim(-1.35,1.35)
 if n>2:ax.add_patch(plt.Circle((0,0),1,fill=False,ec='#b5c9dc',ls='--'))
 else:ax.plot([-1.3,1.3],[0,0],color='#b5c9dc')
 for i,v in enumerate(W.T):
  color=orange if i in active else blue
  ax.annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=2.5,color=color))
  ax.text(*(1.17*v),str(i+1),ha='center',va='center',color=color,weight='bold')
 ax.scatter([0],[0],s=12,color=gray)
 if len(active)==2:
  h=W[:,active].sum(1);ax.annotate('',xy=h,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=2.7,color=teal))
  ax.text(*(h+[.09,.10]),'$h$',color=teal)
fig,axs=plt.subplots(1,3,figsize=(10,3.1))
for ax,n,r in zip(axs,[2,3,5],[1,2,2]):
 draw(ax,n,[0]);ax.set_title(f'd = {r},  n = {n}')
save(1)
a=(np.sqrt(5)-1)/4;b=-(1+np.sqrt(5))/4
W=polygon(5);G=W.T@W
def decode(t):return np.maximum(0,t-a)/(1-a)
def bars(ax,v,title):
 ax.bar(np.arange(1,6),v,color=[orange if i==0 else teal if k>0 else blue for i,k in enumerate(v)],width=.63)
 for i,k in enumerate(v):ax.text(i+1,k+(.07 if k>=0 else -.08),f'{k:.2f}',va='bottom' if k>=0 else 'top',ha='center',fontsize=10)
 ax.axhline(0,color=gray,lw=.8);ax.set_xticks(range(1,6));ax.set_ylim(-1.16,1.4);ax.set_title(title)
fig,axs=plt.subplots(1,3,figsize=(10.5,3))
draw(axs[0],5,[0]);axs[0].set_title('Input 1')
bars(axs[1],G[:,0],'Projections');axs[1].axhline(a,ls='--',color=orange)
bars(axs[2],decode(G[:,0]),'Threshold + gain')
save(2)
def losses(n,t=0):
 Q=polygon(n);X=np.array(list(product([0.,1.],repeat=n)))
 H=np.maximum(X@Q.T@Q-t,0)/(1-t)
 L=((X-H)**2).sum(1);K=X.sum(1).astype(int)
 C=np.bincount(K,weights=L);print(n,t,C)
 return lambda p:sum(c*p**k*(1-p)**(n-k) for k,c in enumerate(C))
L2,L3,L5,L0=losses(2),losses(3),losses(5,a),losses(5)
for p in [.05,.1,.2,.3,.5]:
 np.testing.assert_allclose([L2(p),L3(p)],[2*p*p,1.5*p*p*(1+p)])
 print(p,L5(p),L0(p),3*p)
print('pairs',decode(G[:,0]+G[:,1]),decode(G[:,0]+G[:,2]))
fig,axs=plt.subplots(1,2,figsize=(9.4,3.1))
for ax,end in zip(axs,[.12,1]):
 p=np.linspace(0,end,301)
 for f,c,l in [(L0,gray,'ReLU'),(L5,teal,'Threshold + gain'),(lambda p:3*p,orange,'Keep 2 of 5')]:ax.plot(p,f(p),lw=2.4,color=c,label=l)
 ax.set(xlabel='p',ylabel='Expected squared error',xlim=(0,end));ax.grid(alpha=.18)
axs[0].legend(frameon=False,fontsize=10)
save(3)
fig,axs=plt.subplots(1,3,figsize=(10,3.2))
x=np.array([1,1,-1,-1]);u=np.array([1,-1,1,-1])
for ax,d in zip(axs,[4,16,256]):
 B=np.tile(np.stack([x,u],axis=1),(d//4,1))
 E=B@W;M=E.T@E/d
 np.testing.assert_allclose(M,G,atol=1e-12)
 ax.imshow(M,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_title(f'd = {d}')
 for i,j in product(range(5),repeat=2):ax.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',color='white' if abs(M[i,j])>.7 else '#183a5a',fontsize=9)
 ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
save(5)
fig,axs=plt.subplots(1,2,figsize=(9.4,3.2))
d=np.array([4,16,64,256,1024])
for ax,y,c,name in [(axs[0],1/np.sqrt(d),blue,'Random pair: RMS'),(axs[1],d*a,orange,'Pentagon: adjacent pair')]:
 for v,txt,style in [(y if ax==axs[0] else y/d,'dot / d','-o'),(y*np.sqrt(d) if ax==axs[0] else y/np.sqrt(d),'dot / sqrt(d)','--s')]:
  ax.plot(range(5),v,style,lw=2.2,label=txt,color=c if style=='-o' else gray)
 ax.set_xticks(range(5),d);ax.set_xlabel('d');ax.set_title(name);ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=10)
save(4)
fig,axs=plt.subplots(1,4,figsize=(11,2.8))
for j in [1,2]:
 ax=axs[2*j-2]; draw(ax,5,[0,j]);ax.set(xlim=(-1.85,1.85),ylim=(-1.85,1.85));ax.set_title(f'Input 1 + {j+1}')
 ax=axs[2*j-1];r=decode(G[:,0]+G[:,j])
 ax.bar(range(1,6),r,color=teal,width=.56);ax.scatter(range(1,6),np.eye(5)[0]+np.eye(5)[j],marker='_',color=orange,s=220,lw=3,zorder=3)
 ax.set_xticks(range(1,6));ax.set_ylim(-.08,1.85);ax.set_title('Readout')
 for i,k in enumerate(r):
  if k>1e-8:ax.text(i+1,k+.05,f'{k:.3f}',ha='center')
 np.testing.assert_allclose(np.sum((r-np.eye(5)[0]-np.eye(5)[j])**2),[.4,2.2][j-1])
np.testing.assert_allclose([L5(.1),L0(.1)],[.111561184,.141879426],atol=1e-9)
save(6)
