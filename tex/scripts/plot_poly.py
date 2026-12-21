from poly_summary import *
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b2c1cc','axes.titleweight':'bold','text.color':'#163651','axes.labelcolor':'#163651'})
pal=['#245c9c','#e27232','#058a81','#8a51a3','#c83859','#927021']
names=['Adam','Muon','Matched']
def save(i):
 plt.tight_layout();plt.savefig(root/'figures'/f'poly{i}.png',dpi=225,bbox_inches='tight');plt.close()
def heat(ax,C,label):
 ax.imshow(C,cmap='RdBu_r',vmin=-1,vmax=1);ax.set_title(label)
 n=len(C);ax.set_xticks(range(n),range(1,n+1));ax.set_yticks(range(n),range(1,n+1))
 if n<=6:
  for i in range(n):
   for j in range(n):
    x=C[i,j];txt=f'{x:.2f}' if abs(x)>.015 else '0'
    ax.text(j,i,txt,ha='center',va='center',fontsize=8 if n==6 else 10,color='white' if abs(x)>.65 else '#17334b')
def solid(ax,w,title,edges=True):
 C=geom(w)[0];n=w.shape[1]
 # Pick a camera direction to separate the projected vertices, without moving the points.
 u=w/np.linalg.norm(w,axis=0)
 r=np.random.default_rng(76);R=np.linalg.qr(r.normal(size=(200,3,3)))[0]
 xy=R@u;ij=list(combinations(range(n),2))
 val=np.min([np.linalg.norm(xy[:,:2,i]-xy[:,:2,j],axis=1) for i,j in ij],axis=0)
 ix=np.argmax(val+np.min(np.linalg.norm(xy[:,:2],axis=1),axis=1)*.45)
 if n==4:ix=np.argmin(np.abs(xy[:,2,0]-.955))
 x,y,z=xy[ix];ax.set(aspect='equal',xlim=(-1.28,1.28),ylim=(-1.28,1.28));ax.axis('off');ax.set_title(title)
 for i,j in ij:
  if not edges:continue
  far=(z[i]+z[j])<-.32
  ax.plot(x[[i,j]],y[[i,j]],lw=1.3 if n==6 and C[i,j]<-.9 else 1.6,color='#e07231' if n==6 and C[i,j]<-.9 else '#33668d',alpha=.42 if far else .88,ls='--' if far or (n==6 and C[i,j]<-.9) else '-')
 for i in np.argsort(z):
  ax.plot([0,x[i]],[0,y[i]],color=pal[i],lw=1.1,alpha=.6)
  ax.scatter(x[i],y[i],s=180+38*z[i],color=pal[i],edgecolor='white',zorder=4)
  ax.text(x[i],y[i],str(i+1),color='white',weight='bold',ha='center',va='center',zorder=5,fontsize=9)
 ax.scatter([0],[0],s=14,c='#203953')
fig,axs=plt.subplots(1,4,figsize=(11.7,3.1))
for ax,d in zip(axs,[2,3,4,6]):heat(ax,geom(data(d,6)[0,-1,0,2,:-1])[0],f'd = {d}')
save(1)
for i,(a,j) in enumerate([(extra('sum',3,4),0),(data(3,6),2)],2):
 fig,axs=plt.subplots(1,3,figsize=(10,3.35))
 for ax,k in zip(axs[:2],[0,1]):solid(ax,a[0,-1,k,j,:-1],names[k])
 heat(axs[2],geom(a[0,-1,0,j,:-1])[0],'Adam: cosine')
 save(i)
fig,axs=plt.subplots(1,3,figsize=(10,3.3))
for ax,(d,n),typ in zip(axs,[(4,5),(4,8),(6,12)],['sum','p','p']):
 w=extra(typ,d,n)[0,-1,0,0 if typ=='sum' else 2,:-1]
 C=geom(w)[0]
 if n==2*d:
  order=[]
  for j in range(n):
   if j not in order:order.extend([j,int(np.argmin(C[j]))])
  C=C[order][:,order]
 heat(ax,C,f'd = {d}, n = {n}')
save(4)
fig,axs=plt.subplots(1,2,figsize=(9.6,3.25))
for ax,a,j,title in [(axs[0],extra('sum',3,4),0,'Tetrahedron'),(axs[1],data(3,6),2,'Octahedron')]:
 for k,c in enumerate(pal[:3]):
  yy=np.array([[passgeo(w) for w in row] for row in a[:,:,k,j,:-1]]).sum(0)
  print(title,k,yy)
  ax.plot(range(7),yy,color=c,lw=2,marker=['o','s','^'][k],label=names[k],ls=['-','--',':'][k])
 ax.set(ylim=(-.5,12.6),xticks=range(7),xticklabels=steps,yticks=[0,3,6,9,12],ylabel='Matches / 12',xlabel='Step',title=title);ax.grid(alpha=.18)
axs[1].legend(loc='lower right',frameon=False,fontsize=9)
save(5)
rows=list(csv.DictReader(open(root/'data/poly.csv')))
def arr(d,n,p,k,field='loss_per_feature'):
 return np.array([float(r[field]) for r in rows if int(r['d'])==d and int(r['n'])==n and float(r['p'])==p and r['opt']==names[k]])
fig,axs=plt.subplots(1,2,figsize=(9.8,3.3))
for ax,p in zip(axs,[.6,.1]):
 for k,c in enumerate(pal[:3]):
  v=arr(3,6,p,k)
  ax.scatter(np.arange(12),1000*v,s=29,color=c,label=names[k],marker=['o','s','^'][k])
 ax.set(xticks=range(12),xlabel='Seed',ylabel='MSE per feature x 1000',title=f'p = {p}');ax.grid(alpha=.18)
fig.legend(loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.09))
save(6)
fig,axs=plt.subplots(1,2,figsize=(9.6,3.3))
for ax,field,title in zip(axs,['loss_per_feature','rank'],['MSE per feature x 1000','Effective dimension']):
 for k,c in enumerate(pal[:3]):
  v=np.array([np.median(arr(d,6,.1,k,field)) for d in [2,3,4,6]])
  ax.plot([2,3,4,6],v*(1000 if field=='loss_per_feature' else 1),ls=['-','--',':'][k],marker=['o','s','^'][k],color=c,lw=2,label=names[k])
 ax.set(xticks=[2,3,4,6],xlabel='d',title=title);ax.grid(alpha=.2)
axs[0].legend(frameon=False)
save(7)
with open(root/'data/poly_extra.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['setting','d','n','seed','opt','p','match','err','min_norm','CV'])
 for typ,d in [('sum',3),('sum',4),('sum',6),('dense',3)]:
  z=np.load(root/'data'/f'{typ}{d}_{d+1}.npz')
  for s,aa in enumerate(z['A'][:,-1]):
   for k,row in enumerate(aa):
    for p,a in zip(z['P'],row):wr.writerow([typ,d,d+1,s,names[k],p,int(passgeo(a[:-1])),*geom(a[:-1])[1:]])
fig,axs=plt.subplots(2,5,figsize=(10.2,4.2))
for i,z in enumerate([extra('sum',3,4)[0,:,0,0,:-1],data(3,6)[0,:,0,2,:-1]]):
 r=np.random.default_rng(12);Q=np.linalg.qr(r.normal(size=(500,3,3)))[0]
 u=Q@z[-1];ix=np.argmax(np.min([np.linalg.norm(u[:,:2,j]-u[:,:2,k],axis=1) for j,k in combinations(range(u.shape[-1]),2)],axis=0))
 for col,t in enumerate([0,1,2,3,6]):
  ax=axs[i,col];ax.axis('off');ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),aspect='equal')
  ax.axhline(0,color='#ededed');ax.axvline(0,color='#ededed')
  x,y,h=Q[ix]@z[t]
  for j in np.argsort(h):
   ax.plot([0,x[j]],[0,y[j]],color=pal[j],lw=1.6)
   ax.scatter(x[j],y[j],color=pal[j],s=42+20*h[j],edgecolor='white',lw=.5,zorder=5)
  if i==0:ax.set_title(str(steps[t]))
save(8)
