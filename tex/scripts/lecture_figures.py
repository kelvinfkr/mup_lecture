from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def read(name):
 with open(root/'data'/('gpu_'+name+'.csv')) as f:return list(csv.DictReader(f))
raw=read('all');comp=read('compare');assert len(raw)==720 and len(comp)==24
width=[32,64,128,256,512,1024];methods=['Adam SP','Adam muP','Muon SP','Muon muP']
grid=2.**np.arange(-11,-1);idx=np.arange(6)
a=np.zeros((6,4,10,3,9));seen=set()
for row in raw:
 key=(width.index(int(row['d'])),methods.index(row['method']),int(np.log2(float(row['lr'])))+11,int(row['seed']))
 assert key not in seen;seen.add(key)
 a[key]=list(map(float,list(row.values())[4:]))
assert np.isfinite(a).all()
np.testing.assert_allclose(a[0,::2],a[0,1::2])
mean=a.mean(3);best=mean[:,:,:,0].argmin(2)
direct=np.stack([mean[:,k,best[0,k]] for k in range(4)],1)
tuned=np.stack([mean[idx,k,best[:,k]] for k in range(4)],1)
for row in comp:
 i=width.index(int(row['d']));k=methods.index(row['method'])
 np.testing.assert_allclose(list(map(float,list(row.values())[2:])),np.r_[grid[best[0,k]],grid[best[i,k]],direct[i,k,1]/tuned[i,k,1],direct[i,k],tuned[i,k]],rtol=2e-5)
np.testing.assert_allclose(a[...,6]/a[...,4],a[...,8],rtol=1e-5)
print('Verified all 720 runs, 24 groups and response ratios.')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b6c5cc','axes.titleweight':'bold','text.color':'#153554'})
pal=['#bf4a26','#018878','#99632a','#335898']
def save(i):
 plt.tight_layout();plt.savefig(root/'figures'/f'lab{i}.png',dpi=230,bbox_inches='tight');plt.close()
fig,axs=plt.subplots(2,2,figsize=(9.7,5.4),sharex=True,sharey=True)
for k,ax in enumerate(axs.flat):
 for i in [0,2,5]:
  c=['#a64930','#657e9c','#008677'][[0,2,5].index(i)];x=np.log2(grid)
  ax.plot(x,mean[i,k,:,0],lw=2,c=c,label=str(width[i]))
  j=best[i,k];ax.scatter(x[j],mean[i,k,j,0],c=[c],s=32,zorder=4)
 ax.set(yscale='log',title=methods[k],xticks=range(-11,-1));ax.grid(alpha=.16);ax.axvline(best[0,k]-11,ls=':',c='#213746')
 if k>1:ax.set_xlabel('log2 base learning rate')
 if k%2==0:ax.set_ylabel('Validation MSE')
axs[0,0].legend(frameon=False,loc='lower left',ncol=3,fontsize=9)
save(1)
for i,titles,values in [(2,['Transferred MSE','Transfer / retuned'],[direct[:,:,1],direct[:,:,1]/tuned[:,:,1]]),(3,['Acute angle (degrees)','After retuning (degrees)'],[direct[:,:,2],tuned[:,:,2]]),(4,['Self response','Cross response','Cross / self (%)'],[direct[:,:,4],direct[:,:,6],direct[:,:,8]*100])]:
 fig,axs=plt.subplots(1,len(values),figsize=(10,3.35))
 for ax,title,y in zip(axs,titles,values):
  for k in range(4):
   ax.plot(idx,y[:,k],marker=['o','s','^','D'][k],ls='--' if k%2==0 else '-',color=pal[k],label=methods[k],lw=2)
  if i!=3:ax.set_yscale('log')
  else:ax.set_ylim(-2,94)
  ax.set(xticks=idx,xticklabels=width,title=title,xlabel='Width');ax.grid(alpha=.2)
 fig.legend(loc='lower center',bbox_to_anchor=(.5,-.1),frameon=False,ncol=4,handles=axs[0].lines)
 save(i)
