"""Fig. 2 of the conference paper (defence plane). Run from src/:  python fig_conf.py  -> ../figures/
Revision: macro-F1 on a 0-1 scale (as in the tables), reference stream named in every panel, finite epsilon only."""
import numpy as np, pandas as pd
import plot_style as F
import matplotlib.pyplot as plt
R='../results/'
CH={'MotionSense':1/24,'MHEALTH':1/10,'UCI-HAR':1/30}
fig,axs=plt.subplots(1,4,figsize=(F.PAGEW,2.25),sharey=True)
fig.subplots_adjust(left=0.058,right=0.99,top=0.79,bottom=0.19,wspace=0.10)
def draw(ax,noise,ldp,title,ch):
    for cfg,c,m in [('single',F.SINGLE,'o'),('multi',F.MULTI,'s')]:
        g=noise[noise.config==cfg].groupby('level').agg(f=('f1','mean'),r=('top1','mean')).reset_index()
        ax.plot(g.f,100*g.r,color=c,ls=(0,(3,2)),lw=1.0,marker=m,ms=3.4,mfc='white',mec=c,mew=0.8,zorder=2)
        g=ldp[(ldp.config==cfg)&np.isfinite(ldp.level)].groupby('level').agg(f=('f1','mean'),r=('top1','mean')).reset_index()
        ax.plot(g.f,100*g.r,color=c,lw=1.3,marker=m,ms=3.6,mec='white',mew=0.4,zorder=3)
    ax.axhline(100*ch,color=F.GREY,lw=0.6,ls=(0,(1,1.5)),zorder=1)
    ax.set_xlim(0.05,1.0); ax.set_xticks([0.2,0.4,0.6,0.8,1.0]); ax.set_ylim(0,100); ax.set_yticks([0,25,50,75,100])
    ax.set_xlabel('Activity macro-F1'); ax.set_title(title); ax.grid(axis='x',color=F.GRID,lw=0.5)
REF={'MotionSense':'GRV','MHEALTH':'WRIST','UCI-HAR':'TACC'}
for ax,d in zip(axs[:3],F.DS):
    n=pd.read_csv(R+f'rq4_seeds_{d}.csv').rename(columns={'sigma':'level'}).replace({'best single':'single','all-stream fusion':'multi'})
    l=pd.read_csv(R+f'dp5_{d}.csv').rename(columns={'eps':'level'})
    draw(ax,n,l,f'{d}, within ({REF[d]})',CH[d])
x=pd.read_csv(R+'defense_cross_MotionSense.csv')
draw(axs[3],x[x.defense=='noise'],x[x.defense=='ldp'].assign(level=lambda t:t.level.astype(float)),'MotionSense, across (GYR)',CH['MotionSense'])
axs[0].set_ylabel('Re-identification top-1 (%)')
axs[0].annotate('chance',(0.06,100*CH['MotionSense']),xytext=(0,2),textcoords='offset points',fontsize=6.6,color=F.GREY,va='bottom')
F.top_legend(fig,[F.mk(F.SINGLE,'o',ls='-',label='Single: LDP'),F.mk(F.MULTI,'s',ls='-',label='Fused: LDP'),
                  F.mk(F.SINGLE,'o',False,ls=(0,(3,2)),lw=1.0,label='Single: feature noise'),
                  F.mk(F.MULTI,'s',False,ls=(0,(3,2)),lw=1.0,label='Fused: feature noise')],y=1.0)
import os; os.makedirs('../figures', exist_ok=True)
fig.savefig('../figures/fig_defense_plane.pdf'); fig.savefig('../figures/fig_defense_plane.png', dpi=300)
