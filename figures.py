"""Render all numerical figures directly from the archived tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FuncFormatter
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
out=root/'figures';out.mkdir(exist_ok=True)
navy='#132f48';teal='#007c74';gold='#bc580e';blue='#2966a1';gray='#456279';light='#dbe6ed'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold','axes.titlecolor':navy,'axes.titlesize':12,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':light,'pdf.fonttype':42,'grid.color':light,'grid.linewidth':.7,'axes.axisbelow':True,'legend.frameon':False})
curv=pd.read_csv(root/'square_new/budgets.csv')
nest=pd.read_csv(root/'square_new/nested.csv').query('M==24')
dat=pd.read_csv(root/'internal/results/test_models.csv')
t = pd.read_csv(root/'internal/results/summary.csv')
def sty(ax,title):
    ax.set_title(title,loc='left',pad=11)
    ax.grid(axis='y')
    ax.tick_params(length=0,pad=6)
def cur(ax):
    sty(ax,'A   Loss near a regular boundary')
    d=curv.query('m<=24').groupby('m').ratio.quantile([.1,.5,.9]).unstack()
    ax.fill_between(d.index,100*d[.1],100*d[.9],color='#cce9e5',label='P10 – P90')
    ax.plot(d.index,100*d[.5],color=teal,lw=2.3,label='Median')
    ax.axhline(10,color=gray,lw=.8,ls='--')
    for m in [2,11,24]:
        v=d.loc[m,.5]*100
        ax.scatter([m],[v],s=32,c=teal,clip_on=False,zorder=5)
        ax.annotate(f'{v:.1f}%',(m,v),xytext=(8,7) if m<24 else (-26,21),textcoords='offset points',color=teal,fontweight='bold')
    ax.set(xlim=(0,24),ylim=(0,104),xticks=[0,4,8,12,16,20,24],yticks=[0,25,50,75,100])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_xlabel('Signed squares beyond the affine term')
    ax.set_ylabel('Coefficient relative to affine')
    ax.legend(fontsize=9,loc='upper right')
def sched(ax):
    sty(ax,'B   One order for all budgets')
    for name,color,label in [('greedy',gold,'Greedy'),('top',blue,'Magnitude'),('best',teal,'Best order')]:
        ys=np.sort((nest[name]-1)*100)
        ax.plot(np.linspace(0,100,len(ys)),ys,c=color,lw=2.15,label=label)
    ax.set(xlim=(0,100),ylim=(0,85),xticks=[0,25,50,75,100])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_ylabel('Worst excess over budgets 0–24')
    ax.set_xlabel('Percentile across 478 crossings')
    ax.legend(loc='upper left',fontsize=9)
    ax.text(.84,.91,'↑ peak 409%',ha='right',va='top',color=gold,transform=ax.transAxes,fontsize=9)
def cert(ax):
    sty(ax,'A   Whole-box lower bounds')
    for k,fn,col in [(1,'bounds',blue),(2,'spheres2',teal),(10,'spheres10',gold)]:
        z=pd.read_csv(root/'square_new'/f'{fn}.csv').iloc[:,5].to_numpy()*10.**(-12 if k==1 else -18)
        levels=np.logspace(-8,-1,1200)
        ax.plot(levels,(z[:,None]>levels).sum(axis=0),lw=2.1,c=col,label='Rank ≥ '+str(2*k))
    ax.set_xscale('log');ax.set(xlim=(1e-8,.1),ylim=(0,510),yticks=[0,100,200,300,400,478],xticks=[1e-8,1e-6,1e-4,1e-2])
    ax.set_xlabel('Allowed worst logit loss')
    ax.set_ylabel('Certified boxes')
    ax.legend(loc='lower left',fontsize=9)
    ax.scatter([1e-6],[344],s=35,c=gold)
    ax.annotate('344',(1e-6,344),xytext=(9,2),textcoords='offset points',fontweight='bold',color=gold)
def sub(ax):
    sty(ax,'B   Two squares on convex subsets')
    z=pd.read_csv(root/'two_new/exact.csv')
    for den,c in [(64,blue),(128,teal)]:
        y=z[z.den==den]
        ax.scatter(y.lower_e12*1e-9,y.upper_e12*1e-9,s=18,c=c,alpha=.7,label=f'Radius 1/{den}')
    ax.plot([0,32],[0,32],c=gray,ls='--',lw=1)
    ax.set(xlabel='Semidefinite lower bound × 1,000',ylabel='Signed pair upper bound × 1,000',xlim=(0,32),ylim=(0,32))
    ax.legend(loc='upper left',fontsize=9)
    ax.text(.97,.07,'110 strict gaps',ha='right',color=teal,transform=ax.transAxes,weight='bold')
def speed(ax):
    sty(ax,'A   Full inference on one CPU core')
    for k,c in [(12,gray),(24,teal),(48,gold)]:
        df=dat[(dat.budget==k)&(dat.family=='square')]
        p=df.groupby('width').speed.median()
        ax.plot([0,1,2],p,marker='o',color=c,lw=2,label=f'r = {k}')
        if k==24:
            for j,v in enumerate(p):
                ax.annotate(f'{v:.1f}×',(j,v),xytext=[(6,-2),(8,1),(-28,-11)][j],textcoords='offset points',weight='bold',color=c,bbox=dict(facecolor='white',edgecolor='none',pad=.6))
    ax.set(xlim=(-.08,2.08),ylim=(0,19),xticks=[0,1,2],xticklabels=['256','512','1,024'],yticks=[0,4,8,12,16])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{int(v)}×'))
    ax.set_xlabel('Original block width')
    ax.set_ylabel('Median speedup by width')
    ax.legend(loc='upper left',fontsize=9)
def shifts(ax):
    sty(ax,'B   Label changes under stress')
    for i,(f,c,label) in enumerate([('linear',blue,'Affine'),('square',teal,'Square'),('hinge',gold,'Absolute')]):
        d=t[(t.budget==24)&(t.family==f)].set_index('split').loc[['test','noise','shift']]
        y=d.changed*100/d.n
        ax.bar(np.arange(3)+(i-1)*.235,y,width=.21,color=c,label=label)
    ax.set(xticks=[0,1,2],xticklabels=['Test','Noise','1 px shift'],ylim=(0,8))
    ax.set_ylabel('Disagreement with teacher')
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.legend(loc='upper left',fontsize=9)
for name,one,two in [('local',cur,sched),('finite',cert,sub),('cpu',speed,shifts)]:
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    fig.subplots_adjust(left=.085,right=.977,top=.86,bottom=.185,wspace=.36)
    one(axs[0]);two(axs[1])
    fig.savefig(out/(name+'.pdf'));plt.close(fig)
ref=pd.read_csv(root/'internal/results/sensitivity.csv')
def plot_iters(axs):
    x=np.arange(5)
    labels=['20','80','320','1,280','5,120']
    sty(axs[0], 'A   Relative hidden error')
    sty(axs[1], 'B   Changes of label')
    for a in axs:
        a.set_xlabel('Iteration cap')
        a.set(xticks=x,xticklabels=labels,xlim=(-.15,4.18))
    for splitname,color,desc in [('test',teal,'Test'),('validation',gold,'Validation'),('fit',blue,'Fit')]:
        df=ref[ref.split==splitname].groupby('steps')
        axs[0].plot(x,100*df.nrmse.median(),lw=2,marker='o',c=color,label=desc)
        if splitname!='fit':
            data=df.changed.sum().to_numpy()
            axs[1].plot(x,data,lw=2,marker='o',c=color,label=desc)
            for i,v in enumerate(data):
                sign=1 if (i in [0,2,3])==(splitname=='test') else -1
                axs[1].annotate(str(v),(i,v),textcoords='offset points',xytext=(-7 if i==1 and sign>0 else 0,11 if i==1 and sign>0 else (7 if sign>0 else -15)),ha='center',weight='bold',color=color)
    axs[0].yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    axs[0].set(ylim=(2,5.8),yticks=[2,3,4,5])
    axs[0].legend(fontsize=9,loc='upper right')
    axs[1].set(ylim=(7,39),yticks=[10,20,30])
    axs[1].legend(fontsize=9,loc='upper right')
fig,axs=plt.subplots(1,2,figsize=(10,3.55))
fig.subplots_adjust(left=.063,right=.977,top=.85,bottom=.185,wspace=.24)
plot_iters(axs)
fig.savefig(out/'refit.pdf');plt.close(fig)
