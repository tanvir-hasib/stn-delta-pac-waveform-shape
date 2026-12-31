"""Step 2: draw all figures of the paper from results/figure_values.pkl (made by compute.py) into paper/."""
import pickle
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter
from scipy.signal import hilbert
from scipy.stats import trim_mean
import coupling_tests as T
from comodulogram import FA, FP, comod

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
W = dict(TESTS=T.TESTS)
DB_, OXC_, GR, INK, PUR = "#0F6FB0", "#D9601A", "#8A8F98", "#1F2933", "#7A3E9D"
CM = LinearSegmentedColormap.from_list("pac", ["#123A63", "#4C8FC4", "#C9DFF0", "#FFFFFF", "#FAD5B0", "#E8743B", "#8C1C13"])

def apply_figure_style(sizes=(9, 8, 7)):
    """Open frame, small ticks, three text sizes."""
    a, b, c = sizes
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": a, "axes.labelsize": a, "axes.titlesize": a, "legend.fontsize": b, "xtick.labelsize": c, "ytick.labelsize": c,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8, "xtick.major.width": .8, "ytick.major.width": .8, "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 450, "savefig.bbox": "tight"})

def panel_letter(ax, letter, dx=-.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 1, fontweight="bold", va="bottom", ha="left")

def bp(x, b): return T.bandpass(x, b)
def tm(A): return trim_mean(A, .1, axis=0)
def pc(v): return 100 * np.exp(v)

def pinkn(rng,n):
    f=np.fft.rfftfreq(n,1/200); a=np.zeros(len(f)); k=f>=.5; a[k]=f[k]**-.75
    x=np.fft.irfft(a*np.exp(2j*np.pi*rng.random(len(f))),n); return x/x.std()

def nbn(rng,n,b):
    from scipy.signal import hilbert
    z=hilbert(bp(rng.standard_normal(n),b)); return z/np.sqrt(np.mean(np.abs(z)**2)/2)

def demo(kind,seed):
    rng=np.random.default_rng(seed); n=240*200; d=nbn(rng,n,(1.2,2.2)); ph=np.angle(d); x=.55*pinkn(rng,n)
    A=np.abs(d)
    x=x+1.0*A*np.cos(ph)
    if kind=='shape': x=x+A*sum(.62*k**-.75*np.cos((k+2)*ph+(k+1)*.9-.3) if k else .62*np.cos(2*ph+.6) for k in range(0,16))
    beta=nbn(rng,n,(16,26)).real
    x=x+(.42*(1+(.65*np.cos(ph-2.2) if kind=='true' else 0))*beta if kind!='shape' else .10*beta)
    return x

def spec(x,g):
    n=400; w=np.hanning(n); seg=[x[i:i+n] for i in range(0,len(x)-n+1,n//2) if g[i:i+n].all()]
    P=np.mean([np.abs(np.fft.rfft((s-s.mean())*w))**2 for s in seg],0); f=np.fft.rfftfreq(n,1/200); k=(f>=1)&(f<=45); return f[k],P[k]/P[k].sum()

def byphase(x,g,band=(13,30),slow=(1,4)):
    k=g.copy(); k[:600]=k[-600:]=False; ph=np.angle(hilbert(bp(x,slow)))[k]; a=np.abs(hilbert(bp(x,band)))[k]
    return np.array([a[(ph>=p)&(ph<q)].mean() for p,q in zip(EDG[:-1],EDG[1:])])/a.mean()

def cycle(x,g,slow=(1,4),nb=40):
    k=g.copy(); k[:600]=k[-600:]=False; ph=np.angle(hilbert(bp(x,slow)))[k]; v=(x-x[g].mean())[k]; e=np.linspace(-np.pi,np.pi,nb+1)
    c=np.array([v[(ph>=p)&(ph<q)].mean() for p,q in zip(e[:-1],e[1:])]); c-=c.mean(); return c/np.sqrt(2*np.mean(c**2))

def polar(ax,v,col,edge='white',rmax=None,ref=1.0,lab=True):
    w=np.diff(EDG)[0]; ax.bar(MID,v,width=w*.94,color=col,alpha=.88,edgecolor=edge,lw=.4,zorder=2)
    ax.plot(np.linspace(0,2*np.pi,200),np.full(200,ref),color=INK,lw=.9,ls=(0,(4,2)),zorder=3)
    ax.set_yticks([]); ax.set_xticks([0,np.pi/2,np.pi,3*np.pi/2],['0°','90°','±180°','−90°'] if lab else ['']*4); ax.tick_params(pad=-3,labelsize=7)
    ax.spines['polar'].set_color('#C9CED6'); ax.grid(False); ax.set_ylim(0,rmax or max(v)*1.05)

def cmap_ax(ax,m,vm,boxes=True,yl=True,xl=True):
    ax.set_facecolor('#E3E6EA'); fp,fa=FP,FA
    im=ax.pcolormesh(np.append(fp-.125,fp[-1]+.125),np.append(fa-.5,fa[-1]+.5),np.ma.masked_invalid(m),cmap=CM,vmin=-vm,vmax=vm,rasterized=True)
    ax.set_xticks([1,2,3,4]); ax.set_yticks([5,10,20,30,40]); ax.set_xlim(.875,4.125); ax.set_ylim(4.5,40.5)
    if boxes:
        for (x0,x1,y0,y1) in ((.9,2,4.6,8),(.9,2,8,13),(.9,4.1,13,30)): ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec=INK,lw=.8,ls=(0,(3,2))))
    if yl: ax.set_ylabel('Amplitude frequency (Hz)')
    if xl: ax.set_xlabel('Phase frequency (Hz)')
    return im

def strip(ax,x,v,c,w=.26,ms=4.2,mk='o'):
    v=np.sort(np.asarray(v,float)); ax.plot(x+np.linspace(-w,w,len(v)),v,mk,color=c,ms=ms,alpha=.75,mec='white',mew=.4,zorder=3); ax.plot([x-w-.05,x+w+.05],[np.median(v)]*2,color=INK,lw=2.2,zorder=4,solid_capstyle='butt')

def pz(m): return (m[...,0,:,:]-m[...,1,:,:])/m[...,2,:,:]

def combine(c,fn):
    S=list(DUS if c=="Düsseldorf" else OX); r=fn(np.array([pz(RC[(c,s)]) for s in S])); a=np.full_like(r,np.nan)
    for t,(lo,hi) in {'delta-theta':(0,8),'delta-alpha':(8,13),'delta-beta':(13,99)}.items():
        m=fn(np.array([np.mean(pz(AC[(c,s,t)]),0) for s in S])); k=(FA>=lo)&(FA<hi); a[k]=m[k]
    return r,a

def expected(obs,sims,frac=.3):
    S,r=sims[:,1:],sims[:,0]; mu,sd=S.mean(0),S.std(0); Z,m=(S-mu)/sd,max(40,int(frac*len(S)))
    def sc(q,y,skip=None):
        d=np.sqrt(((Z-q)**2).sum(1)); 
        if skip is not None: d[skip]=np.inf
        nr=np.argsort(d)[:m]; k=1-(d[nr]/d[nr].max())**2; D=np.column_stack([np.ones(m),Z[nr]-q])*np.sqrt(k+1e-6)[:,None]
        b=np.linalg.solve(D.T@D+.05*m*np.diag([0,1,1,1,1]),D.T@(r[nr]*np.sqrt(k+1e-6))); res=r[nr]-b[0]-(Z[nr]-q)@b[1:]
        return b[0],(y-b[0])/np.sqrt(np.sum(k*res**2)/k.sum())
    return sc((obs[1:]-mu)/sd,obs[0]),np.array([sc(Z[i],r[i],i)[0] for i in range(len(r))])

def fig2c(ax,big=False):
    lo,hi=pc(min(es.min(),S0[:,0].min()))*.6,pc(max(es.max(),S0[:,0].max()))*1.6
    ax.plot([lo,hi],[lo,hi],color=INK,lw=1,ls=(0,(4,2)),label='Equal to expected'); ax.plot(pc(es),pc(S0[:,0]),'o',color='#9AA1AC',ms=3.8,alpha=.8,mec='none',label='Artificial signals (300)'); ax.plot(pc(e0),pc(q0[0]),'*',color=DB_,ms=17,mec='white',mew=.8,label='Real recording',zorder=5); ax.set_xscale('log'); ax.set_yscale('log')

def card(ax,x,y,w,h,fc,ec,title,lines,tc='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.10',fc='white',ec=ec,lw=1.2)); ax.add_patch(FancyBboxPatch((x,y+h-.42),w,.42,boxstyle='round,pad=0,rounding_size=.10',fc=ec,ec=ec,lw=1.2)); ax.add_patch(Rectangle((x,y+h-.42),w,.14,fc=ec,ec='none'))
    ax.text(x+.12,y+h-.22,title,color='white',fontsize=8.5,fontweight='bold',va='center')
    for i,l in enumerate(lines): ax.text(x+.12,y+h-.62-.235*i,l,fontsize=7.4,va='center',color=INK)

def fig1():
    fig=plt.figure(figsize=(7.0,6.3)); gs=fig.add_gridspec(4,4,width_ratios=[1,1,1,.05],height_ratios=[.75,.45,1.15,1.35],hspace=.42,wspace=.34,left=.085,right=.93,top=.93,bottom=.075)
    ST={'none':('1.2','1.0'),'shape':('225.6','0.0'),'true':('151.7','4.6')}
    for j,k in enumerate(SIM):
        x=SIM[k]; a,b=int(T0[k]*200),int((T0[k]+3.5)*200); t=np.arange(b-a)/200
        ax=fig.add_subplot(gs[0,j]); ax.plot(t,x[a:b],color=INK,lw=.8); ax.axis('off'); ax.set_xlim(0,3.5); ax.set_title(NAME[k],loc='left',fontsize=9,color=COL[k] if k!='none' else '#5B616B',fontweight='bold'); panel_letter(ax,'abc'[j],dx=-.10,dy=1.12)
        if j==0: ax.text(-.06,.5,'Signal',rotation=90,transform=ax.transAxes,va='center',ha='right',fontsize=8)
        ax=fig.add_subplot(gs[1,j]); y=bp(x,(13,30)); e=np.abs(hilbert(y)); ax.fill_between(t,-e[a:b],e[a:b],color=COL[k],alpha=.18,lw=0); ax.plot(t,y[a:b],color=COL[k],lw=.7); ax.axis('off'); ax.set_xlim(0,3.5)
        if j==0: ax.text(-.06,.5,'13–30 Hz',rotation=90,transform=ax.transAxes,va='center',ha='right',fontsize=8); ax.plot([2.4,3.4],[-1.25*e[a:b].max()]*2,color=INK,lw=1.5,clip_on=False); ax.text(2.9,-1.4*e[a:b].max(),'1 s',ha='center',va='top',fontsize=7)
        ax=fig.add_subplot(gs[2,j],projection='polar'); polar(ax,byphase(x,g1),COL[k],rmax=2.6 if k=='shape' else 1.8); ax.text(1.02,-.02,f'$z_{{\\mathrm{{std}}}}$ = {ST[k][0]}\n$z_{{\\mathrm{{shape}}}}$ = {ST[k][1]}',transform=ax.transAxes,fontsize=7.5,ha='left',va='bottom')
        ax=fig.add_subplot(gs[3,j]); m=(SCM[k][0]-SCM[k][1])/SCM[k][2]; im=cmap_ax(ax,m,60,boxes=False,yl=j==0); ax.add_patch(Rectangle((.9,13),3.2,17,fill=False,ec=INK,lw=.8,ls=(0,(3,2))))
    cb=fig.colorbar(im,cax=fig.add_subplot(gs[3,3]),extend='both'); cb.set_label('Coupling ($z$)'); cb.outline.set_visible(False); return fig

def fig2():
    fig=plt.figure(figsize=(6.85,6.0)); gs=fig.add_gridspec(2,2,height_ratios=[.78,1.5],width_ratios=[1.12,1],hspace=.12,wspace=.3,left=.02,right=.985,top=.975,bottom=.075)
    ax=fig.add_subplot(gs[0,:]); ax.set_xlim(0,10); ax.set_ylim(0,2.45); ax.axis('off')
    card(ax,.1,.1,3.0,2.1,None,DB_,'1  Discovery',['Düsseldorf, rest, off medication','20 patients, 240 s','Method developed here','Result: apparent coupling that','waveform shape can explain','Status: exploratory'])
    card(ax,3.5,.1,3.0,2.1,None,'#4B5563','2  Rules fixed',['Simulated Oxford-size studies','Cut-off, limits, outcome table','Contacts chosen by beta power','Plan and code registered','at osf.io/scgwx before any','Oxford delta result was seen'])
    card(ax,6.9,.1,3.0,2.1,None,OXC_,'3  Registered test, run once',['Main: Oxford, rest, off medication','13 patients, 113–240 s','Secondary: Oxford, stepping','12 patients, on medication','Result: no coupling beyond','waveform shape'])
    for x_ in (3.14,6.54): ax.add_patch(FancyArrowPatch((x_,1.15),(x_+.33,1.15),arrowstyle='-|>',mutation_scale=13,color=INK,lw=1.6))
    ax.text(-.02,2.42,'a',fontsize=10,fontweight='bold',va='top')
    sub=gs[1,0].subgridspec(2,1,height_ratios=[1.35,1],hspace=.1); ax=fig.add_subplot(sub[0]); x,g=DUS[s0]; i0=100*200; L_=5*200
    for i,(v,c) in enumerate([(x,DB_)]+[(A0_[k].astype(float),GR) for k in (0,1,2)]):
        u=v[i0:i0+L_]; u=(u-u.mean())/x[g].std()/7.5; ax.plot(np.arange(L_)/200,u-i*1.05-(.12 if i else 0),color=c,lw=.75); ax.text(-.15,-i*1.05-(.12 if i else 0),'Real' if i==0 else f'Artificial {i}',ha='right',va='center',fontsize=7.6,color=c if i==0 else '#5B616B',fontweight='bold' if i==0 else None)
    ax.plot([4,5],[-3.95]*2,color=INK,lw=1.5); ax.text(4.5,-4.0,'1 s',ha='center',va='top',fontsize=7); ax.axis('off'); ax.set_xlim(-1.25,5.05); ax.set_ylim(-4.35,.85); ax.text(-1.25,.85,'b',fontsize=10,fontweight='bold',va='top')
    ax=fig.add_subplot(sub[1]); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,4.4); ax.text(0,4.35,'d',fontsize=10,fontweight='bold',va='top'); ax.text(.75,4.2,'Registered verdict for the shape-matched $Z$',fontsize=8,va='top')
    for i,(l,r,c) in enumerate((('$Z$ ≥ 4.5, corrected $p$ < 0.05, also\nwithout the 2 strongest patients','More than\nwaveform shape',PUR),('Only corrected $p$ < 0.05','Unclear','#9A6412'),('Otherwise','Waveform shape\ncan explain it','#2F7D5B'))):
        y=2.55-1.12*i; ax.add_patch(FancyBboxPatch((.1,y),5.65,.9,boxstyle='round,pad=0,rounding_size=.12',fc='#F3F4F6',ec='none')); ax.text(.25,y+.45,l,fontsize=6.9,va='center'); ax.add_patch(FancyArrowPatch((5.85,y+.45),(6.5,y+.45),arrowstyle='-|>',mutation_scale=10,color=INK,lw=1.1)); ax.add_patch(FancyBboxPatch((6.6,y),3.3,.9,boxstyle='round,pad=0,rounding_size=.12',fc=c,ec='none')); ax.text(8.25,y+.45,r,fontsize=7.1,va='center',ha='center',color='white',fontweight='bold')
    ax=fig.add_subplot(gs[1,1]); fig2c(ax); ax.set_ylim(None,200); ax.set_xlabel('Coupling expected from shape (% of variance)'); ax.set_ylabel('Observed delta–beta coupling (% of variance)'); ax.legend(frameon=False,loc='upper left',fontsize=7.5,handletextpad=.3)
    for a_ in (ax.xaxis,ax.yaxis): a_.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    ax.set_yticks([1e-4,1e-3,1e-2,.1,1,10]); ax.text(.98,.04,'This patient: $z_{\\mathrm{shape}}$ = −0.16',transform=ax.transAxes,ha='right',fontsize=7.8); panel_letter(ax,'c',dx=-.20); return fig

def fig3():
    fig=plt.figure(figsize=(6.95,4.9)); gs=fig.add_gridspec(2,6,height_ratios=[.82,1.1],hspace=.22,wspace=1.5,left=.09,right=.985,top=.97,bottom=.1)
    ax=fig.add_subplot(gs[0,:])
    for c,DD,ss in (("Düsseldorf",DUS,['BYJoWR','jyC0j3','2IhVOz']),("Oxford",OX,['G30','G31','XG39'])):
        for i,s in enumerate(ss):
            x,g=DD[s]; a=[q for q in range(20*200,len(x)-1200,200) if g[q:q+1200].all()][15]; v=x[a:a+1200]-x[a:a+1200].mean(); v=v/(np.percentile(np.abs(v),99.5)*2); X0=0 if c=="Düsseldorf" else 6.6; ax.plot(X0+np.arange(1200)/200,v-1.15*i,color=rcol[c],lw=.7)
        ax.text(X0,.72,c,color=rcol[c],fontweight='bold',fontsize=9)
    ax.plot([5,6],[-3.0]*2,color=INK,lw=1.5); ax.text(5.5,-3.06,'1 s',ha='center',va='top',fontsize=7); ax.axis('off'); ax.set_xlim(-.1,12.7); ax.set_ylim(-3.4,1.05); panel_letter(ax,'a',dx=-.06,dy=.95)
    ax=fig.add_subplot(gs[1,0:2])
    for c in rcol:
        M=np.array([SP[k] for k in SP if k[0]==c]); [ax.loglog(F45,m*100,color=rcol[c],lw=.4,alpha=.28) for m in M]; ax.loglog(F45,np.median(M,0)*100,color=rcol[c],lw=2,ls='-' if c[0]=='D' else (0,(5,1.2)),label=c)
    ax.axvspan(13,30,color='#EEF0F3',zorder=0,lw=0); ax.text(19.7,ax.get_ylim()[1]*.8,'beta',ha='center',va='top',fontsize=7.5,color='#5B616B'); ax.set_xticks([1,2,4,8,13,30],['1','2','4','8','13','30']); ax.minorticks_off(); ax.set_yticks([.1,1,10],['0.1','1','10']); ax.set_xlabel('Frequency (Hz)'); ax.set_ylabel('Share of power (%)'); ax.legend(frameon=False,loc='lower left',fontsize=7.5); panel_letter(ax,'b',dx=-.30)
    sub=gs[1,2:4].subgridspec(2,1,hspace=.12); pm=np.linspace(-180,180,41); pm=(pm[1:]+pm[:-1])/2
    for i,c in enumerate(rcol):
        ax=fig.add_subplot(sub[i]); [ax.plot(pm,CY[k]-np.cos(np.deg2rad(pm))*(2*np.mean(CY[k]*np.cos(np.deg2rad(pm)))),color=rcol[c],lw=.6,alpha=.6) for k in CY if k[0]==c]; ax.axhline(0,color=INK,lw=1,ls=(0,(4,2)))
        ax.set_xticks([-180,-90,0,90,180],['−180','−90','0','90','180'] if i else ['']*5); ax.set_ylim(-1.25,1.45); ax.set_yticks([-1,0,1],['−1','0','1']); ax.text(-178,1.40,c,color=rcol[c],fontsize=7.5,va='top',fontweight='bold')
        if i==0: panel_letter(ax,'c',dx=-.34,dy=1.02)
    ax.set_xlabel('Delta phase (degrees)'); ax.text(-.27,1.06,'Departure from a sine wave',rotation=90,transform=ax.transAxes,va='center',ha='center',fontsize=8)
    ax=fig.add_subplot(gs[1,4:6]); K=['Delta','Theta','Alpha','Beta']; vd=[2,7,12,16]; vo=[2,4,7,13]
    for i in range(4):
        for off,v,n,c in ((-.2,vd[i],17,DB_),(.2,vo[i],13,OXC_)): ax.bar(i+off,100*v/n,width=.36,color=c,hatch=None if c==DB_ else '////',edgecolor='white',lw=.5); ax.text(i+off,100*v/n+2,f'{v}',ha='center',fontsize=7)
    ax.set_xticks(range(4),K); ax.set_ylabel('Patients with a peak (%)'); ax.set_ylim(0,110); ax.set_yticks([0,25,50,75,100]); panel_letter(ax,'d',dx=-.30); return fig

def fig4():
    fig=plt.figure(figsize=(6.85,4.9)); gs=fig.add_gridspec(2,4,width_ratios=[1,1,1,.05],hspace=.25,wspace=.2,left=.115,right=.93,top=.9,bottom=.095)
    for i,c in enumerate(AG):
        g,a=combine(c,tm)
        for j,(m,t) in enumerate(((g,'Real'),(a,'Shape-matched artificial'),(g-a,'Real − artificial'))):
            ax=fig.add_subplot(gs[i,j]); im=cmap_ax(ax,m,3,yl=j==0,xl=i==1)
            if i==0: ax.set_title(t,loc='left',fontsize=9)
            if j: ax.set_yticklabels([])
            if i==0: ax.set_xticklabels([])
            if j==0:
                ax.text(-.36,.5,f'{c} ($n$ = {20 if i==0 else 13})',transform=ax.transAxes,rotation=90,va='center',ha='center',fontsize=9,fontweight='bold',color=rcol[c])
                if i==0:
                    for yy,l in ((6.3,'δ–θ'),(10.5,'δ–α')): ax.text(2.1,yy,l,fontsize=7.5,va='center',ha='left')
                    ax.text(4.0,28.8,'δ–β',fontsize=7.5,va='top',ha='right')
            panel_letter(ax,'abcdef'[3*i+j],dx=-.05 if j else -.17,dy=1.01 if i else 1.09)
    cb=fig.colorbar(im,cax=fig.add_subplot(gs[:,3]),extend='both'); cb.set_label('Coupling per patient ($z$, trimmed mean)'); cb.outline.set_visible(False)
    return fig

def fig5():
    fig=plt.figure(figsize=(6.9,6.6)); og=fig.add_gridspec(3,2,hspace=.42,wspace=.2,left=.075,right=.915,top=.945,bottom=.07)
    for n,(c,s) in enumerate(pick):
        i,j=n%3,n//3; sg=og[i,j].subgridspec(1,3,wspace=.16,width_ratios=[1,1,1.12])
        for k,m in enumerate((pz(RC[(c,s)]),np.mean(pz(AC[(c,s,'delta-beta')]),0))):
            ax=fig.add_subplot(sg[k]); im=cmap_ax(ax,m,6,boxes=False,yl=(k==0 and j==0),xl=False); ax.add_patch(Rectangle((.9,13),3.2,17,fill=False,ec=INK,lw=.7,ls=(0,(3,2))))
            ax.set_title(('Real','Artificial')[k],fontsize=7.5,loc='left')
            if k: ax.set_yticklabels([])
            if i<2: ax.set_xticklabels([])
            if i==2 and k==0: ax.text(1.08,-.17,'Phase frequency (Hz)',transform=ax.transAxes,ha='center',va='top',fontsize=9)
            if k==0: ax.text(0,1.17,f'{c}, patient {s}',transform=ax.transAxes,fontsize=8.5,fontweight='bold',color=rcol[c]); panel_letter(ax,'abcdef'[n],dx=-.24,dy=1.15)
        x,g=(DUS if c[0]=='D' else OX)[s]; ax=fig.add_subplot(sg[2],projection='polar'); near=[byphase(q.astype(float),g[:len(q)]) for q in ART[(c,s)][:10]]; dev=lambda u:1+5*(np.asarray(u)-1)
        polar(ax,dev(BPH[(c,s)]),rcol[c],rmax=2.1,lab=False)
        for q in near: ax.plot(np.append(MID,MID[0]),np.append(dev(q),dev(q)[0]),color='#4B5563',lw=.5,alpha=.55,zorder=4)
        r=fb[(fb.centre==c)&(fb.patient==s)].iloc[0]; ax.text(.5,-.17,f'$z_{{\\mathrm{{std}}}}$ {r.z:.1f}   $z_{{\\mathrm{{shape}}}}$ {r.zs:.1f}'.replace('-','−'),transform=ax.transAxes,ha='center',fontsize=7.5)
    cb=fig.colorbar(im,cax=fig.add_axes([.935,.35,.014,.3]),extend='both'); cb.set_label('Coupling ($z$)'); cb.outline.set_visible(False); return fig

def fig6():
    fig,axs=plt.subplots(1,2,figsize=(6.9,3.4),gridspec_kw=dict(width_ratios=[1.25,1],wspace=.38,left=.085,right=.985,top=.9,bottom=.15))
    ax=axs[0]; ax.axhspan(-1.64,1.64,color='#F1F3F5',lw=0,zorder=0)
    for i,t in enumerate(W['TESTS']):
        for off,c in ((-.2,"Düsseldorf"),(.2,"Oxford")): strip(ax,i+off,[SH[(c,s,t)]['z'] for s in (DUS if c[0]=='D' else OX)],rcol[c],w=.13,ms=4.6,mk='o' if c[0]=='D' else 's')
    ax.axhline(0,color='#5B616B',lw=1,ls=':'); ax.set_xticks(range(3),['Delta–theta','Delta–alpha','Delta–beta']); ax.set_ylabel('Coupling beyond waveform shape\n($z$ per patient)'); ax.set_ylim(-7.2,3.2)
    for c,m in (("Düsseldorf",'o'),("Oxford",'s')): ax.plot([],[],m,color=rcol[c],label=f'{c} ({"discovery" if c[0]=="D" else "registered test"})',ms=5)
    ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.02,1.0),ncol=2,fontsize=7.5,handletextpad=.2,columnspacing=1); panel_letter(ax,'a',dx=-.15)
    ax=axs[1]; r0=np.random.default_rng(1)
    for y,z,c in ((0,Zn,GR),(1,Zk,PUR)):
        v=ax.violinplot(z,[y],orientation='horizontal',widths=.75,showextrema=False); [b.set(facecolor=c,alpha=.18,edgecolor='none') for b in v['bodies']]; ax.plot(z,y+r0.uniform(-.17,.17,len(z)),'o',color=c,ms=3,alpha=.6,mec='none')
    ax.plot([-1.289],[2],'D',color=OXC_,ms=9,mec='white',zorder=5); ax.text(-1.289,2.27,'$Z$ = −1.29',ha='center',fontsize=8,color='#A8450F',fontweight='bold')
    ax.axvline(4.5,color=INK,lw=1.1,ls=(0,(4,2))); ax.axvline(3.85,color=INK,lw=1.1,ls=':'); ax.set_ylim(-.55,2.95); ax.set_yticks([0,1,2],['Simulated,\nno coupling\n(160 studies)','Simulated,\n30% coupling\n(40 studies)','Oxford,\nobserved'])
    ax.text(4.62,2.93,'cut-off 4.5',fontsize=7.5,va='top'); ax.text(3.73,2.93,'limit 3.85',fontsize=7.5,va='top',ha='right'); ax.set_xlabel('Group $Z$, delta–beta'); ax.set_xlim(-5,7.8); panel_letter(ax,'b',dx=-.30); return fig

def fig7():
    """Limited data and choice of contact pair."""
    G=pd.read_csv(ROOT/"results"/"contact_pairs_groups.csv"); Q=pd.read_csv(ROOT/"results"/"contact_pairs_random.csv")
    fig,axs=plt.subplots(1,3,figsize=(6.9,3.9),gridspec_kw=dict(width_ratios=[.95,1.05,1.05],left=.075,right=.985,top=.87,bottom=.125)); fig.subplots_adjust(wspace=.12)
    ax=axs[0]; z=STUDZ["fewer and shorter"][:,2]; ax.hist(z,48,color='#A9CCE8',lw=0); h=ax.get_ylim()[1]; ax.set_ylim(0,h*1.2); ax.axvline(.4128,ymax=.84,color=OXC_,lw=2); ax.axvline(6.85,ymax=.84,color=DB_,lw=2,ls=(0,(4,2))); ax.text(.41,h*1.02,'Oxford\n0.41',ha='center',va='bottom',fontsize=7.5,color='#A8450F'); ax.text(6.85,h*1.02,'Düsseldorf\n6.85',ha='center',va='bottom',fontsize=7.5,color=DB_); ax.set_xlabel('Standard test, group $z$'); ax.set_ylabel('Samples of Oxford size'); panel_letter(ax,'a',dx=-.24,dy=1.05)
    b=ax.get_position(); ax.set_position([b.x0,b.y0,b.width*.83,b.height]); N={'A':'Main pair','B':'Next pair,\nsame side','C':'Other side','D':'Least beta','E':'Skip-one'}; y=0; yt=[]; yl=[]
    for k,a in enumerate(axs[1:]):
        b=a.get_position(); a.set_position([b.x0+(.085 if k==0 else .035),b.y0,b.width-(.055 if k==0 else .03),b.height])
    for c in rcol:
        g=G[(G.centre==c)&G.choice.isin(list('ABCDE'))]; y0=y
        for r in g.itertuples():
            mk='o' if c[0]=='D' else 's'; axs[1].plot(r.z,y,mk,ms=7,mfc=rcol[c] if r.p<.05 else 'white',mec=rcol[c],mew=1.4,zorder=4); axs[2].plot(r.Z,y,mk,ms=7,color=rcol[c],zorder=4); yt.append(y); yl.append(N[r.choice]); y+=1
        for a,k in ((axs[1],'z'),(axs[2],'Z')):
            q=Q[Q.set==c][k]; v=a.violinplot(q,[y],orientation='horizontal',widths=.8,showextrema=False); [w.set(facecolor=rcol[c],alpha=.3,edgecolor='none') for w in v['bodies']]; a.plot([q.median()]*2,[y-.35,y+.35],color=INK,lw=2)
        yt.append(y); yl.append('Random pairs'); axs[1].text(.98,y0-.62,c,transform=axs[1].get_yaxis_transform(),ha='right',va='center',fontsize=8,fontweight='bold',color=rcol[c]); y+=2
    for a in axs[1:]: a.axvline(0,color='#5B616B',lw=1,ls=':'); a.set_ylim(y-1.4,-1.1); a.set_yticks(yt,yl if a is axs[1] else ['']*len(yt)); a.tick_params(axis='y',length=0)
    axs[2].axvline(4.5,color=INK,lw=1.1,ls=(0,(4,2))); axs[2].text(4.35,-.7,'cut-off',ha='right',va='center',fontsize=7.5); axs[2].set_xlim(-5,5.2)
    axs[1].set_xlabel('Standard test, group $z$'); axs[2].set_xlabel('Beyond waveform shape, group $Z$'); panel_letter(axs[1],'b',dx=-.12,dy=1.05); panel_letter(axs[2],'c',dx=-.05,dy=1.05); return fig

def fig8():
    fig=plt.figure(figsize=(6.85,4.7)); gs=fig.add_gridspec(2,12,hspace=.55,wspace=3.4,left=.085,right=.955,top=.94,bottom=.11,height_ratios=[1,1.05])
    for i,(lab,ix) in enumerate((('Before removal',0),('After removal',1))):
        ax=fig.add_subplot(gs[0,3*i:3*i+3]); [ax.plot(tt[51:-10],EV[s][ix][51:-10],color=OXC_,lw=.7,alpha=.7) for s in EV]; ax.axvline(0,color=INK,lw=.9,ls=':'); ax.set_ylim(-.8,.8); ax.set_yticks([-.5,0,.5],['−0.5','0','0.5'] if i==0 else ['']*3); ax.set_title(lab,loc='left',fontsize=8.5); ax.set_xticks([0,.5],['0','0.5']); ax.set_xlim(-.25,.75)
        if i==0: ax.set_ylabel('Average signal (SD)'); panel_letter(ax,'a',dx=-.33)
        ax.set_xlabel('Time from step (s)',fontsize=8)
    for i,tag in enumerate(('before','after')):
        ax=fig.add_subplot(gs[0,6+3*i:9+3*i]); im=cmap_ax(ax,tm(np.array([pz(SC[(tag,s)]) for s in FEET])),3,boxes=False,yl=False); ax.set_ylabel('Amplitude freq. (Hz)' if i==0 else '',fontsize=8); ax.set_xlabel('Phase frequency (Hz)',fontsize=8); ax.add_patch(Rectangle((.9,13),3.2,17,fill=False,ec=INK,lw=.7,ls=(0,(3,2)))); ax.set_title(('Before removal','After removal')[i],loc='left',fontsize=8.5); panel_letter(ax,'bc'[i],dx=-.30 if i==0 else -.12)
        if i: ax.set_yticklabels([])
    cb=fig.colorbar(im,cax=fig.add_axes([.965,.6,.012,.33]),extend='both'); cb.set_label('Coupling ($z$)',fontsize=8); cb.outline.set_visible(False); cb.set_ticks([-3,0,3])
    ax=fig.add_subplot(gs[1,0:5])
    for p,q_ in zip(B0,A0): ax.plot([0,1],[p,q_],color='#C9CED6',lw=.8,zorder=1)
    for x_,v in ((0,B0),(1,A0)): ax.plot(np.full(12,x_),v,'o',color=OXC_,ms=5,alpha=.75,mec='white',mew=.4); ax.plot([x_-.14,x_+.14],[np.median(v)]*2,color=INK,lw=2.2,zorder=4)
    ax.axhline(0,color='#5B616B',lw=1,ls=':'); ax.set_xticks([0,1],['Before step\nremoval','After step\nremoval']); ax.set_xlim(-.4,1.4); ax.set_ylabel('Coupling beyond\nwaveform shape ($z$)'); panel_letter(ax,'d',dx=-.24)
    ax=fig.add_subplot(gs[1,6:12]); r0=np.random.default_rng(2)
    for y,z,c in ((0,Zsn,GR),(1,Zsk,PUR)):
        v=ax.violinplot(z,[y],orientation='horizontal',widths=.75,showextrema=False); [b.set(facecolor=c,alpha=.18,edgecolor='none') for b in v['bodies']]; ax.plot(z,y+r0.uniform(-.17,.17,len(z)),'o',color=c,ms=3,alpha=.6,mec='none')
    ax.plot([-.6395],[2],'D',color=OXC_,ms=9,mec='white',zorder=5); ax.text(-.64,2.28,'$Z$ = −0.64',ha='center',fontsize=8,color='#A8450F',fontweight='bold'); ax.axvline(4.5,color=INK,lw=1.1,ls=(0,(4,2))); ax.axvline(2.68,color=INK,lw=1.1,ls=':'); ax.set_ylim(-.55,3.0); ax.set_xlim(-3.9,6.6); ax.set_yticks([0,1,2],['Simulated,\nno coupling\n(160 studies)','Simulated,\n30% coupling\n(40 studies)','Oxford stepping,\nobserved']); ax.text(4.6,2.97,'cut-off 4.5',fontsize=7.5,va='top'); ax.text(2.58,2.97,'limit 2.68',fontsize=7.5,va='top',ha='right'); ax.set_xlabel('Group $Z$, delta–beta'); panel_letter(ax,'e',dx=-.30); return fig

def graphical_abstract():
    apply_figure_style(sizes=(11,10,9))
    fig=plt.figure(figsize=(8.6,3.44)); gs=fig.add_gridspec(1,3,width_ratios=[1,1.05,1.12],wspace=.42,left=.035,right=.975,top=.78,bottom=.17)
    sg=gs[0].subgridspec(2,1,hspace=.1); x=SIM['shape']; a=60*200; t=np.arange(700)/200
    ax=fig.add_subplot(sg[0]); ax.plot(t,x[a:a+700],color=INK,lw=1.2); ax.axis('off'); ax.text(.36,.85,'Sharp delta wave',transform=ax.transAxes,fontsize=9)
    ax=fig.add_subplot(sg[1]); y=bp(x,(13,30)); ax.plot(t,y[a:a+700],color=OXC_,lw=1); ax.axis('off'); ax.text(.36,.9,'"Beta" after filtering',transform=ax.transAxes,fontsize=9,color='#A8450F')
    a=fig.add_subplot(gs[1]); fig2c(a); a.set_xticks([]); a.set_yticks([]); a.minorticks_off(); a.set_xlabel('Expected from shape'); a.set_ylabel('Delta–beta coupling'); a.set_ylim(None,900); a.legend(frameon=False,loc='upper left',fontsize=9,handletextpad=.3,borderaxespad=0)
    ax=fig.add_subplot(gs[2])
    for y_,z,c in ((0,Zn,GR),(1,Zk,PUR)):
        v=ax.violinplot(z,[y_],orientation='horizontal',widths=.8,showextrema=False); [b.set(facecolor=c,alpha=.28,edgecolor='none') for b in v['bodies']]; ax.plot(z,np.full(len(z),y_)+np.random.default_rng(y_).uniform(-.15,.15,len(z)),'o',color=c,ms=2.6,alpha=.55,mec='none')
    ax.plot([-1.289],[2],'D',color=OXC_,ms=11,mec='white'); ax.set_yticks([0,1,2],['Simulated:\nno coupling','Simulated:\n30% coupling','Oxford\npatients']); ax.set_xlabel('Coupling beyond shape ($Z$)'); ax.set_ylim(-.55,2.5); ax.set_xlim(-5,7.8)
    for x0,n_,t_ in ((.035,'1','Shape can imitate coupling'),(.345,'2','Compare with matched shapes'),(.70,'3','Registered test: no excess')): fig.text(x0,.9,n_,fontsize=11,fontweight='bold',color='white',ha='center',va='center',bbox=dict(boxstyle='circle,pad=.25',fc=DB_,ec='none')); fig.text(x0+.025,.9,t_,fontsize=10,fontweight='bold',va='center',color=INK)
    return fig

def all_patients(c, DD, nc=5):
    nr=-(-len(DD)//nc); fig,axs=plt.subplots(nr,nc,figsize=(6.9,1.62*nr+.35),gridspec_kw=dict(hspace=.42,wspace=.18,left=.075,right=.92,top=1-.28/(1.62*nr+.35),bottom=.42/(1.62*nr+.35)))
    for a_ in axs.flat[len(DD):]: a_.axis('off')
    for i,(s,a_) in enumerate(zip(DD,axs.flat)):
        r=full[(full.centre==c)&(full.patient==s)&(full.test=='delta-beta')].iloc[0]; im=cmap_ax(a_,pz(RC[(c,s)]),6,boxes=False,yl=False,xl=False); a_.add_patch(Rectangle((.9,13),3.2,17,fill=False,ec=INK,lw=.6,ls=(0,(3,2))))
        a_.set_title(f'{s}  ({r.z:.1f} / {SH[(c,s,"delta-beta")]["z"]:.1f})'.replace('-','−'),fontsize=7.2,loc='left')
        if i%nc: a_.set_yticklabels([])
        if i+nc<len(DD): a_.set_xticklabels([])
    fig.text(.5,.01,'Phase frequency (Hz)',ha='center',fontsize=9); fig.text(.012,.5,'Amplitude frequency (Hz)',rotation=90,va='center',fontsize=9); cb=fig.colorbar(im,cax=fig.add_axes([.94,.35,.014,.3]),extend='both'); cb.set_label('Coupling ($z$)'); cb.outline.set_visible(False)
    return fig

def method_figure():
    """How one artificial signal is made, and the null distributions of the group test."""
    x,g=DUS[s0]; x0,_=T.cut_len(x,g); slow,fast=T.TESTS["delta-beta"]; B=T.Bands(len(x0)); X=np.fft.rfft(x0); f=B.f; rng=np.random.default_rng(12)
    low=X*(f<4); hi=[X*((f>=a)&(f<b)) for a,b in ((4,8),(8,13),(13,30),(30,200))]; d=B.analytic(X,slow); phi=np.angle(d); K=np.arange(2,31); w,share,decay=.8,.35,.5
    h=np.abs(d)*sum(k**-decay*np.cos(k*phi+k*.9-.4) for k in K); H=np.fft.rfft(h)*(f>=4); q=(f>=13)&(f<30); H*=np.sqrt(share*np.sum(np.abs(X[q])**2)/np.sum(np.abs(H[q])**2)); inv=lambda Y: np.fft.irfft(Y,len(x0))
    p1=inv(w*low+np.sqrt(1-w**2)*low*np.exp(2j*np.pi*rng.random(len(f)))); p2=inv(np.sqrt(1-share)*sum(v*np.exp(-2j*np.pi*f*rng.uniform(10,len(x0)/200-10)) for v in hi)); p3=inv(H); tot=p1+p2+p3
    fig=plt.figure(figsize=(6.9,4.9)); gs=fig.add_gridspec(2,2,height_ratios=[1.45,1],hspace=.32,wspace=.25,left=.075,right=.985,top=.97,bottom=.1); ax=fig.add_subplot(gs[0,:]); a=100*200; t=np.arange(1200)/200; sd=x0.std()*6
    for i,(v,l,c) in enumerate(((x0,'Real recording',DB_),(p1,'1  Low frequencies, phases\npartly randomised','#4B5563'),(p2,'2  Faster bands, each\nshifted in time','#4B5563'),(p3,'3  Harmonics of delta,\nrandom strength',OXC_),(tot,'1 + 2 + 3\nArtificial signal',INK))):
        ax.plot(t,(v[a:a+1200]-v[a:a+1200].mean())/sd-i*1.0-(.25 if i==4 else 0),color=c,lw=.8); ax.text(-.12,-i*1.0-(.25 if i==4 else 0),l,ha='right',va='center',fontsize=8,color=c,fontweight='bold' if i in (0,4) else None)
    ax.plot([5,6],[-4.95]*2,color=INK,lw=1.5); ax.text(5.5,-5.0,'1 s',ha='center',va='top',fontsize=7.5); ax.axis('off'); ax.set_xlim(-1.75,6.05); ax.set_ylim(-5.35,.75); ax.text(-1.95,.7,'a',fontsize=10,fontweight='bold',va='top')
    for i,(c,DD) in enumerate((("Düsseldorf",DUS),("Oxford",OX))):
        ax=fig.add_subplot(gs[1,i]); z=[SH[(c,s,'delta-beta')]['z'] for s in DD]; rng=np.random.default_rng(31); n=np.array([rng.choice(SH[(c,s,'delta-beta')]['null'],20000) for s in DD]).mean(0); o=np.mean(z)
        ax.hist(n,60,color='#C9CED6',lw=0); m=ax.get_ylim()[1]; ax.set_ylim(0,m*1.25); ax.axvline(o,ymax=.8,color=rcol[c],lw=2.2); ax.text(o,m*1.03,f'{c}\n$Z$ = {(o-n.mean())/n.std():.2f}'.replace('-','−'),ha='center',va='bottom',fontsize=8,color=rcol[c],fontweight='bold'); cut=n.mean()+4.5*n.std(); ax.axvline(cut,ymax=.8,color=INK,lw=1.1,ls=(0,(4,2))); ax.text(cut,m*1.03,'cut-off',ha='center',va='bottom',fontsize=7.5); ax.set_xlabel('Mean score of the group'); ax.set_ylabel('Sets of artificial scores' if i==0 else ''); ax.margins(x=.02); panel_letter(ax,'bc'[i],dx=-.13,dy=1.0)
    return fig

def extra_simulations():
    """All studies of simulations/run_extra.py."""
    E=pd.read_csv(ROOT/"results"/"simulated_extra_studies.csv"); S=pd.read_csv(ROOT/"results"/"simulated_extra_summary.csv").set_index("case"); LAB=dict(smooth='Smooth',moderate='Moderately sharp',sharp='Very sharp',transient='Separate fast-rise waves',irregular='Irregular 1–4 Hz',asymmetry='Asymmetry drifts',tremor='Smooth, strong tremor',longburst='Smooth, long beta bursts',together='Sharp when coupled',weakbeta='Smooth, half the beta',weakdelta='Smooth, half the delta',sharp_k30_pulse='Very sharp, heartbeat')
    g=[('No coupling',['moderate_k0','transient_k0','irregular_k0','asymmetry_k0','longburst_k0','tremor_k0'],'#8A8F98'),('10%',['smooth_k10','sharp_k10'],'#C9A7DE'),('20%',['smooth_k20','sharp_k20'],'#A872C8'),('30%',['smooth_k30','moderate_k30','irregular_k30','longburst_k30','asymmetry_k30','sharp_k30','transient_k30','together_k30','sharp_k30_pulse','weakdelta_k30','weakbeta_k30','tremor_k30'],'#7A3E9D'),('50%',['smooth_k50','sharp_k50'],'#4B1F66')]
    fig,ax=plt.subplots(figsize=(7.0,6.6)); fig.subplots_adjust(left=.36,right=.84,top=.93,bottom=.08); y=0; yt=[]; yl=[]; rg=np.random.default_rng(0)
    for lab,cs,col in g:
        y0=y
        for c in cs:
            z=E[E.case==c].Z.values; ax.plot(z,y+rg.uniform(-.24,.24,len(z)),'o',ms=2.8,color=col,alpha=.6,mec='none'); ax.plot([np.median(z)]*2,[y-.36,y+.36],color=INK,lw=2); r=S.loc[c]
            ax.text(1.02,y,f'{int(r.detected)}/40  ({r.lo:.0f}–{r.hi:.0f}%)',transform=ax.get_yaxis_transform(),va='center',fontsize=7.5); yt.append(y); yl.append(LAB.get(c,LAB[c.split('_')[0]])); y+=1
        ax.text(-.52,(y0+y-1)/2,lab,transform=ax.get_yaxis_transform(),ha='center',va='center',rotation=90 if len(cs)>4 else 0,fontsize=9,fontweight='bold',color='#7A3E9D' if lab!='No coupling' else '#5B616B'); y+=.7
    ax.axvline(4.5,color=INK,lw=1.1,ls=(0,(4,2))); ax.axvline(-1.289,color=OXC_,lw=1.6); ax.text(4.5,-1.0,'cut-off 4.5',ha='center',fontsize=7.5); ax.text(-1.289,-1.0,'Oxford −1.29',ha='center',fontsize=7.5,color='#A8450F'); ax.text(1.02,-1.0,'Detected (95% CI)',transform=ax.get_yaxis_transform(),fontsize=7.5,fontweight='bold')
    ax.set_yticks(yt,yl); ax.set_ylim(y-.6,-.7); ax.set_xlabel('Group $Z$, delta–beta (one point per simulated study)'); ax.tick_params(axis='y',length=0); return fig

def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print(name)

if __name__ == "__main__":
    apply_figure_style()
    V = pickle.load(open(ROOT / "results" / "figure_values.pkl", "rb"))      # your own file from compute.py; never load a pickle from someone else
    DUS, OX, full, SH, RC, SC, EV, STUDZ, small = (V[k] for k in ("dus", "ox", "full", "shape", "maps", "step_maps", "step_average", "sample_z", "samples"))
    AC = {k: v["maps"] for k, v in SH.items()}; ART = {k[:2]: v["signals"] for k, v in SH.items() if "signals" in v}
    rcol = {"Düsseldorf": DB_, "Oxford": OXC_}; AG = list(rcol); FEET = list(EV); STEP = {k: dict(z=z) for k, z in V["step_z"].items()}; zst = V["step_z"]; tt = np.arange(-100, 160) / 200
    B0 = [zst[("before", s)] for s in FEET]; A0 = [zst[("after", s)] for s in FEET]
    # simulated studies
    q = pd.read_csv(ROOT / "results" / "simulated_rest_studies.csv"); q = q[q.test == "delta-beta"]
    Zn = q[q.case.isin(["none_pulse", "spiky_pulse", "none_spike", "spiky_spike"])].Z.values; Zk = q[q.case == "k30_pulse"].Z.values
    q = pd.read_csv(ROOT / "results" / "simulated_stepping_studies.csv"); q = q[q.stage == "after"]
    Zsn = q[~q.case.str.startswith("k30")].Z.values; Zsk = q[q.case == "k30_step"].Z.values
    # demonstration signals of Fig. 1
    NAME = {"none": "No interaction", "shape": "Waveform shape only", "true": "True interaction"}; COL = {"none": GR, "shape": OXC_, "true": PUR}; T0 = {"none": 60, "shape": 60, "true": 62}
    SIM = {k: demo(k, s) for k, s in (("none", 3), ("shape", 4), ("true", 5))}; g1 = np.ones(48000, bool); SCM = {k: comod(v, g1) for k, v in SIM.items()}
    EDG = np.linspace(-np.pi, np.pi, 19); MID = (EDG[1:] + EDG[:-1]) / 2
    # spectra, average cycles and beta amplitude by delta phase
    SP, CY, BPH = {}, {}, {}
    for c, DD in (("Düsseldorf", DUS), ("Oxford", OX)):
        for s, (x, g) in DD.items(): F45, SP[(c, s)] = spec(x, g); CY[(c, s)] = cycle(x, g); BPH[(c, s)] = byphase(x, g)
    fb = full[full.test == "delta-beta"].copy(); fb["zs"] = [SH[(r.centre, r.patient, "delta-beta")]["z"] for r in fb.itertuples()]
    pick = [("Düsseldorf", "BYJoWR"), ("Düsseldorf", "FIyfdR"), ("Düsseldorf", "2IU8mi"), ("Oxford", "G23"), ("Oxford", "K8"), ("Oxford", "G30")]
    K7 = [("13 patients, Oxford lengths (main)", "Fewer and\nshorter"), ("13 patients, full length", "Fewer\nonly"), ("all 20 patients, Oxford lengths", "Shorter\nonly")]
    # the patient of Fig. 2
    s0 = "BYJoWR"; d0 = SH[("Düsseldorf", s0, "delta-beta")]; S0, q0, A0_ = d0["sims"], d0["obs"], ART[("Düsseldorf", s0)]; (e0, z0), es = expected(q0, S0)

    save(fig1(), "fig1_concept.png"); save(fig2(), "fig2_design.png"); save(fig3(), "fig3_recordings.png"); save(fig4(), "fig4_comodulograms.png")
    save(fig5(), "fig5_patients.png"); save(fig6(), "fig6_main_result.png"); save(fig7(), "fig7_centres.png"); save(fig8(), "fig8_stepping.png")
    save(all_patients("Düsseldorf", DUS), "figS1_dusseldorf_patients.png"); save(all_patients("Oxford", OX), "figS2_oxford_patients.png")
    save(graphical_abstract(), "graphical_abstract.png")
    apply_figure_style(); save(extra_simulations(), "figS3_extra_simulations.png"); save(method_figure(), "figS4_method.png")
