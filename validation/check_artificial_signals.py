"""Checks of the artificial signals and of the difference between the centres (Tables S7 and S8, effect size in Results).

Run figures_code/compute.py first. Usage: python check_artificial_signals.py     Exploratory. Writes results/artificial_signal_check.csv"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "figures_code"))
import coupling_tests as T
from scipy.signal import hilbert
from scipy.stats import spearmanr

F = pickle.load(open(R / "results" / "figure_values.pkl", "rb")); SH, full = F["shape"], F["full"]
SETS = {"Düsseldorf": F["dus"], "Oxford": F["ox"]}

# 1. number of closest artificial signals
print('group Z by share of the 300 artificial signals used')
for c,DD in SETS.items():
    row=[]
    for fr in (.2,.3,.4,.5):
        z=[];N=[]
        for s in DD:
            d=SH[(c,s,'delta-beta')]; a,b,ok=T.excess(d['obs'],d['sims'],fr); z.append(a);N.append(b)
        Z,p=T.group_excess(z,N,np.random.default_rng(31)); row.append((int(fr*300),round(Z,2),round(p,3)))
    print(c,row)
# 2. centres: effect size
def g(a,b):
    n,m=len(a),len(b); sp=np.sqrt(((n-1)*a.var(ddof=1)+(m-1)*b.var(ddof=1))/(n+m-2)); return (a.mean()-b.mean())/sp*(1-3/(4*(n+m)-9))
rng=np.random.default_rng(5)
for t in T.TESTS:
    a=full[(full.centre=='Düsseldorf')&(full.test==t)].coupling.values; b=full[(full.centre=='Oxford')&(full.test==t)].coupling.values
    B=[(lambda u,v:(u.mean()-v.mean(),g(u,v)))(rng.choice(a,len(a)),rng.choice(b,len(b))) for _ in range(10000)]; q=np.percentile(B,[2.5,97.5],axis=0)
    print(t,'mean diff (points of % variance)',round(a.mean()-b.mean(),3),np.round(q[:,0],3),'Hedges g',round(g(a,b),2),np.round(q[:,1],2),'medians',round(np.median(a),3),round(np.median(b),3))
# 3. do artificial signals keep the properties of the recording?
def props(x,g):
    k=g.copy(); k[:600]=k[-600:]=False; e=np.abs(hilbert(T.bandpass(x,(13,30)))); d=hilbert(T.bandpass(x,(1,4))); de=np.abs(d); f=np.diff(np.unwrap(np.angle(d)))*200/2/np.pi; ph=np.angle(d)
    on=(e>np.percentile(e[k],75))&k; z=np.diff(np.r_[0,on.astype(int),0]); a,b=np.flatnonzero(z==1),np.flatnonzero(z==-1); L=(b-a)/200; m=L>=.1; gaps=np.diff(a[m])/200
    n=400; w=np.hanning(n); P=np.mean([np.abs(np.fft.rfft((x[i:i+n]-x[i:i+n].mean())*w))**2 for i in range(0,len(x)-n+1,n//2) if g[i:i+n].all()],0); fr=np.fft.rfftfreq(n,1/200); q=(fr>=1)&(fr<=45)
    ed=np.linspace(-np.pi,np.pi,41); cy=np.array([x[k][(ph[k]>=u)&(ph[k]<v)].mean() for u,v in zip(ed[:-1],ed[1:])]); cy-=cy.mean(); H=np.abs(np.fft.rfft(cy))
    ec=e[k]-e[k].mean(); 
    return dict(beta_burst_duration_s=L[m].mean(),beta_bursts_per_s=m.sum()/(k.sum()/200),burst_interval_cv=gaps.std()/gaps.mean(),beta_amplitude_cv=e[k].std()/e[k].mean(),beta_envelope_autocorr_200ms=np.mean(ec[:-40]*ec[40:])/ec.var(),delta_amplitude_cv=de[k].std()/de[k].mean(),delta_frequency_iqr_hz=np.subtract(*np.percentile(f[k[1:]],[75,25])),delta_nonsinusoidal=np.sqrt((H[2:]**2).sum())/H[1],beta_power_share=P[(fr>=13)&(fr<=30)].sum()/P[q].sum(),delta_power_share=P[(fr>=1)&(fr<=4)].sum()/P[q].sum()),np.log(P[q])
def closest(c, s, j, x):
    """The ten artificial signals closest in shape, made again with the seeds of compute.py."""
    d = SH[(c, s, "delta-beta")]; S = d["sims"][:, 1:]; q = (S - d["obs"][1:]) / S.std(0); near = set(np.argsort((q ** 2).sum(1))[:10])
    rng = np.random.default_rng([j, 2, 21] if c == "Düsseldorf" else [j, 2, 100, 2])
    return [v for i, v in enumerate(T.artificial(x, (1, 4), (13, 30), T.Bands(len(x)), rng, 300)) if i in near]
rows=[]
for c,DD in SETS.items():
    for s,(x,gd) in DD.items():
        j=list(DD).index(s); x,gd=T.cut_len(x,gd); A=closest(c,s,j,x); r,Pr=props(x,gd); a=[props(v.astype(float),gd) for v in A[:10]]
        rows.append(dict(centre=c,patient=s,spectrum_r=np.mean([np.corrcoef(Pr,u[1])[0,1] for u in a]),**{k+'_real':v for k,v in r.items()},**{k+'_art':np.mean([u[0][k] for u in a]) for k in r}))
V=pd.DataFrame(rows); V.to_csv(R/'results/artificial_signal_check.csv',index=False)
for c,d in V.groupby('centre'):
    print('\n',c,'spectrum r median',round(d.spectrum_r.median(),3),'min',round(d.spectrum_r.min(),3))
    for k in r: 
        u,v=d[k+'_real'],d[k+'_art']; print(f'{k:32s} real {u.median():.3f} [{u.quantile(.25):.3f}-{u.quantile(.75):.3f}]  artificial {v.median():.3f} [{v.quantile(.25):.3f}-{v.quantile(.75):.3f}]  median diff {100*((v-u)/u).median():+.0f}%  rho {spearmanr(u,v)[0]:.2f}')
