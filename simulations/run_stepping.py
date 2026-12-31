"""Simulated stepping studies with the real step times. Usage: python run_stepping.py 40

Needs data/oxford_stepping_signals.npz from notebooks/09_oxford_loader.ipynb. Writes results/simulated_stepping_studies.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import simulated_patients as S
from coupling_tests import FS, bandpass, group_excess, join_blocks, remove_events

ROOT = Path(__file__).resolve().parents[1]
INF = -np.inf
DB={'01':.9,'02':INF,'03':9.7,'04':-1.7,'05':4.2,'06':-11.7,'07':-8.1,'08':3.5,'09':-8.5,'10':-6.6,'11':3.1,'13':-8.9}
with np.load(ROOT / "data" / "oxford_stepping_signals.npz") as Z:
    MASK={s:(Z[s+'_good'],[np.round(Z[f'{s}_heel_{f}']*FS).astype(int) for f in ('left','right')]) for s in DB}
for s in DB: S.SLOTS[s]=(len(MASK[s][0])/FS+.01,DB[s])
C2=dict(none=('none',0,0),spiky=('spiky',0,0),spiky_step=('spiky',1,0),step_beta=('none',1,.5),k30=('k30',0,0),k30_step=('k30',1,0))
def one(case,study,s,cal,join=True):
    for q_ in DB: S.SLOTS[q_]=(len(MASK[q_][0])/FS+.01,DB[q_])
    base,ev,mod=C2[case]; rng=np.random.default_rng([study,int(s),list(C2).index(case),5]); g,feet=MASK[s]; n=len(g)
    x=S.patient(rng,base,s,cal)[:n]; g=g[:len(x)]; n=len(x); feet=[f[(f>=0)&(f<n)] for f in feet]
    if ev:
        w=[S.pulse_wave(rng) for _ in range(2)]; h=sum(S.put(n,f,q,1+.2*rng.standard_normal(len(f))) for f,q in zip(feet,w)); share=rng.uniform(.02,.4)
        x=x+h*np.sqrt(share/(1-share)*bandpass(x,(1,45))[g].var()/bandpass(h,(1,45))[g].var())
    if mod:                                                  # beta that changes size with each step, not with delta itself
        allf=np.sort(np.concatenate(feet)); ph=2*np.pi*np.interp(np.arange(n),allf,np.arange(len(allf)))
        x=x+1.2*max(cal[s],1.2)*bandpass(x,(15,28)).std()*(1+mod*np.cos(ph-rng.uniform(-3,3)))*S.nb(rng,n,(15,28)).real
    lev=x*g; r=[]                                            # gaps are flat in the loaded files
    lev[~g]=np.interp(np.flatnonzero(~g),np.flatnonzero(g),x[g])
    for stage,y in (('before',lev),('after',remove_events(lev,feet,g))):
        a,b=join_blocks(y,g) if join else (y,g)
        o,null=S.fast_test(a,b,'delta-beta',rng); r.append((case+('' if join else '_nojoin'),stage,study,s,o['z'],o['matched'],o['p'],b.sum()/FS,null.astype('f4')))
    return r

if __name__ == "__main__":
    cal, n = json.load(open(ROOT / "simulations" / "beta_levels_stepping.json")), int(sys.argv[1])
    R = sum(Parallel(n_jobs=-1, batch_size=4)(delayed(one)(c, q, s, cal) for c in C2 for q in range(n) for s in DB), [])
    D = pd.DataFrame(R, columns="case stage study s z matched p sec null".split()); out = []
    for (c, st, q), d in D.groupby(["case", "stage", "study"], sort=False):
        m = d[d.matched]; rng = np.random.default_rng(31); N = list(m.null); Z, p = group_excess(m.z, N, rng); p2 = group_excess(m.z, N, rng, trim=2)[1]
        out.append((c, st, q, len(m), Z, p, p2, Z >= 4.5 and p < .05 and p2 < .05, p < .05))
    pd.DataFrame(out, columns="case stage study matched Z p p2 more sig".split()).to_csv(ROOT / "results" / "simulated_stepping_studies.csv", index=False)
