"""What does an existing safeguard, the test for locking to delta harmonics (phase-phase coupling), say when true coupling and a sharp wave occur alone or together?

Usage: python existing_check.py 40     Exploratory. Writes results/existing_check_studies.csv"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "simulations"), str(ROOT / "figures_code")]
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import run_extra as E, simulated_patients as S, coupling_tests as T

CASES = {"smooth_k0": dict(), "smooth_k30": dict(k=.3), "sharp_k0": dict(h=S.LONG), "sharp_k30": dict(h=S.LONG, k=.3)}

def study(case, q):
    R = []
    for i, s in enumerate(S.SLOTS):
        idx = list(E.CASES).index(case) if case in E.CASES else 100 + list(CASES).index(case)
        x = E.patient(np.random.default_rng([q, i, idx, 91]), s, E.S_CAL, **CASES[case]); r, n = T.coupling(x, np.ones(len(x), bool), *T.TESTS["delta-beta"], np.random.default_rng([q, i, idx, 92])); R.append((r["R2"], r["S2"], *n))
    return dict(case=case, study=q, coupling_p=T.group_p([a[0] for a in R], [a[2] for a in R])[1], harmonic_p=T.group_p([a[1] for a in R], [a[3] for a in R])[1])

if __name__ == "__main__":
    D = pd.DataFrame(Parallel(n_jobs=-1)(delayed(study)(c, q) for c in CASES for q in range(int(sys.argv[1])))); D.to_csv(ROOT / "results" / "existing_check_studies.csv", index=False)
    print(D.groupby("case", sort=False).agg(standard=("coupling_p", lambda p: (p < .05).sum()), harmonic_warning=("harmonic_p", lambda p: (p < .05).sum()), n=("study", "size")))
