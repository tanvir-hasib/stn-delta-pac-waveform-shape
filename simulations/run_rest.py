"""Simulated resting studies. Usage: python run_rest.py 40   (40 studies per case; several hours on two cores).

Writes results/simulated_rest_studies.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from simulated_patients import CASES, SLOTS, TESTS, job
from coupling_tests import group_excess, holm

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    cal, n = json.load(open(HERE / "beta_levels_rest.json")), int(sys.argv[1])     # beta_levels_rest.json was made with calibrate()
    R = Parallel(n_jobs=-1, batch_size=4)(delayed(job)(c, q, i, s, cal) for c in CASES for q in range(n) for i, s in enumerate(SLOTS))
    D = pd.DataFrame([x for r in R for x in r], columns="case study slot test z matched p beta null".split())
    rows = []
    for (c, q), d in D.groupby(["case", "study"], sort=False):
        P = []
        for t in TESTS:
            m = d[(d.test == t) & d.matched]; rng = np.random.default_rng(31); N = list(m.null)
            Z, p = group_excess(m.z, N, rng); P.append([c, q, t, len(m), Z, p, group_excess(m.z, N, rng, trim=2)[1]])
        rows += [r + [k] for r, k in zip(P, holm([r[5] for r in P]))]
    pd.DataFrame(rows, columns="case study test matched Z p p2 holm".split()).to_csv(HERE.parent / "results" / "simulated_rest_studies.csv", index=False)
