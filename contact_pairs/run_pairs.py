"""Contact-pair check (exploratory). Choices and rules: pairs_plan.md.

Needs data/dus_off_all_pairs.npz (prepare_dusseldorf_pairs.py) and data/ox_off_all_pairs.npz (prepare_oxford_pairs.py)."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "figures_code"))
import numpy as np, pandas as pd
import coupling_tests as T

MIN_S = {"Düsseldorf": 120, "Oxford": 100}
BAND = T.TESTS["delta-beta"]

def job(a):
    key, x, g, s_std, s_shape = a
    r, (null, _) = T.coupling(x, g, *BAND, np.random.default_rng(s_std)); b, nb = T.shape_test(x, g, "delta-beta", np.random.default_rng(s_shape))
    return key, dict(z=r["z"], p=r["p"], R2=r["R2"], coupling=100 * (r["R2"] - null.mean()), z_shape=b["z"], matched=b["matched"], p_shape=b["p"]), null, nb

def load():
    rows, sig = [], {}
    for centre, f in (("Düsseldorf", "dus_off_all_pairs.npz"), ("Oxford", "ox_off_all_pairs.npz")):
        with np.load(ROOT / "data" / f) as Z:
            for k in sorted(q[:-2] for q in Z.files if q.endswith("_x")):
                s, side, pair = k.split("_"); x, g, (b, tr) = Z[k + "_x"].astype(float), Z[k + "_g"], Z[k + "_b"]
                rows.append(dict(centre=centre, patient=s, side=side, pair=pair, gap=int(pair[2]) - int(pair[0]), seconds=g.sum() / T.FS, beta=b, tremor=bool(tr))); sig[(centre, s, side, pair)] = (x, g)
    D = pd.DataFrame(rows); D["usable"] = D.seconds >= D.centre.map(MIN_S); return D, sig

def choices(D):
    """Pair names for each choice of the plan."""
    out = {}
    for centre, main_gap in (("Düsseldorf", 1), ("Oxford", 2)):
        for s, d in D[(D.centre == centre) & D.usable].groupby("patient"):
            if centre == "Düsseldorf": d = d.assign(rank=d.beta.clip(lower=0))      # as in notebook 01: pairs without beta above background are equal, the first one is used
            else: d = d.assign(rank=d.beta)
            m = d[d.gap == main_gap].sort_values(["tremor", "rank"], ascending=[True, False], kind="stable"); q = lambda r: (centre, s, r.side, r.pair)
            top = m.iloc[0]; same, other = m[m.side == top.side], m[m.side != top.side]; far = d[(d.gap == 2) & (d.side == top.side)].sort_values(["tremor", "rank"], ascending=[True, False], kind="stable")
            out[(centre, "A", s)] = q(top)
            if len(same) > 1: out[(centre, "B", s)] = q(same.iloc[1])
            if len(other): out[(centre, "C", s)] = q(other.iloc[0])
            if len(m) > 1: out[(centre, "D", s)] = q(m.sort_values("beta").iloc[0])
            if centre == "Düsseldorf" and len(far): out[(centre, "E", s)] = q(far.iloc[0])
    return out

def group(R, NS, NH, keys):
    ok = [k for k in keys if R[k]["matched"]]; f = lambda t: T.group_excess([R[k]["z_shape"] for k in ok], [NH[k] for k in ok], np.random.default_rng(31), trim=t)
    z, p = T.group_p([R[k]["R2"] for k in keys], [NS[k] for k in keys]); (Z, P), P2 = f(0), f(2)[1]
    return dict(patients=len(keys), matched=len(ok), z=z, p=p, Z=Z, p_shape=P, p_shape_without_top2=P2, more=bool(len(ok) >= .7 * len(keys) and Z >= 4.5 and 3 * P < .05 and P2 < .05))

if __name__ == "__main__":
    D, sig = load(); C = choices(D); ds, ox = sorted(D[D.centre == "Düsseldorf"].patient.unique()), T.OX_PATIENTS; jobs = []
    for n, r in enumerate(D[D.usable].itertuples()):
        k = (r.centre, r.patient, r.side, r.pair); main = C[(r.centre, "A", r.patient)] == k; j = (ds if r.centre == "Düsseldorf" else ox).index(r.patient)
        a, b = ([j, 2, 400, 1], [j, 2, 21]) if r.centre == "Düsseldorf" else ([j, 2, 100, 1], [j, 2, 100, 2])       # seeds of the main analysis for the main pair
        jobs.append((k, *sig[k], a if main else [n, 501], b if main else [n, 502]))
    with ProcessPoolExecutor() as ex: out = list(ex.map(job, jobs))
    R = {k: r for k, r, _, _ in out}; NS = {k: n for k, _, n, _ in out}; NH = {k: n for k, _, _, n in out}
    P = pd.DataFrame([dict(centre=k[0], patient=k[1], side=k[2], pair=k[3], **r) for k, r in R.items()]).merge(D, on=["centre", "patient", "side", "pair"])
    P["choices"] = ["".join(sorted(c for (ce, c, s), v in C.items() if v == (r.centre, r.patient, r.side, r.pair))) for r in P.itertuples()]
    P.to_csv(ROOT / "results" / "contact_pairs_patients.csv", index=False)
    rows, rnd = [], []
    for centre, gap in (("Düsseldorf", 1), ("Oxford", 2)):
        for c in "ABCDE":
            ks = [v for (ce, q, s), v in C.items() if ce == centre and q == c]
            if ks: rows.append(dict(centre=centre, choice=c, **group(R, NS, NH, ks)))
        by = {s: [tuple(v) for v in d[["centre", "patient", "side", "pair"]].to_numpy()] for s, d in P[(P.centre == centre) & (P.gap == gap)].groupby("patient")}
        if centre == "Düsseldorf": far = {s: [tuple(v) for v in d[["centre", "patient", "side", "pair"]].to_numpy()] for s, d in P[(P.centre == centre) & (P.gap == 2)].groupby("patient")}
        # F: mean z of all pairs of a patient against the mean of independent null scores (approximate, pairs of one patient are not independent)
        rng = np.random.default_rng(31); obs = np.mean([np.mean([R[k]["z_shape"] for k in v]) for v in by.values()]); nul = np.mean([np.mean([rng.choice(NH[k], 20000) for k in v], 0) for v in by.values()], 0)
        rows.append(dict(centre=centre, choice="F", patients=len(by), matched=len(by), Z=(obs - nul.mean()) / nul.std(), p_shape=(1 + np.sum(nul >= obs)) / 20001))
        for name, table in ((centre, by),) + (((centre + " skip-one", far),) if centre == "Düsseldorf" else ()):
            for m in range(2000):
                rng = np.random.default_rng([m, len(name), 503]); rnd.append(dict(set=name, **group(R, NS, NH, [v[rng.integers(len(v))] for v in table.values()])))
    G = pd.DataFrame(rows); G.to_csv(ROOT / "results" / "contact_pairs_groups.csv", index=False); Q = pd.DataFrame(rnd); Q.to_csv(ROOT / "results" / "contact_pairs_random.csv", index=False)
    pd.set_option("display.width", 220); print(D.groupby("centre").agg(pairs=("pair", "size"), usable=("usable", "sum"), patients=("patient", "nunique"))); print(G.round(3).to_string(index=False))
    print(Q.groupby("set").agg(standard_significant=("p", lambda p: np.mean(p < .05)), z=("z", "median"), z_low=("z", lambda v: np.percentile(v, 2.5)), z_high=("z", lambda v: np.percentile(v, 97.5)), Z=("Z", "median"), Z_low=("Z", lambda v: np.percentile(v, 2.5)), Z_high=("Z", lambda v: np.percentile(v, 97.5)), Z_max=("Z", "max"), more=("more", "mean")).round(3).to_string())
