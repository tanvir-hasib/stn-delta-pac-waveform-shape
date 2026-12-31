"""Step 1: compute everything the figures need. Writes results/figure_values.pkl (not in the repository).

Put these files, written by the notebooks, into data/:
  stn_signals_with_heartbeat.npz   (11_dusseldorf_heartbeat_kept.ipynb)
  oxford_rest_signals.npz          (09_oxford_loader.ipynb)
  oxford_stepping_signals.npz      (09_oxford_loader.ipynb)
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import coupling_tests as T
from comodulogram import comod
import size_analysis

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
DUS_C, OX_C = "Düsseldorf", "Oxford"
SHOWN = {(DUS_C, s) for s in ("BYJoWR", "FIyfdR", "2IU8mi")} | {(OX_C, s) for s in ("G23", "K8", "G30")}   # single patients in Fig. 5

def load_signals():
    with np.load(DATA / "stn_signals_with_heartbeat.npz") as f:
        dus = {k[:-6]: (f[k], f[k[:-2] + "_g"]) for k in sorted(f.files) if k.endswith("_OFF_x")}
    with np.load(DATA / "oxford_rest_signals.npz") as f:
        ox = {s: (f[f"{s}_OFF_x"], f[f"{s}_OFF_good"]) for s in T.OX_PATIENTS}
    return dus, ox

def shape_job(a):
    """Shape-matched test with the seeds of the notebooks, and maps of the ten artificial signals closest in shape."""
    key, x, good, name, seed, maps = a
    slow, fast = T.TESTS[name]; x0, g0 = T.cut_len(x, good); B = T.Bands(len(x0))
    obs = T.measures(x0, g0, slow, fast, B)
    make = lambda: T.artificial(x0, slow, fast, B, np.random.default_rng(seed), 300)
    sims = np.array([T.measures(q, g0, slow, fast, B) for q in make()])
    z, null, ok = T.excess(obs, sims)
    out = dict(z=float(z), matched=bool(ok), p=float((1 + np.sum(null >= z)) / 301), obs=obs, sims=sims, null=null)
    if maps:
        S = sims[:, 1:]; Z = (S - S.mean(0)) / S.std(0); q = (obs[1:] - S.mean(0)) / S.std(0)
        near = np.argsort(((Z - q) ** 2).sum(1))[:10]; kept = {i: s for i, s in enumerate(make()) if i in set(near)}
        out["maps"] = np.array([comod(kept[i], g0) for i in sorted(kept)])
        if name == "delta-beta" and key[:2] in SHOWN: out["signals"] = np.array([kept[i].astype("f4") for i in near])
    return key, out

def comod_job(a): return a[0], comod(a[1], a[2])

def standard_job(a):
    key, x, good, name, seed = a
    r, (null, snull) = T.coupling(x, good, *T.TESTS[name], np.random.default_rng(seed))
    return key, dict(r, coupling=100 * (r["R2"] - null.mean())), null

def stepping():
    before, after, average, removed = {}, {}, {}, {}
    with np.load(DATA / "oxford_stepping_signals.npz") as f:
        for s in sorted(k[:-2] for k in f.files if k.endswith("_x")):
            x, g = f[f"{s}_x"], f[f"{s}_good"]
            feet = [np.round(f[f"{s}_heel_{q}"] * T.FS).astype(int) for q in ("left", "right")]
            feet = [q[(q >= 0) & (q < len(x))] for q in feet]
            y = T.remove_events(x, feet, g); removed[s] = T.power_removed(x, y, g)
            before[s], after[s] = T.join_blocks(x, g), T.join_blocks(y, g)
            r = [q for q in feet[1] if 100 < q < len(x) - 160 and g[q - 100:q + 160].all()]
            average[s] = [np.mean([v[q - 100:q + 160] for q in r], 0) / x[g].std() for v in (x, y)]
    return before, after, average, removed

if __name__ == "__main__":
    dus, ox = load_signals(); before, after, average, removed = stepping()
    rest = [(c, j, s, x, g) for c, D in ((DUS_C, dus), (OX_C, ox)) for j, (s, (x, g)) in enumerate(D.items())]
    with ProcessPoolExecutor() as ex:
        std = list(ex.map(standard_job, [((c, s, t), x, g, t, [j, i, 400 if c == DUS_C else 100, 1]) for c, j, s, x, g in rest for i, t in enumerate(T.TESTS)]))
        shape = dict(ex.map(shape_job, [((c, s, t), x, g, t, [j, i, 21] if c == DUS_C else [j, i, 100, 2], True) for c, j, s, x, g in rest for i, t in enumerate(T.TESTS)]))
        maps = dict(ex.map(comod_job, [((c, s), x, g) for c, j, s, x, g in rest]))
        step = [(tag, j, s, x, g, seed) for tag, D, seed in (("before", before, 300), ("after", after, 301)) for j, (s, (x, g)) in enumerate(D.items())]
        step_z = {k: o["z"] for k, o in ex.map(shape_job, [((tag, s), x, g, "delta-beta", [j, 0, seed, 2], False) for tag, j, s, x, g, seed in step])}
        step_maps = dict(ex.map(comod_job, [((tag, s), x, g) for tag, j, s, x, g, seed in step]))
    full = pd.DataFrame([dict(centre=k[0], patient=k[1], test=k[2], **r) for k, r, _ in std])
    nulls = {k: n for k, _, n in std}
    sample_z, samples = size_analysis.run(dus, ox, full, nulls); samples.to_csv(OUT / "dusseldorf_cut_to_oxford_size.csv", index=False)
    pickle.dump(dict(sample_z=sample_z, samples=samples, dus=dus, ox=ox, full=full, nulls=nulls, shape=shape, maps=maps, step_z=step_z, step_maps=step_maps, step_average=average), open(OUT / "figure_values.pkl", "wb"))
    for c, D in ((DUS_C, dus), (OX_C, ox)):
        for t in T.TESTS:
            Z, p = T.group_excess([shape[(c, s, t)]["z"] for s in D], [shape[(c, s, t)]["null"] for s in D], np.random.default_rng(31))
            z, pz = T.group_p(full[(full.centre == c) & (full.test == t)].R2, [nulls[(c, s, t)] for s in D])
            print(f"{c:10s} {t:11s} standard z {z:6.2f} p {pz:.4f}   shape-matched Z {Z:6.2f} p {p:.4f}")
    print("step-locked power removed (%)", {s: round(float(v), 1) for s, v in removed.items()})
