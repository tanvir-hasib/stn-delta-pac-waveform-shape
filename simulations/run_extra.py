"""Extra simulated studies (exploratory). Cases and rules: extra_plan.md. Usage: python run_extra.py 40"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.fft import rfft
import simulated_patients as S
from coupling_tests import FS, TESTS, bandpass, cut_len, excess, group_excess

HERE = Path(__file__).resolve().parent
CASES = dict(
    smooth_k10=dict(k=.1), smooth_k20=dict(k=.2), smooth_k30=dict(k=.3), smooth_k50=dict(k=.5),
    moderate_k0=dict(h=S.S6), moderate_k30=dict(h=S.S6, k=.3),
    sharp_k10=dict(h=S.LONG, k=.1), sharp_k20=dict(h=S.LONG, k=.2), sharp_k30=dict(h=S.LONG, k=.3), sharp_k50=dict(h=S.LONG, k=.5),
    sharp_k30_pulse=dict(h=S.LONG, k=.3, pulse=True), together_k30=dict(h=S.LONG, k=.3, together=True),
    transient_k0=dict(transient=True), transient_k30=dict(transient=True, k=.3),
    irregular_k0=dict(h=S.S6, band=(1, 4)), irregular_k30=dict(h=S.S6, band=(1, 4), k=.3),
    asymmetry_k0=dict(h=S.LONG, drift=True), asymmetry_k30=dict(h=S.LONG, drift=True, k=.3),
    tremor_k0=dict(tremor=True), tremor_k30=dict(tremor=True, k=.3),
    longburst_k0=dict(beta=(19, 21)), longburst_k30=dict(beta=(19, 21), k=.3),
    weakbeta_k30=dict(k=.3, beta_gain=.5), weakdelta_k30=dict(k=.3, delta_gain=.5))

def transient_wave(rng, n):
    """Separate waves with a fast rise and a slow decay, at irregular times (mean interval 0.6 s)."""
    at = np.cumsum(.6 * np.clip(1 + .3 * rng.standard_normal(int(n / FS / .3)), .4, None)); at = (at[at < n / FS] * FS).astype(int)
    t = np.arange(0, 1.2, 1 / FS); w = (1 - np.exp(-t / .015)) * np.exp(-t / rng.uniform(.08, .25))
    y = np.zeros(n + len(t)); amp = np.exp(.4 * rng.standard_normal(len(at)))
    for i, a in zip(at, amp): y[i:i + len(t)] += a * w
    y = y[:n]; return y - y.mean()

def patient(rng, slot, cal, k=0, h=(), band=(1, 2.5), beta=(15, 28), transient=False, drift=False, together=False, tremor=False, pulse=False, beta_gain=1, delta_gain=1):
    n = int(S.SLOTS[slot][0] * FS); x = S.pink(rng, n); sd = lambda b: bandpass(x, b).std()
    size = 1.2 * delta_gain * sd((1, 2.5)); gate = 1
    if transient:
        w = transient_wave(rng, n); d = bandpass(w, (1, 4)); ph = np.angle(S.hilbert(d)); out = x + size * w * .9 / d.std()
    else:
        d = S.nb(rng, n, band); ph = np.angle(d); a0, b0 = rng.uniform(-np.pi, np.pi, 2)
        if drift: a0, b0 = (v + 1.2 * S.nb(rng, n, (.05, .3)).real for v in (a0, b0))
        if together: gate = 2 / (1 + np.exp(-3 * S.nb(rng, n, (.05, .3)).real))
        shape = sum(a * np.cos((q + 2) * ph + q * a0 + b0) for q, a in enumerate(h)) if len(h) else 0
        out = x + size * np.abs(d) * (np.cos(ph) + rng.uniform(.3, 1) * gate * shape)
    s = rng.uniform(-np.pi, np.pi)
    for b, amp in zip(((4.5, 7.5), (9, 12), beta), (1.2, 1.2, S_CAL[slot] * beta_gain)):
        ref = sd(b) if b[0] < 13 else sd((15, 28))
        out = out + amp * ref * (1 + k * gate * np.cos(ph - s)) * S.nb(rng, n, b).real
    if tremor:
        q = S.nb(rng, n, (4, 5.5)); p = np.angle(q); a0, b0 = rng.uniform(-np.pi, np.pi, 2)
        out = out + 3 * sd((4, 5.5)) * np.abs(q) * (np.cos(p) + sum(a * np.cos((i + 2) * p + i * a0 + b0) for i, a in enumerate(S.S6)))
    if pulse:
        f = lambda v: bandpass(v, (1, 45)); at = S.beats(rng, n); w = S.put(n, at, S.pulse_wave(rng), 1 + .15 * rng.standard_normal(len(at)))
        share = np.clip(rng.choice(S.CUT) - .9, .1, None) / 100
        out = out + rng.choice([-1, 1]) * w * np.sqrt(share / (1 - share) * f(out).var() / f(w).var())
    return out

S_CAL = json.load(open(HERE / "beta_levels_rest.json"))

def job(case, study, i, slot):
    rng = np.random.default_rng([study, i, list(CASES).index(case), 91]); x = patient(rng, slot, S_CAL, **CASES[case])
    slow, fast = TESTS["delta-beta"]; x, g = cut_len(x, np.ones(len(x), bool)); F = S.Fast(len(x), g, slow, fast)
    obs = F.measures(rfft(x).astype(np.complex64)); sims = np.array([F.measures(q) for q in F.artificial(x, rng, 300)])
    z, null, ok = excess(obs, sims)
    return case, study, slot, float(z), bool(ok), obs, null.astype("f4")

def summarise(rows):
    D = pd.DataFrame(rows, columns="case study slot z matched obs null".split()); out = []
    for (c, q), d in D.groupby(["case", "study"], sort=False):
        m = d[d.matched]; N = list(m.null); rng = np.random.default_rng(31)
        Z, p = group_excess(m.z, N, rng); p2 = group_excess(m.z, N, rng, trim=2)[1]
        out.append((c, q, len(m), Z, p, p2, len(m) >= 9.1 and Z >= 4.5 and 3 * p < .05 and p2 < .05))
    return pd.DataFrame(out, columns="case study matched Z p p_without_top2 more".split())

if __name__ == "__main__":
    n = int(sys.argv[1]); store = HERE / "extra_parts"; store.mkdir(exist_ok=True); rows = []
    with Parallel(n_jobs=-1, batch_size=2) as P:
        for c in CASES:
            f = store / f"{c}_{n}.pkl"; t = time.time()
            if not f.exists(): pickle.dump(P(delayed(job)(c, q, i, s) for q in range(n) for i, s in enumerate(S.SLOTS)), open(f, "wb"))
            rows += (r := pickle.load(open(f, "rb"))); T = summarise(r)
            print(f"{c:16s} {time.time() - t:5.0f} s  detected {T.more.sum():2d}/{len(T)}  Z median {T.Z.median():5.2f}  5% {T.Z.quantile(.05):5.2f}  max {T.Z.max():5.2f}  matched min {T.matched.min()}", flush=True)
    summarise(rows).to_csv(HERE.parent / "results" / "simulated_extra_studies.csv", index=False)
