"""Düsseldorf cut down to the size of the Oxford study (exploratory). Code and seeds of notebooks/13_why_oxford_differs.ipynb."""
import numpy as np, pandas as pd
from scipy.fft import rfft, irfft
from scipy.signal import hilbert
from coupling_tests import FS, FS_OUT, TESTS, bandpass, group_p, holm

N_PIECES, N_KEEP, N_STUDIES = 12, 2000, 4000

def pieces_of(x, good, seconds, rng, n):
    """Random pieces of a recording that hold `seconds` of usable signal (or the whole recording if it is shorter)."""
    c = np.concatenate([[0], np.cumsum(good)]); need = int(round(seconds * FS))
    if c[-1] <= need: return [(0, len(x))]
    last = np.searchsorted(c, c[-1] - need, side="right") - 1         # latest start that still leaves enough
    return [(a, int(np.searchsorted(c, c[a] + need))) for a in rng.integers(0, last + 1, n)]

def short_coupling(x, good, slow, fast, rng):
    """The standard test on one piece, without the wave-shape part. Same formulas as `coupling`."""
    x = x - x[good].mean(); step = FS // FS_OUT
    keep = good.copy(); keep[:3 * FS] = keep[-3 * FS:] = False; keep = keep[::step]
    phi = np.angle(hilbert(bandpass(x, slow)))[::step][keep]
    y = np.log(np.abs(hilbert(bandpass(x, fast))[::step][keep])); y = y - y.mean()
    X = np.column_stack([np.cos(phi), np.sin(phi)]); X = X - X.mean(0)
    F = np.conj(rfft(y)); R2 = sum(irfft(rfft(q) * F, len(y)) ** 2 for q in np.linalg.qr(X)[0].T) / np.sum(y ** 2)
    return R2[0], rng.choice(R2[10 * FS_OUT:len(y) - 10 * FS_OUT], N_KEEP).astype(np.float32)

def study(R, N, names):
    """Group z and p for each pair, with the registered rule: significant if the Holm-corrected p is below .05."""
    zp = [group_p(R[t], N[t]) for t in names]
    return [z for z, _ in zp], holm([p for _, p in zp])

def run(DUS, OX, full, FULLN):
    """Returns the group z of every sample and a summary table."""
    LENGTHS = {s: OX[s][1].sum() / FS for s in OX}
    R, N = {}, {}
    for j, (s, (x, good)) in enumerate(DUS.items()):
        for l, (o, sec) in enumerate(LENGTHS.items()):
            for q, (a, b) in enumerate(pieces_of(x, good, sec, np.random.default_rng([j, l, 71]), N_PIECES)):
                for i, (name, (slow, fast)) in enumerate(TESTS.items()):
                    R[(s, o, q, name)], N[(s, o, q, name)] = short_coupling(x[a:b], good[a:b], slow, fast, np.random.default_rng([j, l, q, i, 72]))
    COUNT = {}
    for s, o, q, _ in R: COUNT[(s, o)] = max(COUNT.get((s, o), 0), q + 1)

    def draw(kind, rng):
        """One small study. Patients are drawn without replacement, and each gets the recording length of one Oxford patient."""
        names = list(DUS); lengths = list(LENGTHS)
        if kind == "shorter only":
            who = names; what = list(rng.permutation(lengths)) + list(rng.choice(lengths, max(0, len(names) - len(lengths))))
            what = list(rng.permutation(what[:len(names)]))
        else:
            who = list(rng.choice(names, len(lengths), replace=False)); what = list(rng.permutation(lengths))
        r, n = {}, {}
        pick = {s: int(rng.integers(COUNT[(s, o)])) for s, o in zip(who, what)}
        for t in TESTS:
            if kind == "fewer only":
                r[t] = [FULLR[(s, t)] for s in who]; n[t] = [FULLN[("Düsseldorf", s, t)][:N_KEEP] for s in who]
            else:
                r[t] = [R[(s, o, pick[s], t)] for s, o in zip(who, what)]; n[t] = [N[(s, o, pick[s], t)] for s, o in zip(who, what)]
        return study(r, n, TESTS)

    FULLR = {(r.patient, r.test): r.R2 for r in full[full.centre == "Düsseldorf"].itertuples()}
    KINDS = {"fewer and shorter": "13 patients, Oxford lengths (main)", "fewer only": "13 patients, full length", "shorter only": f"all {len(DUS)} patients, Oxford lengths"}
    OXZ = {t: group_p(full[(full.centre == "Oxford") & (full.test == t)].R2, [FULLN[("Oxford", s, t)] for s in OX])[0] for t in TESTS}
    rows, STUDZ = [], {}
    for k, (kind, label) in enumerate(KINDS.items()):
        S = [draw(kind, np.random.default_rng([k, m, 73])) for m in range(N_STUDIES)]
        z, ph = np.array([a for a, _ in S]), np.array([b for _, b in S]); STUDZ[kind] = z
        for i, t in enumerate(TESTS):
            rows.append(dict(study=label, test=t, significant=np.mean(ph[:, i] < .05), z_median=np.median(z[:, i]), z_5pct=np.percentile(z[:, i], 5), z_95pct=np.percentile(z[:, i], 95), oxford_z=OXZ[t], at_or_below_oxford=np.mean(z[:, i] <= OXZ[t])))
    return STUDZ, pd.DataFrame(rows)
