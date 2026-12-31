"""Every contact pair of the Düsseldorf rest recordings, off medication, cleaned as in notebooks/11_dusseldorf_heartbeat_kept.ipynb.

Usage: python prepare_dusseldorf_pairs.py <folder with ds004998> <output.npz>      Reads only; no coupling is computed.
"""
import re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, mne
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly, welch

FS, DUR, PAD_S, LOAD_S, BETA = 200, 240, 1.0, 330, (13, 30)

def clean_spans(events):
    """Rest before the first movement, minus padded artefacts, in seconds from the start of the file."""
    move = events[events.trial_type.astype(str).str.contains("Hold|Move")]
    first = move.onset.min() if len(move) else np.inf
    rest = events[(events.trial_type == "rest") & (events.onset < first)]
    bad = events[events.trial_type.astype(str).str.lower().str.startswith("bad")]
    spans = []
    for _, r in rest.iterrows():
        t, end = r.onset, min(r.onset + r.duration, first - PAD_S)
        for _, b in bad.sort_values("onset").iterrows():
            b0, b1 = b.onset - PAD_S, b.onset + b.duration + PAD_S
            if b1 <= t or b0 >= end:
                continue
            if b0 > t:
                spans.append((t, b0))
            t = max(t, b1)
        if t < end:
            spans.append((t, end))
    return spans

def levels(montage, side):
    """Contact levels from bottom to top. Directional segments are grouped into rings."""
    old = list(montage.sort_values(f"{side}_contacts_new")[f"{side}_contacts_old"])
    return [[old[0]], old[1:4], old[4:7], [old[7]]] if len(old) == 8 else [[c] for c in old]

def gaps(good):
    d = np.diff(np.concatenate([[1], good.astype(int), [1]]))
    return list(zip(np.flatnonzero(d == -1), np.flatnonzero(d == 1)))

def level_gaps(x, good, w=100):
    """Join the signal across each unusable stretch, so that no jump in level is left there."""
    x, offset, idx = x.copy(), np.zeros(len(x)), np.flatnonzero(good)
    for i, j in gaps(good):
        k = np.searchsorted(idx, i)
        before, after = idx[max(0, k - w):k], idx[k:k + w]
        if len(before) and len(after): offset[j:] += np.median(x[after]) - np.median(x[before])
    x -= offset
    t = np.arange(len(x))
    return np.interp(t, idx, x[idx])

def find_steps(x, good):
    """Sudden lasting jumps. The level must change within about 20 ms and stay changed, so spikes and pulse waves do not count."""
    c = np.concatenate([[0], np.cumsum(x)])
    t = np.arange(30, len(x) - 30)
    m = lambda a, b: (c[t + b] - c[t + a]) / (b - a)
    D, L = m(0, 4) - m(-4, 0), m(4, 30) - m(-30, -4)
    g = good[t]
    sd = 1.4826 * np.median(np.abs(D[g] - np.median(D[g])))
    return t[(np.abs(D) > 6 * sd) & (D * L > 0) & (np.abs(D) > .6 * np.abs(L)) & (np.abs(L) > .6 * np.abs(D)) & g]

def tidy(x, good):
    """Join gaps, take out steps, then remove drift below 0.5 Hz. Returns the signal, the usable samples and the number of steps."""
    x = level_gaps(x, good)
    st = find_steps(x, good)
    n_steps = 0
    if len(st):
        n_steps = 1 + int((np.diff(st) > FS // 4).sum())
        bad = np.zeros(len(x), bool); bad[st] = True
        good = good & ~binary_dilation(bad, iterations=FS // 4)
        x = level_gaps(x, good)
    return sosfiltfilt(butter(2, .5, btype="highpass", fs=FS, output="sos"), x - x[good].mean()), good, n_steps

def clean(x, good, fs):
    """Same rule as the signal check: drop values beyond 8 robust SD with 1 s around them, keep DUR seconds."""
    y = sosfiltfilt(butter(2, 1, btype="highpass", fs=fs, output="sos"), x)
    sd = 1.4826 * np.median(np.abs(y[good] - np.median(y[good])))
    hit = (np.abs(y) > 8 * sd) & good
    if hit.any():
        sec = np.add.reduceat(hit, np.arange(0, len(hit), int(fs))) > 0
        hit = np.repeat(binary_dilation(sec), int(fs))[:len(hit)]
    keep = good & ~hit
    keep[np.searchsorted(np.cumsum(keep), DUR * fs) + 1:] = False
    return keep

def sel(f, a, b):
    return (f >= a) & (f <= b)

def phase(x, fs, band):
    return np.angle(hilbert(sosfiltfilt(butter(3, band, btype="band", fs=fs, output="sos"), x)))

def beta_measure(x, good, fs):
    """Same formulas as the Düsseldorf signal check: beta above its background, and whether it looks like tremor harmonics."""
    n = int(2 * fs)
    P = [welch(x[i:i + n], fs, nperseg=n)[1] for i in range(0, len(x) - n + 1, n // 2) if good[i:i + n].all()]
    f, P = np.fft.rfftfreq(n, 1 / fs), np.mean(P, axis=0)
    S2 = median_filter(P, size=int(2 / (f[1] - f[0])) | 1, mode="nearest")
    k = sel(f, 7, 14)
    f_lo = f[k][np.argmin(S2[k] * f[k])]
    p_lo, p_hi = S2[f == f_lo][0], np.median(P[sel(f, 36, 46)])
    B = p_lo * (np.maximum(f, 1e-6) / f_lo) ** (np.log(p_hi / p_lo) / np.log(41 / f_lo))
    k = sel(f, *BETA)
    r = P[k].sum() / B[k].sum() - 1
    k = sel(f, 3.5, 7.5)
    ft = f[k][np.argmax(P[k] * f[k])]
    tremor = 10 * np.log10(P[f == ft][0] / np.median(P[sel(f, ft - 2.5, ft - 1.5) | sel(f, ft + 1.5, ft + 2.5)]))
    ph, lock = phase(x, fs, (ft - 1, ft + 1)), []
    for q in range(2, 9):
        if BETA[0] <= q * ft <= BETA[1]:
            lock.append(np.abs(np.mean(np.exp(1j * (phase(x, fs, (q * ft - 1, q * ft + 1)) - q * ph))[good])))
    return dict(beta_over=r, beta_db=10 * np.log10(r) if r > 0 else -np.inf, tremor_beta=bool(max(lock, default=0) > .3 and tremor > 3))

def read(p): return pd.read_csv(p, sep="\t", encoding="utf-8-sig")

def best_file(s):
    """The recording used before: the longest clean rest in each medication state, and the contacts that are good in both."""
    best = {}
    for ev in sorted(s.glob("meg/*_events.tsv")):
        m = re.search(r"task-(\w+?)_acq-Med(Off|On)_run-(\d+)(?:_split-(\d+))?_events", ev.name)
        if not m or (m[4] and int(m[4]) > 1): continue
        spans = clean_spans(read(ev)); total = sum(b - a for a, b in spans); med = m[2].upper()
        if spans and (med not in best or round(total, -1) > round(best[med][0], -1)):
            ch = read(ev.with_name(re.sub(r"(_split-\d+)?_events\.tsv$", "", ev.name) + "_channels.tsv"))
            best[med] = (total, spans, ev.with_name(ev.name.replace("_events.tsv", "_meg.fif")), {n for n, q in zip(ch.name, ch.status) if q == "good"})
    return best["OFF"][1], best["OFF"][2], set.intersection(*(b[3] for b in best.values()))

if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2]); parts = out.parent / (out.stem + "_parts"); parts.mkdir(exist_ok=True)
    for s in sorted(root.glob("sub-*/ses-PeriOp")):
        sub = s.parent.name[4:]; f = parts / f"{sub}.npz"
        if f.exists(): continue
        spans, path, good_names = best_file(s); montage = read(next(s.glob("montage/*_montage.tsv")))
        lev = {side: [[c for c in l if c in good_names] for l in levels(montage, side)] for side in ("left", "right")}
        names = sorted({c for v in lev.values() for l in v for c in l})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); raw = mne.io.read_raw_fif(path, preload=False, on_split_missing="ignore", verbose="error")
        fs = raw.info["sfreq"]; t0, end = spans[0][0], min(spans[-1][1], raw.times[-1]); acc = 0
        for a, b in spans:
            if acc + b - a >= LOAD_S + 2: end = min(end, a + LOAD_S + 4 - acc); break
            acc += b - a
        i0, i1 = raw.time_as_index([t0, end]); X = raw.get_data(picks=names, start=i0, stop=i1) * 1e6
        good = np.zeros(X.shape[1], bool)
        for a, b in spans: good[max(0, int((a - t0) * fs)):int((b - t0) * fs)] = True
        stop = np.searchsorted(np.cumsum(good), LOAD_S * fs) + 1; X, good = X[:, :stop], good[:stop]; save = {}
        for side in lev:
            for gap in (1, 2):
                for i in range(4 - gap):
                    p, q = lev[side][i], lev[side][i + gap]
                    if not p or not q: continue
                    x = X[[names.index(c) for c in p]].mean(0) - X[[names.index(c) for c in q]].mean(0)
                    keep = clean(x, good, fs); last = np.flatnonzero(keep)[-1] + 1; k = keep[:last]
                    j = np.arange(last); v = np.interp(j, j[k], x[:last][k]); b = beta_measure(v, k, fs)
                    y, g, _ = tidy(resample_poly(v - v.mean(), 1, round(fs / FS)), k[::round(fs / FS)][:len(range(0, last, round(fs / FS)))])
                    key = f"{sub}_{side}_{i}-{i + gap}"; save[key + "_x"] = y.astype("f4"); save[key + "_g"] = g; save[key + "_b"] = np.array([b["beta_over"], b["tremor_beta"]], float)
        np.savez_compressed(f, **save); print(sub, len(save) // 3, "pairs", flush=True)
    every = {}
    for f in sorted(parts.glob("*.npz")):
        with np.load(f) as z: every.update({k: z[k] for k in z.files})
    np.savez_compressed(out, **every); print("done", len(every) // 3)
