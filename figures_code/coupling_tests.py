"""Standard and shape-matched coupling tests.

The functions are copied unchanged from notebooks/12_oxford_main_test.ipynb (registered code) and
notebooks/13_why_oxford_differs.ipynb. Do not edit them here.
"""
import numpy as np, pandas as pd
from scipy import sparse
from scipy.fft import rfft, irfft, ifft
from scipy.signal import butter, sosfiltfilt, sosfreqz, hilbert

FS, FS_OUT, N_SURR, N_ART, MIN_MATCHED, Z_CUT = 200, 100, 5000, 300, .7, 4.5
TESTS = {"delta-theta": ((1, 2), (4, 8)), "delta-alpha": ((1, 2), (8, 13)), "delta-beta": ((1, 4), (13, 30))}
OX_PATIENTS = ["G23", "G28", "G30", "G31", "G32", "G33", "G34", "K11", "K6", "K7", "K8", "XG37", "XG39"]

def bandpass(x, band, order=3, axis=-1):
    return sosfiltfilt(butter(order, band, btype="band", fs=FS, output="sos"), x, axis=axis)

def shifted(parts, y, rng):
    F = np.conj(rfft(y))
    R2 = sum(irfft(rfft(q) * F, len(y)) ** 2 for q in parts) / np.sum(y ** 2)
    lo = 10 * FS_OUT
    return R2[0], rng.choice(R2[lo:len(y) - lo], N_SURR)

def coupling(x, good, slow, fast, rng, heart=None):
    """Amplitude of `fast` against phase of `slow`. With `heart`, everything tied to the time since the last beat is removed first."""
    x = x - x[good].mean()
    step = FS // FS_OUT
    keep = good.copy(); keep[:3 * FS] = keep[-3 * FS:] = False
    keep = keep[::step]
    phi = np.angle(hilbert(bandpass(x, slow)))[::step][keep]
    zf = hilbert(bandpass(x, fast))[::step][keep]
    y, v = np.log(np.abs(zf)), zf.real.copy()
    X = np.column_stack([np.cos(phi), np.sin(phi)])
    C = np.ones((len(y), 1))
    if heart is not None:
        h = heart[::step][keep]
        C = np.column_stack([C] + [f(k * h) for k in range(1, 7) for f in (np.cos, np.sin)])
    Qc = np.linalg.qr(C)[0]
    out = lambda A: A - Qc @ (Qc.T @ A)
    y, X, v = out(y), out(X), out(v)
    R2, null = shifted(np.linalg.qr(X)[0].T, y, rng)
    ks = range(max(2, int(np.ceil(fast[0] / slow[1]))), int(fast[1] / slow[0]) + 1)
    wide = np.angle(hilbert(bandpass(x, (.7, 4))))[::step][keep]      # follows delta even when its speed varies
    pairs = [(k, ph) for ph in (phi, wide) for k in ks]
    for k in (2, 3):                                                   # sharp waves also tie each harmonic to lower ones
        pairs.append((k, np.angle(hilbert(bandpass(x, (fast[0] / k, fast[1] / k))))[::step][keep]))
    H = [q / np.linalg.norm(q) for k, ph in pairs for q in (np.cos(k * ph), np.sin(k * ph))]
    S2, snull = shifted(H, v, rng)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    return dict(R2=R2, z=(R2 - null.mean()) / null.std(), p=(1 + np.sum(null >= R2)) / (1 + N_SURR), S2=S2,
                swing_pct=100 * np.hypot(*w), chance_pct=100 * y.std() * np.sqrt(2 * null.mean())), (null, snull)

def group_p(obs, nulls, trim=0):
    """Mean effect over patients against shifted recordings. `trim` drops the strongest patients, in the null as well."""
    sd = np.array([n.std() for n in nulls])
    m = lambda A: np.sort(A, 0)[:len(sd) - trim].mean(0)
    o, null = m(np.asarray(obs) / sd), m(np.array(nulls) / sd[:, None])
    return (o - null.mean()) / null.std(), (1 + np.sum(null >= o)) / (1 + len(null))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p))
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out

def cut_len(x, good, h=800):
    n = len(x) // h * h
    return x[:n] - x[:n].mean(), good[:n]

class Bands:
    """Fast zero-phase band filters for signals of one length (same response as the earlier Butterworth filters)."""
    def __init__(self, n):
        self.n, self.f, self.H = n, np.fft.rfftfreq(n, 1 / FS), {}
    def gain(self, band):
        if band not in self.H:
            h = np.abs(sosfreqz(butter(3, band, btype="band", fs=FS, output="sos"), self.f, fs=FS)[1]) ** 2
            self.H[band] = 2 * h
        return self.H[band]
    def analytic(self, X, band, step=1):
        """Filtered complex signal, keeping every `step`-th sample."""
        m = self.n // step
        half = min(m // 2, len(X)) if step > 1 else len(X)
        full = np.zeros(m, complex); full[:half] = (X * self.gain(band))[:half]
        return ifft(full) / step

def measures(x, good, slow, fast, B):
    """Coupling (first value) and four measures of how strongly the fast signal follows the delta wave shape."""
    step = FS // FS_OUT
    keep = good.copy(); keep[:3 * FS] = keep[-3 * FS:] = False
    keep = keep[::step]
    X = rfft(x)
    ph = lambda band: np.angle(B.analytic(X, band, step))[keep]
    zf = B.analytic(X, fast, step)[keep]
    y = np.log(np.abs(zf)); y -= y.mean(); y /= np.linalg.norm(y)
    v = zf.real - zf.real.mean(); v /= np.linalg.norm(v)
    proj = lambda s, e: 2 / len(s) * np.abs(np.sum(s * e)) ** 2
    phi, wide = np.exp(1j * ph(slow)), np.exp(1j * ph((.7, 4)))
    ks = range(max(2, int(np.ceil(fast[0] / slow[1]))), int(fast[1] / slow[0]) + 1)
    follow = lambda e: sum(proj(v, e ** k) for k in ks)
    low = [proj(v, np.exp(1j * k * ph((fast[0] / k, fast[1] / k)))) for k in (2, 3)]
    return np.log(np.array([proj(y, phi), follow(phi), follow(wide), *low]) + 1e-9)

def randomise(P, rng):
    return P * np.exp(2j * np.pi * rng.random(len(P)))

def artificial(x, slow, fast, B, rng, n):
    """Yield signals with the patient's own delta, background and bursts, a delta wave of random shape, and no true interaction."""
    X, f = rfft(x), B.f
    top = 4.0 if slow[1] > 2 else 2.5
    edges = [top] + [e for e in (4, 8, 13, 30) if e > top] + [FS]
    low = X * (f < top)
    parts = [X * ((f >= a) & (f < b)) for a, b in zip(edges[:-1], edges[1:])]
    d = B.analytic(X, slow); A, phi = np.abs(d), np.angle(d)
    K = np.arange(2, int(fast[1] / slow[0]) + 1)
    E = np.exp(1j * phi)
    inband = (f >= fast[0]) & (f < fast[1])
    total = np.sum(np.abs(X[inband]) ** 2)
    for _ in range(n):
        w, share, decay = rng.uniform(.3, 1), rng.uniform(0, 1) ** 2 * .9, rng.uniform(0, 2)
        if rng.random() < .3: share = 0.0
        ang = K * rng.uniform(-np.pi, np.pi) + rng.uniform(-np.pi, np.pi) + rng.uniform(0, 1) * rng.standard_normal(len(K))
        c = K ** -decay * np.exp(1j * ang)
        h = np.zeros(B.n, complex)
        for ck in c[::-1]: h = (h + ck) * E
        H = rfft(A * (h * E).real) * (f >= top)
        H *= np.sqrt(share * total / np.sum(np.abs(H[inband]) ** 2))
        bg = np.zeros(len(X), complex)
        for q in parts: bg += q * np.exp(-2j * np.pi * f * rng.uniform(10, B.n / FS - 10))   # shift in time
        left = np.sqrt(1 - share)
        yield irfft(w * low + np.sqrt(1 - w ** 2) * randomise(low, rng) + left * bg + H, B.n)

def excess(obs, sims, frac=.3):
    """How far the real coupling lies above artificial signals with the same shape measures. Also returns the same score for each artificial signal."""
    S, r = sims[:, 1:], sims[:, 0]
    mu, sd = S.mean(0), S.std(0)
    Z, m = (S - mu) / sd, max(40, int(frac * len(S)))
    def score(q, y, skip=None):
        d = np.sqrt(((Z - q) ** 2).sum(1))
        if skip is not None: d[skip] = np.inf
        near = np.argsort(d)[:m]
        k = 1 - (d[near] / d[near].max()) ** 2
        D = np.column_stack([np.ones(m), Z[near] - q]) * np.sqrt(k + 1e-6)[:, None]
        b = np.linalg.solve(D.T @ D + .05 * m * np.diag([0, 1, 1, 1, 1]), D.T @ (r[near] * np.sqrt(k + 1e-6)))
        res = r[near] - b[0] - (Z[near] - q) @ b[1:]
        return (y - b[0]) / np.sqrt(np.sum(k * res ** 2) / k.sum())
    q = (obs[1:] - mu) / sd
    null = np.array([score(Z[i], r[i], i) for i in range(len(r))])
    reach = np.sort(np.sqrt(((Z - q) ** 2).sum(1)))[9]                     # distance to the 10th closest artificial signal
    typical = np.quantile([np.sort(np.sqrt(((Z - z) ** 2).sum(1)))[10] for z in Z], .99)
    return score(q, obs[0]), null, reach <= 1.5 * typical

def shape_test(x, good, name, rng, n_art=300):
    slow, fast = TESTS[name]
    x, good = cut_len(x, good); B = Bands(len(x))
    obs = measures(x, good, slow, fast, B)
    sims = np.array([measures(s, good, slow, fast, B) for s in artificial(x, slow, fast, B, rng, n_art)])
    z, null, ok = excess(obs, sims)
    return dict(z=z, matched=ok, p=(1 + np.sum(null >= z)) / (1 + len(null)), real=obs[0]), null

def group_excess(z, nulls, rng, trim=0, n=20000):
    z = np.asarray(z); m = lambda A: np.sort(A, 0)[:len(z) - trim].mean(0)
    N = np.array([rng.choice(q, n) for q in nulls])
    o, null = m(z), m(N)
    return (o - null.mean()) / null.std(), (1 + np.sum(null >= o)) / (1 + n)

def group_shape(rows, nulls):
    """Group result of the shape-matched test and its verdict."""
    out = []
    for name in dict.fromkeys(rows.test):
        d = rows[rows.test == name]; m = d[d.matched]
        r = dict(test=name, patients=len(d), matched=len(m), Z=np.nan, p=1.0, p_without_top2=1.0, patients_p05=int((m.p < .05).sum()), median_z=m.z.median())
        if len(m) >= 5:
            N, rng = [nulls[(k, name)] for k in m.key], np.random.default_rng(31)
            r["Z"], r["p"] = group_excess(m.z, N, rng)
            r["p_without_top2"] = group_excess(m.z, N, rng, trim=2)[1]
        out.append(r)
    t = pd.DataFrame(out); t["p_holm"] = holm(t.p)
    t["verdict"] = np.select([t.matched < MIN_MATCHED * t.patients, (t.Z >= Z_CUT) & (t.p_holm < .05) & (t.p_without_top2 < .05), t.p_holm < .05],
                             ["cannot tell: shape not matched", "MORE than wave shape", "unclear"], "wave shape can explain it")
    return t

def conclusion(significant, verdict):
    """The outcome table of the plan."""
    if verdict == "wave shape can explain it": return "Düsseldorf result replicated" if significant else "No apparent coupling to explain. Not a replication"
    if significant and verdict == "MORE than wave shape": return "Hypothesis not supported. The paper's message changes"
    return "Inconclusive"

def run_tests(signals, tests, seed):
    """Both tests for every recording. signals: {key: (signal, usable samples)}"""
    A, NA, B, NB = [], {}, [], {}
    for j, (key, (x, good)) in enumerate(signals.items()):
        for i, name in enumerate(tests):
            r, n = coupling(x, good, *TESTS[name], np.random.default_rng([j, i, seed, 1])); A.append(dict(key=key, test=name, **r)); NA[(key, name)] = n
            r, n = shape_test(x, good, name, np.random.default_rng([j, i, seed, 2]), N_ART); B.append(dict(key=key, test=name, **r)); NB[(key, name)] = n
        print("done", key, end="   ")
    print()
    return pd.DataFrame(A), NA, pd.DataFrame(B), NB

def join_blocks(x, good, min_gap=2, guard=1):
    """Cut out unusable stretches of 2 s or more and join the rest. One second on each side of a join is not used."""
    long = np.zeros(len(x), bool)
    d = np.diff(np.concatenate([[1], good.astype(int), [1]]))
    for a, b in zip(np.flatnonzero(d == -1), np.flatnonzero(d == 1)):
        if b - a >= min_gap * FS: long[a:b] = True
    keep = np.flatnonzero(~long)
    g, joins = good[keep].copy(), np.flatnonzero(np.diff(keep) > 1) + 1
    for j in joins: g[max(0, j - guard * FS):j + guard * FS] = False
    return x[keep], g

def remove_events(x, trains, good):
    """Subtract the average signal around each kind of event (allowed to change slowly), solved together. With one kind this is the heartbeat removal."""
    lags = np.arange(int(-.25 * FS), int(.75 * FS))
    n, t = len(x), np.linspace(-1, 1, len(x))
    parts = []
    for pk in trains:
        at = (pk[:, None] + lags).ravel(); col = np.tile(np.arange(len(lags)), len(pk))
        ok = (at >= 0) & (at < n)
        E = sparse.csr_matrix((np.ones(ok.sum()), (at[ok], col[ok])), shape=(n, len(lags)))
        parts += [E, E.multiply(t[:, None]).tocsr()]
    E = sparse.hstack(parts).tocsr(); G = E[good]
    y = x[good] - x[good].mean()
    w = np.linalg.solve((G.T @ G).toarray() + 1e-3 * np.mean([len(p) for p in trains]) * np.eye(G.shape[1]), G.T @ y)
    return x - E @ w

def heart_in_lfp(x, pk, good, rng, n_surr=1000):
    """Is the average STN signal around the beats larger than around shifted beats?"""
    v = np.where(good, x - x[good].mean(), 0.0)
    imp = np.zeros(len(v)); imp[pk] = 1
    c = irfft(np.conj(rfft(imp)) * rfft(v), len(v)) / len(pk)
    a, b = int(-.25 * FS), int(.55 * FS)
    c = np.roll(c, -a)
    energy = np.array([0.0]); run = np.cumsum(np.concatenate([[0], c ** 2, c[:b - a] ** 2]))
    energy = run[b - a:b - a + len(c)] - run[:len(c)]
    null = rng.choice(energy[10 * FS:-10 * FS], n_surr)
    return c[:b - a], (1 + np.sum(null >= energy[0])) / (1 + n_surr)

def power_removed(x, clean_x, good):
    """Per cent of 1-45 Hz power taken out. Below zero means that the removal made the signal worse."""
    b = lambda s: np.var(bandpass(s, (1, 45))[good])
    return 100 * (1 - b(clean_x) / b(x))
