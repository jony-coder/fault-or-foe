"""Work at message level: read recordings per ID and inject faults into clean ones."""
import numpy as np

from .data import BIN_MS, N_SIGNALS, OFFSET, PERIOD_MS, SIG_ID, SIG_NAMES

COUNTERS = {"id1.s2", "id3.s1", "id6.s2", "id7.s2", "id10.s2"}
PHYS = np.array([s for s, n in enumerate(SIG_NAMES) if n not in COUNTERS])
SET_A = ["frozen", "drift", "noise", "silent"]
SET_B = ["stuck_elsewhere", "offset", "ramp_hold", "partial_loss", "babbling"]


def split_ids(df):
    """Per ID: message times (ms from start) and values."""
    t0 = df["Time"].iloc[0]
    out = []
    for i in range(10):
        g = df[df["ID"] == i]
        v = g[["s1", "s2", "s3", "s4"]].to_numpy(np.float32)[:, :N_SIGNALS[i]]
        out.append((g["Time"].to_numpy() - t0, v.copy()))
    return out


def grid(rec, n):
    x = np.full((n, 20), np.nan, np.float32)
    counts = np.zeros((n, 10), np.int16)
    for i, (t, v) in enumerate(rec):
        b = np.minimum((t // BIN_MS).astype(int), n - 1)
        counts[:, i] = np.bincount(b, minlength=n)
        last = np.r_[b[1:] != b[:-1], True]
        x[np.ix_(b[last], range(OFFSET[i], OFFSET[i] + N_SIGNALS[i]))] = v[last]
    idx = np.where(np.isnan(x), 0, np.arange(n)[:, None])
    np.maximum.accumulate(idx, axis=0, out=idx)
    x = np.take_along_axis(x, idx, 0)
    return np.nan_to_num(x), counts


def schedule(n, count, rng, first=2000):
    """Evenly spread, jittered event times; 4.2 to 8.4 s like SynCAN's attacks."""
    step = (n - first - 400) / count
    a = (first + step * (np.arange(count) + rng.uniform(0, 0.4, count))).astype(int)
    return np.c_[a, a + rng.integers(93, 187, count)]


def inject(rec, n, kinds, count, seed, noise_level=None):
    """Return a faulty copy, plus a list of (start_bin, end_bin, kind, signal)."""
    rng = np.random.default_rng(seed)
    rec = [(t.copy(), v.copy()) for t, v in rec]
    clean = [(t.copy(), v.copy()) for t, v in rec]
    log, extra, drop = [], {i: [] for i in range(10)}, {i: [] for i in range(10)}
    order = rng.permutation(np.resize(np.array(kinds), count))
    for (a, b), kind in zip(schedule(n, count, rng), order):
        s = int(rng.choice(PHYS))
        i, k = SIG_ID[s], s - OFFSET[SIG_ID[s]]
        t, v = rec[i]
        lo, hi = np.searchsorted(t, [a * BIN_MS, b * BIN_MS])
        m, y = hi - lo, clean[i][1][lo:hi, k].copy()
        sign = -1 if y.mean() > 0.5 else 1
        if kind == "frozen":
            v[lo:hi, k] = v[lo - 1, k]
        elif kind == "drift":
            v[lo:hi, k] = y + sign * rng.uniform(0.15, 0.5) * np.linspace(0, 1, m)
        elif kind == "noise":
            v[lo:hi, k] = y + rng.normal(0, rng.uniform(0.03, 0.1), m)
        elif kind == "stuck_elsewhere":
            v[lo:hi, k] = rng.uniform(0, 1)
        elif kind == "offset":
            v[lo:hi, k] = y + sign * rng.uniform(0.1, 0.4)
        elif kind == "ramp_hold":
            r = np.minimum(np.linspace(0, rng.uniform(1.5, 4), m), 1)
            v[lo:hi, k] = v[lo - 1, k] * (1 - r) + rng.uniform(0, 1) * r
        elif kind == "replay":
            back = rng.integers(m + 100, lo) if lo > m + 101 else m + 100
            v[lo:hi, k] = clean[i][1][lo - back:hi - back, k]
            v[lo:hi, k] += rng.normal(0, noise_level or 0, m) if noise_level else 0
        elif kind == "silent":
            drop[i].append(np.arange(lo, hi))
        elif kind == "partial_loss":
            drop[i].append(lo + np.where(rng.random(m) < rng.uniform(0.5, 0.9))[0])
        elif kind == "babbling":
            r = int(rng.integers(5, 20))
            src = np.repeat(np.arange(lo, hi), r)
            when = t[src] + np.tile(np.arange(1, r + 1), m) * PERIOD_MS[i] / (r + 1)
            extra[i].append((when, v[src]))
        if kind not in ("silent", "partial_loss", "babbling"):
            v[lo:hi, k] = np.clip(v[lo:hi, k], 0, 1)
        log.append((int(a), int(b), str(kind), s))
    out = []
    for i, (t, v) in enumerate(rec):
        if drop[i]:
            keep = np.ones(len(t), bool)
            keep[np.concatenate(drop[i])] = False
            t, v = t[keep], v[keep]
        if extra[i]:
            t = np.r_[t, np.concatenate([e[0] for e in extra[i]])]
            v = np.r_[v, np.concatenate([e[1] for e in extra[i]])]
            o = np.argsort(t, kind="stable")
            t, v = t[o], v[o]
        out.append((t, v))
    return out, log
