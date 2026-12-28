"""Given an alert: attack, or fault? A black-box classifier and two evidence rules."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import BIN_MS, OFFSET, PERIOD_MS, SIG_ID, events
from .detect import EXPECTED, causal_mean, timing_alarm
from .faults import PHYS

LOOK = 67                                     # bins, 3 s after the alert


def first_alert(on, a, b):
    """First alarm bin inside an event (1 s of grace after it ends), or None."""
    i = np.where(on[a:b + 22])[0]
    return int(a + i[0]) if len(i) else None


def features(x, counts, resid, score, t):
    """Shape of the first 3 s of an alert, compared with the 3 s before it."""
    a, b, p = max(t - 22, 0), min(t + LOOK, len(x)), max(t - 22 - LOOK, 0)
    j = int(score[a:b].max(0).argmax())
    y, r, before = x[a:b, PHYS[j]], resid[a:b, j], x[p:a + 1, PHYS[j]]
    d = np.diff(y)
    rate = counts[a:b].mean(0) / EXPECTED
    top = np.sort(score[a:b].max(0))[::-1]
    ramp = np.arange(len(r)) - len(r) / 2
    return [r.mean(), r.std(), r.max(), (r * ramp).sum() / (ramp ** 2).sum(),
            np.abs(d).max(), np.abs(d).mean(), (np.abs(d) < 1e-6).mean(), y.std(), np.ptp(y),
            y.mean() - before.mean(), before.std(), np.abs(np.diff(d)).mean(),
            top[0], top[1], top[2], top[1] / (top[0] + 1e-9), rate.max(), rate.min(),
            counts[a:b].std(0).max()]


def contradicts(rec, i, t, min_share=0.05, delta=0.005):
    """Extra messages whose value fights the sender's: A, B, A within neighbours."""
    tt, v = rec[i]
    lo, hi = np.searchsorted(tt, [(t - 22) * BIN_MS, (t + LOOK) * BIN_MS])
    for s in PHYS[SIG_ID[PHYS] == i]:
        y = v[lo:hi, s - OFFSET[i]]
        if len(y) < 10:
            continue
        flip = (np.abs(np.diff(y)[:-1]) > delta) & (np.abs(y[2:] - y[:-2]) < delta / 4)
        if flip.mean() >= min_share:
            return True
    return False


def replayed(rec, s, t, window_ms=1500, tol=1e-6):
    """Did this signal send exactly the same moving stretch before?"""
    i = SIG_ID[s]
    tt, v = rec[i]
    y = v[:, s - OFFSET[i]]
    n = int(window_ms / PERIOD_MS[i])
    p = int(np.searchsorted(tt, t * BIN_MS))
    if p < 3 * n:
        return False
    q = y[p - n:p]
    if np.ptp(q) < 0.005 or len(np.unique(q)) < 8:
        return False
    # cheap filter on the first value, then compare the full stretch
    past = y[:p - n]
    c = np.where(np.abs(past[:len(past) - n + 1] - q[0]) <= tol)[0]
    return bool(len(c) and (np.abs(sliding_window_view(past, n)[c] - q).max(1) <= tol).any())


def evidence(rec, counts_ratio, score, t, end):
    """'extra messages', 'replay' or '' (unclear), using data up to `end`."""
    w = counts_ratio[t:min(t + LOOK, len(counts_ratio))].max(0)
    if w.max() > 1.4 and contradicts(rec, int(w.argmax()), t):
        return "extra messages"
    for u in range(t + 33, min(max(end, t + LOOK), len(score)) + 1, 11):
        for j in np.argsort(-score[t:u].max(0))[:3]:
            if replayed(rec, PHYS[j], u):
                return "replay"
    return ""


def analyse(det, rec, x, counts, log):
    """One row per event: detected? delay, pointed-at signal, features, evidence."""
    resid = det.model.residual(x)
    score = causal_mean(resid) / det.scale / det.thr
    tim, ratio = timing_alarm(counts)
    content, timing = score.max(1) > 1, tim.any(1)
    rows = []
    for a, b, kind, s in log:
        t = first_alert(content | timing, a, b)
        r = dict(start=a, kind=kind, content=first_alert(content, a, b) is not None,
                 timing=first_alert(timing, a, b) is not None, alert=t is not None)
        if t is not None:
            r["delay_s"] = (t - a) * BIN_MS / 1000
            r["f"] = features(x, counts, resid, score, t)
            r["evidence"] = evidence(rec, ratio, score, t, b)
            r["located"] = None if s is None else bool(
                PHYS[score[t:t + LOOK].max(0).argmax()] == s)
        rows.append(r)
    return rows


def attack_log(label, kind, lo, hi):
    return [(int(a), int(b), kind, None) for a, b in events(label) if lo <= a and b <= hi]
