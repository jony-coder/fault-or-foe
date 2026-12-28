"""Four ways to score how odd each physical signal looks, plus a timing rule."""
import numpy as np
from sklearn.ensemble import IsolationForest

from .data import EXPECTED
from .faults import PHYS

LAGS = np.array([0, 1, 2, 4, 8, 16, 32, 64])
P = len(PHYS)
SMOOTH = 22                                   # bins, about 1 s


def causal_mean(a, w=SMOOTH):
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), 0)
    i = np.arange(1, len(a) + 1)
    j = np.maximum(i - w, 0)
    return (c[i] - c[j]) / (i - j)[:, None]


def lagged(x):
    """(time, signal, lag) for the physical signals."""
    n = len(x)
    idx = np.maximum(np.arange(n)[:, None] - LAGS[None], 0)
    return x[:, PHYS][idx].transpose(0, 2, 1)


class OwnHistory:
    """Each signal alone: how badly does its own recent past predict the next value?"""
    def fit(self, xs, seed=0):
        self.w = []
        for j in range(P):
            z = np.vstack([lagged(x)[:, j][::5] for x in xs]).astype(np.float64)
            a, y = z[:, 1:] - 0.5, z[:, 0] - 0.5
            self.w.append(np.linalg.solve(a.T @ a + 1e-4 * len(a) * np.eye(a.shape[1]), a.T @ y))
        self.w = np.array(self.w)
        return self

    def residual(self, x):
        z = lagged(x) - 0.5
        return np.abs(z[:, :, 0] - np.einsum("tjl,jl->tj", z[:, :, 1:], self.w))


class Forest:
    """Isolation Forest on values and 1 s changes; one score for the whole vehicle."""
    @staticmethod
    def f(x):
        p = x[:, PHYS]
        return np.hstack([p, p - p[np.maximum(np.arange(len(p)) - SMOOTH, 0)]])

    def fit(self, xs, seed=0):
        z = np.vstack([self.f(x) for x in xs])
        self.m = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1).fit(
            z[np.random.default_rng(seed).choice(len(z), 100_000, replace=False)])
        return self

    def residual(self, x):
        return np.repeat(-self.m.score_samples(self.f(x))[:, None], P, 1)


class LinearVirtual:
    """Ridge: predict each signal from all the others and their recent past."""
    def fit(self, xs, seed=0):
        z = np.vstack([lagged(x).reshape(len(x), -1)[::5] for x in xs]).astype(np.float64)
        self.mu = z.mean(0)
        z = z - self.mu
        g = z.T @ z
        self.w = np.zeros((P * len(LAGS), P))
        for j in range(P):
            keep = np.ones(P * len(LAGS), bool)
            keep[j * len(LAGS):(j + 1) * len(LAGS)] = False
            a = g[np.ix_(keep, keep)] + 1e-4 * len(z) * np.eye(keep.sum())
            self.w[keep, j] = np.linalg.solve(a, g[keep, j * len(LAGS)])
        return self

    def predict(self, x):
        z = lagged(x).reshape(len(x), -1) - self.mu
        return z @ self.w + self.mu[::len(LAGS)]

    def residual(self, x):
        return np.abs(x[:, PHYS] - self.predict(x))


class NeuralVirtual:
    """One network for all signals: hide a signal, predict it from the rest."""
    def __init__(self, steps=20_000, width=256):
        self.steps, self.width = steps, width

    def fit(self, xs, seed=0):
        import torch
        from torch import nn
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        d = P * len(LAGS)
        w = self.width
        self.net = nn.Sequential(nn.Linear(d + P, w), nn.GELU(), nn.Linear(w, w), nn.GELU(),
                                 nn.Linear(w, w), nn.GELU(), nn.Linear(w, 1))
        z = torch.tensor(np.vstack([lagged(x).reshape(len(x), -1) for x in xs]))
        opt = torch.optim.AdamW(self.net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, self.steps)
        for _ in range(self.steps):
            i = torch.from_numpy(rng.integers(0, len(z), 1024))
            j = torch.from_numpy(rng.integers(0, P, 1024))
            b = z[i]
            y = b[torch.arange(1024), j * len(LAGS)]
            loss = nn.functional.smooth_l1_loss(self.net(self.hide(b, j)).squeeze(1), y, beta=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        return self

    @staticmethod
    def hide(b, j):
        import torch
        hot = torch.nn.functional.one_hot(j, P).float()
        keep = 1 - hot.repeat_interleave(len(LAGS), 1)
        return torch.cat([(b - 0.5) * keep, hot], 1)

    def predict(self, x):
        import torch
        z = torch.tensor(lagged(x).reshape(len(x), -1))
        out = np.zeros((len(x), P), np.float32)
        with torch.no_grad():
            for j in range(P):
                for a in range(0, len(z), 20_000):
                    b = z[a:a + 20_000]
                    out[a:a + 20_000, j] = self.net(
                        self.hide(b, torch.full((len(b),), j))).squeeze(1).numpy()
        return out

    def residual(self, x):
        return np.abs(x[:, PHYS] - self.predict(x))


METHODS = {"own history": OwnHistory, "isolation forest": Forest,
           "linear virtual sensors": LinearVirtual, "neural virtual sensors": NeuralVirtual}


def runs(on, gap=44):
    """Merge alarm bins less than 2 s apart into alerts [start, end)."""
    i = np.where(on)[0]
    if not len(i):
        return np.zeros((0, 2), int)
    cut = np.where(np.diff(i) > gap)[0]
    return np.c_[i[np.r_[0, cut + 1]], i[np.r_[cut, len(i) - 1]] + 1]


def timing_alarm(counts):
    """An ID sends under 60% or over 140% of its usual messages over 1 s."""
    r = causal_mean(counts.astype(float)) / EXPECTED
    r[:SMOOTH] = 1
    return (r < 0.6) | (r > 1.4), r


class Detector:
    def __init__(self, model):
        self.model = model

    def calibrate(self, x, per_hour=1.0):
        s = causal_mean(self.model.residual(x))
        self.scale = np.quantile(s, 0.9999, 0) + 1e-6
        top = (s / self.scale).max(1)
        want = per_hour * len(x) * 0.045 / 3600
        lo, hi = 0.0, float(top.max()) + 1
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if len(runs(top > mid)) > want or (top > mid).mean() > .05 else (lo, mid)
        self.thr = hi
        return self

    def score(self, x):
        """Per-signal score; 1.0 is the alarm line."""
        return causal_mean(self.model.residual(x)) / self.scale / self.thr
