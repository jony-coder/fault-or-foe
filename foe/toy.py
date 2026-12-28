"""Made-up traffic in SynCAN's layout, for the tests and the demo."""
import numpy as np
import pandas as pd

from .data import N_SIGNALS, PERIOD_MS


def traffic(seed=0, n=12_000):
    """20 signals driven by 3 hidden ones, so the signals back each other up."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(n * 45 / 15)) * 15.0
    knots = np.arange(0, t[-1] + 4000, 2000)
    h = np.stack([np.interp(t, knots, rng.random(len(knots))) for _ in range(3)], 1)
    mix = np.random.default_rng(1).dirichlet(np.ones(3), 20)
    s, rows, o = h @ mix.T, [], 0
    for i, k in enumerate(N_SIGNALS):
        q = slice(None, None, PERIOD_MS[i] // 15)
        d = pd.DataFrame({"Label": 0, "Time": t[q] + 0.1 * i, "ID": i})
        for c in range(4):
            d[f"s{c + 1}"] = s[q, o + c] if c < k else np.nan
        rows.append(d)
        o += k
    return pd.concat(rows).sort_values("Time", ignore_index=True)
