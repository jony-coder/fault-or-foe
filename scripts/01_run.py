"""Run both parts of the analysis. Takes about 15 to 30 minutes on a laptop CPU."""
import _path  # noqa: F401
import argparse
import json
import time
from pathlib import Path

import numpy as np

from foe.data import ATTACKS, SIG_NAMES, load, read_csv
from foe.detect import METHODS, Detector, causal_mean, runs, timing_alarm
from foe.faults import PHYS, SET_A, SET_B, grid, inject, split_ids
from foe.triage import analyse, attack_log, features


def plain(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def clean_alerts(det, names):
    out = {}
    for n in names:
        x, c, _ = load(n)
        content = det.score(x).max(1) > 1
        t = timing_alarm(c)[0].any(1)
        out[n] = dict(hours=len(x) * 0.045 / 3600, content=len(runs(content)), timing=len(runs(t)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--out", default="results/full")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def recording(name):
        return split_ids(read_csv(Path(a.csv) / f"{name}.csv"))

    fit = [load(f)[0] for f in ("train_1", "train_2")]
    cal = load("train_3")[0]
    atk = {k: (recording(f"test_{k}"), *load(f"test_{k}")) for k in ATTACKS}
    r3, r4 = recording("train_3"), recording("train_4")
    n3, n4 = len(cal), len(load("train_4")[0])
    sets = {"train_A": inject(r3, n3, SET_A, 300, 1), "train_B": inject(r3, n3, SET_B, 300, 2),
            "test_A": inject(r4, n4, SET_A, 200, 3), "test_B": inject(r4, n4, SET_B, 200, 4)}
    for lv in (0, 0.0005, 0.002, 0.01):
        sets[f"replay_{lv}"] = inject(r4, n4, ["replay"], 100, 5, lv)
    print("data ready", round(time.time() - t0))

    rows, clean, placebo = [], [], []
    for name, cls in METHODS.items():
        for seed in range(3 if name == "neural virtual sensors" else 1):
            model = cls(steps=a.steps) if name == "neural virtual sensors" else cls()
            det = Detector(model.fit(fit, seed)).calibrate(cal)
            tag = dict(method=name, seed=seed)
            clean.append({**tag, **{"alerts": clean_alerts(det, ["train_4", "test_normal"])}})
            for k, (rec, x, c, l) in atk.items():
                h = len(x) // 2
                for part, lo, hi in (("train", 0, h), ("test", h, len(x))):
                    rows += [{**tag, "set": f"{part}_attack", "attack": 1, **r}
                             for r in analyse(det, rec, x, c, attack_log(l, k, lo, hi))]
            for s, (rec, log) in sets.items():
                x, c = grid(rec, n3 if s.startswith("train") else n4)
                rows += [{**tag, "set": s, "attack": int("replay" in s), **r}
                         for r in analyse(det, rec, x, c, log)]
            # placebo: quiet windows from attack files and from the fault recordings
            rng = np.random.default_rng(seed)
            for src, names in ((1, [f"test_{k}" for k in ATTACKS]), (0, ["train_3", "train_4"])):
                for n in names:
                    x, c, l = load(n)
                    res = det.model.residual(x)
                    sc = causal_mean(res) / det.scale / det.thr
                    bad = np.convolve(l, np.ones(401), "same") > 0
                    ok = np.where(~bad[500:-500])[0] + 500
                    part = "test" if n == "train_4" else "train"
                    for t in rng.choice(ok, min(len(ok), 60 if src else 150), replace=False):
                        p = ("train" if t < len(x) // 2 else "test") if src else part
                        placebo.append({**tag, "part": p, "attack": src,
                                        "f": features(x, c, res, sc, int(t))})
            print(name, seed, "thr %.2f" % det.thr, round(time.time() - t0), "s", flush=True)
    json.dump(dict(rows=rows, clean=clean, placebo=placebo,
                   signals=[SIG_NAMES[s] for s in PHYS]), open(out / "events.json", "w"), default=plain)
