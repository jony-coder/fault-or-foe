"""Turn results/full/events.json into tables and figures."""
import _path  # noqa: F401
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from foe.data import ATTACKS
from foe.faults import SET_A, SET_B

MODELS = ("linear virtual sensors", "neural virtual sensors")
INK, GREY, BLUE, RED = "#1f2933", "#9aa5b1", "#2f6db3", "#c8553d"


def ci(hits, groups, n=2000):
    """Mean and 95% interval, resampling events (seeds of one event stay together)."""
    d = pd.DataFrame({"h": np.asarray(hits, float), "g": groups}).groupby("g").h.mean().to_numpy()
    b = np.random.default_rng(0).choice(d, (n, len(d))).mean(1)
    return d.mean(), *np.quantile(b, [0.025, 0.975])


def clf(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                          l2_regularization=1.0, class_weight="balanced",
                                          random_state=seed)


def calls(d, train, test):
    """Per seed: train on `train`, return test rows with the call (1 = attack)."""
    out = []
    for s in sorted(d.seed.unique()):
        a, b = train[train.seed == s], test[test.seed == s].copy()
        m = clf(s).fit(np.stack(a.f), a.attack)
        b["p"] = m.predict_proba(np.stack(b.f))[:, 1]
        out.append(b.assign(call=(b.p > 0.5).astype(int)))
    return pd.concat(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/full")
    out = Path(ap.parse_args().out)
    raw = json.load(open(out / "events.json"))
    d = pd.DataFrame(raw["rows"])
    d["ev"] = d["set"] + "/" + d.kind + "/" + d.start.astype(str)
    lines, table = [], []

    def say(*a):
        print(*a)
        lines.append(" ".join(map(str, a)))

    say("PART 1: share of test events found by the content check (95% interval)")
    test = d[d["set"].isin(["test_attack", "test_A", "test_B"])]
    for m in d.method.unique():
        q = test[test.method == m]
        for k in ATTACKS + SET_A + SET_B:
            z = q[q.kind == k]
            table.append(dict(method=m, kind=k, n=z.ev.nunique(),
                              **dict(zip(["found", "lo", "hi"], ci(z.content, z.ev))),
                              with_timing=z.alert.mean(), delay_s=z.delay_s.median()))
        for name, ks in (("content attacks", ATTACKS[:3]), ("all attacks", ATTACKS)):
            z = q[q.kind.isin(ks)]
            col = z.content if name.startswith("content") else z.alert
            say(f"  {m:24s} {name:16s} %.2f [%.2f, %.2f] n={z.ev.nunique()}" % ci(col, z.ev))
    pd.DataFrame(table).round(3).to_csv(out / "detection.csv", index=False)
    for c in raw["clean"]:
        h = sum(v["hours"] for v in c["alerts"].values())
        say("  false alerts/hour", c["method"], c["seed"],
            "content %.2f" % (sum(v["content"] for v in c["alerts"].values()) / h),
            "timing %.2f" % (sum(v["timing"] for v in c["alerts"].values()) / h), "over %.1f h" % h)

    both = {}
    for model in MODELS:
        n = d[d.method == model]
        z = n[n["set"].isin(["test_A", "test_B"]) & n.alert & ~n.kind.isin(
            ["silent", "partial_loss", "babbling"])]
    

        say(f"\nPART 2: attack or fault, on alerts from the {model}")
        say("  right signal named on content faults: %.2f [%.2f, %.2f]" % ci(z.located, z.ev))
        a = n[n.alert & n.f.notna()]
        tr = a[a["set"].isin(["train_attack", "train_A"])]
        te = {k: a[a["set"] == k] for k in ("test_attack", "test_A", "test_B")}
        res = calls(a, tr, pd.concat(te.values()))
        for k, name in (("test_attack", "attacks called attack"), ("test_A", "set A faults called attack"),
                        ("test_B", "set B faults called attack")):
            r = res[res["set"] == k]
            say(f"  black-box: {name:28s} %.2f [%.2f, %.2f]" % ci(r.call, r.ev), "n=%d" % r.ev.nunique())
        for k in ("test_A", "test_B"):
            r = res[res["set"].isin(["test_attack", k])]
            say(f"  black-box ROC AUC, attacks vs {k}: %.3f" % np.mean(
                [roc_auc_score(g.attack, g.p) for _, g in r.groupby("seed")]))
        for k, name in (("test_attack", "attacks with evidence"), ("test_A", "set A faults accused"),
                        ("test_B", "set B faults accused")):
            say(f"  rules:     {name:28s} %.2f [%.2f, %.2f]" % ci(te[k].evidence != "", te[k].ev))
        kinds = []
        for k in ATTACKS + SET_A + SET_B:
            r, e = res[res.kind == k], pd.concat(te.values())
            e = e[e.kind == k]
            kinds.append(dict(kind=k, attack=int(k in ATTACKS), alerts=r.ev.nunique(),
                              black_box=r.call.mean(), rules=(e.evidence != "").mean()))
        kinds = pd.DataFrame(kinds)
        say(kinds.round(2).to_string(index=False))

        say("\n  leave one fault type out (trained on all other types, sets A and B)")
        loo = []
        full = a[a["set"].isin(["train_attack", "train_A", "train_B"])]
        seen = calls(a, full, pd.concat(te.values()))
        for k in SET_A + SET_B:
            r = calls(a, full[full.kind != k], pd.concat(te.values()).query("kind == @k"))
            loo.append(dict(kind=k, unseen=r.call.mean(), seen=seen[seen.kind == k].call.mean()))
        loo = pd.DataFrame(loo)
        say(loo.round(2).to_string(index=False))
        say("  mean: unseen %.2f, seen %.2f; attacks still called attack when all types are seen %.2f" % (
            loo.unseen.mean(), loo.seen.mean(), seen[seen.attack == 1].call.mean()))

        p = pd.DataFrame(raw["placebo"])
        p = p[p.method == model]
        r = calls(p, p[p.part == "train"], p[p.part == "test"])
        say("\n  placebo, clean windows by source: ROC AUC %.3f (0.5 = chance)" % np.mean(
            [roc_auc_score(g.attack, g.p) for _, g in r.groupby("seed")]))
        say("  replay with added noise (share of alerted replays with evidence)")
        noise = []
        for s in sorted(x for x in n["set"].unique() if x.startswith("replay_")):
            z = a[a["set"] == s]
            noise.append((float(s[7:]), (z.evidence == "replay").mean()))
            say("    noise sd %-7s evidence %.2f, found by detector %.2f" % (
                s[7:], noise[-1][1], n[n["set"] == s].alert.mean()))
        both[model] = kinds.merge(loo, how="left")
    kinds = both[MODELS[0]]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    pd.concat([v.assign(model=k) for k, v in both.items()]).round(3).to_csv(
        out / "triage.csv", index=False)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY})
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    y = np.arange(len(kinds))[::-1] - (kinds.attack == 0) * 0.8
    ax.barh(y + 0.19, kinds.black_box, 0.36, color=GREY, label="Black-box classifier")
    ax.barh(y - 0.19, kinds.rules, 0.36, color=BLUE, label="Evidence rules")
    ax.set_yticks(y, [k.replace("_", " ") for k in kinds.kind])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of alerts called an attack")
    ax.text(1.01, y[:5].mean(), "attacks:\nhigher is better", va="center")
    ax.text(1.01, y[5:].mean(), "faults:\nlower is better", va="center")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncols=2)
    fig.savefig(out / "attack_or_fault.png", dpi=160, bbox_inches="tight")

    t = pd.DataFrame(table)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, (m, c) in enumerate(zip(t.method.unique(), ("#d3d9df", GREY, RED, BLUE))):
        q = t[(t.method == m) & t.kind.isin(ATTACKS[:3])]
        ax.bar(np.arange(3) + (i - 1.5) * 0.2, q.found, 0.19, color=c, label=m,
               yerr=[q.found - q.lo, q.hi - q.found], ecolor=INK, error_kw=dict(lw=0.8))
    ax.set_xticks(range(3), ATTACKS[:3])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of attacks found")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncols=4, fontsize=9)
    fig.savefig(out / "detection.png", dpi=160, bbox_inches="tight")
