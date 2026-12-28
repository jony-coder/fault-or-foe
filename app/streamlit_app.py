"""Demo on made-up traffic: break a signal, see the alert and what it can prove."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foe.data import BIN_MS, SIG_NAMES  # noqa: E402
from foe.detect import Detector, LinearVirtual, causal_mean, timing_alarm  # noqa: E402
from foe.faults import PHYS, grid, inject, split_ids  # noqa: E402
from foe.toy import traffic  # noqa: E402
from foe.triage import evidence, first_alert  # noqa: E402

N = 12_000
CASES = {"Attack: replay of old values": ("replay", None),
         "Attack: replay with a little noise": ("replay", 0.01),
         "Fault: sensor frozen": ("frozen", None), "Fault: slow drift": ("drift", None),
         "Fault: stuck at a wrong value": ("stuck_elsewhere", None),
         "Fault: sudden offset": ("offset", None), "Fault: node goes silent": ("silent", None),
         "Fault: node repeats itself too fast": ("babbling", None)}

st.set_page_config(page_title="Fault or foe", layout="wide")
st.title("Is it an attack or a broken sensor?")
st.write("Each signal is checked against what the rest of the vehicle says it should be. "
         "The tool calls something an attack only when it has evidence that a fault would not leave.")
st.caption("This page runs on made-up traffic. The results below come from the SynCAN benchmark.")


@st.cache_resource
def ready():
    rec = split_ids(traffic(0, N))
    x, _ = grid(rec, N)
    return rec, Detector(LinearVirtual().fit([x])).calibrate(grid(split_ids(traffic(5, N)), N)[0])


rec, det = ready()
c1, c2 = st.columns([2, 1])
case = c1.selectbox("What happens", list(CASES))
seed = c2.number_input("Example", 1, 50, 1)
kind, noise = CASES[case]
bad, log = inject(rec, N, [kind], 3, int(seed), noise)
a, b, _, s = log[1]
x, counts = grid(bad, N)
pred = det.model.predict(x)
score = causal_mean(np.abs(x[:, PHYS] - pred)) / det.scale / det.thr
late, ratio = timing_alarm(counts)
t = first_alert((score.max(1) > 1) | late.any(1), a, b)
j = int(np.where(PHYS == s)[0][0])

if t is None:
    st.info("No alert: the change is too small to stand out from normal behaviour.")
else:
    ev = evidence(bad, ratio, score, t, b)
    secs = (t - a) * BIN_MS / 1000
    if ev:
        why = {"replay": "the signal repeats an earlier stretch exactly",
               "extra messages": "extra messages contradict the real sender"}[ev]
        st.error(f"**Attack evidence:** {why}. Send to security. (First alert after {secs:.1f} s.)")
    else:
        what = ("messages are missing or too frequent" if late[t:t + 67].any() else
                f"{SIG_NAMES[PHYS[score[t:t + 67].max(0).argmax()]]} disagrees with the other signals")
        st.warning(f"**Unclear:** {what}. This could be a fault or an attack, so both service "
                   f"and security should look. (First alert after {secs:.1f} s.)")

w = slice(max(a - 200, 0), min(b + 200, N))
sec = np.arange(w.start, w.stop) * BIN_MS / 1000
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.axvspan(a * BIN_MS / 1000, b * BIN_MS / 1000, color="#c8553d", alpha=0.12, lw=0)
ax.plot(sec, pred[w, j], color="#9aa5b1", lw=1.5, label="expected from the other signals")
ax.plot(sec, x[w, s], color="#2f6db3", lw=1.5, label=f"received ({SIG_NAMES[s]})")
if t is not None:
    ax.axvline(t * BIN_MS / 1000, color="#1f2933", ls=":", lw=1.2, label="alert")
ax.set_xlabel("seconds")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
st.pyplot(fig)

st.header("Results on SynCAN")
res = ROOT / "results" / "full"
if (res / "triage.csv").exists():
    d = pd.read_csv(res / "triage.csv")
    d = d[d.model == "linear virtual sensors"]
    k1, k2 = st.columns([3, 2])
    k1.image(str(res / "attack_or_fault.png"))
    k2.write("Share of alerts called an attack")
    k2.dataframe(pd.DataFrame({
        "Event": d.kind.str.replace("_", " "), "Really": np.where(d.attack == 1, "attack", "fault"),
        "Black box": (d.black_box * 100).round().astype(int).astype(str) + "%",
        "Evidence rules": (d.rules * 100).round().astype(int).astype(str) + "%"}),
        hide_index=True, height=530)
