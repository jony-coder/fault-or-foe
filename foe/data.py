"""Load SynCAN and put it on a regular time grid.

Every bin holds the last value seen for each of the 20 signals, and how many
messages each of the 10 IDs sent in that bin.
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_SIGNALS = (2, 3, 2, 1, 2, 2, 2, 1, 1, 4)           # id1 ... id10
PERIOD_MS = np.array([15, 30, 15, 45, 15, 30, 15, 15, 30, 45])
SIG_ID = np.repeat(np.arange(10), N_SIGNALS)         # signal -> ID index
SIG_NAMES = [f"id{i + 1}.s{k + 1}" for i, n in enumerate(N_SIGNALS) for k in range(n)]
OFFSET = np.r_[0, np.cumsum(N_SIGNALS)[:-1]]
BIN_MS = 45.0
EXPECTED = BIN_MS / PERIOD_MS                        # messages per bin
TRAIN = ["train_1", "train_2", "train_3", "train_4"]
ATTACKS = ["plateau", "continuous", "playback", "suppress", "flooding"]
FILES = TRAIN + ["test_normal"] + [f"test_{a}" for a in ATTACKS]


def to_grid(df):
    t = df["Time"].to_numpy()
    ids = df["ID"].to_numpy()
    b = ((t - t[0]) // BIN_MS).astype(int)
    n = b[-1] + 1
    x = np.full((n, 20), np.nan, np.float32)
    counts = np.zeros((n, 10), np.int16)
    vals = df[["s1", "s2", "s3", "s4"]].to_numpy(np.float32)
    for i in range(10):
        m = ids == i
        counts[:, i] = np.bincount(b[m], minlength=n)
        for k in range(N_SIGNALS[i]):
            # duplicate bins: numpy keeps the last write, i.e. the newest value
            x[b[m], OFFSET[i] + k] = vals[m, k]
    x = pd.DataFrame(x).ffill().bfill().to_numpy(np.float32)
    label = np.zeros(n, np.int8)
    np.maximum.at(label, b, df["Label"].to_numpy().astype(np.int8))
    return x, counts, label


def read_csv(path):
    df = pd.read_csv(path, header=None, skiprows=1,
                     names=["Label", "Time", "ID", "s1", "s2", "s3", "s4"])
    df["ID"] = df["ID"].str[2:].astype(int) - 1
    return df


def load(name, folder="data"):
    d = np.load(Path(folder) / f"{name}.npz")
    return d["x"], d["counts"], d["label"]


def events(label):
    """[start, end) bins of each labelled stretch."""
    e = np.diff(np.r_[0, label.astype(int), 0])
    return np.c_[np.where(e == 1)[0], np.where(e == -1)[0]]
