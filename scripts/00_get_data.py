"""Download SynCAN from its official GitHub page and grid it (about 400 MB).

SynCAN may be used for research and personal experiments but not redistributed,
so this repository does not contain it. Licence: github.com/etas/SynCAN
"""
import _path  # noqa: F401
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from foe.data import FILES, read_csv, to_grid

URL = "https://raw.githubusercontent.com/etas/SynCAN/master/{}.zip"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-folder", help="use CSV files you already have")
    a = ap.parse_args()
    out = Path("data")
    out.mkdir(exist_ok=True)
    for f in FILES:
        csv = Path(a.from_folder or out) / f"{f}.csv"
        if not csv.exists():
            print("downloading", f)
            with urllib.request.urlopen(URL.format(f)) as r:
                zipfile.ZipFile(io.BytesIO(r.read())).extractall(out)
        if not (out / f"{f}.npz").exists():
            x, c, l = to_grid(read_csv(csv))
            np.savez_compressed(out / f"{f}.npz", x=x, counts=c, label=l)
            print("gridded", f, x.shape)
