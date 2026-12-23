#!/usr/bin/env python3
"""Rebuild `models/bnn/regression_data.npz` from untouched upstream files.

    uv run --with openpyxl --with xlrd python scripts/build_bnn_regression_data.py DOWNLOADS IZMAILOV_NPY OUT

`DOWNLOADS` holds the UCI archives (CC BY 4.0) `airfoil.zip` (291), `concrete.zip` (165),
`energy.zip` (242), `forest.zip` (162), `yacht.zip` (243), and `diabetes.tab` (the
Efron et al. 2004 LARS data, `diabetes.tab.txt`). `IZMAILOV_NPY` is
`experiments/synthetic_regression/ckpts/data.npy` from `wjmaddox/drbayes` (BSD-2), the 1-D
set of Izmailov et al. Columns are raw and unstandardised, target last.

`sinusoidal` and `regression2d` are the two synthetic tasks of Wiese et al. (2023). They
are drawn here from the authors' generating functions, so they are not the authors' draws.
"""

from __future__ import annotations

import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np


def _member(folder: Path, archive: str, name: str) -> bytes:
    return zipfile.ZipFile(folder / f"{archive}.zip").read(name)


def _forest(raw: str) -> np.ndarray:
    month = {k: i + 1 for i, k in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
    day = {k: i + 1 for i, k in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])}
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    return np.array([[float(r[0]), float(r[1]), month[r[2]], day[r[3]], *map(float, r[4:])] for r in rows])


def synthetic() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2304_02902)
    x = rng.uniform(0.0, 8.0, size=(150, 1))
    sinus = np.column_stack([x, np.sin(x[:, 0]) + 0.3 * rng.normal(size=150)])
    x2 = rng.uniform(-2.0, 2.0, size=(256, 2))
    f2 = x2[:, 0] * (np.sin(x2[:, 0]) + np.cos(x2[:, 1]))
    return {"sinusoidal": sinus, "regression2d": np.column_stack([x2, f2 + 0.1 * rng.normal(size=256)])}


def main() -> None:
    import openpyxl
    import xlrd

    src, izmailov, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sheet = xlrd.open_workbook(file_contents=_member(src, "concrete", "Concrete_Data.xls")).sheet_by_index(0)
    book = openpyxl.load_workbook(io.BytesIO(_member(src, "energy", "ENB2012_data.xlsx")), data_only=True).worksheets[0]
    data = {
        "airfoil": np.loadtxt(io.BytesIO(_member(src, "airfoil", "airfoil_self_noise.dat"))),
        "concrete": np.array([[float(v) for v in sheet.row_values(i)[:9]] for i in range(1, sheet.nrows) if sheet.row_values(i)[0] != ""]),
        "energy": np.array([[float(v) for v in r[:9]] for r in book.iter_rows(min_row=2, values_only=True) if r[0] is not None]),
        "forest_fire": _forest(_member(src, "forest", "forestfires.csv").decode()),
        "yacht": np.array([[float(v) for v in line.split()] for line in _member(src, "yacht", "yacht_hydrodynamics.data").decode().splitlines() if line.strip()]),
        "diabetes": np.loadtxt(src / "diabetes.tab", skiprows=1),
        "izmailov": np.load(izmailov).astype(np.float64),
        **synthetic(),
    }
    for name, arr in data.items():
        print(name, arr.shape, bool(np.isfinite(arr).all()))
    np.savez_compressed(out, **data)
    print(hashlib.sha256(out.read_bytes()).hexdigest(), out.stat().st_size)


if __name__ == "__main__":
    main()
