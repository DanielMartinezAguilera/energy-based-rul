"""NASA N-CMAPSS turbofan engines: complete flights at 1 Hz until failure (subsets DS01 to DS08).

A file has several GB and does not fit in memory, so it is read in blocks into a temporary
DuckDB database and summarised there with SQL (folder ``sql``). The result is three small tables:

  <subset>_flights.parquet   one row per flight
  <subset>_minutes.parquet   one row per minute of flight
  <subset>_wear.parquet      true wear of each module per flight: ONLY to evaluate, never to train

Groups of columns of the original file (Arias Chao et al., 2021, doi:10.3390/data6010005):
  W    flight conditions          -> conditions
  X_s  measured sensors           -> sensors
  X_v  virtual sensors            -> not read: a real engine does not measure them
  T    wear parameters            -> wear table
  Y    RUL                        -> rul
  A    unit, cycle, flight class (Fc) and healthy state (hs)
Each group has a "dev" part (training) and a "test" part, with different units.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SQL = Path(__file__).parent / "sql"
SPLITS = ("dev", "test")
CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
HEALTHY_CYCLES = 15  # first flights of an engine, taken as healthy. The shortest life has 48
ROWS_PER_BLOCK = 500_000


class DamagedFileError(RuntimeError):
    """The file is incomplete or does not have the N-CMAPSS structure."""


def find(folder: Path, subset: str) -> Path:
    """The .h5 file of a subset, also inside subfolders (each zip creates its own)."""
    files = sorted(Path(folder).rglob(f"*{subset}*.h5"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one .h5 file of {subset} in {folder}, found {[f.name for f in files]}")
    return files[0]


def _open(path: Path):
    import h5py  # only needed to read the original files

    try:
        return h5py.File(path, "r")
    except OSError as e:
        raise DamagedFileError(f"{path} cannot be opened: download it again ({e})") from e


def _names(f, group: str) -> list[str]:
    return [n.decode() if isinstance(n, bytes) else str(n) for n in np.asarray(f[f"{group}_var"]).ravel()]


def structure(path: Path) -> dict:
    """Column names and rows per split. Fails if a group is missing or has a different length."""
    with _open(path) as f:
        try:
            names = {g: _names(f, g) for g in ("W", "X_s", "T", "A")}
            shapes = {(s, g): f[f"{g}_{s}"].shape for s in SPLITS for g in ("W", "X_s", "T", "A", "Y")}
        except KeyError as e:
            raise DamagedFileError(f"{path} does not have the N-CMAPSS structure: {e}") from e
        rows = {s: shapes[s, "A"][0] for s in SPLITS}
        for (s, g), shape in shapes.items():
            if shape[0] != rows[s] or (g != "Y" and shape[1] != len(names[g])):
                raise DamagedFileError(f"{path}: {g}_{s} has shape {shape}, expected {rows[s]} rows")
    if names["W"] != CONDITIONS:
        raise DamagedFileError(f"{path}: flight conditions {names['W']}, expected {CONDITIONS}")
    return {"names": names, "rows": rows}


def _blocks(path: Path, size: int):
    """The readings of the file, in blocks, with plain column names."""
    names = structure(path)["names"]
    with _open(path) as f:
        for split in SPLITS:
            for i in range(0, len(f[f"A_{split}"]), size):
                part = {g: f[f"{g}_{split}"][i : i + size] for g in ("A", "W", "X_s", "T", "Y")}
                a = pd.DataFrame(part["A"], columns=names["A"])
                head = pd.DataFrame(
                    {
                        "split": split,
                        "unit": a["unit"].astype("int32"),
                        "cycle": a["cycle"].astype("int32"),
                        "row": np.arange(i, i + len(a)),
                        "flight_class": a["Fc"].astype("int32"),
                        "healthy": a["hs"].astype("int32"),
                        "rul": part["Y"].ravel().astype("int32"),
                    }
                )
                tables = [pd.DataFrame(part[g].astype("float32"), columns=names[g]) for g in ("W", "X_s", "T")]
                yield pd.concat([head, *tables], axis=1)


def summarise(path: Path, block: int = ROWS_PER_BLOCK) -> dict[str, pd.DataFrame]:
    """Tables ``flights``, ``minutes`` and ``wear`` of one file."""
    import duckdb  # only needed to summarise the original files

    wear = _wear_columns(path)
    with tempfile.TemporaryDirectory() as tmp, duckdb.connect(str(Path(tmp) / "readings.duckdb")) as db:
        for i, data in enumerate(_blocks(path, block)):
            db.register("data", data)
            db.execute("CREATE TABLE raw AS SELECT * FROM data" if i == 0 else "INSERT INTO raw SELECT * FROM data")
            db.unregister("data")
        # The wear parameters leave here, before anything that a model can see is computed.
        quoted = ", ".join(f'"{c}"' for c in wear)
        db.execute(
            f"""CREATE VIEW readings AS
                SELECT * EXCLUDE (row, {quoted}),
                       row - MIN(row) OVER (PARTITION BY split, unit, cycle) AS second
                FROM raw"""
        )
        for name in ("minutes", "flights"):
            db.execute((SQL / f"ncmapss_{name}.sql").read_text(encoding="utf-8"))
        db.execute(
            f"""CREATE TABLE wear AS
                SELECT split, unit, cycle, {", ".join(f'AVG("{c}") AS "{c}"' for c in wear)}
                FROM raw GROUP BY split, unit, cycle ORDER BY split, unit, cycle"""
        )
        return {name: db.table(name).df() for name in ("flights", "minutes", "wear")}


def _wear_columns(path: Path) -> list[str]:
    return structure(path)["names"]["T"]


def check(tables: dict[str, pd.DataFrame]) -> dict:
    """Facts to compare with the publication, and errors if the flights are not usable."""
    flights, wear = tables["flights"], tables["wear"]
    wrong = flights.groupby(["split", "unit"])["cycle"].agg(lambda c: list(c) != list(range(1, len(c) + 1)))
    if wrong.any():
        raise DamagedFileError(f"Units with missing flights: {wrong[wrong].index.tolist()}")
    if not (flights["rul"] == flights["rul_file"]).all():
        raise DamagedFileError("The RUL of the file does not match the last flight of the units")
    if flights.isna().any().any() or tables["minutes"].isna().any().any():
        raise DamagedFileError("There are empty values")
    end = wear.sort_values("cycle").groupby(["split", "unit"]).tail(1).drop(columns=["split", "unit", "cycle"])
    return {
        "units": {s: sorted(g["unit"].unique().tolist()) for s, g in flights.groupby("split")},
        "flights": len(flights),
        "minutes": len(tables["minutes"]),
        "life": [int(x) for x in flights.groupby(["split", "unit"])["cycle"].max().agg(["min", "max"])],
        "worn": [c for c in end if end[c].abs().max() > 1e-6],
    }


def save(tables: dict[str, pd.DataFrame], folder: Path, subset: str) -> None:
    """Parquet files written by DuckDB: no other library is needed to save or to read them."""
    import duckdb

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        for name, table in tables.items():
            db.from_df(table).write_parquet(str(folder / f"{subset}_{name}.parquet"))


def _read(path: Path) -> pd.DataFrame:
    import duckdb

    with duckdb.connect() as db:
        return db.read_parquet(str(path)).df()


def load(folder: Path, subset: str, table: str = "flights") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) from the saved tables. Both hold complete lives, until failure."""
    if table == "wear":
        raise ValueError("The true wear is only for evaluation: read it with load_wear")
    d = _read(Path(folder) / f"{subset}_{table}.parquet")
    if table == "minutes":
        rul = _read(Path(folder) / f"{subset}_flights.parquet")[["split", "unit", "cycle", "rul"]]
        d = d.merge(rul, on=["split", "unit", "cycle"], validate="many_to_one")
    return tuple(d[d["split"] == s].drop(columns="split").reset_index(drop=True) for s in SPLITS)


def load_several(folder: Path, subsets: list[str], table: str = "minutes") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) of several subsets together. ``unit`` becomes, for example, "DS01-07"."""
    parts = [load(folder, s, table) for s in subsets]
    for subset, both in zip(subsets, parts, strict=True):
        for d in both:
            d["unit"] = f"{subset}-" + d["unit"].astype(str).str.zfill(2)
    return tuple(pd.concat(p, ignore_index=True) for p in zip(*parts, strict=True))


def load_wear(folder: Path, subset: str) -> pd.DataFrame:
    """True wear per flight. ONLY to evaluate a model that has already been trained."""
    return _read(Path(folder) / f"{subset}_wear.parquet")
