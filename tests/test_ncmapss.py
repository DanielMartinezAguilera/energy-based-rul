"""N-CMAPSS reader, on a small invented file with the same structure (the real ones have GB)."""

import h5py
import numpy as np
import pandas as pd
import pytest

from rul_adapters import ncmapss

SENSORS = ["T24", "T30", "Nf"]
WEAR = ["fan_eff_mod", "HPT_eff_mod"]


@pytest.fixture
def raw():
    """Readings per split: units 1-2 (dev) and 3 (test), flights of 90 to 200 seconds."""
    rng, splits = np.random.default_rng(0), {}
    for split, units in {"dev": [1, 2], "test": [3]}.items():
        rows = []
        for unit in units:
            for cycle in range(1, 5 + unit):
                n = int(rng.integers(90, 201))
                d = pd.DataFrame(rng.normal(size=(n, 7)), columns=[*ncmapss.CONDITIONS, *SENSORS])
                wear = {"fan_eff_mod": 0.0, "HPT_eff_mod": -0.01 * cycle}
                rows.append(d.assign(**wear, unit=unit, cycle=cycle, Fc=1, hs=int(cycle < 3), rul=4 + unit - cycle))
        splits[split] = pd.concat(rows, ignore_index=True)
    return splits


@pytest.fixture
def file(raw, tmp_path):
    path = tmp_path / "zip" / "N-CMAPSS_DS01-005.h5"
    path.parent.mkdir()
    groups = {"W": ncmapss.CONDITIONS, "X_s": SENSORS, "T": WEAR, "A": ["unit", "cycle", "Fc", "hs"], "Y": ["rul"]}
    with h5py.File(path, "w") as f:
        for g, cols in groups.items():
            f[f"{g}_var"] = np.array(cols, dtype="S20")
            for split, d in raw.items():
                f[f"{g}_{split}"] = d[cols].to_numpy(float)
    return path


@pytest.mark.parametrize("block", [77, 10_000])  # flights cut between blocks, and all in one block
def test_sql_summary_equals_pandas(file, raw, block):
    tables = ncmapss.summarise(file, block=block)
    cols = [*ncmapss.CONDITIONS, *SENSORS]
    for split, d in raw.items():
        flights = tables["flights"]
        flights = flights[flights["split"] == split].set_index(["unit", "cycle"])
        by_flight = d.groupby(["unit", "cycle"])
        np.testing.assert_allclose(flights[cols], by_flight[cols].mean(), atol=1e-6)
        np.testing.assert_array_equal(flights["seconds"], by_flight.size())
        np.testing.assert_array_equal(flights["rul"], by_flight["rul"].first())
        minute = (by_flight.cumcount() // 60).rename("minute")
        by_minute = d.groupby(["unit", "cycle", minute])[cols].mean()
        minutes = tables["minutes"]
        minutes = minutes[minutes["split"] == split].set_index(["unit", "cycle", "minute"])
        np.testing.assert_allclose(minutes[cols], by_minute, atol=1e-6)


def test_wear_stays_out_of_the_tables_for_training(file, tmp_path):
    tables = ncmapss.summarise(file)
    ncmapss.save(tables, tmp_path / "out", "DS01")
    for table in ("flights", "minutes"):
        for part in ncmapss.load(tmp_path / "out", "DS01", table):
            assert not set(WEAR) & set(part.columns)
            assert {"unit", "cycle", "rul", *ncmapss.CONDITIONS, *SENSORS} <= set(part.columns)
    with pytest.raises(ValueError, match="only for evaluation"):
        ncmapss.load(tmp_path / "out", "DS01", "wear")
    assert set(WEAR) <= set(ncmapss.load_wear(tmp_path / "out", "DS01").columns)


def test_engines_of_several_subsets_keep_their_name(file, tmp_path):
    tables = ncmapss.summarise(file)
    for subset in ("DS01", "DS04"):
        ncmapss.save(tables, tmp_path / "out", subset)
    train, test = ncmapss.load_several(tmp_path / "out", ["DS01", "DS04"])
    assert sorted(train["unit"].unique()) == ["DS01-01", "DS01-02", "DS04-01", "DS04-02"]
    assert sorted(test["unit"].unique()) == ["DS01-03", "DS04-03"]


def test_facts(file):
    facts = ncmapss.check(ncmapss.summarise(file))
    assert facts["units"] == {"dev": [1, 2], "test": [3]}
    assert facts["life"] == [5, 7]
    assert facts["worn"] == ["HPT_eff_mod"]


def test_missing_flight_is_detected(file):
    tables = ncmapss.summarise(file)
    tables["flights"] = tables["flights"].query("not (unit == 2 and cycle == 3)")
    with pytest.raises(ncmapss.DamagedFileError, match="missing flights"):
        ncmapss.check(tables)


def test_incomplete_download_is_refused(file):
    file.write_bytes(file.read_bytes()[: file.stat().st_size // 2])
    with pytest.raises(ncmapss.DamagedFileError):
        ncmapss.summarise(file)


def test_find_looks_in_subfolders(file, tmp_path):
    assert ncmapss.find(tmp_path, "DS01") == file
    with pytest.raises(FileNotFoundError, match="DS04"):
        ncmapss.find(tmp_path, "DS04")
