"""Check that the healthy state of N-CMAPSS does not depend on the flight conditions.

    python scripts/evaluate_healthy_state.py --data data/N-CMAPSS

It needs the tables of scripts/summarise_ncmapss.py. The healthy state is learnt from the first
flights of the TRAINING engines of the four subsets with a single failure. Then it is applied to
engines it has not seen: the test engines of those subsets, and those of three subsets whose
failures are combinations or a different module. The wear and health labels of the files are not used.

Writes reference_results/healthy_state_sensors.csv and healthy_state_signatures.csv, and
figures/ncmapss_healthy_state.png.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_rul.config import BLUE, GREY  # noqa: E402
from rul_adapters.ncmapss import CONDITIONS, HEALTHY_CYCLES, SENSORS, load_several  # noqa: E402
from rul_core.healthy import ContinuousCalibration  # noqa: E402

SINGLE = {"DS01": "HP turbine", "DS04": "fan", "DS05": "HP compressor", "DS07": "LP turbine"}
OTHERS = {"DS02": "both turbines", "DS03": "both turbines", "DS06": "both compressors"}
LAST = 5  # flights before the failure that define its signature
OPPOSITE = 3  # healthy standard deviations
SHOWN = "T50"  # exhaust temperature: the sensor of the two curves


def explained(values: np.ndarray, conditions: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Share of the changes between flights of an engine that its conditions predict (R^2).

    Linear model, always scored on an engine left out, so it can be slightly negative."""

    def centred(a):
        return pd.DataFrame(a).groupby(unit).transform(lambda v: v - v.mean()).to_numpy()

    X, Y = centred(conditions), centred(values)
    X, pred = X / X.std(0), np.empty_like(Y)
    for u in np.unique(unit):
        out = unit == u
        pred[out] = X[out] @ np.linalg.lstsq(X[~out], Y[~out], rcond=None)[0]
    return 1 - ((Y - pred) ** 2).sum(0) / (Y**2).sum(0)


def evaluate(healthy: ContinuousCalibration, folder: Path, subsets) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(per sensor, signatures, flights) for the test engines of some subsets."""
    _, test = load_several(folder, list(subsets))
    mean = test.groupby(["unit", "cycle"], sort=False)[[*CONDITIONS, *SENSORS, "rul"]].mean().reset_index()
    residual = healthy.residual(test)
    early = (mean["cycle"] <= HEALTHY_CYCLES).to_numpy()
    unit, c = mean["unit"].to_numpy()[early], mean.loc[early, CONDITIONS].to_numpy()
    raw = mean.loc[early, SENSORS].to_numpy()
    sensors = pd.DataFrame(
        {
            "sensor": SENSORS,
            "std_raw": raw.std(0),
            "std_residual": residual[early].std(0),
            "explained_by_conditions_raw": explained(raw, c, unit),
            "explained_by_conditions_residual": explained(residual[early], c, unit),
            "rms_z": np.sqrt(((residual[early] / healthy.std) ** 2).mean(0)),
        }
    )
    end = (mean["rul"] < LAST).to_numpy()
    z = pd.DataFrame(residual / healthy.std, columns=SENSORS)
    signatures = z[end].groupby(mean["unit"][end]).mean().reset_index()  # one per engine
    flights = mean[["unit", "cycle", SHOWN]].assign(residual=residual[:, SENSORS.index(SHOWN)])
    return sensors, signatures, flights


def figure(flights: pd.DataFrame, signatures: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(10, 6.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    for ax, column, title in zip(
        top.subplots(1, 2),
        (SHOWN, "residual"),
        (
            f"Measured {SHOWN}, mean of each flight (°R)",
            f"{SHOWN} minus its healthy value for the same conditions (°R)",
        ),
        strict=True,
    ):
        for _, engine in flights.groupby("unit"):
            ax.plot(engine["cycle"], engine[column], color=BLUE, lw=1, alpha=0.55)
        ax.axvspan(1, HEALTHY_CYCLES, color=GREY, alpha=0.15, lw=0)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("Flight")
        ax.margins(x=0)
    ax.text(HEALTHY_CYCLES + 1, ax.get_ylim()[1] * 0.93, "grey: flights taken as healthy", color="#555", fontsize=8)

    ax = bottom.subplots()
    by_subset = signatures.groupby(signatures["unit"].str[:4])[SENSORS]
    table = by_subset.mean().loc[[*SINGLE, *OTHERS]]
    opposite = ((by_subset.max() > OPPOSITE) & (by_subset.min() < -OPPOSITE)).loc[table.index]
    colour = table.div(table.abs().max(axis=1), axis=0).mask(opposite, 0)
    ax.imshow(colour, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i, row in enumerate(table.to_numpy()):
        for j, value in enumerate(row):
            white = abs(colour.iat[i, j]) > 0.6
            text = "±" if opposite.iat[i, j] else "0" if abs(value) < 0.5 else f"{value:+.0f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if white else "#333")
    ax.grid(False)
    ax.axhline(len(SINGLE) - 0.5, color="white", lw=5)
    ax.set_xticks(range(len(SENSORS)), SENSORS)
    ax.set_yticks(range(len(table)), [f"{k}: {v}" for k, v in {**SINGLE, **OTHERS}.items()])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(
        f"Mean change in the last {LAST} flights, in healthy standard deviations. Colour: relative to the largest "
        "of each row.\n±: engines of the same subset that move in opposite directions. The healthy state was learnt "
        "without the last three subsets.",
        loc="left", fontsize=9.5,
    )  # fmt: skip
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "N-CMAPSS")
    ap.add_argument("--out", type=Path, default=ROOT / "reference_results")
    ap.add_argument("--figures", type=Path, default=ROOT / "figures")
    a = ap.parse_args()

    train, _ = load_several(a.data, list(SINGLE))
    healthy = ContinuousCalibration.fit(train, CONDITIONS, SENSORS, HEALTHY_CYCLES)
    errors = ", ".join(f"{d + 1}: {e:.2%}" for d, e in enumerate(healthy.cv_error))
    print(f"Error on training engines left out, by degree: {errors}. Chosen degree: {healthy.degree}")

    results = {
        "single failures": evaluate(healthy, a.data, SINGLE),
        "other failures": evaluate(healthy, a.data, OTHERS),
    }
    sensors = pd.concat([r[0].assign(test_engines=k) for k, r in results.items()])
    signatures = pd.concat([r[1] for r in results.values()])
    a.out.mkdir(parents=True, exist_ok=True)
    sensors.round(5).to_csv(a.out / "healthy_state_sensors.csv", index=False)
    signatures.round(2).to_csv(a.out / "healthy_state_signatures.csv", index=False)
    figure(results["single failures"][2], signatures, a.figures / "ncmapss_healthy_state.png")
    print(sensors.round(4).to_string(index=False), "\n", signatures.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
