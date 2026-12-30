"""Unit tests of the serving logic, on the example engines (no dataset download needed)."""

import numpy as np
import pytest
from conftest import example_history

from rul_service.predictor import InvalidHistoryError


@pytest.mark.parametrize("engine", [1, 3, 31])
def test_matches_thesis_evaluation(predictor, thesis_predictions, engine):
    """Serving one engine gives exactly the RUL of the thesis batch evaluation."""
    r = predictor.predict(example_history(engine))
    assert r.rul == pytest.approx(thesis_predictions.loc[engine, "rul_pred"], abs=1e-9)


def test_output_ranges(predictor):
    r = predictor.predict(example_history(31))
    assert 0 <= r.rul <= 125
    assert r.last_cycle == 196
    assert len(r.trajectory) == 196
    assert r.trajectory["rul"].between(0, 125).all()


def test_degraded_engine_fires_alarm_and_healthy_does_not(predictor):
    """Engine 31 is 8 cycles from failure; engine 1 has 112 cycles left."""
    degraded, healthy = predictor.predict(example_history(31)), predictor.predict(example_history(1))
    assert degraded.alarm and degraded.alarm_cycle is not None
    assert not healthy.alarm and healthy.alarm_cycle is None
    assert degraded.health_indicator > healthy.health_indicator
    assert degraded.rul < healthy.rul


def test_causal(predictor):
    """The prediction at cycle t uses only cycles <= t: truncating the history at t gives the
    same value as the full trajectory at t. This is what makes the model usable online."""
    h = example_history(31)
    full = predictor.predict(h).trajectory.set_index("cycle")
    for t in (10, 50, 120, 180):
        assert predictor.predict(h[h.cycle <= t]).rul == pytest.approx(full.loc[t, "rul"], abs=1e-9)


def test_order_and_extra_columns_do_not_matter(predictor):
    h = example_history(3)
    shuffled = h.sample(frac=1, random_state=0).assign(comment="ignored")
    assert predictor.predict(shuffled).rul == predictor.predict(h).rul


def test_deterministic(predictor):
    h = example_history(3)
    assert predictor.predict(h).rul == predictor.predict(h).rul


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda h: h.drop(columns="s2"), "Missing columns"),
        (lambda h: h.head(9), "At least 10 cycles"),
        (lambda h: h[h.cycle != 5], "consecutive"),
        (lambda h: h[h.cycle > 1], "start at 1"),
        (lambda h: h.assign(s3=np.where(h.cycle == 4, np.nan, h.s3)), "Missing values"),
        (lambda h: h.assign(op3=60.0), "do not match any regime"),
    ],
)
def test_invalid_histories_are_rejected(predictor, mutate, message):
    with pytest.raises(InvalidHistoryError, match=message):
        predictor.predict(mutate(example_history(3)))
