from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.constants import DT_H, PARAM_NAMES
from src.data_loader import (
    RAIN_COLUMNS,
    compute_areal_rainfall,
    load_event,
    load_parameter_bounds,
    load_params,
)


WEIGHTS = np.array([0.22, 0.18, 0.15, 0.17, 0.13, 0.15])


@pytest.mark.parametrize("event_id", ["event1", "event2", "event3", "event4"])
def test_thiessen_areal_rainfall_recalculation(event_id):
    event = load_event(event_id)
    raw = pd.read_csv(
        Path(__file__).resolve().parents[1] / "data" / "events" / f"{event_id}.csv",
        encoding="utf-8-sig",
    )
    weighted = raw.loc[:, list(RAIN_COLUMNS)].to_numpy(float) @ WEIGHTS
    given = raw["面雨量P(mm)"].to_numpy(float)

    # 数据文件的面雨量按一位小数发布，先验证原始加权值只差发布舍入量，
    # 再按同一精度复算，避免把 0.1 mm 的数据舍入误当作浮点误差。
    assert WEIGHTS.sum() == pytest.approx(1.0)
    assert np.max(np.abs(weighted - given)) <= 0.05 + 1e-12
    assert compute_areal_rainfall(raw) == pytest.approx(np.round(weighted, 1), abs=1e-12)
    assert event["P"] == pytest.approx(given, abs=1e-12)


@pytest.mark.parametrize("event_id", ["event1", "event2", "event3", "event4"])
def test_loaded_event_inputs_are_aligned(event_id):
    event = load_event(event_id)

    assert set(event) == {"event_id", "time", "P", "EM", "Q_obs", "state0", "metadata", "issues"}
    assert event["event_id"] == event_id
    assert isinstance(event["time"], pd.DatetimeIndex)
    assert event["issues"] == []
    assert len(event["time"]) == len(event["P"]) == len(event["EM"]) == len(event["Q_obs"]) == 40
    assert np.all(event["time"][1:] - event["time"][:-1] == pd.Timedelta(hours=DT_H))
    assert np.array_equal(event["time"], pd.date_range(event["time"][0], periods=40, freq=f"{DT_H}h"))
    assert set(event["state0"]) == {"WU", "WL", "WD", "S", "QS", "QI", "QG"}


def test_parameters_and_bounds_come_from_config():
    params = load_params()
    bounds = load_parameter_bounds()

    assert set(params) == set(bounds) == set(PARAM_NAMES)
    assert params["K"] == pytest.approx(0.75)
    assert bounds["K"] == (0.7, 1.1)
    for name in PARAM_NAMES:
        lower, upper = bounds[name]
        assert lower <= params[name] <= upper
