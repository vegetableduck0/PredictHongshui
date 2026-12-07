"""率定产物存在时启用的四场精度回归。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_event, load_params
from src.evaluation import evaluate_event
from src.model import simulate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATED_PATH = PROJECT_ROOT / "config" / "params_calibrated.csv"
EVENT_IDS = ("event1", "event2", "event3", "event4")

pytestmark = pytest.mark.skipif(
    not CALIBRATED_PATH.is_file(),
    reason="config/params_calibrated.csv 尚未生成；请先运行 scripts/run_calibration.py，再启用四场回归基线",
)


@pytest.fixture(scope="module")
def current_metrics():
    # 先固定率定参数，再加载四场数据；event4 不参与任何参数选择。
    params = load_params(CALIBRATED_PATH)
    metrics = {}
    for event_id in EVENT_IDS:
        event = load_event(event_id, data_dir=PROJECT_ROOT / "data", strict=True)
        result = simulate(event["P"], event["EM"], params, event["state0"])
        metrics[event_id] = evaluate_event(event, result)
    return metrics


def test_four_event_metrics_are_finite_and_event4_meets_dc_threshold(current_metrics):
    assert set(current_metrics) == set(EVENT_IDS)
    for event_id, metrics in current_metrics.items():
        assert np.isfinite(metrics["DC"]), f"{event_id} DC 非有限值"
        assert np.isfinite(metrics["RMSE"]) and metrics["RMSE"] >= 0.0
        assert metrics["n_periods"] == 40
    assert current_metrics["event4"]["DC"] >= 0.85


def test_metrics_reproduce_recorded_four_event_baseline(current_metrics):
    baseline_specs = (
        (PROJECT_ROOT / "outputs" / "metrics" / "calibration_metrics.csv", EVENT_IDS[:3]),
        (PROJECT_ROOT / "outputs" / "metrics" / "validation_metrics.csv", EVENT_IDS[3:]),
    )
    for path, expected_ids in baseline_specs:
        if not path.is_file():
            pytest.fail(
                f"率定参数已存在，但回归基线 {path.relative_to(PROJECT_ROOT)} 缺失；"
                "请依次运行 scripts/run_calibration.py 和 scripts/run_validation.py"
            )
        recorded = pd.read_csv(path, encoding="utf-8-sig").set_index("event_id")
        assert set(recorded.index) == set(expected_ids)
        for event_id in expected_ids:
            current = current_metrics[event_id]
            baseline = recorded.loc[event_id]
            # run_calibration 的基线由内存参数计算，而参数 CSV 以 %.12g 落盘；
            # 1e-6 仅容纳该序列化舍入，远低于下方 0.01 的 DC 退化门禁。
            assert current["DC"] == pytest.approx(float(baseline["DC"]), abs=1e-6)
            assert current["RMSE"] == pytest.approx(float(baseline["RMSE"]), abs=1e-6)
            assert current["DC"] >= float(baseline["DC"]) - 0.01, (
                f"{event_id} DC 相对基线下降超过 0.01"
            )
