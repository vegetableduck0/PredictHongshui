"""共享测试配置与项目内数据读取辅助。"""

from pathlib import Path
import sys

import matplotlib
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
matplotlib.use("Agg", force=True)


@pytest.fixture
def initial_params():
    frame = pd.read_csv(PROJECT_ROOT / "config" / "params_initial.csv", encoding="utf-8-sig")
    return dict(zip(frame["参数"], frame["参数值"].astype(float)))


@pytest.fixture
def read_event():
    """仅使用仓库相对路径读取正常场次，作为模型集成测试输入。"""
    def _read(event_id):
        frame = pd.read_csv(PROJECT_ROOT / "data" / "events" / f"{event_id}.csv", encoding="utf-8-sig")
        index = pd.read_csv(PROJECT_ROOT / "data" / "events_index.csv", encoding="utf-8-sig")
        metadata = index.loc[index["场次编号"] == event_id].iloc[0]
        state0 = {
            "WU": float(metadata["初始WU(mm)"]),
            "WL": float(metadata["初始WL(mm)"]),
            "WD": float(metadata["初始WD(mm)"]),
            "S": float(metadata["初始S(mm)"]),
            "QS": float(metadata["初始QS(m³/s)"]),
            "QI": float(metadata["初始QI(m³/s)"]),
            "QG": float(metadata["初始QG(m³/s)"]),
        }
        return {
            "event_id": event_id,
            "time": pd.to_datetime(frame["时间"]),
            "P": frame["面雨量P(mm)"].to_numpy(float),
            "EM": frame["蒸发皿EM(mm)"].to_numpy(float),
            "Q_obs": frame["实测流量Q(m3/s)"].to_numpy(float),
            "state0": state0,
            "frame": frame,
        }
    return _read
