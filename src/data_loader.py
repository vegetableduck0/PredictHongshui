# -*- coding: utf-8 -*-
"""模型参数、流域配置与洪水场次数据加载。"""

from collections.abc import Mapping
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .constants import DT_H, PARAM_NAMES
from .data_validator import load_event as _validate_event

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"
_DEFAULT_CONFIG_DIR = _PROJECT_ROOT / "config"

STATION_NAMES = ("青岭", "石林", "溪口", "龙潭", "白沙", "梅溪")
RAIN_COLUMNS = tuple(f"P_{name}(mm)" for name in STATION_NAMES)
AREAL_RAINFALL_COLUMN = "面雨量P(mm)"
EM_COLUMN = "蒸发皿EM(mm)"
Q_OBS_COLUMN = "实测流量Q(m3/s)"
AREAL_TOLERANCE = 1e-8

_STATE_INDEX_COLUMNS = {
    "WU": "初始WU(mm)",
    "WL": "初始WL(mm)",
    "WD": "初始WD(mm)",
    "S": "初始S(mm)",
    "QS": "初始QS(m³/s)",
    "QI": "初始QI(m³/s)",
    "QG": "初始QG(m³/s)",
}
_INDEX_REQUIRED_COLUMNS = [
    "场次编号", "用途", "起始时间", "结束时间", "时段数",
    "面雨量合计(mm)", "实测洪峰(m³/s)", "洪峰时段序号",
    *_STATE_INDEX_COLUMNS.values(),
]
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE_PATTERN = re.compile(
    rf"^\s*({_NUMBER})\s*(?:~|～|至|-)\s*({_NUMBER})\s*$"
)


def load_parameter_table(path=None) -> pd.DataFrame:
    """读取参数 CSV，默认返回项目 config 下的初始参数表。"""
    table_path = Path(path) if path is not None else _DEFAULT_CONFIG_DIR / "params_initial.csv"
    return pd.read_csv(table_path, encoding="utf-8-sig")


def load_params(path=None) -> dict:
    """读取 16 个模型参数及其数值，返回参数名到浮点值的字典。"""
    table = load_parameter_table(path)
    missing_cols = [col for col in ("参数", "参数值") if col not in table.columns]
    if missing_cols:
        raise ValueError(f"参数文件缺少必需的数据列: {missing_cols}")
    prm = {}
    for row in table.to_dict("records"):
        name = str(row["参数"]).strip()
        if name in PARAM_NAMES:
            prm[name] = float(row["参数值"])
    missing = [name for name in PARAM_NAMES if name not in prm]
    if missing:
        raise ValueError(f"参数文件缺少参数: {missing}")
    return prm


def load_parameter_bounds(path=None) -> dict[str, tuple[float, float]]:
    """解析参数表参考范围，返回各参数的浮点上下限。"""
    table = load_parameter_table(path)
    missing_cols = [col for col in ("参数", "参考范围") if col not in table.columns]
    if missing_cols:
        raise ValueError(f"参数文件缺少必需的数据列: {missing_cols}")
    bounds = {}
    for row in table.to_dict("records"):
        name = str(row["参数"]).strip()
        if name not in PARAM_NAMES:
            continue
        range_text = str(row["参考范围"])
        match = _RANGE_PATTERN.fullmatch(range_text)
        if match is None:
            raise ValueError(f"参数 {name} 的参考范围无法解析: {range_text!r}")
        lower, upper = float(match.group(1)), float(match.group(2))
        if lower > upper:
            raise ValueError(f"参数 {name} 的参考范围下限大于上限: {range_text!r}")
        bounds[name] = (lower, upper)
    missing = [name for name in PARAM_NAMES if name not in bounds]
    if missing:
        raise ValueError(f"参数文件缺少参数: {missing}")
    return bounds


def load_basin_info(path=None) -> dict:
    """读取流域信息表，返回“项目”到原始“取值”的字典。"""
    info_path = Path(path) if path is not None else _DEFAULT_CONFIG_DIR / "basin_info.csv"
    table = pd.read_csv(info_path, encoding="utf-8-sig", dtype=str)
    missing = [col for col in ("项目", "取值") if col not in table.columns]
    if missing:
        raise ValueError(f"流域信息文件缺少必需的数据列: {missing}")
    return {
        str(row["项目"]).strip(): row["取值"]
        for row in table.to_dict("records")
    }


def _default_weights() -> dict[str, float]:
    info = load_basin_info()
    text = str(info.get("泰森权重", ""))
    weights = {}
    for name in STATION_NAMES:
        match = re.search(rf"{re.escape(name)}\s*[:：]?\s*({_NUMBER})", text)
        if match is None:
            raise ValueError(f"流域信息的泰森权重缺少雨量站: {name}")
        weights[name] = float(match.group(1))
    return weights


def compute_areal_rainfall(df, weights=None) -> np.ndarray:
    """按六站泰森权重复算面雨量，并按数据文件口径保留一位小数。"""
    missing = [col for col in RAIN_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"场次数据缺少雨量站数据列: {missing}")
    if weights is None:
        weights = _default_weights()
    if isinstance(weights, Mapping):
        try:
            weight_values = np.asarray(
                [weights[name] for name in STATION_NAMES], dtype=float
            )
        except KeyError as exc:
            raise ValueError(f"泰森权重缺少雨量站: {exc.args[0]}") from exc
    else:
        weight_values = np.asarray(weights, dtype=float)
    if weight_values.shape != (len(STATION_NAMES),):
        raise ValueError("泰森权重必须包含青岭、石林、溪口、龙潭、白沙、梅溪六项")
    station_rain = df.loc[:, list(RAIN_COLUMNS)].to_numpy(dtype=float)
    return np.round(station_rain @ weight_values, 1)


def _read_event_index(data_dir: Path) -> pd.DataFrame:
    index_path = data_dir / "events_index.csv"
    table = pd.read_csv(index_path, encoding="utf-8-sig")
    missing = [col for col in _INDEX_REQUIRED_COLUMNS if col not in table.columns]
    if missing:
        raise ValueError(f"场次索引缺少必需字段: {missing}")
    return table


def load_event(event_id, data_dir=None, strict=True) -> dict:
    """加载指定场次，复算面雨量并返回时间、模型输入、实测流量、初态及元信息。"""
    event_id = str(event_id)
    root = Path(data_dir) if data_dir is not None else _DEFAULT_DATA_DIR
    index_table = _read_event_index(root)
    selected = index_table.loc[index_table["场次编号"].astype(str) == event_id]
    if selected.empty:
        raise ValueError(f"场次索引中未找到场次: {event_id}")
    metadata = selected.iloc[0].to_dict()

    event_path = root / "events" / f"{event_id}.csv"
    df, issues = _validate_event(event_path, strict=strict)
    P = compute_areal_rainfall(df)
    EM = df[EM_COLUMN].to_numpy(dtype=float)
    Q_obs = df[Q_OBS_COLUMN].to_numpy(dtype=float)
    time = pd.DatetimeIndex(pd.to_datetime(df["时间"]))

    if not (len(P) == len(EM) == len(Q_obs) == len(time)):
        raise ValueError("P、EM、Q_obs 与时间索引长度不一致")

    given_P = df[AREAL_RAINFALL_COLUMN].to_numpy(dtype=float)
    deviation = np.abs(P - given_P)
    if np.any(deviation > AREAL_TOLERANCE):
        row_index = int(np.nanargmax(deviation))
        raise ValueError(
            "面雨量复算校验失败："
            f"第 {row_index + 2} 行（{time[row_index]}）绝对偏差 "
            f"{deviation[row_index]:.12g} mm，超过容差 {AREAL_TOLERANCE:g} mm"
        )

    expected_delta = pd.Timedelta(hours=DT_H)
    bad_time = np.asarray((time[1:] - time[:-1]) != expected_delta)
    if bad_time.any() and strict:
        bad_index = int(np.flatnonzero(bad_time)[0]) + 1
        raise ValueError(f"时间索引未按 {DT_H:g} 小时间隔对齐，首个异常时刻: {time[bad_index]}")

    expected_n = int(metadata["时段数"])
    if len(time) != expected_n:
        raise ValueError(f"场次 {event_id} 实际为 {len(time)} 个时段，索引记录为 {expected_n} 个")

    state0 = {
        state: float(metadata[column])
        for state, column in _STATE_INDEX_COLUMNS.items()
    }
    return {
        "event_id": event_id,
        "time": time,
        "P": P,
        "EM": EM,
        "Q_obs": Q_obs,
        "state0": state0,
        "metadata": metadata,
        "issues": issues,
    }


__all__ = [
    "load_params",
    "load_parameter_table",
    "load_parameter_bounds",
    "load_basin_info",
    "compute_areal_rainfall",
    "load_event",
]
