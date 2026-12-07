# -*- coding: utf-8 -*-
"""洪水模拟精度指标计算。"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .constants import DT_H, F_BASIN


def _validated_arrays(q_obs: Any, q_sim: Any) -> tuple[np.ndarray, np.ndarray]:
    """将输入转换为一维、等长且有限的浮点数组。"""
    observed = np.asarray(q_obs, dtype=float).reshape(-1)
    simulated = np.asarray(q_sim, dtype=float).reshape(-1)
    if observed.size == 0:
        raise ValueError("流量序列不能为空")
    if observed.shape != simulated.shape:
        raise ValueError(
            f"实测与模拟流量长度不一致: {observed.size} != {simulated.size}"
        )
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(simulated)):
        raise ValueError("实测与模拟流量必须全部为有限数值")
    return observed, simulated


def dc_coefficient(Q_obs: Any, Q_sim: Any) -> float:
    """计算确定性系数（Nash-Sutcliffe efficiency，DC/NSE）。"""
    observed, simulated = _validated_arrays(Q_obs, Q_sim)
    denominator = float(np.sum((observed - observed.mean()) ** 2))
    if denominator <= 0.0:
        return float("nan")
    numerator = float(np.sum((observed - simulated) ** 2))
    return float(1.0 - numerator / denominator)


def rmse(Q_obs: Any, Q_sim: Any) -> float:
    """计算均方根误差，单位与输入流量一致。"""
    observed, simulated = _validated_arrays(Q_obs, Q_sim)
    return float(np.sqrt(np.mean((observed - simulated) ** 2)))


def precision_grade(dc: float) -> str:
    """按 PRD 采用的 SL 250—2000 思路给出 DC 精度等级。"""
    if not np.isfinite(dc):
        return "需重新率定"
    if dc >= 0.90:
        return "甲级"
    if dc >= 0.70:
        return "乙级"
    if dc >= 0.50:
        return "丙级"
    return "需重新率定"


def _relative_error_pct(simulated: float, observed: float) -> float:
    if observed == 0.0:
        return float("nan") if simulated != 0.0 else 0.0
    return float((simulated - observed) / observed * 100.0)


def evaluate_event(event: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """评定单场洪水。

    峰现索引从 0 开始，时段序号从 1 开始；峰现误差为“模拟减实测”，
    正值表示模拟滞后，负值表示模拟提前。累计总量按 6 h 时段积分，
    同时给出总水量（m³）和流域平均径流深（mm）。
    """
    if "Q_obs" not in event or "Q" not in result:
        raise KeyError("event 必须含 Q_obs，result 必须含 Q")
    observed, simulated = _validated_arrays(event["Q_obs"], result["Q"])

    obs_peak_index = int(np.argmax(observed))
    sim_peak_index = int(np.argmax(simulated))
    obs_peak = float(observed[obs_peak_index])
    sim_peak = float(simulated[sim_peak_index])

    # m³/s × s；径流深 = 水量 / 流域面积，并换算为 mm。
    interval_seconds = float(DT_H) * 3600.0
    basin_area_m2 = float(F_BASIN) * 1.0e6
    obs_volume = float(np.sum(observed) * interval_seconds)
    sim_volume = float(np.sum(simulated) * interval_seconds)
    obs_depth = obs_volume / basin_area_m2 * 1000.0
    sim_depth = sim_volume / basin_area_m2 * 1000.0

    dc = dc_coefficient(observed, simulated)
    metrics: dict[str, Any] = {
        "event_id": str(event.get("event_id", "unknown")),
        "n_periods": int(observed.size),
        "DC": dc,
        "RMSE": rmse(observed, simulated),
        "precision_grade": precision_grade(dc),
        "Q_obs_peak": obs_peak,
        "Q_sim_peak": sim_peak,
        "peak_relative_error_pct": _relative_error_pct(sim_peak, obs_peak),
        "obs_peak_index_0based": obs_peak_index,
        "sim_peak_index_0based": sim_peak_index,
        "obs_peak_period_1based": obs_peak_index + 1,
        "sim_peak_period_1based": sim_peak_index + 1,
        "peak_time_error_periods": sim_peak_index - obs_peak_index,
        "peak_time_abs_error_periods": abs(sim_peak_index - obs_peak_index),
        "Q_obs_cumulative": float(np.sum(observed)),
        "Q_sim_cumulative": float(np.sum(simulated)),
        "obs_total_volume_m3": obs_volume,
        "sim_total_volume_m3": sim_volume,
        "obs_runoff_depth_mm": obs_depth,
        "sim_runoff_depth_mm": sim_depth,
        "total_relative_error_pct": _relative_error_pct(sim_volume, obs_volume),
    }

    time = event.get("time")
    if time is not None and len(time) == observed.size:
        metrics["obs_peak_time"] = str(time[obs_peak_index])
        metrics["sim_peak_time"] = str(time[sim_peak_index])
    return metrics
