# -*- coding: utf-8 -*-
"""基于既定参数集的单参数 ±10% 敏感性分析（不参与调参）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .calibration import (
    PARAM_NAMES,
    evaluate_parameter_set,
    normalize_bounds,
    validate_parameters,
)


def sensitivity_analysis(
    events: Sequence[Mapping[str, Any]],
    base_params: Mapping[str, Any],
    bounds: Any,
    perturbation: float = 0.10,
) -> pd.DataFrame:
    """逐个扰动 16 个参数并返回排序后的宽表。

    每次仅改变一个参数，负向、正向扰动分别按参考边界截断。每个方向
    均给出各场基准/扰动 DC、RMSE 及其差值。敏感性分数定义为该参数
    两个方向、所有传入场次的 ``abs(扰动DC-基准DC)`` 平均值，避免正负
    方向或不同场次相互抵消；所有变化均为“扰动减基准”。
    """
    if not events:
        raise ValueError("敏感性分析场次不能为空")
    if not np.isfinite(perturbation) or perturbation <= 0.0:
        raise ValueError("扰动比例必须是有限正数")
    event_ids = [str(event.get("event_id", "")) for event in events]
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("敏感性分析场次不能重复")

    normalized_bounds = normalize_bounds(bounds)
    baseline_params = validate_parameters(base_params, normalized_bounds)
    baseline_metrics, _ = evaluate_parameter_set(events, baseline_params)

    rows: list[dict[str, Any]] = []
    absolute_dc_changes: dict[str, list[float]] = {name: [] for name in PARAM_NAMES}
    absolute_rmse_changes: dict[str, list[float]] = {name: [] for name in PARAM_NAMES}

    for name in PARAM_NAMES:
        base_value = baseline_params[name]
        lower, upper = normalized_bounds[name]
        for sign in (-1, 1):
            requested = base_value * (1.0 + sign * perturbation)
            disturbed_value = float(np.clip(requested, lower, upper))
            disturbed_params = dict(baseline_params)
            disturbed_params[name] = disturbed_value
            was_truncated = not np.isclose(
                requested, disturbed_value, rtol=0.0, atol=1.0e-12
            )

            if disturbed_value == base_value:
                disturbed_metrics = baseline_metrics
            else:
                disturbed_metrics, _ = evaluate_parameter_set(events, disturbed_params)

            baseline_dc = float(np.mean([
                baseline_metrics[event_id]["DC"] for event_id in event_ids
            ]))
            baseline_rmse = float(np.mean([
                baseline_metrics[event_id]["RMSE"] for event_id in event_ids
            ]))
            disturbed_dc = float(np.mean([
                disturbed_metrics[event_id]["DC"] for event_id in event_ids
            ]))
            disturbed_rmse = float(np.mean([
                disturbed_metrics[event_id]["RMSE"] for event_id in event_ids
            ]))
            row: dict[str, Any] = {
                "parameter": name,
                "direction": f"{sign * perturbation:+.0%}",
                "sign": sign,
                "requested_perturbation_pct": sign * perturbation * 100.0,
                "base_value": base_value,
                "requested_value": float(requested),
                "perturbed_value": disturbed_value,
                "actual_change_pct": (
                    (disturbed_value - base_value) / base_value * 100.0
                    if base_value != 0.0 else 0.0
                ),
                "lower_bound": lower,
                "upper_bound": upper,
                "boundary_truncated": was_truncated,
                "baseline_mean_DC": baseline_dc,
                "perturbed_mean_DC": disturbed_dc,
                "delta_mean_DC": disturbed_dc - baseline_dc,
                "delta_DC": disturbed_dc - baseline_dc,
                "baseline_mean_RMSE": baseline_rmse,
                "perturbed_mean_RMSE": disturbed_rmse,
                "delta_mean_RMSE": disturbed_rmse - baseline_rmse,
                "delta_RMSE": disturbed_rmse - baseline_rmse,
            }
            for event_id in event_ids:
                base_dc = float(baseline_metrics[event_id]["DC"])
                new_dc = float(disturbed_metrics[event_id]["DC"])
                base_rmse_value = float(baseline_metrics[event_id]["RMSE"])
                new_rmse = float(disturbed_metrics[event_id]["RMSE"])
                dc_change = new_dc - base_dc
                rmse_change = new_rmse - base_rmse_value
                row[f"{event_id}_baseline_DC"] = base_dc
                row[f"{event_id}_DC"] = new_dc
                row[f"{event_id}_delta_DC"] = dc_change
                row[f"{event_id}_baseline_RMSE"] = base_rmse_value
                row[f"{event_id}_RMSE"] = new_rmse
                row[f"{event_id}_delta_RMSE"] = rmse_change
                absolute_dc_changes[name].append(abs(dc_change))
                absolute_rmse_changes[name].append(abs(rmse_change))
            rows.append(row)

    for row in rows:
        name = row["parameter"]
        row["mean_abs_event_delta_DC"] = float(np.mean(absolute_dc_changes[name]))
        row["max_abs_event_delta_DC"] = float(np.max(absolute_dc_changes[name]))
        row["mean_abs_event_delta_RMSE"] = float(np.mean(absolute_rmse_changes[name]))
        # 明确的别名便于排序表和龙卷风图共用同一分数。
        row["sensitivity_score"] = row["mean_abs_event_delta_DC"]

    ordered_names = sorted(
        PARAM_NAMES,
        key=lambda name: (-float(np.mean(absolute_dc_changes[name])), name),
    )
    ranks = {name: rank for rank, name in enumerate(ordered_names, start=1)}
    for row in rows:
        row["rank"] = ranks[row["parameter"]]

    result = pd.DataFrame(rows).sort_values(
        ["rank", "sign"], ascending=[True, True], kind="stable"
    )
    leading = [
        "rank", "parameter", "direction", "sign", "base_value",
        "requested_value", "perturbed_value", "actual_change_pct",
        "lower_bound", "upper_bound", "boundary_truncated",
        "sensitivity_score", "mean_abs_event_delta_DC",
        "max_abs_event_delta_DC", "mean_abs_event_delta_RMSE",
        "baseline_mean_DC", "perturbed_mean_DC", "delta_mean_DC",
        "baseline_mean_RMSE", "perturbed_mean_RMSE", "delta_mean_RMSE",
    ]
    remaining = [column for column in result.columns if column not in leading]
    return result.loc[:, leading + remaining].reset_index(drop=True)


__all__ = ["sensitivity_analysis"]
