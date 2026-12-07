# -*- coding: utf-8 -*-
"""仅使用率定场、以平均 DC 为目标的可复现分阶段参数率定。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from .evaluation import dc_coefficient, evaluate_event, rmse
from .model import simulate

PARAM_NAMES = (
    "K", "WUM", "WLM", "WDM", "C", "B", "IM",
    "SM", "EX", "KI", "KG", "CS", "CI", "CG", "KE", "X",
)
PARAMETER_STAGES = (
    ("water", ("K", "WUM", "WLM", "WDM", "B", "IM", "C")),
    ("allocation", ("SM", "EX", "KI", "KG")),
    ("shape", ("CS", "CI", "CG", "KE", "X")),
)
CALIBRATION_EVENT_IDS = ("event1", "event2", "event3")
INVALID_OBJECTIVE = 1.0e6


def _parse_range(value: Any) -> tuple[float, float]:
    if isinstance(value, str):
        parts = value.replace("～", "~").replace("—", "~").split("~")
        if len(parts) == 2:
            return float(parts[0]), float(parts[1])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 2:
            return float(value[0]), float(value[1])
    raise ValueError(f"无法解析参数范围: {value!r}")


def normalize_bounds(bounds: Any) -> dict[str, tuple[float, float]]:
    """将字典或参数表形式的范围统一为 ``{参数: (下限, 上限)}``。"""
    normalized: dict[str, tuple[float, float]] = {}
    if isinstance(bounds, pd.DataFrame):
        if "参数" not in bounds.columns:
            raise ValueError("参数范围表缺少‘参数’列")
        for _, row in bounds.iterrows():
            name = str(row["参数"]).strip()
            if name not in PARAM_NAMES:
                continue
            if "参考下限" in row.index and "参考上限" in row.index:
                pair = (float(row["参考下限"]), float(row["参考上限"]))
            elif "下限" in row.index and "上限" in row.index:
                pair = (float(row["下限"]), float(row["上限"]))
            elif "参考范围" in row.index:
                pair = _parse_range(row["参考范围"])
            else:
                raise ValueError("参数范围表需含参考上下限或参考范围列")
            normalized[name] = pair
    elif isinstance(bounds, Mapping):
        for name in PARAM_NAMES:
            if name not in bounds:
                continue
            value = bounds[name]
            if isinstance(value, Mapping):
                if "参考范围" in value:
                    normalized[name] = _parse_range(value["参考范围"])
                    continue
                lower = next(
                    (value[k] for k in ("lower", "min", "下限", "参考下限") if k in value),
                    None,
                )
                upper = next(
                    (value[k] for k in ("upper", "max", "上限", "参考上限") if k in value),
                    None,
                )
                if lower is None or upper is None:
                    raise ValueError(f"参数 {name} 的范围缺少上下限")
                normalized[name] = (float(lower), float(upper))
            else:
                normalized[name] = _parse_range(value)
    elif isinstance(bounds, Sequence) and len(bounds) == len(PARAM_NAMES):
        normalized = {
            name: _parse_range(pair) for name, pair in zip(PARAM_NAMES, bounds)
        }
    else:
        raise TypeError("bounds 必须是参数范围字典、DataFrame 或 16 组上下限序列")

    missing = [name for name in PARAM_NAMES if name not in normalized]
    if missing:
        raise ValueError(f"参数范围缺少: {missing}")
    for name, (lower, upper) in normalized.items():
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError(f"参数 {name} 的范围无效: {(lower, upper)}")
    return {name: normalized[name] for name in PARAM_NAMES}


def validate_parameters(
    params: Mapping[str, Any], bounds: Any
) -> dict[str, float]:
    """校验 16 个参数及物理边界；越界时直接报错，不静默修改初值。"""
    normalized_bounds = normalize_bounds(bounds)
    missing = [name for name in PARAM_NAMES if name not in params]
    if missing:
        raise ValueError(f"参数集缺少: {missing}")
    validated: dict[str, float] = {}
    for name in PARAM_NAMES:
        value = float(params[name])
        lower, upper = normalized_bounds[name]
        if not np.isfinite(value):
            raise ValueError(f"参数 {name} 不是有限数值")
        if value < lower or value > upper:
            raise ValueError(
                f"参数 {name}={value} 超出参考范围 [{lower}, {upper}]"
            )
        validated[name] = value
    return validated


def evaluate_parameter_set(
    events: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, Mapping[str, Any]]]:
    """在传入场次上正向模拟并评定，不读取任何额外场次。"""
    metrics: dict[str, dict[str, Any]] = {}
    results: dict[str, Mapping[str, Any]] = {}
    for event in events:
        event_id = str(event["event_id"])
        result = simulate(event["P"], event["EM"], params, event["state0"])
        results[event_id] = result
        metrics[event_id] = evaluate_event(event, result)
    return metrics, results


def _parameter_distance(
    left: Mapping[str, float],
    right: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
) -> float:
    scaled = []
    for name in PARAM_NAMES:
        lower, upper = bounds[name]
        width = upper - lower
        if width > 0.0:
            scaled.append((left[name] - right[name]) / width)
    return float(np.linalg.norm(scaled) / np.sqrt(len(scaled)))


def _build_candidates(
    records: list[dict[str, Any]],
    bounds: Mapping[str, tuple[float, float]],
    tolerance: float,
    max_candidates: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    valid = [record for record in records if record["valid"]]
    if not valid:
        raise RuntimeError("率定没有得到有效模拟，请检查模型与输入数据")
    valid.sort(key=lambda row: (-row["mean_DC"], row["mean_RMSE"]))
    best = valid[0]

    unique: list[dict[str, Any]] = []
    for record in valid:
        distance = _parameter_distance(best["_params"], record["_params"], bounds)
        if distance > 1.0e-8:
            record = dict(record)
            record["_distance"] = distance
            unique.append(record)

    close = [
        row for row in unique
        if best["mean_DC"] - row["mean_DC"] <= tolerance
        and row["_distance"] >= 0.02
    ]
    # 优先保留精度高且确有参数差异的组合。
    close.sort(key=lambda row: (-row["mean_DC"], -row["_distance"], row["mean_RMSE"]))
    selected = [best] + close[: max_candidates - 1]
    close_found = bool(close)

    # 极端的小预算搜索可能尚未形成近优群体；仍保留真实次优轨迹并明确标记。
    if len(selected) < 2 and unique:
        unique.sort(key=lambda row: (best["mean_DC"] - row["mean_DC"], -row["_distance"]))
        selected.append(unique[0])

    rows: list[dict[str, Any]] = []
    for rank, record in enumerate(selected, start=1):
        params = best["_params"] if rank == 1 else record["_params"]
        distance = 0.0 if rank == 1 else _parameter_distance(
            best["_params"], params, bounds
        )
        gap = float(best["mean_DC"] - record["mean_DC"])
        row: dict[str, Any] = {
            "candidate_id": f"C{rank}",
            "rank": rank,
            "is_best": rank == 1,
            "within_tolerance": rank == 1 or (
                gap <= tolerance and distance >= 0.02
            ),
            "mean_DC": float(record["mean_DC"]),
            "mean_RMSE": float(record["mean_RMSE"]),
            "DC_gap_to_best": gap,
            "normalized_l2_distance_to_best": float(distance),
        }
        for event_id in CALIBRATION_EVENT_IDS:
            if event_id in record["_metrics"]:
                row[f"{event_id}_DC"] = float(record["_metrics"][event_id]["DC"])
                row[f"{event_id}_RMSE"] = float(record["_metrics"][event_id]["RMSE"])
        row.update({name: float(params[name]) for name in PARAM_NAMES})
        rows.append(row)

    info = {
        "dc_tolerance": float(tolerance),
        "minimum_normalized_distance": 0.02,
        "close_candidate_found": close_found,
        "selection_rule": (
            "平均DC与最优值之差不超过容差，且16参数按参考范围归一化的"
            "RMS距离至少为0.02；按DC与参数差异排序"
        ),
    }
    return pd.DataFrame(rows), info


def calibrate(
    events: Sequence[Mapping[str, Any]],
    initial_params: Mapping[str, Any],
    bounds: Any,
    seed: int = 2026,
    maxiter: int = 12,
    popsize: int = 6,
    passes: int = 1,
    equifinality_tolerance: float = 0.02,
) -> dict[str, Any]:
    """分阶段率定参数。

    目标函数严格为所传场次的平均 DC 最大化。每个阶段依次处理水量、
    三水源分配和汇流形态参数；固定种子、单线程更新且缓存重复参数，
    因而结果可复现并避免无意义重复模拟。默认进行 3 个阶段，
    目标函数评估为千次级（重复参数不计模拟）。
    """
    if not events:
        raise ValueError("率定场次不能为空")
    event_ids = [str(event.get("event_id", "")) for event in events]
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("率定场次不能重复")
    forbidden = [event_id for event_id in event_ids if event_id not in CALIBRATION_EVENT_IDS]
    if forbidden:
        raise ValueError(f"检测到非率定场，禁止用于目标函数: {forbidden}")
    if maxiter < 0 or popsize < 2 or passes < 1:
        raise ValueError("maxiter 须非负、popsize 至少为 2、passes 至少为 1")
    if equifinality_tolerance < 0.0:
        raise ValueError("异参同效 DC 容差不能为负")

    normalized_bounds = normalize_bounds(bounds)
    initial = validate_parameters(initial_params, normalized_bounds)
    working = dict(initial)
    cache: dict[tuple[float, ...], float] = {}
    cache_hits = 0
    records: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    generation = 0

    def evaluate_vector(
        vector: Sequence[float], names: Sequence[str], stage: str
    ) -> float:
        nonlocal best_record, cache_hits
        candidate = dict(working)
        candidate.update({name: float(value) for name, value in zip(names, vector)})
        # 仅消除优化器机器精度级别的越界，不用于放宽初值约束。
        for name in PARAM_NAMES:
            lower, upper = normalized_bounds[name]
            candidate[name] = float(np.clip(candidate[name], lower, upper))
        key = tuple(candidate[name] for name in PARAM_NAMES)
        if key in cache:
            cache_hits += 1
            return cache[key]

        evaluation = len(records) + 1
        valid = True
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                metrics, _ = evaluate_parameter_set(events, candidate)
            dc_values = [float(metrics[event_id]["DC"]) for event_id in event_ids]
            rmse_values = [float(metrics[event_id]["RMSE"]) for event_id in event_ids]
            mean_dc = float(np.mean(dc_values))
            mean_rmse = float(np.mean(rmse_values))
            if not np.isfinite(mean_dc) or not np.isfinite(mean_rmse):
                valid = False
        except (ArithmeticError, FloatingPointError, ValueError):
            metrics = {}
            mean_dc = float("nan")
            mean_rmse = float("nan")
            valid = False

        objective = -mean_dc if valid else INVALID_OBJECTIVE
        record: dict[str, Any] = {
            "evaluation": evaluation,
            "stage": stage,
            "generation": generation,
            "valid": valid,
            "objective": float(objective),
            "mean_DC": mean_dc,
            "mean_RMSE": mean_rmse,
            "best_mean_DC": float("nan"),
            "best_mean_RMSE": float("nan"),
            "_params": candidate,
            "_metrics": metrics,
        }
        for event_id in event_ids:
            event_metrics = metrics.get(event_id, {})
            record[f"{event_id}_DC"] = float(event_metrics.get("DC", np.nan))
            record[f"{event_id}_RMSE"] = float(event_metrics.get("RMSE", np.nan))
        for name in PARAM_NAMES:
            record[f"param_{name}"] = candidate[name]

        if valid and (
            best_record is None
            or mean_dc > best_record["mean_DC"]
            or (mean_dc == best_record["mean_DC"] and mean_rmse < best_record["mean_RMSE"])
        ):
            best_record = record
        if best_record is not None:
            record["best_mean_DC"] = best_record["mean_DC"]
            record["best_mean_RMSE"] = best_record["mean_RMSE"]
        records.append(record)
        cache[key] = float(objective)
        return float(objective)

    def callback(_xk: np.ndarray, _convergence: float) -> None:
        nonlocal generation
        generation += 1

    evaluate_vector(
        [initial[name] for name in PARAM_NAMES], PARAM_NAMES, "initial"
    )

    stage_counter = 0
    for pass_index in range(passes):
        for stage_name, stage_params in PARAMETER_STAGES:
            stage_counter += 1
            stage_label = f"pass{pass_index + 1}_{stage_name}"
            generation = 0
            stage_bounds = [normalized_bounds[name] for name in stage_params]
            x0 = np.asarray([working[name] for name in stage_params], dtype=float)

            def objective(x: np.ndarray, names: Sequence[str] = stage_params,
                          label: str = stage_label) -> float:
                return evaluate_vector(x, names, label)

            result = differential_evolution(
                objective,
                bounds=stage_bounds,
                strategy="best1bin",
                maxiter=maxiter,
                popsize=popsize,
                tol=1.0e-5,
                atol=0.0,
                mutation=(0.5, 1.0),
                recombination=0.7,
                seed=seed + stage_counter,
                callback=callback,
                disp=False,
                polish=True,
                init="latinhypercube",
                updating="immediate",
                workers=1,
                x0=x0,
            )
            for name, value in zip(stage_params, result.x):
                lower, upper = normalized_bounds[name]
                working[name] = float(np.clip(value, lower, upper))
            evaluate_vector(
                [working[name] for name in PARAM_NAMES], PARAM_NAMES, stage_label
            )

    if best_record is None:
        raise RuntimeError("所有率定模拟均无效，未产生参数集")

    best_params = dict(best_record["_params"])
    final_metrics, final_results = evaluate_parameter_set(events, best_params)
    mean_dc = float(np.mean([final_metrics[event_id]["DC"] for event_id in event_ids]))
    mean_rmse = float(np.mean([final_metrics[event_id]["RMSE"] for event_id in event_ids]))
    candidates, candidate_info = _build_candidates(
        records, normalized_bounds, equifinality_tolerance
    )
    public_records = [
        {key: value for key, value in record.items() if not key.startswith("_")}
        for record in records
    ]
    trace = pd.DataFrame(public_records)

    return {
        "params": best_params,
        "bounds": normalized_bounds,
        "metrics": final_metrics,
        "results": final_results,
        "mean_DC": mean_dc,
        "mean_RMSE": mean_rmse,
        "trace": trace,
        "candidates": candidates,
        "metadata": {
            "method": "固定随机种子的分阶段差分进化（水量→分配→形态）",
            "objective": "所传率定场平均DC最大化",
            "seed": int(seed),
            "maxiter_per_stage": int(maxiter),
            "popsize_multiplier": int(popsize),
            "passes": int(passes),
            "stage_order": [stage[0] for stage in PARAMETER_STAGES],
            "event_ids": event_ids,
            "n_objective_evaluations": int(len(records)),
            "n_simulations": int(len(records) * len(events)),
            "n_cached_evaluations_skipped": int(cache_hits),
            "n_invalid_evaluations": int(sum(not row["valid"] for row in records)),
            "equifinality": candidate_info,
        },
    }


# 常用辅助函数保持可从服务层直接复用。
__all__ = [
    "CALIBRATION_EVENT_IDS",
    "PARAM_NAMES",
    "PARAMETER_STAGES",
    "calibrate",
    "dc_coefficient",
    "evaluate_parameter_set",
    "normalize_bounds",
    "rmse",
    "validate_parameters",
]
