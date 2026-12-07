# -*- coding: utf-8 -*-
"""率定入口：仅使用 event1、event2、event3。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import PARAM_NAMES, calibrate  # noqa: E402
from src.data_loader import (  # noqa: E402
    load_event,
    load_parameter_bounds,
    load_parameter_table,
)
from src.plotting import (  # noqa: E402
    plot_calibration_trace,
    plot_hydrograph,
)

SEED = 2026
CALIBRATION_EVENTS = ("event1", "event2", "event3")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    raise TypeError(f"无法序列化 {type(value).__name__}")


def main() -> None:
    config_dir = PROJECT_ROOT / "config"
    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    initial_path = config_dir / "params_initial.csv"
    # 只构造上述三个率定场；独立检验数据不会在本入口中加载。
    events = [
        load_event(event_id, data_dir=PROJECT_ROOT / "data", strict=True)
        for event_id in CALIBRATION_EVENTS
    ]
    parameter_table = load_parameter_table(initial_path)
    bounds = load_parameter_bounds(initial_path)

    outcome = calibrate(
        events=events,
        initial_params={
            str(row["参数"]).strip(): float(row["参数值"])
            for _, row in parameter_table.iterrows()
        },
        bounds=bounds,
        seed=SEED,
    )

    calibrated_table = parameter_table.copy()
    calibrated_table["参数"] = calibrated_table["参数"].astype(str).str.strip()
    calibrated_table["参数值"] = calibrated_table["参数"].map(outcome["params"])
    if calibrated_table["参数值"].isna().any():
        raise ValueError("率定结果未能完整写回 16 个参数")
    calibrated_table["参考下限"] = calibrated_table["参数"].map(
        {name: pair[0] for name, pair in outcome["bounds"].items()}
    )
    calibrated_table["参考上限"] = calibrated_table["参数"].map(
        {name: pair[1] for name, pair in outcome["bounds"].items()}
    )
    calibrated_path = config_dir / "params_calibrated.csv"
    # 不写 CSV 注释行，保证 load_params/pandas 可直接读取；元数据见配套 JSON。
    calibrated_table.to_csv(
        calibrated_path, index=False, encoding="utf-8-sig"
    )

    metrics = [outcome["metrics"][event_id] for event_id in CALIBRATION_EVENTS]
    pd.DataFrame(metrics).to_csv(
        metrics_dir / "calibration_metrics.csv", index=False, encoding="utf-8-sig"
    )
    outcome["trace"].to_csv(
        metrics_dir / "calibration_trace.csv", index=False, encoding="utf-8-sig"
    )
    outcome["candidates"].to_csv(
        metrics_dir / "equifinality_candidates.csv", index=False, encoding="utf-8-sig"
    )

    table_by_name = calibrated_table.set_index("参数")
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    summary = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "method": outcome["metadata"]["method"],
        "objective": outcome["metadata"]["objective"],
        "calibration_events": list(CALIBRATION_EVENTS),
        "data_leakage_control": "目标函数仅接收上述率定场；本流程未加载独立检验场",
        "mean_DC": outcome["mean_DC"],
        "mean_RMSE": outcome["mean_RMSE"],
        "per_event_metrics": metrics,
        "parameters": [
            {
                "name": name,
                "value": outcome["params"][name],
                "lower_bound": outcome["bounds"][name][0],
                "upper_bound": outcome["bounds"][name][1],
                "meaning": str(table_by_name.loc[name, "含义"])
                if "含义" in table_by_name.columns else "",
                "unit": str(table_by_name.loc[name, "单位"])
                if "单位" in table_by_name.columns else "",
                "reference_range": str(table_by_name.loc[name, "参考范围"])
                if "参考范围" in table_by_name.columns else "",
            }
            for name in PARAM_NAMES
        ],
        "run": outcome["metadata"],
        "equifinality_candidates": outcome["candidates"].to_dict(orient="records"),
        "files": {
            "parameters": "config/params_calibrated.csv",
            "metrics": "outputs/metrics/calibration_metrics.csv",
            "trace": "outputs/metrics/calibration_trace.csv",
            "candidates": "outputs/metrics/equifinality_candidates.csv",
        },
    }
    with (metrics_dir / "calibration_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=_json_default)

    for event in events:
        event_id = event["event_id"]
        result = outcome["results"][event_id]
        plot_hydrograph(
            event["time"],
            event["Q_obs"],
            result["Q"],
            title=f"{event_id} 率定期实测与模拟流量过程",
            output_path=figures_dir / f"{event_id}_calibration_hydrograph.png",
        )
    plot_calibration_trace(
        outcome["trace"], figures_dir / "calibration_trace.png"
    )

    print(f"率定完成，平均 DC={outcome['mean_DC']:.6f}，平均 RMSE={outcome['mean_RMSE']:.6f} m³/s")
    print(f"目标函数实际评估 {outcome['metadata']['n_objective_evaluations']} 次")
    print(f"率定参数：{calibrated_path}")
    print(f"指标与轨迹：{metrics_dir}")
    print(f"率定图件：{figures_dir}")
    if not outcome["metadata"]["equifinality"]["close_candidate_found"]:
        print("提示：当前搜索预算下未找到满足设定距离与 DC 容差的异参同效组合，候选表已如实标记。")


if __name__ == "__main__":
    main()
