# -*- coding: utf-8 -*-
"""独立检验入口：读取既定率定参数后，仅对 event4 模拟一次。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_event, load_params  # noqa: E402
from src.evaluation import evaluate_event  # noqa: E402
from src.model import simulate  # noqa: E402
from src.plotting import plot_hydrograph, plot_source_composition  # noqa: E402


def main() -> None:
    calibrated_path = PROJECT_ROOT / "config" / "params_calibrated.csv"
    if not calibrated_path.is_file():
        raise FileNotFoundError(
            f"未找到率定参数文件：{calibrated_path}\n"
            "请先执行 python scripts/run_calibration.py；独立检验不会自动率定或修改参数。"
        )

    # 必须先固定参数，再读取独立场并做一次正向模拟。
    params = load_params(calibrated_path)
    event = load_event("event4", data_dir=PROJECT_ROOT / "data", strict=True)
    result = simulate(event["P"], event["EM"], params, event["state0"])
    metrics = evaluate_event(event, result)

    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([metrics]).to_csv(
        metrics_dir / "validation_metrics.csv", index=False, encoding="utf-8-sig"
    )
    arrays = {
        "time": np.asarray(event["time"], dtype=str),
        "Q_obs": np.asarray(event["Q_obs"], dtype=float),
    }
    for key in (
        "Q", "Q_in", "QS", "QI", "QG", "R", "E", "W", "S",
        "RS_mm", "RI_mm", "RG_mm",
    ):
        arrays[key] = np.asarray(result[key], dtype=float)
    np.savez_compressed(metrics_dir / "validation_result.npz", **arrays)

    plot_hydrograph(
        event["time"],
        event["Q_obs"],
        result["Q"],
        title="event4 独立检验实测与模拟流量过程",
        output_path=figures_dir / "event4_validation_hydrograph.png",
    )
    plot_source_composition(
        event["time"],
        result["QS"],
        result["QI"],
        result["QG"],
        result["Q"],
        output_path=figures_dir / "event4_validation_sources.png",
        title="event4 独立检验三水源组成",
    )

    print(
        f"event4 独立检验完成：DC={metrics['DC']:.6f}，"
        f"RMSE={metrics['RMSE']:.6f} m³/s，精度等级={metrics['precision_grade']}"
    )
    print(f"检验指标：{metrics_dir / 'validation_metrics.csv'}")
    print(f"检验过程数据：{metrics_dir / 'validation_result.npz'}")
    print(f"检验图件：{figures_dir}")


if __name__ == "__main__":
    main()
