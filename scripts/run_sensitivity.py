# -*- coding: utf-8 -*-
"""率定后分析：16 个参数逐个 ±10% 扰动，不回写任何参数。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (  # noqa: E402
    load_event,
    load_parameter_bounds,
    load_params,
)
from src.plotting import plot_sensitivity  # noqa: E402
from src.sensitivity import sensitivity_analysis  # noqa: E402

EVENT_IDS = ("event1", "event2", "event3", "event4")


def main() -> None:
    calibrated_path = PROJECT_ROOT / "config" / "params_calibrated.csv"
    if not calibrated_path.is_file():
        raise FileNotFoundError(
            f"未找到率定参数文件：{calibrated_path}\n"
            "敏感性分析是率定后的诊断，请先执行 python scripts/run_calibration.py。"
        )

    base_params = load_params(calibrated_path)
    bounds = load_parameter_bounds(PROJECT_ROOT / "config" / "params_initial.csv")
    events = [
        load_event(event_id, data_dir=PROJECT_ROOT / "data", strict=True)
        for event_id in EVENT_IDS
    ]
    table = sensitivity_analysis(
        events=events,
        base_params=base_params,
        bounds=bounds,
        perturbation=0.10,
    )

    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = metrics_dir / "sensitivity.csv"
    table.to_csv(output_path, index=False, encoding="utf-8-sig")
    figure_path = figures_dir / "sensitivity_tornado.png"
    plot_sensitivity(table, output_path=figure_path)

    top = table.drop_duplicates("parameter").nsmallest(5, "rank")
    print("敏感性分析完成（不参与调参），DC 敏感性前五：")
    for _, row in top.iterrows():
        print(f"  {int(row['rank'])}. {row['parameter']}: score={row['sensitivity_score']:.6f}")
    print(f"排序与逐场指标：{output_path}")
    print(f"龙卷风图：{figure_path}")


if __name__ == "__main__":
    main()
