"""青河流域洪水预报图表绘制。"""

from pathlib import Path
import re

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


_DPI = 160
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CHINESE_FONTS = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Heiti SC",
    "Arial Unicode MS",
)


def _chinese_font():
    available = {item.name.casefold(): item.fname for item in font_manager.fontManager.ttflist}
    for name in _CHINESE_FONTS:
        path = available.get(name.casefold())
        if path:
            return font_manager.FontProperties(fname=path), True
    return None, False


def _title(text, has_chinese_font, english_fallback):
    text = str(text)
    if has_chinese_font or not _CJK_RE.search(text):
        return text
    ascii_part = _CJK_RE.sub("", text).encode("ascii", "ignore").decode("ascii")
    ascii_part = re.sub(r"\s+", " ", ascii_part).strip(" -—–_:：,，()（）")
    return f"{ascii_part} {english_fallback}".strip() if ascii_part else english_fallback


def _label(has_chinese_font, chinese, english):
    return chinese if has_chinese_font else english


def _save(fig, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")


def _format_time_axis(ax, time):
    values = np.asarray(time)
    if np.issubdtype(values.dtype, np.datetime64):
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _normalise_column(name):
    return "".join(char for char in str(name).casefold() if char.isalnum())


def _find_column(frame, candidates, required=True):
    columns = {_normalise_column(column): column for column in frame.columns}
    for candidate in candidates:
        column = columns.get(_normalise_column(candidate))
        if column is not None:
            return column
    if required:
        raise ValueError(f"缺少绘图所需列，可选列名为: {list(candidates)}")
    return None


def plot_hydrograph(time, q_obs, q_sim, title, output_path):
    """绘制实测与模拟流量过程线，并保存到 ``output_path``。"""
    font, chinese = _chinese_font()
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    try:
        ax.plot(time, q_obs, color="#222222", linewidth=1.6,
                label=_label(chinese, "实测流量", "Observed discharge"))
        ax.plot(time, q_sim, color="#0072B2", linewidth=1.6, linestyle="--",
                label=_label(chinese, "模拟流量", "Simulated discharge"))
        ax.set_title(_title(title, chinese, "Hydrograph"), fontproperties=font)
        ax.set_xlabel(_label(chinese, "时间（日期，6 h/时段）", "Time (date, 6 h/step)"),
                      fontproperties=font)
        ax.set_ylabel(_label(chinese, "流量（m³/s）", "Discharge (m³/s)"),
                      fontproperties=font)
        ax.legend(prop=font, frameon=False)
        ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.7)
        _format_time_axis(ax, time)
        _save(fig, output_path)
    finally:
        plt.close(fig)


def plot_source_composition(time, qs, qi, qg, q, output_path, title="三水源组成"):
    """绘制地表、壤中、地下径流及河道演算后的合成流量过程。"""
    font, chinese = _chinese_font()
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    try:
        ax.plot(time, qs, color="#D55E00", linewidth=1.4,
                label=_label(chinese, "地表径流 QS", "Surface runoff QS"))
        ax.plot(time, qi, color="#009E73", linewidth=1.4,
                label=_label(chinese, "壤中流 QI", "Interflow QI"))
        ax.plot(time, qg, color="#0072B2", linewidth=1.4,
                label=_label(chinese, "地下径流 QG", "Groundwater runoff QG"))
        ax.plot(time, q, color="#222222", linewidth=1.8, linestyle="--",
                label=_label(chinese, "合成流量 Q", "Routed discharge Q"))
        ax.set_title(_title(title, chinese, "Source Composition"), fontproperties=font)
        ax.set_xlabel(_label(chinese, "时间（日期，6 h/时段）", "Time (date, 6 h/step)"),
                      fontproperties=font)
        ax.set_ylabel(_label(chinese, "流量（m³/s）", "Discharge (m³/s)"),
                      fontproperties=font)
        ax.legend(prop=font, frameon=False, ncol=2)
        ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.7)
        _format_time_axis(ax, time)
        _save(fig, output_path)
    finally:
        plt.close(fig)


def plot_sensitivity(df, output_path):
    """以双面板龙卷风图绘制各参数扰动后的 DC 与 RMSE 变化范围。"""
    frame = df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
    parameter_col = _find_column(frame, ("参数", "参数名", "parameter", "param"))
    dc_col = _find_column(frame, (
        "DC变化量", "DC变化", "ΔDC", "delta_DC", "delta_mean_DC", "dc_change", "dDC",
    ))
    rmse_col = _find_column(frame, (
        "RMSE变化量", "RMSE变化", "ΔRMSE", "delta_RMSE", "delta_mean_RMSE",
        "rmse_change", "dRMSE",
    ))
    changes = frame[[parameter_col, dc_col, rmse_col]].copy()
    changes.columns = ["parameter", "dc_change", "rmse_change"]
    work = changes.groupby("parameter", as_index=False, sort=False).agg(
        dc_min=("dc_change", "min"), dc_max=("dc_change", "max"),
        rmse_min=("rmse_change", "min"), rmse_max=("rmse_change", "max"),
    )
    # 正负扰动不能取均值抵消；条形覆盖所有扰动结果并始终包含零线。
    work["score"] = np.maximum(work["dc_min"].abs(), work["dc_max"].abs())
    work = work.sort_values("score", kind="stable")

    font, chinese = _chinese_font()
    height = max(4.5, 0.42 * len(work) + 2.0)
    fig, (ax_dc, ax_rmse) = plt.subplots(
        1, 2, figsize=(11, height), sharey=True, constrained_layout=True,
    )
    try:
        y = np.arange(len(work))
        labels = work["parameter"].astype(str)
        dc_left = np.minimum(0.0, work["dc_min"])
        dc_right = np.maximum(0.0, work["dc_max"])
        rmse_left = np.minimum(0.0, work["rmse_min"])
        rmse_right = np.maximum(0.0, work["rmse_max"])
        ax_dc.barh(y, dc_right - dc_left, left=dc_left, color="#0072B2", height=0.65,
                   label=_label(chinese, "DC 变化范围", "DC change range"))
        ax_rmse.barh(y, rmse_right - rmse_left, left=rmse_left, color="#D55E00", height=0.65,
                     label=_label(chinese, "RMSE 变化范围", "RMSE change range"))
        ax_dc.set_yticks(y, labels=labels)
        for ax in (ax_dc, ax_rmse):
            ax.axvline(0.0, color="#555555", linewidth=0.8)
            ax.grid(True, axis="x", color="#d9d9d9", linewidth=0.6, alpha=0.7)
            ax.legend(prop=font, frameon=False, loc="best")
        ax_dc.set_xlabel(_label(chinese, "ΔDC（无量纲）", "ΔDC (dimensionless)"),
                         fontproperties=font)
        ax_rmse.set_xlabel(_label(chinese, "ΔRMSE（m³/s）", "ΔRMSE (m³/s)"),
                           fontproperties=font)
        ax_dc.set_ylabel(_label(chinese, "参数", "Parameter"), fontproperties=font)
        fig.suptitle(_label(chinese, "参数敏感性分析", "Parameter Sensitivity"),
                     fontproperties=font)
        _save(fig, output_path)
    finally:
        plt.close(fig)


def plot_calibration_trace(trace, output_path):
    """绘制率定迭代轮次对应的平均 DC 和平均 RMSE 轨迹。"""
    frame = trace.copy() if isinstance(trace, pd.DataFrame) else pd.DataFrame(trace)
    iteration_col = _find_column(
        frame, ("evaluation", "迭代轮次", "轮次", "iteration", "iter", "round"), required=False,
    )
    dc_col = _find_column(frame, (
        "平均DC", "mean_DC", "avg_DC", "dc_mean", "DC",
    ))
    rmse_col = _find_column(frame, (
        "平均RMSE", "mean_RMSE", "avg_RMSE", "rmse_mean", "RMSE",
    ))
    iterations = (
        frame[iteration_col].to_numpy()
        if iteration_col is not None else np.arange(1, len(frame) + 1)
    )

    font, chinese = _chinese_font()
    fig, ax_dc = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    try:
        ax_rmse = ax_dc.twinx()
        line_dc = ax_dc.plot(
            iterations, frame[dc_col], color="#0072B2", marker="o", markersize=3.5,
            linewidth=1.5, label=_label(chinese, "平均 DC", "Mean DC"),
        )[0]
        line_rmse = ax_rmse.plot(
            iterations, frame[rmse_col], color="#D55E00", marker="s", markersize=3.2,
            linewidth=1.5, label=_label(chinese, "平均 RMSE", "Mean RMSE"),
        )[0]
        ax_dc.set_title(_label(chinese, "参数率定轨迹", "Calibration Trace"),
                        fontproperties=font)
        ax_dc.set_xlabel(_label(chinese, "迭代轮次（次）", "Iteration"),
                         fontproperties=font)
        ax_dc.set_ylabel(_label(chinese, "平均 DC（无量纲）", "Mean DC (dimensionless)"),
                         fontproperties=font)
        ax_rmse.set_ylabel(_label(chinese, "平均 RMSE（m³/s）", "Mean RMSE (m³/s)"),
                           fontproperties=font)
        ax_dc.legend(handles=[line_dc, line_rmse], prop=font, frameon=False)
        ax_dc.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.7)
        _save(fig, output_path)
    finally:
        plt.close(fig)
