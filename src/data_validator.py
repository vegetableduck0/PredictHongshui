# -*- coding: utf-8 -*-
"""洪水场次 CSV 的原始数据质量校验。"""

import pandas as pd

from .constants import DT_H

REQUIRED_COLUMNS = [
    "时间",
    "P_青岭(mm)", "P_石林(mm)", "P_溪口(mm)",
    "P_龙潭(mm)", "P_白沙(mm)", "P_梅溪(mm)",
    "面雨量P(mm)", "蒸发皿EM(mm)", "实测流量Q(m3/s)",
]
DT_HOURS = DT_H
MISSING_MARK = -999


def load_event(path, strict=False):
    """读取并校验场次 CSV，返回原始数据表及缺测、负值、乱序问题列表。"""
    df = pd.read_csv(path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"文件缺少必需的数据列: {missing_cols}")

    try:
        times = pd.to_datetime(df["时间"])
    except Exception as e:
        raise ValueError(f"时间列无法解析: {e}")

    issues = []
    t_str = times.dt.strftime("%Y-%m-%d %H:%M")

    for col in REQUIRED_COLUMNS[1:]:
        vals = df[col]
        for i in df.index[vals.isna()]:
            issues.append(f"缺测 | 第{i + 2}行({t_str[i]}) | {col}：空值")
        for i in df.index[vals == MISSING_MARK]:
            issues.append(f"缺测 | 第{i + 2}行({t_str[i]}) | {col}：缺测标记 {MISSING_MARK}")

    for col in REQUIRED_COLUMNS[1:]:
        vals = df[col]
        bad = df.index[(vals < 0) & (vals != MISSING_MARK) & vals.notna()]
        for i in bad:
            issues.append(f"负值 | 第{i + 2}行({t_str[i]}) | {col}：{vals[i]}")

    diffs = times.diff().dt.total_seconds() / 3600.0
    for i in range(1, len(times)):
        if diffs[i] <= 0:
            issues.append(
                f"乱序 | 第{i + 2}行({t_str[i]}) | "
                f"时间回退，早于或等于上一行({t_str[i - 1]})"
            )
        elif diffs[i] != DT_HOURS:
            issues.append(
                f"乱序 | 第{i + 2}行({t_str[i]}) | "
                f"与上一行间隔 {diffs[i]:g} 小时，应为 {DT_HOURS:g} 小时"
            )

    if strict and issues:
        raise ValueError(f"数据校验未通过，共 {len(issues)} 处问题：\n" + "\n".join(issues))
    return df, issues
