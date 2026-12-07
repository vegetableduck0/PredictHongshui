# -*- coding: utf-8 -*-
"""流域、时段及单位换算常量。"""

F = 2000.0
DT_H = 6.0
U = F / (3.6 * DT_H)

# 与教学版参考实现一致的别名，便于各模块复用同一组常量。
F_BASIN = F
DT = DT_H
U_CONV = U

PARAM_NAMES = [
    "K", "WUM", "WLM", "WDM", "C", "B", "IM",
    "SM", "EX", "KI", "KG", "CS", "CI", "CG", "KE", "X",
]
