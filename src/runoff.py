# -*- coding: utf-8 -*-
"""新安江模型蓄满产流计算。"""


def runoff(PE, W, prm):
    """计算产流量 R、不透水面积产流 RIM、产流面积比 FR 和异常滞蓄 W_over。"""
    WM = prm["WUM"] + prm["WLM"] + prm["WDM"]
    B, IM = prm["B"], prm["IM"]
    W_over = max(W - WM, 0.0)
    W = min(W, WM)
    if PE <= 0.0:
        return W_over, 0.0, 0.0, W_over
    WMM = WM * (1.0 + B)
    A0 = WMM * (1.0 - (1.0 - W / WM) ** (1.0 / (1.0 + B)))
    if PE + A0 < WMM:
        R = PE - WM + W + WM * (1.0 - (PE + A0) / WMM) ** (1.0 + B)
    else:
        R = PE - (WM - W)
    R = max(R, 0.0) + W_over
    RIM = PE * IM
    FR = max(R - W_over, 0.0) / PE
    return R, RIM, FR, W_over
