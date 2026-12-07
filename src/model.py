# -*- coding: utf-8 -*-
"""新安江模型正向模拟主流程。"""

import numpy as np

from .evapotranspiration import evapotranspire
from .routing import muskingum, route
from .runoff import runoff
from .source_split import split_sources


def _clip_initial_state(state0, prm):
    WU = min(state0["WU"], prm["WUM"])
    WL = min(state0["WL"], prm["WLM"])
    WD = min(state0["WD"], prm["WDM"])
    S = min(state0["S"], prm["SM"])
    return WU, WL, WD, S


def _update_tension_water(W0, PE, R, W_over, prm):
    WM = prm["WUM"] + prm["WLM"] + prm["WDM"]
    W_new = min(W0, WM) + PE - (R - W_over)
    W_new = min(max(W_new, 0.0), WM)
    WU = min(W_new, prm["WUM"])
    WL = min(max(W_new - WU, 0.0), prm["WLM"])
    WD = max(W_new - WU - WL, 0.0)
    return W_new, WU, WL, WD


def simulate(P, EM, prm, state0):
    """按降雨和蒸发皿序列完成整场正向模拟，返回流量、状态及三水源过程。"""
    P = np.asarray(P, float)
    EM = np.asarray(EM, float)
    n = len(P)
    WU, WL, WD, S = _clip_initial_state(state0, prm)
    QS0 = state0.get("QS", 0.0)
    QI0, QG0 = state0["QI"], state0["QG"]

    E_a = np.zeros(n)
    R_a = np.zeros(n)
    W_a = np.zeros(n)
    S_a = np.zeros(n)
    RSs = np.zeros(n)
    RIa = np.zeros(n)
    RGa = np.zeros(n)

    for t in range(n):
        W0 = WU + WL + WD
        EP = prm["K"] * EM[t]
        E, WU, WL, WD = evapotranspire(P[t], EP, WU, WL, WD, prm)
        PE = P[t] - E
        R, RIM, FR, W_over = runoff(max(PE, 0.0), W0, prm)
        W_new, WU, WL, WD = _update_tension_water(W0, PE, R, W_over, prm)
        RS, RI, RG, S = split_sources(R - W_over, FR, S, prm)
        RSs[t] = RS + RIM + W_over
        RIa[t], RGa[t] = RI, RG
        E_a[t], R_a[t], W_a[t], S_a[t] = E, R + RIM, W_new, S

    QS, QI, QG = route(RSs, RIa, RGa, QS0, QI0, QG0, prm)
    Q_in = QS + QI + QG
    Q = muskingum(Q_in, prm["KE"], prm["X"])
    return {
        "Q": Q, "Q_in": Q_in, "QS": QS, "QI": QI, "QG": QG,
        "R": R_a, "E": E_a, "W": W_a, "S": S_a,
        "RS_mm": RSs, "RI_mm": RIa, "RG_mm": RGa,
        "state_end": {
            "WU": WU, "WL": WL, "WD": WD, "S": S,
            "QS": QS[-1], "QI": QI[-1], "QG": QG[-1],
        },
    }
