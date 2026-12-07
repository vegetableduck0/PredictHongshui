# -*- coding: utf-8 -*-
"""三水源线性水库汇流与马斯京根河道演算。"""

import numpy as np

from .constants import DT_H, U


def route(RS_s, RI, RG, QS0, QI0, QG0, prm):
    """对三水源分别进行线性水库汇流，返回 QS、QI、QG 流量序列。"""
    n = len(RS_s)
    CS, CI, CG = prm["CS"], prm["CI"], prm["CG"]
    QS = np.zeros(n)
    QI = np.zeros(n)
    QG = np.zeros(n)
    qs, qi, qg = QS0, QI0, QG0
    for t in range(n):
        qs = CS * qs + (1.0 - CS) * U * RS_s[t]
        qi = CI * qi + (1.0 - CI) * U * RI[t]
        qg = CG * qg + (1.0 - CG) * U * RG[t]
        QS[t], QI[t], QG[t] = qs, qi, qg
    return QS, QI, QG


def muskingum(I, KE, x, dt_h=DT_H):
    """按给定传播时间和楔蓄权重进行马斯京根河道演算。"""
    dt = dt_h
    den = KE - KE * x + 0.5 * dt
    C0 = (0.5 * dt - KE * x) / den
    C1 = (0.5 * dt + KE * x) / den
    C2 = (KE - KE * x - 0.5 * dt) / den
    O = np.zeros(len(I))
    O[0] = I[0]
    for t in range(1, len(I)):
        O[t] = C0 * I[t] + C1 * I[t - 1] + C2 * O[t - 1]
    return O
