# -*- coding: utf-8 -*-
"""新安江模型三层蒸散发计算。"""


def evapotranspire(P, EP, WU, WL, WD, prm):
    """计算时段蒸散发量，并返回更新后的上、下、深层张力水状态。"""
    WUM, WLM, C = prm["WUM"], prm["WLM"], prm["C"]
    if WU + P >= EP:
        EU, EL, ED = EP, 0.0, 0.0
    else:
        EU = WU + P
        if WL >= C * WLM:
            EL, ED = min((EP - EU) * WL / WLM, WL), 0.0
        elif WL >= C * (EP - EU):
            EL, ED = C * (EP - EU), 0.0
        else:
            EL = WL
            ED = min(C * (EP - EU) - EL, WD)
    WU = WU + P - EU
    WL = WL - EL
    WD = WD - ED
    return EU + EL + ED, WU, WL, WD
