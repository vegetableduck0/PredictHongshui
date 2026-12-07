# -*- coding: utf-8 -*-
"""自由水蓄水库三水源划分。"""


def split_sources(R_perm, FR, S, prm):
    """划分地表、壤中和地下径流，返回三水源及更新后的自由水蓄量。"""
    SM, EX, KI, KG = prm["SM"], prm["EX"], prm["KI"], prm["KG"]
    S = min(max(S, 0.0), SM)
    if R_perm <= 0.0 or FR <= 0.0:
        return 0.0, 0.0, 0.0, S
    SMM = SM * (1.0 + EX)
    AU = SMM * (1.0 - (1.0 - S / SM) ** (1.0 / (1.0 + EX)))
    if R_perm + AU < SMM:
        RB = FR * (
            R_perm - (SM - S)
            + SM * (1.0 - (R_perm + AU) / SMM) ** (1.0 + EX)
        )
    else:
        RB = FR * (R_perm - SM + S)
    RI = KI * S * FR
    RG = KG * S * FR
    if RI + RG > RB:
        f = RB / (RI + RG)
        RI, RG = RI * f, RG * f
    RS = max(RB - RI - RG, 0.0)
    S_raw = S + R_perm - RB
    S_new = min(max(S_raw, 0.0), SM)
    RS = RS + max(S_raw - SM, 0.0)
    return RS, RI, RG, S_new
