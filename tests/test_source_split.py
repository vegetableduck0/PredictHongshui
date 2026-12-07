import pytest

from src.source_split import split_sources


def test_split_sources_matches_capacity_curve(initial_params):
    R_perm, FR, S = 20.0, 0.6, 10.0
    SM, EX = initial_params["SM"], initial_params["EX"]
    SMM = SM * (1.0 + EX)
    AU = SMM * (1.0 - (1.0 - S / SM) ** (1.0 / (1.0 + EX)))
    RB = FR * (R_perm - (SM - S) + SM * (1.0 - (R_perm + AU) / SMM) ** (1.0 + EX))
    expected_RI = initial_params["KI"] * S * FR
    expected_RG = initial_params["KG"] * S * FR

    RS, RI, RG, S_new = split_sources(R_perm, FR, S, initial_params)

    assert RI == pytest.approx(expected_RI)
    assert RG == pytest.approx(expected_RG)
    assert RS == pytest.approx(RB - expected_RI - expected_RG)
    assert S_new == pytest.approx(S + R_perm - RB)
    assert RS + RI + RG + S_new - S == pytest.approx(R_perm, abs=1e-12)


def test_split_sources_scales_interflow_and_groundwater_proportionally(initial_params):
    # S=SM 且净产流仅 0.1 mm，未缩减的 KI*S 与 KG*S 之和远大于 RB。
    RS, RI, RG, S_new = split_sources(0.1, 1.0, initial_params["SM"], initial_params)

    total = initial_params["KI"] + initial_params["KG"]
    assert RI == pytest.approx(0.1 * initial_params["KI"] / total, abs=1e-12)
    assert RG == pytest.approx(0.1 * initial_params["KG"] / total, abs=1e-12)
    assert RI / RG == pytest.approx(initial_params["KI"] / initial_params["KG"])
    assert RS == pytest.approx(0.0, abs=1e-15)
    assert S_new == pytest.approx(initial_params["SM"])
    assert RS + RI + RG + S_new - initial_params["SM"] == pytest.approx(0.1)
