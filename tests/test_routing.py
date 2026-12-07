import numpy as np
import pytest

from src.constants import U
from src.routing import muskingum, route


def test_linear_reservoir_single_impulse(initial_params):
    inputs = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
    zeros = np.zeros_like(inputs)
    QS, QI, QG = route(inputs, zeros, zeros, 0.0, 0.0, 0.0, initial_params)

    first = (1.0 - initial_params["CS"]) * U * inputs[0]
    expected = first * initial_params["CS"] ** np.arange(len(inputs))
    assert QS == pytest.approx(expected)
    assert QI == pytest.approx(zeros)
    assert QG == pytest.approx(zeros)


def test_linear_reservoir_volume_balance_with_terminal_storage(initial_params):
    RS = np.array([2.0, 0.0, 5.0, 1.0, 0.0, 0.0])
    RI = np.array([0.5, 1.0, 0.0, 0.0, 2.0, 0.0])
    RG = np.array([0.2, 0.0, 0.0, 0.4, 0.0, 0.0])
    QS, QI, QG = route(RS, RI, RG, 0.0, 0.0, 0.0, initial_params)

    # 有限时段末水库仍有蓄水；扣除 C/(1-C)*Q[-1] 后应严格守恒，
    # 而不是把尚未流出的末尾水量误当作模型误差。
    for values, outflow, coefficient in (
        (RS, QS, initial_params["CS"]),
        (RI, QI, initial_params["CI"]),
        (RG, QG, initial_params["CG"]),
    ):
        terminal_storage = coefficient / (1.0 - coefficient) * outflow[-1]
        assert outflow.sum() + terminal_storage == pytest.approx(U * values.sum(), abs=1e-10)


def test_muskingum_coefficients_and_first_step_alignment():
    inflow = np.array([100.0, 50.0, 25.0, 0.0])
    KE, X, dt = 6.0, 0.3, 6.0
    den = KE - KE * X + 0.5 * dt
    C0 = (0.5 * dt - KE * X) / den
    C1 = (0.5 * dt + KE * X) / den
    C2 = (KE - KE * X - 0.5 * dt) / den

    outflow = muskingum(inflow, KE, X, dt_h=dt)

    assert C0 + C1 + C2 == pytest.approx(1.0)
    assert (C0, C1, C2) == pytest.approx((1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0))
    assert outflow[0] == inflow[0]
    assert outflow[1] == pytest.approx(C0 * inflow[1] + C1 * inflow[0] + C2 * inflow[0])
    assert outflow[2] == pytest.approx(C0 * inflow[2] + C1 * inflow[1] + C2 * outflow[1])
