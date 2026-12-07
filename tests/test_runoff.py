import pytest

from src.runoff import runoff


def test_runoff_course_example_unsaturated(initial_params):
    params = {**initial_params, "WUM": 20.0, "WLM": 60.0, "WDM": 20.0, "B": 0.3}
    R, RIM, FR, W_over = runoff(36.0, 80.0, params)

    # 课件 WM=100、B=0.3、W=80、PE=36 的精确复算值。
    assert R == pytest.approx(16.354418021200487, abs=1e-12)
    assert R == pytest.approx(16.4, abs=0.05)
    assert FR == pytest.approx(0.4542893894777913, abs=1e-12)
    assert FR == pytest.approx(0.45, abs=0.005)
    assert RIM == pytest.approx(36.0 * params["IM"])
    assert W_over == 0.0


def test_runoff_saturated(initial_params):
    # WM=110，PE=100 时 PE+A0 超过 WMM，产流为 PE-(WM-W)。
    R, RIM, FR, W_over = runoff(100.0, 80.0, initial_params)

    assert R == pytest.approx(70.0, abs=1e-12)
    assert FR == pytest.approx(0.7, abs=1e-12)
    assert RIM == pytest.approx(100.0 * initial_params["IM"])
    assert W_over == 0.0


def test_runoff_nonpositive_net_rain_produces_no_runoff(initial_params):
    assert runoff(0.0, 80.0, initial_params) == (0.0, 0.0, 0.0, 0.0)
