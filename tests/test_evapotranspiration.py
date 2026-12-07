import pytest

from src.evapotranspiration import evapotranspire


@pytest.mark.parametrize(
    "P,EP,WU,WL,WD,expected",
    [
        # 1. 上层张力水与降雨足以满足全部蒸散发能力。
        (3.0, 5.0, 4.0, 30.0, 10.0, (5.0, 2.0, 30.0, 10.0)),
        # 2. 上层不足，WL >= C*WLM，按下层供水能力蒸发。
        (0.0, 10.0, 2.0, 60.0, 10.0,
         (2.0 + 8.0 * 60.0 / 70.0, 0.0, 60.0 - 8.0 * 60.0 / 70.0, 10.0)),
        # 3. WL < C*WLM，但 WL >= C*(EP-EU)，下层按 C 控制蒸发。
        (0.0, 10.0, 0.0, 5.0, 10.0, (2.0, 0.0, 3.0, 10.0)),
        # 4. 下层也不足，剩余需求由深层蒸发提供。
        (0.0, 10.0, 0.0, 1.0, 10.0, (2.0, 0.0, 0.0, 9.0)),
    ],
    ids=["upper_layer", "lower_capacity", "lower_demand", "deep_layer"],
)
def test_evapotranspiration_four_branches(initial_params, P, EP, WU, WL, WD, expected):
    actual = evapotranspire(P, EP, WU, WL, WD, initial_params)
    assert actual == pytest.approx(expected, abs=1e-12)
