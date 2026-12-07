import numpy as np
import pytest

from src.model import simulate


@pytest.mark.parametrize("event_id", ["event1", "event2", "event3", "event4"])
def test_event_water_balance(event_id, initial_params, read_event):
    event = read_event(event_id)
    result = simulate(event["P"], event["EM"], initial_params, event["state0"])

    P, E = event["P"], result["E"]
    # 模型输出的 R 按参考实现含不透水面积直接产流 RIM，而 RIM 不进入
    # 张力水蓄水更新。因此 PRD 左端必须加回 RIM，才是该输出口径下
    # 真正守恒的 P-E-(R-RIM)-DeltaW；不能用放宽容差掩盖这部分水量。
    RIM = np.maximum(P - E, 0.0) * initial_params["IM"]
    # 参考实现先按各层容量截断初始状态（例如初值 WU=20、WUM=15），
    # 所以平衡起点必须是模型实际采用的截断后蓄量，而非文件原始蓄量。
    state0 = event["state0"]
    W0 = (
        min(state0["WU"], initial_params["WUM"])
        + min(state0["WL"], initial_params["WLM"])
        + min(state0["WD"], initial_params["WDM"])
    )
    delta_W = result["W"][-1] - W0
    residual = abs(P.sum() - E.sum() - result["R"].sum() + RIM.sum() - delta_W)

    assert residual <= 1e-6 * P.sum()
