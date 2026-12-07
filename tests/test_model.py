import numpy as np

from src.model import simulate


def _state(WU=0.0, WL=0.0, WD=0.0, S=0.0):
    return {"WU": WU, "WL": WL, "WD": WD, "S": S, "QS": 0.0, "QI": 0.0, "QG": 0.0}


def test_zero_rainfall_dry_system_has_zero_runoff(initial_params):
    n = 30
    result = simulate(np.zeros(n), np.zeros(n), initial_params, _state())

    for key in ("Q", "Q_in", "QS", "QI", "QG", "R", "E", "RS_mm", "RI_mm", "RG_mm"):
        assert np.allclose(result[key], 0.0, atol=0.0, rtol=0.0), key


def test_extreme_storm_keeps_states_within_capacities(initial_params):
    n = 30
    result = simulate(np.full(n, 250.0), np.zeros(n), initial_params, _state())
    WM = initial_params["WUM"] + initial_params["WLM"] + initial_params["WDM"]

    assert np.all(np.isfinite(result["Q"]))
    assert np.all(result["W"] >= 0.0)
    assert np.all(result["W"] <= WM + 1e-10)
    assert np.all(result["S"] >= 0.0)
    assert np.all(result["S"] <= initial_params["SM"] + 1e-10)
    assert result["state_end"]["S"] <= initial_params["SM"] + 1e-10


def test_extreme_drought_never_creates_negative_storage(initial_params):
    n = 100
    state = _state(initial_params["WUM"], initial_params["WLM"], initial_params["WDM"])
    result = simulate(np.zeros(n), np.full(n, 20.0), initial_params, state)

    assert np.all(result["E"] >= 0.0)
    assert np.all(result["W"] >= 0.0)
    assert np.all(result["S"] >= 0.0)
    assert result["W"][-1] == 0.0
    assert result["state_end"]["WU"] >= 0.0
    assert result["state_end"]["WL"] >= 0.0
    assert result["state_end"]["WD"] >= 0.0


def test_simulate_does_not_modify_inputs(initial_params):
    P = np.array([0.0, 12.0, 30.0, 5.0, 0.0, 0.0])
    EM = np.array([0.8, 1.2, 0.5, 1.5, 1.8, 0.7])
    state0 = _state(12.0, 30.0, 10.0, 8.0)
    P_before, EM_before = P.copy(), EM.copy()
    params_before = initial_params.copy()
    state_before = state0.copy()

    simulate(P, EM, initial_params, state0)

    assert np.array_equal(P, P_before)
    assert np.array_equal(EM, EM_before)
    assert initial_params == params_before
    assert state0 == state_before
