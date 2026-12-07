from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src import plotting


def _assert_png_closed(path):
    assert path.is_file()
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plt.get_fignums() == []


def test_plot_hydrograph_datetime_and_nested_directory(tmp_path):
    time = pd.date_range("2023-06-22", periods=6, freq="6h")
    output = tmp_path / "nested" / "hydrograph.png"

    plotting.plot_hydrograph(time, [1, 3, 5, 4, 2, 1], [1, 2, 4, 4, 3, 1],
                             "event1 率定", output)

    _assert_png_closed(output)


def test_plot_source_composition(tmp_path):
    time = pd.date_range("2023-06-22", periods=5, freq="6h")
    output = tmp_path / "sources.png"

    plotting.plot_source_composition(time, [1, 3, 2, 1, 0.5], [0.3] * 5,
                                     [0.5] * 5, [1.8, 3.8, 2.8, 1.8, 1.3], output)

    _assert_png_closed(output)


def test_plot_sensitivity_and_calibration_trace(tmp_path):
    sensitivity = pd.DataFrame({
        "parameter": ["K", "K", "B", "B", "SM", "SM"],
        "sign": [-1, 1, -1, 1, -1, 1],
        "delta_mean_DC": [0.04, -0.03, -0.02, 0.015, 0.01, -0.008],
        "delta_mean_RMSE": [-3.0, 2.5, 2.0, -1.5, -1.0, 0.7],
    })
    trace = [
        {"iteration": 1, "mean_DC": 0.65, "mean_RMSE": 45.0},
        {"iteration": 2, "mean_DC": 0.78, "mean_RMSE": 31.0},
        {"iteration": 3, "mean_DC": 0.82, "mean_RMSE": 27.0},
    ]

    plotting.plot_sensitivity(sensitivity, tmp_path / "sensitivity.png")
    plotting.plot_calibration_trace(trace, tmp_path / "calibration.png")

    _assert_png_closed(tmp_path / "sensitivity.png")
    _assert_png_closed(tmp_path / "calibration.png")


def test_english_fallback_avoids_cjk_glyph_warnings(tmp_path, monkeypatch, recwarn):
    monkeypatch.setattr(plotting, "_chinese_font", lambda: (None, False))
    output = tmp_path / "fallback.png"

    plotting.plot_source_composition(range(3), [1, 2, 1], [0.2] * 3,
                                     [0.3] * 3, [1.5, 2.5, 1.5], output)

    _assert_png_closed(output)
    assert not [warning for warning in recwarn if "Glyph" in str(warning.message)]
