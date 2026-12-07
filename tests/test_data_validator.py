from pathlib import Path

import pytest

from src.data_validator import load_event


DATA = Path(__file__).resolve().parent / "data"


def test_validator_accepts_normal_sample_without_modifying_rows():
    frame, issues = load_event(DATA / "event1_正常.csv")

    assert issues == []
    assert len(frame) == 40
    assert frame["面雨量P(mm)"].sum() == pytest.approx(104.0)


def test_validator_reports_empty_and_minus_999_missing_values():
    frame, issues = load_event(DATA / "event1_缺测.csv")
    missing = [issue for issue in issues if issue.startswith("缺测")]

    assert len(frame) == 40
    assert len(missing) == 2
    assert any("P_白沙" in issue and "空值" in issue for issue in missing)
    assert any("-999" in issue for issue in missing)


def test_validator_reports_negative_rainfall_but_preserves_it():
    frame, issues = load_event(DATA / "event1_负值.csv")
    negative = [issue for issue in issues if issue.startswith("负值")]

    assert len(negative) == 1
    assert "P_龙潭" in negative[0] and "-2.5" in negative[0]
    assert (frame["P_龙潭(mm)"] == -2.5).sum() == 1


def test_validator_reports_time_reversal_and_irregular_interval():
    _, issues = load_event(DATA / "event1_乱序.csv")
    disorder = [issue for issue in issues if issue.startswith("乱序")]

    assert any("时间回退" in issue for issue in disorder)
    assert any("间隔" in issue for issue in disorder)


def test_validator_strict_mode_raises_with_all_issue_context():
    with pytest.raises(ValueError, match="数据校验未通过") as exc_info:
        load_event(DATA / "event1_缺测.csv", strict=True)

    assert "缺测" in str(exc_info.value)
    assert "P_白沙" in str(exc_info.value)
