from src.notification import _temperature_caveat_line


def test_caveat_zh_states_lag_and_no_reverse_trade():
    line = _temperature_caveat_line("zh")
    assert "不是预测" in line
    assert "反转段" in line
    assert "不等于反手做空" in line
    assert "不构成任何操作含义" in line


def test_caveat_en_and_ko():
    assert "not a forecast" in _temperature_caveat_line("en")
    assert "예측이 아닙니다" in _temperature_caveat_line("ko")
