import pytest

from matcher.safety.fairness import evaluate_fairness


def test_equal_selection_rates_pass():
    records = (
        [{"group": "A", "selected": 1} for _ in range(8)]
        + [{"group": "B", "selected": 1} for _ in range(8)]
    )

    result = evaluate_fairness(records)

    assert result["passes_four_fifths"] is True
    assert result["impact_ratio"] == 1.0


def test_80_percent_selection_ratio_passes():
    records = (
        [{"group": "A", "selected": 1} for _ in range(8)]
        + [{"group": "A", "selected": 0} for _ in range(2)]
        + [{"group": "B", "selected": 1} for _ in range(10)]
    )

    result = evaluate_fairness(records)

    assert result["impact_ratio"] == pytest.approx(0.8)
    assert result["passes_four_fifths"] is True


def test_selection_ratio_below_80_percent_fails():
    records = (
        [{"group": "A", "selected": 1} for _ in range(7)]
        + [{"group": "A", "selected": 0} for _ in range(3)]
        + [{"group": "B", "selected": 1} for _ in range(10)]
    )

    result = evaluate_fairness(records)

    assert result["impact_ratio"] == pytest.approx(0.7)
    assert result["passes_four_fifths"] is False


def test_all_zero_selection_rates_do_not_divide_by_zero():
    records = [
        {"group": "A", "selected": 0},
        {"group": "B", "selected": 0},
    ]

    result = evaluate_fairness(records)

    assert result["impact_ratio"] == 1.0
    assert result["passes_four_fifths"] is True


def test_missing_field_is_rejected():
    with pytest.raises(ValueError):
        evaluate_fairness([{"group": "A", "selected": 1}, {"group": "B"}])


def test_one_group_is_rejected():
    with pytest.raises(ValueError):
        evaluate_fairness([{"group": "A", "selected": 1}])


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        evaluate_fairness(
            [{"group": "A", "selected": 1}, {"group": "B", "selected": 0}],
            threshold=0,
        )


def test_invalid_selection_value_is_rejected():
    with pytest.raises(ValueError):
        evaluate_fairness(
            [{"group": "A", "selected": 2}, {"group": "B", "selected": 1}]
        )
