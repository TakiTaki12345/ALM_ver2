import numpy as np
import pytest

from alm.banking.eve import economic_value, eve_changes, eve_outlier_test
from alm.banking.positions import FixedRateLoan, TermDeposit
from alm.core.curve import YieldCurve
from alm.scenarios.basel import basel_scenarios

CURVE = YieldCurve(tenors=[1, 5], rates=[0.02, 0.02])  # flat 2%

# Loan: 3 at 1Y, 103 at 2Y. Deposit: -101.5 at 1Y.
# Gaps: 9M-1Y (midpoint 0.875) = 3 - 101.5 = -98.5; 1.5Y-2Y (midpoint 1.75) = 103.
POSITIONS = [FixedRateLoan(100, 0.03, 2), TermDeposit(100, 0.015, 1)]


def eve_by_hand(r):
    return -98.5 * np.exp(-r * 0.875) + 103 * np.exp(-r * 1.75)


def test_economic_value_by_hand():
    # -98.5 * e^(-0.02 * 0.875) + 103 * e^(-0.02 * 1.75) = 2.6661
    assert economic_value(POSITIONS, CURVE) == pytest.approx(eve_by_hand(0.02))


def test_eve_change_by_hand():
    # +200 bp on a flat 2% curve: EVE at 4% - EVE at 2% = -1.7417
    changes = eve_changes(POSITIONS, CURVE, {"up": CURVE.shift(200), "none": CURVE})
    assert changes["up"] == pytest.approx(eve_by_hand(0.04) - eve_by_hand(0.02))
    assert changes["none"] == pytest.approx(0)


def test_eve_changes_for_the_six_basel_shocks():
    changes = eve_changes(POSITIONS, CURVE, basel_scenarios(CURVE, 200, 300, 150))
    assert len(changes) == 6
    assert changes["parallel_up"] < 0 < changes["parallel_down"]


def test_outlier_test():
    result = eve_outlier_test({"parallel_up": -20, "parallel_down": 5}, 100)
    assert result["worst_scenario"] == "parallel_up"
    assert result["max_loss"] == pytest.approx(20)
    assert result["ratio"] == pytest.approx(0.20)
    assert result["outlier"]


def test_outlier_test_without_losses():
    result = eve_outlier_test({"parallel_up": 3, "parallel_down": 5}, 100)
    assert result["max_loss"] == 0
    assert not result["outlier"]


def test_outlier_test_rejects_non_positive_capital():
    with pytest.raises(ValueError):
        eve_outlier_test({"parallel_up": -20}, 0)
