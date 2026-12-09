import pytest

from alm.banking.gap import repricing_gap
from alm.banking.positions import (
    DemandDeposit,
    FixedRateLoan,
    FloatingRateLoan,
    TermDeposit,
)
from alm.core.curve import YieldCurve

CURVE = YieldCurve(tenors=[1, 5], rates=[0.02, 0.03])


def test_flow_on_a_bucket_edge_falls_in_the_earlier_bucket():
    # Buckets are "lower < t <= upper":
    # reset at 3M → bucket 2 (1M-3M); payment at 1Y → bucket 5 (9M-1Y).
    positions = [FloatingRateLoan(100, 0.02, 0.25), FixedRateLoan(100, 0.03, 1)]
    table = repricing_gap(positions, CURVE)
    assert table["assets"][2] == pytest.approx(100.5)
    assert table["assets"][5] == pytest.approx(103)
    assert table["assets"].sum() == pytest.approx(203.5)


def test_monthly_payment_falls_in_the_one_month_bucket():
    # The first payment of a 1-year monthly loan is at 1 - 11/12, which is 1/12
    # up to rounding: bucket 1 (O/N-1M), coupon 100 * 0.12 / 12 = 1.
    table = repricing_gap([FixedRateLoan(100, 0.12, 1, frequency=12)], CURVE)
    assert table["assets"][1] == pytest.approx(1)


def test_non_core_deposits_are_overnight():
    table = repricing_gap([DemandDeposit(100, "retail_transactional", 0.6, 3)], CURVE)
    assert table["liabilities"][0] == pytest.approx(-40)  # overnight
    assert table["liabilities"][8] == pytest.approx(-60)  # 2Y-3Y


def test_gap_and_cumulative_gap():
    # Loan: 3 at 1Y, 103 at 2Y. Deposit: -100 * (1 + 0.015) = -101.5 at 1Y.
    positions = [FixedRateLoan(100, 0.03, 2), TermDeposit(100, 0.015, 1)]
    table = repricing_gap(positions, CURVE)
    assert table["gap"][5] == pytest.approx(3 - 101.5)  # 9M-1Y
    assert table["gap"][7] == pytest.approx(103)  # 1.5Y-2Y
    assert table["cumulative_gap"][-1] == pytest.approx(3 - 101.5 + 103)


def test_flows_beyond_20_years_fall_in_the_last_bucket():
    table = repricing_gap([FixedRateLoan(100, 0.0, 30)], CURVE)
    assert len(table["midpoints"]) == 19
    assert table["midpoints"][-1] == 25
    assert table["assets"][-1] == pytest.approx(100)
