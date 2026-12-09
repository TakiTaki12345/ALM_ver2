import pytest

from alm.banking.positions import (
    OVERNIGHT,
    DemandDeposit,
    FixedRateLoan,
    FloatingRateLoan,
    Position,
    TermDeposit,
)
from alm.core.curve import YieldCurve

CURVE = YieldCurve(tenors=[1, 5], rates=[0.02, 0.03])


def test_fixed_rate_loan_annual():
    # 3-year loan at 3%: coupons of 3, principal 100 at the end.
    cf = FixedRateLoan(100, 0.03, 3).cashflows(CURVE)
    assert list(cf.times) == [1.0, 2.0, 3.0]
    assert list(cf.amounts) == pytest.approx([3, 3, 103])


def test_fixed_rate_loan_semiannual():
    # Semiannual coupons of 100 * 0.04 / 2 = 2.
    cf = FixedRateLoan(100, 0.04, 1.5, frequency=2).cashflows(CURVE)
    assert list(cf.times) == pytest.approx([0.5, 1.0, 1.5])
    assert list(cf.amounts) == pytest.approx([2, 2, 102])


def test_fixed_rate_loan_short_first_period():
    # 2.5 years left: payments at 0.5, 1.5 and 2.5.
    cf = FixedRateLoan(100, 0.03, 2.5).cashflows(CURVE)
    assert list(cf.times) == pytest.approx([0.5, 1.5, 2.5])
    assert list(cf.amounts) == pytest.approx([3, 3, 103])


def test_floating_rate_loan_repays_at_next_reset():
    # 100 at 2% resetting in 3 months: 100 * (1 + 0.02 * 0.25) = 100.5.
    cf = FloatingRateLoan(100, 0.02, 0.25).cashflows(CURVE)
    assert list(cf.times) == [0.25]
    assert list(cf.amounts) == pytest.approx([100.5])


def test_term_deposit_is_an_outflow():
    # 100 at 1.5% for 2 years, simple interest: -103.
    cf = TermDeposit(100, 0.015, 2).cashflows(CURVE)
    assert list(cf.times) == [2.0]
    assert list(cf.amounts) == pytest.approx([-103])


def test_demand_deposit_split_into_core_and_non_core():
    cf = DemandDeposit(100, "retail_transactional", 0.6, 3).cashflows(CURVE)
    assert list(cf.times) == pytest.approx([OVERNIGHT, 3])
    assert list(cf.amounts) == pytest.approx([-40, -60])


def test_demand_deposit_at_the_basel_caps():
    # Wholesale caps: core ratio at most 50%, average maturity at most 4 years.
    cf = DemandDeposit(100, "wholesale", 0.5, 4).cashflows(CURVE)
    assert list(cf.times) == pytest.approx([OVERNIGHT, 4])
    assert list(cf.amounts) == pytest.approx([-50, -50])


def test_every_position_follows_the_interface():
    positions = [
        FixedRateLoan(100, 0.03, 3),
        FloatingRateLoan(100, 0.02, 0.25),
        TermDeposit(100, 0.015, 2),
        DemandDeposit(100, "retail_transactional", 0.6, 3),
    ]
    for position in positions:
        assert isinstance(position, Position)


def test_base_class_requires_cashflows():
    # A subclass that forgets to implement cashflows(curve) fails loudly.
    with pytest.raises(NotImplementedError):
        Position().cashflows(CURVE)


def test_rejects_invalid_input():
    invalid = [
        lambda: FixedRateLoan(0, 0.03, 3),
        lambda: FixedRateLoan(100, 0.03, 0),
        lambda: FixedRateLoan(100, 0.03, 3, frequency=0),
        lambda: FloatingRateLoan(100, 0.02, 0),
        lambda: TermDeposit(-100, 0.015, 2),
        lambda: TermDeposit(100, 0.015, 0),
        lambda: DemandDeposit(100, "savings", 0.6, 3),  # unknown category
        lambda: DemandDeposit(100, "retail_transactional", 0.95, 3),  # above 90%
        lambda: DemandDeposit(100, "retail_transactional", 0.6, 5.5),  # above 5Y
        lambda: DemandDeposit(100, "retail_non_transactional", 0.6, 4.6),  # above 4.5Y
        lambda: DemandDeposit(100, "wholesale", 0.6, 3),  # above 50%
        lambda: DemandDeposit(100, "retail_transactional", 0.6, 0),
    ]
    for make in invalid:
        with pytest.raises(ValueError):
            make()
