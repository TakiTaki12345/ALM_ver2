from alm.banking.gap import repricing_gap
from alm.core.cashflow import CashFlow


def economic_value(positions, curve):
    # EVE under the Basel standardized framework: the net cash flow (gap) of
    # each time bucket is discounted from the bucket midpoint t_k.
    # EVE = sum_k gap_k * exp(-r(t_k) * t_k)
    table = repricing_gap(positions, curve)
    return CashFlow(table["midpoints"], table["gap"]).present_value(curve)


def eve_changes(positions, curve, scenarios):
    # ΔEVE in each scenario = EVE on the shocked curve - EVE on the base curve.
    # Negative means a loss. `scenarios` is {name: shocked curve}, for example
    # basel_scenarios(curve, 200, 300, 150).
    # The positions also get the shocked curve, so rate-dependent cash flows
    # (prepayment, deposit runoff) are picked up once they are added.
    # There are no option positions yet, so there is no add-on for automatic
    # interest rate options.
    base = economic_value(positions, curve)
    return {
        name: economic_value(positions, shocked) - base
        for name, shocked in scenarios.items()
    }


def eve_outlier_test(changes, tier1_capital, threshold=0.15):
    # Basel outlier test: the largest EVE loss across the scenarios against
    # 15% of Tier 1 capital. If no scenario loses money, the loss is 0.
    # changes = {"parallel_up": -20, "parallel_down": 5}, tier1_capital = 100
    #   → worst "parallel_up", max loss 20, ratio 0.20, outlier True
    if tier1_capital <= 0:
        raise ValueError("tier1_capital must be positive")

    worst = min(changes, key=changes.get)
    max_loss = max(0.0, -changes[worst])
    return {
        "worst_scenario": worst,
        "max_loss": max_loss,
        "ratio": max_loss / tier1_capital,
        "outlier": max_loss > threshold * tier1_capital,
    }
