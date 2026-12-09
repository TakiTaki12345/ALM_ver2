import math

import numpy as np

from alm.core.cashflow import CashFlow

# Sign convention: assets are positive cash flows, liabilities negative.
OVERNIGHT = 1 / 365

# Basel caps on core demand deposits, by category (SRP31 Table 4):
#   category: (max core ratio, max average maturity of the core part in years)
CORE_DEPOSIT_CAPS = {
    "retail_transactional": (0.90, 5.0),
    "retail_non_transactional": (0.70, 4.5),
    "wholesale": (0.50, 4.0),
}


class Position:
    # Base class for every banking position.
    # A subclass overrides cashflows(curve) and returns a CashFlow.
    # Today's products ignore the curve, but the argument is part of the
    # interface so that rate-dependent behavior (prepayment, deposit runoff)
    # can be added later without changing the code that calls it.
    def cashflows(self, curve):
        raise NotImplementedError("subclasses must implement cashflows(curve)")


class FixedRateLoan(Position):
    # A bullet loan: coupons of notional * rate / frequency, principal at maturity.
    # Payments are counted back from maturity, so a remaining life that is not a
    # whole number of periods starts with a shorter first period.
    # FixedRateLoan(100, 0.03, 2.5).cashflows(curve)
    #   → times [0.5, 1.5, 2.5], amounts [3, 3, 103]
    def __init__(self, notional, rate, maturity, frequency=1):
        if notional <= 0:
            raise ValueError("notional must be positive")
        if maturity <= 0:
            raise ValueError("maturity must be positive")
        if frequency < 1:
            raise ValueError("frequency must be at least 1")

        self.notional = notional
        self.rate = rate
        self.maturity = maturity
        self.frequency = frequency

    def cashflows(self, curve):
        n = math.ceil(self.maturity * self.frequency - 1e-9)
        times = self.maturity - np.arange(n)[::-1] / self.frequency
        amounts = np.full(n, self.notional * self.rate / self.frequency)
        amounts[-1] += self.notional
        return CashFlow(times, amounts)


class FloatingRateLoan(Position):
    # A floating-rate loan, treated the Basel way: at the next reset date the
    # rate resets to the market, so the loan behaves like a loan that repays
    # notional plus interest at that date. No forward rates are needed.
    # FloatingRateLoan(100, 0.02, 0.25).cashflows(curve)
    #   → times [0.25], amounts [100.5]
    def __init__(self, notional, rate, next_reset):
        if notional <= 0:
            raise ValueError("notional must be positive")
        if next_reset <= 0:
            raise ValueError("next_reset must be positive")

        self.notional = notional
        self.rate = rate
        self.next_reset = next_reset

    def cashflows(self, curve):
        amount = self.notional * (1 + self.rate * self.next_reset)
        return CashFlow([self.next_reset], [amount])


class TermDeposit(Position):
    # A time deposit: the bank repays principal plus simple interest at maturity.
    # TermDeposit(100, 0.015, 2).cashflows(curve) → times [2], amounts [-103]
    def __init__(self, amount, rate, maturity):
        if amount <= 0:
            raise ValueError("amount must be positive")
        if maturity <= 0:
            raise ValueError("maturity must be positive")

        self.amount = amount
        self.rate = rate
        self.maturity = maturity

    def cashflows(self, curve):
        repayment = self.amount * (1 + self.rate * self.maturity)
        return CashFlow([self.maturity], [-repayment])


class DemandDeposit(Position):
    # A demand deposit with no fixed maturity, split into two parts:
    #   non-core: can leave at any time, so it is repaid overnight;
    #   core:     stable, so it is repaid at its average maturity.
    # The core ratio and average maturity may not exceed the Basel caps for the
    # deposit's category (CORE_DEPOSIT_CAPS).
    # DemandDeposit(100, "retail_transactional", 0.6, 3).cashflows(curve)
    #   → times [1/365, 3], amounts [-40, -60]
    def __init__(self, balance, category, core_ratio, core_maturity):
        if balance <= 0:
            raise ValueError("balance must be positive")
        if category not in CORE_DEPOSIT_CAPS:
            raise ValueError(f"category must be one of {list(CORE_DEPOSIT_CAPS)}")

        max_ratio, max_maturity = CORE_DEPOSIT_CAPS[category]
        if not 0 <= core_ratio <= max_ratio:
            raise ValueError(f"core_ratio must be between 0 and {max_ratio}")
        if not OVERNIGHT < core_maturity <= max_maturity:
            raise ValueError(
                f"core_maturity must be above overnight and at most {max_maturity}"
            )

        self.balance = balance
        self.category = category
        self.core_ratio = core_ratio
        self.core_maturity = core_maturity

    def cashflows(self, curve):
        core = self.balance * self.core_ratio
        non_core = self.balance - core
        return CashFlow([OVERNIGHT, self.core_maturity], [-non_core, -core])
