from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from alm.core.curve import YieldCurve
from alm.core.risk import convexity, macaulay_duration


class Bond:
    # A bond seen through its cash flows at a single flat yield y.
    def __init__(self, cashflow, y):
        self.cashflow = cashflow
        self.y = y

    @property
    def pv(self):
        flat_curve = YieldCurve(tenors=[1, 2], rates=[self.y, self.y])
        return self.cashflow.present_value(flat_curve)

    @property
    def duration(self):
        return macaulay_duration(self.cashflow, self.y)

    @property
    def convexity(self):
        return convexity(self.cashflow, self.y)


@dataclass
class PortfolioResult:
    weights: np.ndarray  # PV amount put into each bond
    asset_convexity: float
    liability_convexity: float
    convexity_satisfied: bool  # asset convexity >= liability convexity?
    success: bool  # did the solver find a feasible portfolio?
    message: str


def immunize(liability, bonds, y, allow_short=False):
    # Redington immunization with N bonds, solved as a linear program:
    #   maximize    sum_i w_i * C_i              (portfolio convexity)
    #   subject to  sum_i w_i       = PV_L       (PV match)
    #               sum_i w_i * D_i = PV_L * D_L (duration match)
    #               w_i >= 0                     (unless allow_short)
    # w_i is the PV amount put into bond i.
    if len(bonds) < 2:
        raise ValueError("immunization requires at least two bonds")

    flat_curve = YieldCurve(tenors=[1, 2], rates=[y, y])
    pv_l = liability.present_value(flat_curve)
    d_l = macaulay_duration(liability, y)
    c_l = convexity(liability, y)

    durations = np.array([b.duration for b in bonds])
    convexities = np.array([b.convexity for b in bonds])

    A_eq = np.vstack([np.ones(len(bonds)), durations])
    b_eq = np.array([pv_l, pv_l * d_l])
    lower = None if allow_short else 0.0
    bounds = [(lower, None)] * len(bonds)
    # linprog minimizes, so negate the convexities to maximize them.
    result = linprog(-convexities, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not result.success:
        return PortfolioResult(
            weights=np.full(len(bonds), np.nan),
            asset_convexity=np.nan,
            liability_convexity=c_l,
            convexity_satisfied=False,
            success=False,
            message=result.message,
        )

    weights = np.asarray(result.x, dtype=float)
    asset_convexity = float(np.dot(weights, convexities) / pv_l)
    return PortfolioResult(
        weights=weights,
        asset_convexity=asset_convexity,
        liability_convexity=c_l,
        convexity_satisfied=asset_convexity >= c_l - 1e-9,
        success=True,
        message=result.message,
    )
