import numpy as np

from alm.banking.positions import OVERNIGHT

# Basel standardized time buckets (SRP31 Table 3): (upper bound, midpoint) in years.
# Each bucket is "lower < t <= upper", so a flow at exactly 1 year falls in
# 9M-1Y, not in 1Y-1.5Y. The midpoints are used for discounting in ΔEVE.
BASEL_BUCKETS = np.array(
    [
        (OVERNIGHT, 0.0028),  # overnight
        (1 / 12, 0.0417),  # O/N-1M
        (3 / 12, 0.1667),  # 1M-3M
        (6 / 12, 0.375),  # 3M-6M
        (9 / 12, 0.625),  # 6M-9M
        (1, 0.875),  # 9M-1Y
        (1.5, 1.25),  # 1Y-1.5Y
        (2, 1.75),  # 1.5Y-2Y
        (3, 2.5),  # 2Y-3Y
        (4, 3.5),  # 3Y-4Y
        (5, 4.5),  # 4Y-5Y
        (6, 5.5),  # 5Y-6Y
        (7, 6.5),  # 6Y-7Y
        (8, 7.5),  # 7Y-8Y
        (9, 8.5),  # 8Y-9Y
        (10, 9.5),  # 9Y-10Y
        (15, 12.5),  # 10Y-15Y
        (20, 17.5),  # 15Y-20Y
        (np.inf, 25),  # above 20Y
    ]
)


def repricing_gap(positions, curve):
    # Sum the repricing cash flows (principal and interest) of all positions in
    # each Basel bucket. Assets are positive and liabilities negative, so
    # gap = assets + liabilities.
    # [FixedRateLoan(100, 0.03, 1), DemandDeposit(100, "retail_transactional", 0.6, 3)]
    #   overnight: liabilities -40
    #   9M-1Y:     assets 103
    #   2Y-3Y:     liabilities -60
    upper, midpoints = BASEL_BUCKETS.T
    n = len(BASEL_BUCKETS)
    assets = np.zeros(n)
    liabilities = np.zeros(n)

    for position in positions:
        cf = position.cashflows(curve)
        # Bucket index of each flow: t <= 1/365 → 0, 1/365 < t <= 1/12 → 1, ...
        # The 1e-9 tolerance keeps a time computed as 1 - 11/12 = 0.08333333333333337
        # in the bucket that ends at 1/12 = 0.08333333333333333.
        k = np.digitize(cf.times - 1e-9, upper, right=True)
        assets += np.bincount(k, weights=np.maximum(cf.amounts, 0), minlength=n)
        liabilities += np.bincount(k, weights=np.minimum(cf.amounts, 0), minlength=n)

    gap = assets + liabilities
    return {
        "midpoints": midpoints,
        "assets": assets,
        "liabilities": liabilities,
        "gap": gap,
        "cumulative_gap": np.cumsum(gap),
    }
