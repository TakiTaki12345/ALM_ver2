# ALM_ver2
Asset-liability management toolkit for banks and life insurers.

## Conventions

- Rates are decimals (0.02 = 2%), continuously compounded.
- Shocks are in basis points (100 bp = 0.01).
- Time is in years.

## Modules

### `alm.core.curve`

| Function | Description |
| --- | --- |
| `YieldCurve(tenors, rates)` | Zero-coupon yield curve. Zero rates are interpolated linearly and held flat outside the tenors. |
| `.zero_rate(t)` | Zero rate at time `t`. |
| `.discount_factor(t)` | Discount factor `exp(-r(t) * t)`. |
| `.forward_rate(t1, t2)` | Forward rate for the period from `t1` to `t2`. |
| `.shift(shocks_bp)` | New curve with a shock added: one number for a parallel shift, or one per tenor. |

### `alm.core.cashflow`

| Function | Description |
| --- | --- |
| `CashFlow(times, amounts)` | A stream of cash flows, sorted by time. Negative amounts are outflows. |
| `.present_value(curve)` | Present value under a yield curve. |
| `.merge(other)` | Combine two streams into one, e.g. assets and liabilities. |
| `.bucket(edges)` | Total amount in each time band, e.g. `edges=[0, 1, 5, np.inf]`. |

### `alm.core.risk`

| Function | Description |
| --- | --- |
| `macaulay_duration(cashflow, y)` | PV-weighted average time to cash flow, at a flat yield `y`. |
| `modified_duration(cashflow, y)` | Sensitivity of PV to `y`; equals Macaulay duration under continuous compounding. |
| `convexity(cashflow, y)` | Second-order sensitivity of PV to `y`. |
| `effective_duration(cashflow, curve, shift_bp=1)` | Duration from shifting the whole curve down and up by `shift_bp`. Works on any curve shape. |

### `alm.core.mortality`

| Function | Description |
| --- | --- |
| `LifeTable(q, start_age=0)` | Life table from annual mortality rates `q_x`. |
| `LifeTable.from_lx(lx, start_age=0)` | Build from numbers living `l_x`. |
| `LifeTable.sult()` | Default table: the SOA Standard Ultimate Life Table, ages 20 to 120. |
| `.q_x(age)`, `.p_x(age)` | Probability of dying / surviving within one year. |
| `.survival(age, t, assumption="udd")` | Probability of surviving `t` years. Fractional years use `"udd"` or `"constant_force"`. |
| `.deferred_death_prob(age, t, assumption="udd")` | Probability of dying within `t` years. |

### `alm.scenarios.basel`

| Function | Description |
| --- | --- |
| `basel_shocks(tenors, parallel_bp, short_bp, long_bp)` | The six Basel IRRBB standard shocks, in bp at each tenor. |
| `basel_scenarios(curve, parallel_bp, short_bp, long_bp, floor=None)` | `{scenario name: shocked curve}` for the six shocks. `floor` is an optional lower limit on post-shock rates (no higher than 0). |

The six scenarios are `parallel_up`, `parallel_down`, `steepener`, `flattener`, `short_up` and `short_down`. Shock sizes are passed in by the user: the Basel table has no TWD values, so state the source or assumption for the numbers you use.

### `alm.scenarios.rate_tree`

| Function | Description |
| --- | --- |
| `RateTree(r0, u, d, n_steps, p=0.5, dt=1.0)` | Recombining binomial tree of short rates, `r(i, j) = r0 * u**j * d**(i - j)`. |
| `.short_rate(i, j)` | Short rate at step `i`, node `j` (number of up-moves). |
| `.node_count()` | Total number of nodes, `(n + 1)(n + 2) / 2`. |
| `price_bond(cashflow, tree)` | Price a bond's cash flows by backward induction on the tree. |
| `price_bond_with_option(cashflow, tree, option_type, schedule)` | Price a callable (`"call"`) or putable (`"put"`) bond; `schedule` maps a step to its strike. |

### `alm.banking.positions`

Every position inherits from `Position` and overrides `.cashflows(curve)`, which returns a `CashFlow` (assets positive, liabilities negative). The curve is not used yet; it is part of the interface so that rate-dependent behavior can be added later. A new product only needs a new subclass.

| Function | Description |
| --- | --- |
| `FixedRateLoan(notional, rate, maturity, frequency=1)` | Bullet loan: coupons each period, principal at maturity. |
| `FloatingRateLoan(notional, rate, next_reset)` | Floating-rate loan, repaid with interest at the next reset date (Basel treatment). |
| `TermDeposit(amount, rate, maturity)` | Time deposit: principal plus simple interest paid at maturity. |
| `DemandDeposit(balance, category, core_ratio, core_maturity)` | Deposit with no fixed maturity: the non-core part leaves overnight, the core part at its average maturity. `ValueError` if the core ratio or average maturity is above the Basel cap for the category. |
| `CORE_DEPOSIT_CAPS` | Basel caps (SRP31 Table 4), `{category: (max core ratio, max average maturity)}`: `retail_transactional` 90% / 5 years, `retail_non_transactional` 70% / 4.5 years, `wholesale` 50% / 4 years. |

### `alm.banking.gap`

| Function | Description |
| --- | --- |
| `BASEL_BUCKETS` | The 19 Basel time buckets (SRP31 Table 3) as rows of `(upper bound, midpoint)`. A bucket is `lower < t <= upper`. |
| `repricing_gap(positions, curve)` | Repricing gap table: assets, liabilities, gap and cumulative gap in each Basel bucket, plus the bucket midpoints. Returns a dict of arrays. |

### `alm.banking.eve`

| Function | Description |
| --- | --- |
| `economic_value(positions, curve)` | EVE the Basel way: the gap in each bucket discounted from the bucket midpoint. |
| `eve_changes(positions, curve, scenarios)` | `{scenario name: ΔEVE}`, where ΔEVE = EVE on the shocked curve − EVE on the base curve (negative = loss). `scenarios` is `{name: curve}`, e.g. from `basel_scenarios`. |
| `eve_outlier_test(changes, tier1_capital, threshold=0.15)` | Largest EVE loss across the scenarios against 15% of Tier 1 capital. Returns the worst scenario, the loss, the loss / Tier 1 ratio and whether the bank is an outlier. |

### `alm.insurance.life_insurance`

| Function | Description |
| --- | --- |
| `term_insurance(table, curve, age, n, benefit=1.0)` | Actuarial present value of an n-year term insurance, paid at the end of the year of death. |
| `whole_life_insurance(table, curve, age, benefit=1.0)` | Actuarial present value of a whole life insurance (term insurance to the end of the table). |
| `life_annuity_due(table, curve, age, n=None, payment=1.0)` | Actuarial present value of a life annuity paid at the start of each year while alive; for life if `n` is None. |

### `alm.analysis.immunization`

| Function | Description |
| --- | --- |
| `Bond(cashflow, y)` | A bond at a flat yield `y`, with `.pv`, `.duration` and `.convexity`. |
| `immunize(liability, bonds, y, allow_short=False)` | Choose how much PV to put into each bond so the portfolio matches the liability's PV and duration, with the highest convexity (a linear program). Returns weights, convexities and whether the solver succeeded. |

## Notebooks

Each notebook shows the basic functions first, then how the modules work together.

| Notebook | Basic functions | How the modules work together |
| --- | --- | --- |
| [01 Curves and cash flows](notebooks/01_curves_and_cashflows.ipynb) | Zero rates, discount factors, forward rates, `shift`; `CashFlow` PV, `merge`, `bucket` | A bond and two deposits merged into one net cash flow, then grouped into a repricing gap table |
| [02 Interest rate risk](notebooks/02_interest_rate_risk.ipynb) | Duration, convexity, effective duration; the six Basel shocks and the floor | A small bank's ΔEVE under each Basel shock, checked against its equity duration |
| [03 Life insurance](notebooks/03_life_insurance.ipynb) | SULT table, survival, insurance and annuity prices, net premiums (checked against published SULT values) | An annuity block turned into a `CashFlow`, with its duration and its value under the Basel shocks |
| [04 End-to-end ALM](notebooks/04_end_to_end_alm.ipynb) | Rate tree; plain, callable and putable bonds | The annuity liability immunized with zero-coupon bonds, then stress-tested with parallel moves and the Basel shocks |
| [05 Bank IRRBB](notebooks/05_bank_irrbb.ipynb) | Banking positions, the Basel repricing gap table, ΔEVE under the six shocks, the outlier test, the deposit caps | Each bucket's share of the worst ΔEVE, and how the core deposit maturity assumption decides whether the bank is an outlier |

## Example

```python
from alm.core.cashflow import CashFlow
from alm.core.curve import YieldCurve
from alm.core.risk import effective_duration
from alm.scenarios.basel import basel_scenarios

curve = YieldCurve(tenors=[1, 5, 10], rates=[0.015, 0.02, 0.025])
bond = CashFlow(times=[1, 2, 3], amounts=[5, 5, 105])

bond.present_value(curve)  # 109.40
effective_duration(bond, curve)  # 2.87

base = bond.present_value(curve)
for name, shocked in basel_scenarios(curve, 200, 300, 150).items():
    print(name, bond.present_value(shocked) - base)
# parallel_up -6.09, parallel_down 6.46, steepener 1.37, ...
```

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -m pytest
```