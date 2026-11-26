import numpy as np


def term_insurance(table, curve, age, n, benefit=1.0):
    # n-year term insurance: pays `benefit` at the end of the year of death,
    # if death happens within n years.
    # APV = sum_{k=1}^{n} v^k * {k-1}p_x * q_{x+k-1} * benefit
    if n < 1:
        raise ValueError("term n must be at least 1")

    ks = np.arange(1, n + 1)
    discounts = curve.discount_factor(ks)
    # Death in year k: survive k-1 years, then die in that year.
    death_probs = np.array(
        [table.survival(age, k - 1) * table.q_x(age + k - 1) for k in ks]
    )
    return float(np.sum(discounts * death_probs * benefit))


def whole_life_insurance(table, curve, age, benefit=1.0):
    # Whole life insurance: term insurance run to the end of the table.
    # SULT at 5%: whole_life_insurance(LifeTable.sult(), curve, 65) → 0.35477
    years_left = table.start_age + table.q.size - age
    if years_left < 1:
        raise ValueError(f"age {age} is at or beyond the end of the table")
    return term_insurance(table, curve, age, years_left, benefit=benefit)


def life_annuity_due(table, curve, age, n=None, payment=1.0):
    # Life annuity-due: pays `payment` at the start of each year while alive,
    # for n years, or for life if n is None.
    # APV = sum_{k=0}^{n-1} v^k * {k}p_x * payment
    # SULT at 5%: life_annuity_due(LifeTable.sult(), curve, 65) → 13.5498
    if n is None:
        n = table.start_age + table.q.size - age + 1
    if n < 1:
        raise ValueError("annuity term n must be at least 1")

    ks = np.arange(0, n)
    discounts = curve.discount_factor(ks)
    survival_probs = np.array([table.survival(age, k) for k in ks])
    return float(np.sum(discounts * survival_probs * payment))
