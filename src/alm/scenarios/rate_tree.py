import numpy as np


class RateTree:
    # A recombining binomial tree of short rates.
    # Node (i, j): time step i (0..n_steps), reached with j up-moves (0..i).
    #   r(i, j) = r0 * u**j * d**(i - j)
    # Up-then-down lands on the same node as down-then-up, so step i has
    # i + 1 nodes instead of 2**i.
    def __init__(self, r0, u, d, n_steps, p=0.5, dt=1.0):
        if not 0 <= p <= 1:
            raise ValueError("p must be a probability in [0, 1]")
        # Negative rates come from a negative r0, never a negative factor.
        if u <= 0 or d <= 0:
            raise ValueError("u and d must be positive")
        if u <= d:
            raise ValueError("up factor u must exceed down factor d")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if dt <= 0:
            raise ValueError("dt must be positive")

        self.r0 = r0
        self.u = u
        self.d = d
        self.n_steps = n_steps
        self.p = p
        self.dt = dt
        # rates[i] holds the i + 1 short rates at step i, bottom node first.
        self.rates = []
        for i in range(n_steps + 1):
            j = np.arange(i + 1)
            self.rates.append(r0 * u**j * d ** (i - j))

    def short_rate(self, i, j):
        if not 0 <= i <= self.n_steps:
            raise ValueError(f"step i must be in [0, {self.n_steps}]")
        if not 0 <= j <= i:
            raise ValueError(f"node j must be in [0, {i}] at step {i}")
        return float(self.rates[i][j])

    def node_count(self):
        # (n + 1)(n + 2) / 2 nodes in total.
        n = self.n_steps
        return (n + 1) * (n + 2) // 2


def price_bond(cashflow, tree):
    # A plain bond is a callable bond with no call dates.
    return price_bond_with_option(cashflow, tree, "call", {})


def price_bond_with_option(cashflow, tree, option_type, schedule):
    # Price a callable or putable bond by backward induction on the tree:
    #   hold(i, j) = CF(i) + exp(-r(i, j) * dt)
    #                * (p * V(i+1, j+1) + (1 - p) * V(i+1, j))
    #   callable (issuer decides): V = min(hold, strike)
    #   putable (holder decides):  V = max(hold, strike)
    # schedule maps a step to its strike, e.g. {3: 101.0, 4: 100.0}.
    if option_type == "call":
        decide = min
    elif option_type == "put":
        decide = max
    else:
        raise ValueError('option_type must be "call" or "put"')

    n = tree.n_steps
    for step in schedule:
        if not 0 <= step <= n:
            raise ValueError(f"option step {step} is outside [0, {n}]")

    # Put each cash flow on its tree step; times must be multiples of dt.
    cf_at_step = np.zeros(n + 1)
    for t, amount in zip(cashflow.times, cashflow.amounts, strict=True):
        step = round(t / tree.dt)
        if abs(t / tree.dt - step) > 1e-9:
            raise ValueError(f"cash flow time {t} is not a multiple of dt={tree.dt}")
        if step > n:
            raise ValueError(f"cash flow time {t} is beyond the last step {n}")
        cf_at_step[step] += amount

    # Last step: the cash flow paid there, then the exercise decision.
    values = np.full(n + 1, cf_at_step[n])
    if n in schedule:
        values = np.array([decide(v, schedule[n]) for v in values])

    # Fold back to the root one step at a time.
    for i in range(n - 1, -1, -1):
        next_values = values
        values = np.empty(i + 1)
        for j in range(i + 1):
            discount = np.exp(-tree.short_rate(i, j) * tree.dt)
            expected = tree.p * next_values[j + 1] + (1 - tree.p) * next_values[j]
            hold = cf_at_step[i] + discount * expected
            values[j] = decide(hold, schedule[i]) if i in schedule else hold

    return float(values[0])
