"""Futures in the accounting engine and allocations over futures products (B10)."""

import numpy as np
import pytest

import quantbacktest as qb

MULTIPLIER = 50.0


def futures_market(days=260, contracts=5, every=63, seed=3):
    """A spot index and quarterly futures on it at cost of carry."""
    rng = np.random.default_rng(seed)
    total = max(days, contracts * every + 1)
    dates = np.arange("2021-01-01", "2024-12-31", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:total]
    spot = 4000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.011, total))
    gap = np.diff(dates).astype("int64")
    rate = np.concatenate([[0.0], 0.04 * gap / 360.0])
    close = np.full((total, 1 + contracts), np.nan)
    close[:, 0] = spot
    expiry_rows = [(c + 1) * every for c in range(contracts)]
    for c, row in enumerate(expiry_rows):
        growth = np.array([np.prod(1.0 + rate[t + 1 : row + 1]) for t in range(row)])
        close[:row, 1 + c] = spot[:row] * growth
    instruments = {
        "kind": ["equity"] + ["future"] * contracts,
        "multiplier": [1.0] + [MULTIPLIER] * contracts,
        "expiry": [None] + [dates[row] for row in expiry_rows],
        "final_settlement": [np.nan] + [spot[row] for row in expiry_rows],
        "initial_margin": [np.nan] + [0.06] * contracts,
        "maintenance_margin": [np.nan] + [0.05] * contracts,
    }
    return dates[:days], close[:days], rate[:days], instruments


def kwargs(instruments, rate, **overrides):
    out = dict(
        method="equal_weight",
        lookback=20,
        rebalance="monthly",
        initial_capital=1e7,
        proportional_cost=0.0001,
        cash_rate=rate,
        instruments=instruments,
        futures_roots={"ES": [1, 2, 3, 4, 5]},
        roll_days_before_expiry=8,
        cost_per_unit=[0.0, 2.5, 2.5, 2.5, 2.5, 2.5],
    )
    out.update(overrides)
    return out


def test_allocation_over_a_product_rolls_and_conserves_value():
    dates, close, rate, instruments = futures_market()
    result = qb.run_allocation(dates, close, **kwargs(instruments, rate))
    strategy = result["strategy"]
    assert result["allocations"]["columns"] == [0, "ES"]
    assert result["allocations"]["weights"].shape[1] == 2
    status = strategy["journal"]["status"]
    assert "expired" not in status and "rejected_expired" not in status
    # Both legs of each roll are in the journal.
    assets = strategy["journal"]["asset"]
    assert len(set(assets[assets > 0])) >= 3
    change = np.diff(strategy["value"])
    explained = (
        strategy["position_pnl"]
        + strategy["dividends"]
        + strategy["interest"]
        - strategy["costs"]
        - strategy["borrow_cost"]
    )[1:]
    assert np.allclose(change, explained, rtol=0, atol=1e-5)
    held = strategy["shares"][:, 1:]
    assert np.array_equal(held, np.round(held))
    assert (strategy["initial_margin"][30:] > 0).all()
    assert "variation margin" in result["conventions"]["futures"]
    # The per-contract fee is charged on every futures fill.
    journal = strategy["journal"]
    futures = journal["asset"] > 0
    expected = (
        2.5 * np.abs(journal["quantity"][futures])
        + 0.0001
        * np.abs(journal["quantity"][futures])
        * journal["price"][futures]
        * MULTIPLIER
    )
    assert np.allclose(journal["cost"][futures], expected)


def test_decision_at_over_a_product():
    dates, close, rate, instruments = futures_market()
    args = kwargs(instruments, rate, rebalance=10)
    result = qb.run_allocation(dates, close, **args)
    decided = {d: k for k, d in enumerate(result["allocations"]["dates"])}
    names = ["SPX"] + [f"ES{c}" for c in range(5)]
    for day in dates[25::9]:
        d = qb.decision_at(dates, close, as_of=day, assets=names, **args)
        assert d["columns"] == ["SPX", "ES"]
        assert d["rebalances"] == (day in decided)
        if d["rebalances"]:
            expected = result["allocations"]["weights"][decided[day]]
            assert np.array_equal(d["weights"], expected, equal_nan=True)
            assert set(d["weights_by_asset"]) == {"SPX", "ES"}


def test_futures_need_a_declared_book_and_roll():
    dates, close, rate, instruments = futures_market()
    with pytest.raises(qb.Error, match="futures book"):
        qb.run_allocation(
            dates,
            close,
            **kwargs(
                instruments, rate, futures_roots=None, roll_days_before_expiry=None
            ),
        )
    with pytest.raises(qb.Error, match="roll_days_before_expiry"):
        qb.run_allocation(
            dates, close, **kwargs(instruments, rate, roll_days_before_expiry=None)
        )
    broken = dict(instruments, maintenance_margin=[np.nan] + [0.07] * 5)
    with pytest.raises(qb.Error, match="maintenance margin cannot be above"):
        qb.run_allocation(dates, close, **kwargs(broken, rate))


def test_grid_over_a_product():
    dates, close, rate, instruments = futures_market()
    args = kwargs(instruments, rate)
    for key in ("method", "lookback", "rebalance"):
        args.pop(key)
    grid = [
        {"method": "equal_weight", "lookback": 20, "rebalance": "monthly"},
        {"method": "minimum_variance", "lookback": 40, "rebalance": 21},
    ]
    result = qb.run_allocation_grid(dates, close, grid=grid, **args)
    assert result["returns"].shape == (len(dates) - 1, 2)
    single = qb.run_allocation(dates, close, **kwargs(instruments, rate))
    value = single["strategy"]["value"]
    assert np.allclose(
        result["returns"][:, 0], value[1:] / value[:-1] - 1.0, rtol=0, atol=1e-12
    )


def two_products(days=280, contracts=6, every=63, seed=7):
    """An equity, and two products: one rising in contango (negative carry),
    one falling in backwardation (positive carry), quarterly contracts."""
    rng = np.random.default_rng(seed)
    total = max(days, contracts * every + 1)
    dates = np.arange("2021-01-01", "2025-12-31", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:total]
    gap = np.diff(dates).astype("int64")
    rate = np.concatenate([[0.0], 0.04 * gap / 360.0])
    up = 4000.0 * np.cumprod(1.0 + rng.normal(0.002, 0.008, total))
    down = 80.0 * np.cumprod(1.0 + rng.normal(-0.002, 0.012, total))
    close = np.full((total, 1 + 2 * contracts), np.nan)
    close[:, 0] = 100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, total))
    expiry_rows = [(c + 1) * every for c in range(contracts)]
    for c, row in enumerate(expiry_rows):
        growth = np.array([np.prod(1.0 + rate[t + 1 : row + 1]) for t in range(row)])
        tau = (dates[row] - dates[:row]).astype("int64") / 365.0
        close[:row, 1 + c] = up[:row] * growth
        # A convenience yield of 20 % a year: the curve slopes down.
        close[:row, 1 + contracts + c] = down[:row] * growth * np.exp(-0.20 * tau)
    instruments = {
        "kind": ["equity"] + ["future"] * (2 * contracts),
        "multiplier": [1.0] + [MULTIPLIER] * (2 * contracts),
        "expiry": [None] + [dates[row] for row in expiry_rows] * 2,
        "final_settlement": [np.nan]
        + [up[row] for row in expiry_rows]
        + [down[row] for row in expiry_rows],
        "initial_margin": [np.nan] + [0.06] * (2 * contracts),
        "maintenance_margin": [np.nan] + [0.05] * (2 * contracts),
    }
    roots = {
        "UP": list(range(1, 1 + contracts)),
        "DN": list(range(1 + contracts, 1 + 2 * contracts)),
    }
    return dates[:days], close[:days], rate[:days], instruments, roots


def run_on_products(script, **overrides):
    dates, close, rate, instruments, roots = two_products()
    arguments = dict(
        initial_capital=1e7,
        cash_rate=rate,
        borrow_rate=np.full(len(dates), 0.01 / 252.0),
        instruments=instruments,
        futures_roots=roots,
        roll_days_before_expiry=8,
        allow_short=True,
        allow_borrowing=True,
    )
    arguments.update(overrides)
    return qb.run_strategy(script, dates, close, **arguments)


def test_time_series_momentum_and_carry_on_futures_products():
    # Time-series momentum on the products (B12): long the rising one, short
    # the falling one, whatever the equity does.
    trend = run_on_products(
        'strategy "Trend"\nuniverse all\nschedule rebalance monthly\n'
        "portfolio ts_momentum(lookback=3m, target=40%, center_of_mass=20d, window=63d)\n"
    )
    columns = trend["allocations"]["columns"]
    assert columns == [0, "UP", "DN"]
    weights = trend["allocations"]["weights"]
    assert len(weights) >= 4
    assert (weights[:, 1] > 0.0).all() and (weights[:, 2] < 0.0).all()
    assert "Moskowitz, Ooi and Pedersen" in trend["read_back"]
    # Carry (Koijen et al. 2018) from the two nearest contracts: the product in
    # backwardation has the positive carry and is bought, the one in contango
    # is sold; the equity has no carry and is not held.
    carry = run_on_products(
        'strategy "Carry"\nuniverse all\nschedule rebalance monthly\n'
        "signal c = carry()\n"
        "portfolio long_short(c, long=top 50%, short=bottom 50%, window=21d)\n"
    )
    weights = carry["allocations"]["weights"]
    assert len(weights) >= 4
    assert (weights[:, 0] == 0.0).all()
    assert (weights[:, 1] < 0.0).all() and (weights[:, 2] > 0.0).all()
    assert "Koijen, Moskowitz, Pedersen and Vrugt (2018)" in carry["read_back"]
