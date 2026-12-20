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


@pytest.mark.parametrize(
    "portfolio, product, sign",
    [
        ("equal_weight(window=21d)", "UP", 1.0),
        (
            "ts_momentum(lookback=3m, target=40%, center_of_mass=20d, window=63d)",
            "DN",
            -1.0,
        ),
    ],
)
def test_a_product_that_rolls_out_of_the_universe_is_closed(portfolio, product, sign):
    """Issue #78: the next contract is not a member on the day of the roll.
    The position, long or short, is closed there instead of stopping the run,
    and a rebalancing opens it again once its active contract is a member."""
    dates, close, _, instruments, roots = two_products()
    # The contract left out is the third: the short has its signal by then.
    before, out, after = roots[product][1:4]
    members = np.ones(close.shape, dtype=bool)
    members[:, out] = False
    script = (
        f'strategy "t"\nuniverse u\nschedule rebalance monthly\nportfolio {portfolio}\n'
    )
    result = run_on_products(script, universes={"u": members})
    shares = result["strategy"]["shares"]

    # Held to the roll, never in the contract left out, then in the next one.
    assert (shares[:, out] == 0.0).all()
    held = np.flatnonzero(shares[:, before])
    assert (np.sign(shares[held, before]) == sign).all()
    expiry = np.datetime64(instruments["expiry"][before])
    roll = np.flatnonzero((expiry - dates).astype("int64") <= 8)[0]
    # Decided at the close of the roll day, executed on the next one.
    assert held[-1] == roll
    again = np.flatnonzero(shares[:, after])
    assert len(again) and again[0] > roll + 20
    product_shares = shares[:, roots[product]]
    assert (product_shares[roll + 1 : again[0]] == 0.0).all()

    # With every contract a member, the same script rolls into it.
    everyone = run_on_products(
        script, universes={"u": np.ones(close.shape, dtype=bool)}
    )
    assert everyone["strategy"]["shares"][roll + 1, out] * sign > 0.0


# ---- Tables by column of the data, read by a strategy over products (#77) ----
#
# The strategy sees E0, E1, E2, UP, DN; the tables have one column per equity
# and per contract, in any order. Every reader must give the same answer in
# each layout: an equity reads its own column, a product its active contract.

EQUITIES, CONTRACTS = 3, 6
UP = list(range(EQUITIES, EQUITIES + CONTRACTS))
DN = list(range(EQUITIES + CONTRACTS, EQUITIES + 2 * CONTRACTS))
LAYOUTS = {
    "equities_first": [0, 1, 2, *UP, *DN],
    "futures_first": [*UP, *DN, 0, 1, 2],
    "interleaved": [0, *DN, 1, *UP, 2],
}
MONTHLY = 'strategy "t"\nuniverse {}\nschedule rebalance monthly\n'


class Products:
    """Three equities near 200, 500 and 1000 with a split and dividends, UP
    near 4000 and DN near 80. `order` lists the columns of the first layout in
    the order the data have them."""

    def __init__(self, order):
        self.order = np.array(order)
        self.dates, close, self.rate, instruments, _ = two_products()
        days = len(self.dates)
        noise = np.random.default_rng(77).normal(0.0, 0.004, (days, EQUITIES))
        equities = np.array([200.0, 500.0, 1000.0]) * np.cumprod(1.0 + noise, axis=0)
        self.split_row = 100
        equities[self.split_row :, 1] /= 2.0
        table = np.hstack([equities, close[:, 1:]])
        at = {c: int(np.flatnonzero(self.order == c)[0]) for c in range(table.shape[1])}
        self.at = at
        self.close = table[:, self.order]
        specs = {k: [v[0]] * EQUITIES + list(v[1:]) for k, v in instruments.items()}
        fee = np.full(table.shape, 0.01 / 252.0)
        fee[:, 0] = 0.05 / 252.0
        self.arguments = dict(
            initial_capital=1e8,
            cash_rate=self.rate,
            borrow_rate=fee[:, self.order],
            instruments={k: [v[c] for c in order] for k, v in specs.items()},
            futures_roots={"UP": [at[c] for c in UP], "DN": [at[c] for c in DN]},
            roll_days_before_expiry=8,
            allow_short=True,
            allow_borrowing=True,
            splits=([at[1]], self.dates[[self.split_row]], [2.0]),
            dividends=([at[0], at[2]], self.dates[[130, 200]], [4.0, 10.0]),
        )

    def run(self, script, **tables):
        return qb.run_strategy(
            script, self.dates, self.close, **self.arguments, **tables
        )

    def weights(self, script, **tables):
        result = self.run(script, **tables)
        # The last rebalancing is also the decision at its date.
        record = result["allocations"]
        decision = qb.decide_strategy(
            script,
            self.dates,
            self.close,
            as_of=record["dates"][-1],
            **self.arguments,
            **tables,
        )
        assert len(record["dates"]) >= 8
        assert np.array_equal(decision["weights"], record["weights"][-1])
        return record["weights"]


@pytest.fixture(params=LAYOUTS, name="products")
def products_fixture(request):
    return Products(LAYOUTS[request.param])


def test_membership_of_one_equity_holds_it_on_every_rebalancing():
    """The example of #77: it was held on 4 rebalancing days of 11."""
    dates, close, rate, instruments = futures_market()
    members = np.zeros(close.shape, dtype=bool)
    members[:, 0] = True
    result = qb.run_strategy(
        MONTHLY.format("all")
        + 'portfolio equal_weight(where=membership("m"), window=21d)\non_undefined cash\n',
        dates,
        close,
        universes={"m": members},
        initial_capital=1e7,
        cash_rate=rate,
        instruments=instruments,
        futures_roots={"ES": [1, 2, 3, 4, 5]},
        roll_days_before_expiry=8,
    )
    weights = result["allocations"]["weights"]
    assert len(weights) == 11
    assert (weights == [1.0, 0.0]).all()


def test_membership_is_the_universe_on_products(products):
    """`where=membership(u)` is `universe u`, which RootMarket maps itself."""
    rng = np.random.default_rng(5)
    days = len(products.dates)
    table = np.repeat(rng.random((14, EQUITIES + 2 * CONTRACTS)) < 0.6, 20, axis=0)
    table[:, 1] = True
    # A contract is a member only around the time it is active (it expires
    # every 63 rows); DN leaves between two rolls.
    table[:, EQUITIES:] = False
    for c in range(CONTRACTS):
        table[max(0, 63 * c - 20) : 63 * (c + 1), UP[c]] = True
        table[max(0, 63 * c - 20) : min(days, 63 * c + 30), DN[c]] = True
    members = table[:, products.order]
    portfolio = "portfolio equal_weight({}window=21d)\n"
    a = products.weights(
        MONTHLY.format("all") + portfolio.format('where=membership("u"), '),
        universes={"u": members},
    )
    b = products.weights(
        MONTHLY.format("u") + portfolio.format(""), universes={"u": members}
    )
    assert np.array_equal(a, b)
    assert len(np.unique(a > 0.0, axis=0)) > 2


@pytest.mark.parametrize("by_date", [False, True])
def test_groups_on_products(products, by_date):
    # {E0, E1, DN} and {E2, UP}: the lowest prices are DN and E2.
    sector = np.array([0, 0, 1] + [1] * CONTRACTS + [0] * CONTRACTS)
    script = MONTHLY.format("all") + (
        "portfolio equal_weight(where=bottom(price(), 1, within=sector), window=21d)\n"
    )
    table = np.tile(sector, (len(products.dates), 1)) if by_date else sector
    expected = np.array([0.0, 0.0, 0.5, 0.0, 0.5])
    weights = products.weights(script, groups={"sector": table[..., products.order]})
    assert (weights == expected).all()
    if by_date:
        # DN leaves its group, and UP joins it, on one date: {E0, E1, UP}
        # and {E2}.
        change = 150
        table[change:, UP], table[change:, DN] = 0, -1
        result = products.run(script, groups={"sector": table[:, products.order]})
        record = result["allocations"]
        after = record["dates"] >= products.dates[change]
        assert (record["weights"][~after] == expected).all()
        # E1 trades at half its price after the split: near 250, E0 near 200.
        assert (record["weights"][after] == [0.5, 0.0, 0.5, 0.0, 0.0]).all()


@pytest.mark.parametrize("by_date", [False, True])
def test_sector_neutrality_on_products(products, by_date):
    # By price, DN < E0 (E1 after its split is between) < E2 < UP. The sectors
    # {DN, E2} and {E0, UP} each hold one long and one short.
    sector = np.array([1, -1, 0] + [1] * CONTRACTS + [0] * CONTRACTS)
    table = np.tile(sector, (len(products.dates), 1)) if by_date else sector
    weights = products.weights(
        MONTHLY.format("all") + "portfolio rank_weights(price(), window=21d)\n"
        "overlay neutral(sector, by=sector)\n",
        groups={"sector": table[..., products.order]},
    )
    seen = np.array([1, -1, 0, 1, 0])
    assert (np.abs(weights[:, seen == 0]) > 0.1).all()
    for group in (0, 1):
        # The tolerance of TheNeutralitiesHoldOnEveryRebalancing (C++).
        assert np.abs(weights[:, seen == group].sum(axis=1)).max() <= 1e-13


def test_fundamentals_on_products(products):
    """An equity reads its filings; a product those of its active contract,
    none if there are none."""
    script = MONTHLY.format("all") + (
        'portfolio equal_weight(where=fundamental("f") > 2.5, window=21d)\n'
    )
    values = {0: 1.0, 1: 3.0, 2: 2.0}

    def filings(given):
        when = np.full(len(given), products.dates[0])
        return {"f": ([products.at[c] for c in given], when, list(given.values()))}

    weights = products.weights(script, fundamentals=filings(values))
    assert (weights == [0.0, 1.0, 0.0, 0.0, 0.0]).all()
    values.update({c: 5.0 for c in UP})
    values.update({c: 1.0 for c in DN})
    weights = products.weights(script, fundamentals=filings(values))
    assert (weights == [0.0, 0.5, 0.0, 0.5, 0.0]).all()


def test_market_equity_on_products(products):
    """Shares by column of the data, splits and closes: 10 shares of 200, 8 of
    500 and then 16 of 250, 1 of 1000."""
    given = {0: 10.0, 1: 8.0, 2: 1.0}
    weights = products.weights(
        MONTHLY.format("all")
        + "portfolio equal_weight(where=market_equity(lag=5d) > 3000, window=21d)\n",
        fundamentals={
            "shares_outstanding": (
                [products.at[c] for c in given],
                np.full(3, products.dates[0]),
                list(given.values()),
            )
        },
    )
    assert (weights == [0.0, 1.0, 0.0, 0.0, 0.0]).all()


def test_prices_events_fees_and_universes_do_not_depend_on_the_layout():
    """Prices, dividends, splits, borrow fees, the universe of the run and the
    contracts: the same book, whatever the order of the columns."""
    rng = np.random.default_rng(9)
    table = np.repeat(rng.random((14, EQUITIES + 2 * CONTRACTS)) < 0.9, 20, axis=0)
    table[:, EQUITIES:] = True
    script = MONTHLY.format("u") + (
        "signal r = return(3m)\nportfolio rank_weights(r, window=63d)\n"
        "costs proportional(5bp)\non_undefined hold\n"
    )
    runs = {}
    for name, order in LAYOUTS.items():
        p = Products(order)
        result = p.run(script, universes={"u": table[:, p.order]})
        shares = np.empty_like(result["strategy"]["shares"])
        shares[:, p.order] = result["strategy"]["shares"]
        runs[name] = (result, shares)
    first, shares = runs.pop("equities_first")
    assert first["strategy"]["borrow_cost"].sum() > 0.0
    assert first["strategy"]["dividends"].any()
    for result, other in runs.values():
        assert np.array_equal(
            first["allocations"]["weights"], result["allocations"]["weights"]
        )
        # The value sums the positions in the order of the columns: at most
        # 15 additions, each rounded once.
        eps = 15 * np.finfo(float).eps * len(p.dates)
        assert np.allclose(
            first["strategy"]["value"], result["strategy"]["value"], rtol=eps, atol=0
        )
        assert np.allclose(shares, other, rtol=eps, atol=0)
