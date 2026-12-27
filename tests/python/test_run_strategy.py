import numpy as np
import pytest

import quantbacktest as qb


def market(days=320, assets=8, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.arange("2020-01-01", "2023-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    volatility = rng.uniform(0.01, 0.03, assets)
    returns = rng.normal(0.0004, volatility, (days, assets))
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.002, (days, assets)))
    volume = rng.uniform(1e5, 1e6, (days, assets))
    gap = np.diff(dates).astype("int64")
    cash = np.concatenate([[0.0], 0.03 * gap / 360.0])
    return dates, close, open_, volume, cash


MINIMUM_VARIANCE = """strategy "Minimum variance"
universe all
schedule rebalance every(20d), execute next_close
portfolio minimum_variance(window=60d, max_weight=30%)
costs proportional(5bp)
"""


def test_a_script_runs_the_built_in_method_bit_for_bit():
    dates, close, open_, _, cash = market()
    scripted = qb.run_strategy(
        MINIMUM_VARIANCE, dates, close, initial_capital=1e6, cash_rate=cash
    )
    built_in = qb.run_allocation(
        dates,
        close,
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        initial_capital=1e6,
        proportional_cost=0.0005,
        max_weight=0.3,
        cash_rate=cash,
    )
    for name in ("strategy", "equal_weight", "buy_and_hold", "gross"):
        assert np.array_equal(scripted[name]["value"], built_in[name]["value"])
    assert np.array_equal(
        scripted["allocations"]["weights"], built_in["allocations"]["weights"]
    )
    assert (
        scripted["fingerprint"] == qb.validate_strategy(MINIMUM_VARIANCE)["fingerprint"]
    )
    assert scripted["first_decision"] == built_in["allocations"]["dates"][0]
    assert "minimum-variance portfolio" in scripted["read_back"]


MOMENTUM = """strategy "Momentum"
universe big
schedule rebalance monthly, execute next_open
signal mom = momentum(3m, 5d)
portfolio long_short(mom, long=top 50%, window=21d)
costs proportional(5bp), impact(sqrt, coefficient=0.1)
"""


def momentum_run(**overrides):
    dates, close, open_, volume, cash = market()
    big = np.ones(close.shape, dtype=bool)
    big[:, 0] = False
    kwargs = dict(
        initial_capital=1e6,
        open=open_,
        volume=volume,
        cash_rate=cash,
        universes={"big": big},
    )
    kwargs.update(overrides)
    return (dates, close, kwargs), qb.run_strategy(MOMENTUM, dates, close, **kwargs)


def test_the_selection_holds_the_top_half_of_the_universe():
    _, result = momentum_run()
    weights = result["allocations"]["weights"]
    assert (weights[:, 0] == 0).all()  # outside the universe
    assert (result["allocations"]["eligible"] == 4).all()  # half of seven, rounded
    assert np.allclose(np.sort(weights, axis=1)[:, -4:], 0.25)
    # The script's costs and execution reached the engine.
    assert "open" in result["conventions"]["execution"]
    assert result["cost_summary"]["participation"] is not None
    assert result["warm_up"]["months"] == 3


def test_the_decision_at_a_date_is_the_backtest_on_that_day():
    (dates, close, kwargs), result = momentum_run()
    record = result["allocations"]
    k = len(record["dates"]) // 2
    as_of = record["dates"][k]
    decision = qb.decide_strategy(MOMENTUM, dates, close, as_of=as_of, **kwargs)
    assert decision["rebalances"]
    assert np.array_equal(decision["weights"], record["weights"][k])
    assert decision["fingerprint"] == result["fingerprint"]
    # The rows after as_of do not reach the engine.
    scrambled = close.copy()
    day = int(np.searchsorted(dates, as_of))
    scrambled[day + 1 :] *= 1.5
    kwargs["universes"]["big"][day + 1 :, 1] = False
    again = qb.decide_strategy(MOMENTUM, dates, scrambled, as_of=as_of, **kwargs)
    assert np.array_equal(again["weights"], decision["weights"])


def test_an_invalid_script_or_missing_data_is_a_located_error():
    dates, close, *_ = market()
    with pytest.raises(qb.Error, match="line 4, column 11: unknown portfolio"):
        qb.run_strategy(
            MINIMUM_VARIANCE.replace("minimum_variance", "minimal_variance"),
            dates,
            close,
            initial_capital=1e6,
        )
    with pytest.raises(
        qb.Error, match='line 2, column 10: the data hold no universe "big"'
    ):
        qb.run_strategy(MOMENTUM, dates, close, initial_capital=1e6)
    with pytest.raises(qb.Error, match="needs 600 trading days"):
        qb.run_strategy(
            MINIMUM_VARIANCE.replace("window=60d", "window=600d"),
            dates,
            close,
            initial_capital=1e6,
        )


VALUE = """strategy "Value within sectors, low beta"
universe all
schedule rebalance monthly
signal bm = fundamental("book_equity") / price()
signal b = beta(to=factor("mkt_rf"), window=60d)
score s = rank(bm) within sector - rank(b)
portfolio long_short(s, long=top 3, window=21d)
"""


def test_fundamentals_factors_and_groups_are_read_point_in_time():
    dates, close, *_ = market()
    assets = close.shape[1]
    rng = np.random.default_rng(1)
    filed = dates[::63]
    which = np.repeat(np.arange(assets), len(filed))
    when = np.tile(filed, assets)
    book = rng.uniform(50.0, 150.0, len(which))
    tables = dict(
        factors={"mkt_rf": rng.normal(0.0, 0.01, len(dates))},
        groups={"sector": np.arange(assets) % 3},
        fundamentals={"book_equity": (which, when, book)},
    )
    result = qb.run_strategy(VALUE, dates, close, initial_capital=1e6, **tables)
    assert (result["allocations"]["eligible"] == 3).all()
    as_of = result["allocations"]["dates"][-2]
    decision = qb.decide_strategy(
        VALUE, dates, close, as_of=as_of, initial_capital=1e6, **tables
    )
    # Filings after as_of, and factor returns after it, change nothing.
    later = when > as_of
    tables["fundamentals"] = {
        "book_equity": (which, when, np.where(later, book * 10.0, book))
    }
    day = int(np.searchsorted(dates, as_of))
    tables["factors"]["mkt_rf"][day + 1 :] = 0.5
    again = qb.decide_strategy(
        VALUE, dates, close, as_of=as_of, initial_capital=1e6, **tables
    )
    assert np.array_equal(again["weights"], decision["weights"])
    with pytest.raises(
        qb.Error, match='line 4, column 25: the data hold no fundamentals "book_equity"'
    ):
        qb.run_strategy(
            VALUE,
            dates,
            close,
            initial_capital=1e6,
            factors=tables["factors"],
            groups=tables["groups"],
        )


LOW_IDIOSYNCRATIC = """strategy "Low idiosyncratic volatility"
universe all
schedule rebalance monthly
signal x = low_idiosyncratic_volatility(["mkt_rf"], 60d)
portfolio long_short(x, long=top 25%, window=21d)
"""


def test_factors_may_carry_the_date_they_became_available():
    """Issue #68: (dates, values, available_from), as French publishes."""
    dates, close, *_ = market(assets=16, seed=6)
    values = np.random.default_rng(7).normal(0.0, 0.01, len(dates))

    def run(factor, **kwargs):
        return qb.run_strategy(
            LOW_IDIOSYNCRATIC,
            dates,
            close,
            initial_capital=1e6,
            factors={"mkt_rf": factor},
            **kwargs,
        )

    plain = run(values)
    assert "factors" not in plain["conventions"]
    same_day = run((dates, values, dates))
    assert np.array_equal(plain["strategy"]["value"], same_day["strategy"]["value"])

    # Published 40 days late, the last value 60 rows before the end.
    late = (dates[:-60], values[:-60], dates[:-60] + np.timedelta64(40, "D"))
    result = run(late)
    words = result["conventions"]["factors"]
    assert f"the last value is of {dates[-61]}" in words
    assert "on the regressions are stale" in words
    assert result["allocations"]["dates"][-1] > late[2][-1]
    assert result["first_decision"] > plain["first_decision"]
    report = qb.strategy_report(
        result, bootstrap_replications=0, mean_block_length=5.0, seed=1
    )
    assert report["identity"]["conventions"]["factors"] == words

    # A value published after as_of cannot move the decision.
    record = result["allocations"]
    k = len(record["dates"]) // 2
    as_of = record["dates"][k]
    hidden = (late[0] <= as_of) & (late[2] > as_of)
    assert hidden.any()
    for changed in (late[1], np.where(late[2] > as_of, 0.5, late[1])):
        decision = qb.decide_strategy(
            LOW_IDIOSYNCRATIC,
            dates,
            close,
            as_of=as_of,
            initial_capital=1e6,
            factors={"mkt_rf": (late[0], changed, late[2])},
        )
        assert np.array_equal(decision["weights"], record["weights"][k])
    assert "factors" in decision["conventions"]
    curve = qb.strategy_cost_sensitivity(
        LOW_IDIOSYNCRATIC,
        dates,
        close,
        initial_capital=1e6,
        proportional_costs=[0.0, 0.001],
        factors={"mkt_rf": late},
    )
    assert curve["convention"].endswith(words)
    with pytest.raises(qb.Error, match="three arrays of the same length"):
        run((dates, values[:-1], dates))
    with pytest.raises(qb.Error, match="before its own day"):
        run((dates, values, dates - np.timedelta64(1, "D")))


SECTORS = """strategy "Sector neutral momentum"
universe all
schedule rebalance monthly
signal mom = rank(momentum(3m, 5d)) within sector
portfolio rank_weights(mom, window=21d)
overlay neutral(sector, by=sector), max_weight(30%)
"""


def test_groups_may_change_over_time():
    """Issue #69: a dates x assets table of groups, read on the decision day."""
    dates, close, *_ = market(assets=24, seed=5)
    fixed = np.arange(24) % 3
    later = np.arange(24) // 8
    account = dict(
        initial_capital=1e6,
        allow_short=True,
        borrow_rate=np.full(len(dates), 0.01 / 252.0),
    )
    once = qb.run_strategy(SECTORS, dates, close, groups={"sector": fixed}, **account)
    table = np.tile(fixed, (len(dates), 1))
    same = qb.run_strategy(SECTORS, dates, close, groups={"sector": table}, **account)
    assert np.array_equal(once["strategy"]["value"], same["strategy"]["value"])

    # A reclassification moves the decisions from its date on, none before.
    decided = once["allocations"]["dates"]
    k = len(decided) // 2
    change = int(np.searchsorted(dates, decided[k])) + 1
    table[change:] = later
    moved = qb.run_strategy(SECTORS, dates, close, groups={"sector": table}, **account)
    weights, before = (r["allocations"]["weights"] for r in (moved, once))
    assert np.array_equal(weights[: k + 1], before[: k + 1])
    assert not np.array_equal(weights[k + 1], before[k + 1])
    net = [np.abs(weights[k + 1 :][:, later == g].sum(axis=1)).max() for g in range(3)]
    assert max(net) < 1e-13
    for day in (decided[k], decided[k + 1]):
        decision = qb.decide_strategy(
            SECTORS, dates, close, as_of=day, groups={"sector": table}, **account
        )
        row = list(decided).index(day)
        assert np.array_equal(decision["weights"], weights[row])
    with pytest.raises(qb.Error, match="one row per date"):
        qb.run_strategy(SECTORS, dates, close, groups={"sector": table.T}, **account)


NAMED_VALUE = """strategy "Value, Novy-Marx lag"
universe all
schedule rebalance monthly
signal bm = value(price_lag=6m)
portfolio long_short(bm, long=top 3, window=21d)
"""


def test_a_named_signal_reads_the_tables_its_paper_needs():
    dates, close, *_ = market()
    assets = close.shape[1]
    rng = np.random.default_rng(2)
    filed = dates[::63]
    which = np.repeat(np.arange(assets), len(filed))
    when = np.tile(filed, assets)
    book = rng.uniform(-20.0, 150.0, len(which))
    shares = rng.uniform(1.0, 3.0, len(which))
    fundamentals = {
        "book_equity": (which, when, book),
        "shares_outstanding": (which, when, shares),
    }
    result = qb.run_strategy(
        NAMED_VALUE, dates, close, initial_capital=1e6, fundamentals=fundamentals
    )
    assert "Fama and French (1993)" in result["read_back"]
    assert "6 months before the day" in result["read_back"]
    # The market equity is measured six months before: the warm-up says it.
    assert result["warm_up"]["months"] == 6
    del fundamentals["shares_outstanding"]
    with pytest.raises(
        qb.Error,
        match='line 4, column 13: the data hold no fundamentals "shares_outstanding"',
    ):
        qb.run_strategy(
            NAMED_VALUE, dates, close, initial_capital=1e6, fundamentals=fundamentals
        )


RISK_MANAGED = """strategy "Risk-managed minimum variance"
universe all
schedule rebalance monthly
portfolio minimum_variance(window=60d)
overlay risk_managed(target=12%, window=42d, max_gross=100%)
"""


def test_a_realized_scaling_holds_nothing_before_its_window():
    dates, close, *_ = market()
    result = qb.run_strategy(RISK_MANAGED, dates, close, initial_capital=1e6)
    assert "Barroso and Santa-Clara 2015" in result["read_back"]
    assert result["warm_up"]["days"] == 102
    first = np.searchsorted(dates, result["first_decision"])
    assert first >= 102
    assert (result["strategy"]["shares"][: first + 1] == 0.0).all()
    reasons = result["allocations"]["reasons"]
    assert all(r[-1]["cause"] == "portfolio_volatility" for r in reasons)
    assert all(r[-1]["limit"] == 0.12 for r in reasons)
    with pytest.raises(qb.Error, match="must allow borrowing"):
        qb.run_strategy(
            RISK_MANAGED.replace("max_gross=100%", "max_gross=150%"),
            dates,
            close,
            initial_capital=1e6,
        )


NEUTRAL_LONG_SHORT = """strategy "Neutral momentum"
universe all
schedule rebalance monthly
signal mom = momentum(lookback=3m, skip=5d)
signal b = beta(factor("mkt_rf"), 63d)
portfolio long_short(mom, long=top 25%, short=bottom 25%, weights=rank, window=21d)
overlay neutral(beta, by=b), neutral(dollar), max_weight(40%)
"""


def test_the_equal_weight_comparison_waits_for_an_asset():
    """Issue #103: it starts before the strategy, on days without an asset."""
    dates, close, *_ = market(days=700, assets=20, seed=1)
    late = np.ones(close.shape, dtype=bool)
    late[:150] = False
    script = """strategy "t"
universe late
schedule rebalance monthly
signal s = momentum(12m, 0d)
portfolio long_short(s, long=top 20%, window=21d)
"""
    common = dict(initial_capital=1e6, universes={"late": late})
    result = qb.run_strategy(script, dates, close, **common)
    first = int(np.searchsorted(dates, result["first_decision"]))
    assert first > 252
    equal = result["equal_weight"]
    held = (equal["shares"] != 0.0).sum(axis=1)
    assert (equal["value"][:151] == 1e6).all()
    start = int(np.flatnonzero(held)[0])
    # The first rebalancing of the month after the universe opens, and the
    # next close.
    assert 150 < start <= 150 + 24
    assert (held[start:] == 20).all()
    decision = qb.decide_strategy(
        script, dates, close, as_of=result["first_decision"], **common
    )
    assert decision["rebalances"]


@pytest.mark.parametrize(
    "rules",
    [
        "schedule rebalance monthly, drift(absolute=0.05%)",
        "schedule rebalance none\noverlay volatility_cap(maximum=10%, band=1%)",
    ],
)
def test_an_asset_that_left_the_universe_is_never_bought_by_a_trigger(rules):
    """Issue #110: the run stopped on the first trigger."""
    dates, close, *_ = market(days=700, assets=20, seed=1)
    members = np.ones(close.shape, dtype=bool)
    members[120:200, 0] = False
    schedule, *overlay = rules.split("\n")
    script = "\n".join(
        [
            'strategy "t"',
            "universe members",
            schedule,
            "portfolio equal_weight(window=63d)",
            *overlay,
        ]
    )
    result = qb.run_strategy(
        script, dates, close, initial_capital=1e6, universes={"members": members}
    )
    shares = result["equal_weight"]["shares"][:, 0]
    assert shares[119] > 0.0
    # Sold in the end, and never bought while it is outside.
    assert (np.diff(shares[120:200]) <= 0.0).all()


def test_the_equal_weight_comparison_waits_for_enough_assets_for_the_risk_cap():
    """Issue #111: three assets cannot respect a cap of 30 %."""
    dates, close, *_ = market(days=700, assets=20, seed=1)
    late = np.ones(close.shape, dtype=bool)
    late[:150, 3:] = False
    script = """strategy "t"
universe late
schedule rebalance monthly
signal s = momentum(12m, 0d)
portfolio long_short(s, long=top 20%, window=63d)
overlay risk_contribution_cap(maximum=30%, band=0%)
"""
    result = qb.run_strategy(
        script, dates, close, initial_capital=1e6, universes={"late": late}
    )
    held = (result["equal_weight"]["shares"] != 0.0).sum(axis=1)
    start = int(np.flatnonzero(held)[0])
    assert 150 < start <= 150 + 24
    assert (held[start:] == 20).all()


def test_a_neutral_long_short_portfolio_has_no_net_weight_and_no_beta():
    dates, close, *_ = market(assets=24, seed=3)
    rng = np.random.default_rng(4)
    factor = rng.normal(0.0, 0.01, len(dates))
    borrow = np.full(len(dates), 0.01 / 252.0)
    with pytest.raises(qb.Error, match="must allow short selling"):
        qb.run_strategy(
            NEUTRAL_LONG_SHORT,
            dates,
            close,
            initial_capital=1e6,
            factors={"mkt_rf": factor},
        )
    result = qb.run_strategy(
        NEUTRAL_LONG_SHORT,
        dates,
        close,
        initial_capital=1e6,
        factors={"mkt_rf": factor},
        allow_short=True,
        borrow_rate=borrow,
    )
    assert "Frazzini and Pedersen 2014" in result["read_back"]
    assert (
        "beta neutral" in result["read_back"]
        or "Make the portfolio beta neutral" in result["read_back"]
    )
    weights = result["allocations"]["weights"]
    assert len(weights) > 5
    assert np.abs(weights.sum(axis=1)).max() < 1e-13
    assert np.abs(np.abs(weights).sum(axis=1) - 2.0).max() < 1e-13
    assert np.abs(weights).max() <= 0.4
    assert (weights < 0.0).any() and (result["strategy"]["shares"] < 0.0).any()


BETTING_AGAINST_BETA = """strategy "Betting against beta"
universe all
schedule rebalance monthly
signal b = shrunk_beta(factor("mkt_rf"), volatility=60d, correlation=120d, shrink=0.6)
portfolio betting_against_beta(b, window=21d)
"""


def test_betting_against_beta_levers_each_leg_to_a_beta_of_one():
    rng = np.random.default_rng(11)
    days, assets = 400, 16
    dates = np.arange("2015-01-01", "2020-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    factor = rng.normal(0.0003, 0.01, days)
    beta = np.linspace(0.4, 1.6, assets)
    returns = factor[:, None] * beta[None, :] + rng.normal(0.0, 0.003, (days, assets))
    returns[0] = 0.0
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    borrow = np.full(days, 0.01 / 252.0)
    checked = qb.validate_strategy(BETTING_AGAINST_BETA, allow_short=True)
    assert not checked["ok"]
    assert "must allow borrowing" in checked["errors"][0]["message"]
    result = qb.run_strategy(
        BETTING_AGAINST_BETA,
        dates,
        close,
        initial_capital=1e6,
        factors={"mkt_rf": factor},
        allow_short=True,
        allow_borrowing=True,
        borrow_rate=borrow,
    )
    assert "Frazzini and Pedersen" in result["read_back"]
    weights = result["allocations"]["weights"]
    assert len(weights) > 5
    long_leg = np.where(weights > 0.0, weights, 0.0)
    short_leg = np.where(weights < 0.0, -weights, 0.0)
    # At one against the planted betas shrunk as the script asks, within the
    # error of their estimate; not against the planted betas themselves.
    shrunk = 0.6 * beta + 0.4
    assert np.abs(long_leg @ shrunk - 1.0).max() < 0.05
    assert np.abs(short_leg @ shrunk - 1.0).max() < 0.05
    assert (long_leg @ beta < 0.9).all()
    # Long the low betas: the long leg is levered above 100 %.
    assert (long_leg.sum(axis=1) > 1.0).all() and (short_leg.sum(axis=1) < 1.0).all()


UNDEFINED_CASH = """strategy "Maximum Sharpe, cash when undefined"
universe all
schedule rebalance every(20d)
portfolio maximum_sharpe(window=60d)
on_undefined cash
"""


def test_the_script_declares_what_a_day_without_a_portfolio_does():
    rng = np.random.default_rng(81)
    dates = np.arange("2015-01-01", "2020-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:400]
    growth = 1.0 + rng.normal(0.0006, 0.01, (400, 4))
    growth[150:260] = 0.996 + rng.normal(0.0, 0.004, (110, 4))
    growth[0] = 1.0
    close = 100.0 * np.cumprod(growth, axis=0)
    with pytest.raises(qb.Error, match="not defined"):
        qb.run_strategy(
            UNDEFINED_CASH.replace("on_undefined cash\n", ""),
            dates,
            close,
            initial_capital=1e6,
        )
    result = qb.run_strategy(UNDEFINED_CASH, dates, close, initial_capital=1e6)
    assert "sells everything that day (on_undefined cash)" in result["read_back"]
    days = result["undefined_days"]
    assert days["rule"] == "cash" and days["count"] >= 2
    report = qb.strategy_report(
        result, bootstrap_replications=100, mean_block_length=5.0, seed=1
    )
    assert report["identity"]["undefined_days"]["count"] == days["count"]
    assert "sells everything" in report["identity"]["conventions"]["strategy"]
