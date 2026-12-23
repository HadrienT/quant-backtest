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
    high = np.maximum(open_, close) * 1.004
    low = np.minimum(open_, close) * 0.996
    gap = np.diff(dates).astype("int64")
    cash = np.concatenate([[0.0], 0.03 * gap / 360.0])
    return dates, close, open_, high, low, cash


def run(**overrides):
    dates, close, open_, high, low, cash = market()
    kwargs = dict(
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        initial_capital=1e6,
        proportional_cost=0.0005,
        open=open_,
        high=high,
        low=low,
        cash_rate=cash,
        max_weight=0.3,
    )
    kwargs.update(overrides)
    return (dates, close), qb.run_allocation(dates, close, **kwargs)


def test_strategy_comes_with_its_comparison_points():
    (dates, close), result = run()
    for name in ("strategy", "equal_weight", "buy_and_hold"):
        r = result[name]
        assert r["dates"].dtype == np.dtype("datetime64[D]")
        assert (r["dates"] == dates).all()
        assert r["value"].shape == (len(dates),)
        assert r["shares"].shape == close.shape
        assert r["value"][0] == 1e6
        # Conservation, from what the wheel returns.
        positions = (r["shares"] * close).sum(axis=1)
        assert np.allclose(r["value"], r["cash"] + positions, rtol=1e-9)
        change = np.diff(r["value"])
        explained = (r["position_pnl"] + r["dividends"] + r["interest"] - r["costs"])[
            1:
        ]
        assert np.allclose(change, explained, rtol=0, atol=1e-6)
    journal = result["strategy"]["journal"]
    assert set(journal["status"]) == {"filled"}
    assert (journal["execution_date"] > journal["decision_date"]).all()
    assert result["strategy"]["costs"].sum() > 0


def test_weights_are_within_the_bounds_decided_by_the_optimiser():
    _, result = run()
    weights = result["allocations"]["weights"]
    assert weights.shape[1] == 8
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert weights.min() >= 0.0
    assert weights.max() <= 0.3
    assert (result["allocations"]["eligible"] == 8).all()
    assert np.isfinite(result["allocations"]["in_sample_sharpe"]).all()
    assert "minimum variance" in result["conventions"]["strategy"]
    assert "5 basis points" in result["conventions"]["costs"]
    assert "close of t+1" in result["conventions"]["execution"]


def test_an_infeasible_cap_is_an_error():
    with pytest.raises(qb.Error, match="infeasible"):
        run(max_weight=0.1)
    with pytest.raises(qb.Error, match="unknown method"):
        run(method="markowitz")
    with pytest.raises(qb.Error, match="explicit cost model") as _:
        run(timing="same_close", proportional_cost=0.0, spread_estimator=None)


def test_same_close_needs_a_cost_and_runs_with_one():
    _, result = run(timing="same_close")
    journal = result["strategy"]["journal"]
    assert (journal["execution_date"] == journal["decision_date"]).all()


def test_events_universe_and_estimated_spread():
    dates, close, open_, high, low, cash = market()
    universe = np.ones(close.shape, dtype=bool)
    universe[:, 0] = False
    dividends = (np.array([1, 2]), dates[[100, 150]], np.array([0.5, 0.25]))
    # A two-for-one split of asset 3 on day 200: raw prices halve.
    for t in (close, open_, high, low):
        t[200:, 3] /= 2.0
    splits = (np.array([3]), dates[[200]], np.array([2.0]))
    result = qb.run_allocation(
        dates,
        close,
        method="risk_parity",
        lookback=60,
        rebalance="monthly",
        initial_capital=1e6,
        proportional_cost=0.0002,
        open=open_,
        high=high,
        low=low,
        cash_rate=cash,
        universe=universe,
        dividends=dividends,
        splits=splits,
        spread_estimator="abdi_ranaldo",
        timing="next_open",
    )
    weights = result["allocations"]["weights"]
    assert (weights[:, 0] == 0).all()
    assert (weights[:, 1:] > 0).all()
    assert result["strategy"]["dividends"].sum() > 0
    # The split leaves no jump in the value.
    value = result["strategy"]["value"]
    assert abs(value[200] / value[199] - 1.0) < 0.05
    assert "Abdi and Ranaldo" in result["conventions"]["costs"]
    months = result["allocations"]["dates"].astype("datetime64[M]")
    assert len(set(months)) == len(months)


def test_bad_data_is_refused_with_a_readable_message():
    dates, close, *_ = market()
    bad = close.copy()
    bad[10, 2] = -1.0
    with pytest.raises(qb.Error, match="zero, negative or infinite"):
        qb.run_allocation(
            dates,
            bad,
            method="equal_weight",
            lookback=20,
            rebalance=5,
            initial_capital=1e6,
            proportional_cost=0.0,
        )
    with pytest.raises(qb.Error, match="datetime64"):
        qb.run_allocation(
            np.arange(len(dates)),
            close,
            method="equal_weight",
            lookback=20,
            rebalance=5,
            initial_capital=1e6,
            proportional_cost=0.0,
        )
    with pytest.raises(TypeError):
        qb.run_allocation(dates, close, method="equal_weight")


def test_sharpe_difference():
    rng = np.random.default_rng(1)
    common = rng.normal(0, 0.01, 1500)
    first = 0.002 + common
    second = 0.0005 + 0.9 * common + rng.normal(0, 0.004, 1500)
    d = qb.sharpe_difference(
        first, second, bootstrap_replications=300, mean_block_length=5.0, seed=2
    )
    assert d["analytical"]["value"] > 0
    assert d["p_value"] < 0.01
    assert d["bootstrap"]["lower"] > 0
    assert d["bootstrap_p_value"] < 0.05
    assert 0.8 < d["correlation"] < 1.0
    # Ledoit and Wolf (2008): HAC inference and the studentized bootstrap.
    assert d["hac"]["lower"] > 0 and d["hac_p_value"] < 0.01
    assert d["studentized"]["lower"] > 0
    assert d["studentized_p_value"] == 1 / 301
    assert d["block_size"] == 5
    assert d["studentized"]["unit"] == "annualised Sharpe ratio"
    fixed = qb.sharpe_difference(
        first,
        second,
        bootstrap_replications=300,
        mean_block_length=5.0,
        seed=2,
        block_size=10,
    )
    assert fixed["block_size"] == 10
    assert "blocks of 10" in fixed["studentized"]["method"]
    plain = qb.sharpe_difference(
        first, second, bootstrap_replications=0, mean_block_length=1.0, seed=0
    )
    assert plain["bootstrap"] is None and plain["bootstrap_p_value"] is None
    assert plain["studentized"] is None and plain["block_size"] is None
    assert plain["hac"] == d["hac"]
    assert plain["analytical"] == d["analytical"]


def test_gross_run_and_cost_summary():
    _, result = run()
    assert result["gross"]["value"][-1] > result["strategy"]["value"][-1]
    assert result["gross"]["costs"].sum() == 0.0
    summary = result["cost_summary"]
    assert summary["annualized_turnover"] > 0
    # 5 basis points on twice the one-way turnover.
    expected = 0.0005 * 2 * summary["annualized_turnover"] * 1e4
    assert summary["annual_cost_bps"] == pytest.approx(expected, rel=0.02)
    assert set(summary["break_even_cost"]) >= {"value", "standard_error", "lower"}

    _, free = run(proportional_cost=0.0)
    assert free["gross"] is None
    assert free["cost_summary"]["annual_cost_bps"] == 0.0


def test_total_returns_and_period_rates():
    dates = np.array(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
        dtype="datetime64[D]",
    )
    close = np.array(
        [[100.0, 50.0], [110.0, 50.0], [55.0, np.nan], [66.0, 52.0], [66.0, 52.0]]
    )
    dividends = (np.array([0, 0]), dates[[1, 2]], np.array([1.0, 0.5]))
    splits = (np.array([0]), dates[[2]], np.array([2.0]))
    returns = qb.total_returns(dates, close, dividends=dividends, splits=splits)
    assert returns.shape == close.shape
    assert np.isnan(returns[0]).all()
    assert returns[1, 0] == pytest.approx(111.0 / 100.0 - 1.0)
    assert returns[2, 0] == pytest.approx(2.0 * 55.5 / 110.0 - 1.0)
    # No return across a missing quote.
    assert np.isnan(returns[2, 1]) and np.isnan(returns[3, 1])
    assert returns[4, 1] == 0.0

    annual = np.array([0.036, 0.072, 0.072, 0.072, 0.5])
    rates = qb.period_rates(dates, annual, basis=360.0)
    assert rates[0] == 0.0
    assert rates[1] == pytest.approx(0.036 / 360.0)
    # Friday to Monday: three days, at the rate known on Friday.
    assert rates[4] == pytest.approx(0.072 * 3 / 360.0)
    with pytest.raises(TypeError):
        qb.period_rates(dates, annual)
    with pytest.raises(qb.Error):
        qb.period_rates(dates, annual[:2], basis=360.0)


def test_short_positions_whole_shares_and_impact():
    dates, close, open_, high, low, cash = market()
    rng = np.random.default_rng(5)
    volume = rng.uniform(1e5, 1e6, close.shape)
    # Asset 1 is a leveraged copy of asset 0: worth selling against it.
    returns0 = np.diff(close[:, 0]) / close[:-1, 0]
    close[1:, 1] = close[0, 1] * np.cumprod(1.0 + 1.5 * returns0)
    kwargs = dict(
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        initial_capital=1e6,
        proportional_cost=0.0005,
        cash_rate=cash,
        volume=volume,
    )
    with pytest.raises(qb.Error, match="not allowed"):
        qb.run_allocation(dates, close, min_weight=-0.3, max_weight=0.6, **kwargs)
    with pytest.raises(qb.Error, match="borrow_rate"):
        qb.run_allocation(
            dates, close, min_weight=-0.3, max_weight=0.6, allow_short=True, **kwargs
        )
    borrow = np.full(len(dates), 0.02 / 252.0)
    result = qb.run_allocation(
        dates,
        close,
        min_weight=-0.3,
        max_weight=0.6,
        allow_short=True,
        borrow_rate=borrow,
        whole_shares=True,
        impact_coefficient=1.0,
        **kwargs,
    )
    assert result["allocations"]["weights"].min() < 0
    run = result["strategy"]
    assert run["shares"].min() < 0
    assert run["borrow_cost"].sum() > 0
    assert (run["journal"]["quantity"] == np.trunc(run["journal"]["quantity"])).all()
    change = np.diff(run["value"])
    explained = (
        run["position_pnl"]
        + run["dividends"]
        + run["interest"]
        - run["costs"]
        - run["borrow_cost"]
    )[1:]
    assert np.allclose(change, explained, rtol=0, atol=1e-6)
    assert "square-root market impact" in result["conventions"]["costs"]
    share = result["cost_summary"]["participation"]
    assert share["executions"] > 0
    assert 0 < share["median"] <= share["maximum"]

    with pytest.raises(qb.Error, match="volume"):
        qb.run_allocation(
            dates,
            close,
            method="equal_weight",
            lookback=60,
            rebalance=20,
            initial_capital=1e6,
            proportional_cost=0.0,
            impact_coefficient=1.0,
        )
    _, plain = run_default()
    assert plain["cost_summary"]["participation"] is None


def test_borrow_fee_by_asset():
    dates, close, *_, cash = market()
    returns0 = np.diff(close[:, 0]) / close[:-1, 0]
    close[1:, 1] = close[0, 1] * np.cumprod(1.0 + 1.5 * returns0)
    kwargs = dict(
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        min_weight=-0.3,
        max_weight=0.6,
        initial_capital=1e6,
        proportional_cost=0.0005,
        cash_rate=cash,
        allow_short=True,
    )
    # A table whose columns all hold the rate charges what the rate charges.
    rate = np.full(len(dates), 0.02 / 252.0)
    table = np.tile(rate[:, None], (1, close.shape[1]))
    by_rate = qb.run_allocation(dates, close, borrow_rate=rate, **kwargs)["strategy"]
    by_table = qb.run_allocation(dates, close, borrow_rate=table, **kwargs)["strategy"]
    assert np.allclose(by_rate["borrow_cost"], by_table["borrow_cost"], atol=1e-9)
    assert by_table["borrow_cost"].sum() > 0

    # Hard to borrow on some days: never short then, and the book still adds up.
    table[(np.arange(len(dates)) // 15) % 4 == 0, :] = np.nan
    run = qb.run_allocation(dates, close, borrow_rate=table, **kwargs)["strategy"]
    blocked = np.isnan(table)
    assert (run["shares"][blocked] >= 0).all()
    statuses = set(run["journal"]["status"])
    assert "recalled" in statuses or "rejected_no_borrow" in statuses
    change = np.diff(run["value"])
    explained = (
        run["position_pnl"]
        + run["dividends"]
        + run["interest"]
        - run["costs"]
        - run["borrow_cost"]
    )[1:]
    assert np.allclose(change, explained, rtol=0, atol=1e-6)


def run_default():
    return run()


def test_grid_is_the_table_the_validation_takes():
    dates, close, open_, high, low, cash = market()
    grid = [
        {"method": method, "lookback": lookback, "rebalance": 20}
        for method in ("equal_weight", "minimum_variance", "risk_parity")
        for lookback in (40, 80)
    ]
    grid.append(
        {
            "method": "minimum_variance",
            "lookback": 60,
            "rebalance": "monthly",
            "max_weight": 0.3,
            "expanding": True,
            "covariance": "sample",
        }
    )
    common = dict(initial_capital=1e6, proportional_cost=0.0005, cash_rate=cash)
    table = qb.run_allocation_grid(dates, close, grid=grid, threads=3, **common)
    assert table["returns"].shape == (len(dates) - 1, 7)
    assert (table["dates"] == dates[1:]).all()
    assert len(table["descriptions"]) == 7
    assert "minimum variance" in table["descriptions"][2]

    # A column is the run of its configuration.
    single = qb.run_allocation(
        dates, close, method="minimum_variance", lookback=80, rebalance=20, **common
    )
    value = single["strategy"]["value"]
    assert np.array_equal(table["returns"][:, 3], value[1:] / value[:-1] - 1.0)
    assert table["final_values"][3] == value[-1]
    again = qb.run_allocation_grid(dates, close, grid=grid, threads=1, **common)
    assert np.array_equal(again["returns"], table["returns"])

    # And it feeds the validation as it is.
    assert qb.deflated_sharpe(table["returns"])["trials"] == 7
    assert qb.walk_forward(table["returns"], train=120, test=40)["first_row"] == 120

    with pytest.raises(qb.Error, match="configuration 1"):
        bad = [grid[0], dict(grid[2], max_weight=0.05)]
        qb.run_allocation_grid(dates, close, grid=bad, **common)
    with pytest.raises(qb.Error, match="unknown key"):
        qb.run_allocation_grid(dates, close, grid=[dict(grid[0], window=5)], **common)
    with pytest.raises(qb.Error, match="needs the key"):
        qb.run_allocation_grid(
            dates, close, grid=[{"method": "equal_weight"}], **common
        )


# ---- Rebalancing policy and the decision at one date (B9, ADR-018) ----


def data_kwargs():
    dates, close, open_, high, low, cash = market()
    return dates, close, dict(open=open_, high=high, low=low, cash_rate=cash)


POLICY = dict(
    method="minimum_variance",
    lookback=60,
    rebalance=40,
    rebalance_anchor="2020-05-01",
    triggers={
        "drift": {"absolute": 0.04, "action": "to_band_edge"},
        "volatility_cap": {"maximum": 0.35, "band": 0.1, "action": "redistribute"},
        "volatility_target": {"target": 0.12, "band": 0.25},
        "volatility": {"estimator": "ewma", "window": 30, "decay": 0.94},
    },
    min_trade=0.005,
    initial_capital=1e6,
    proportional_cost=0.0005,
    max_weight=0.3,
)


def test_triggers_rebalance_between_calendar_days_and_say_why():
    dates, close, data = data_kwargs()
    result = qb.run_allocation(dates, close, **POLICY, **data)
    allocations = result["allocations"]
    causes = [reasons[0]["cause"] for reasons in allocations["reasons"]]
    assert causes[0] == "calendar"
    assert set(causes) - {"calendar"}, "no trigger fired"
    assert allocations["weights"].shape == (len(causes), close.shape[1])
    # A partial rebalancing leaves the assets no rule moved untouched (NaN).
    for k, cause in enumerate(causes):
        if cause == "drift":
            assert np.isnan(allocations["weights"][k]).any()
    assert "Whalley and Wilmott" in result["conventions"]["strategy"]


def same_reasons(a, b):
    key = lambda r: (r["cause"], r["asset"])
    numbers = lambda rs: np.array([[r["observed"], r["limit"]] for r in rs])
    return [key(r) for r in a] == [key(r) for r in b] and np.array_equal(
        numbers(a), numbers(b), equal_nan=True
    )


def test_decision_at_is_the_backtest_on_that_day():
    dates, close, data = data_kwargs()
    result = qb.run_allocation(dates, close, **POLICY, **data)
    allocations = result["allocations"]
    names = [f"A{i}" for i in range(close.shape[1])]
    decided = {d: k for k, d in enumerate(allocations["dates"])}
    for day in dates[60::7]:
        d = qb.decision_at(dates, close, as_of=day, assets=names, **POLICY, **data)
        assert d["as_of"] == day
        assert d["rebalances"] == (day in decided)
        if d["rebalances"]:
            k = decided[day]
            expected = allocations["weights"][k]
            assert np.array_equal(d["weights"], expected, equal_nan=True)
            assert same_reasons(d["reasons"], allocations["reasons"][k])
            assert set(d["weights_by_asset"]) == {
                n for n, w in zip(names, expected) if not np.isnan(w)
            }
            assert sorted(d["untouched"]) == sorted(
                n for n, w in zip(names, expected) if np.isnan(w)
            )
        else:
            assert d["weights"] is None and d["reasons"] == []
        # The book held in the replay is the one of the backtest.
        t = int(np.searchsorted(dates, day))
        shares = result["strategy"]["shares"][t]
        value = result["strategy"]["value"][t]
        assert np.allclose(d["held"], shares * close[t] / value, rtol=0, atol=1e-12)
        assert "replaying" in d["conventions"]["decision"]


def test_decision_at_gives_the_target_quantities_the_run_then_holds():
    """Issue #45: sized at the decision close, decision_at returns the shares
    to hold after the next execution; run_allocation holds exactly them, unless
    its journal says why not."""
    dates, close, data = data_kwargs()
    sized = dict(POLICY, sizing="decision_close", whole_shares=True)
    result = qb.run_allocation(dates, close, **sized, **data)
    shares = result["strategy"]["shares"]
    journal = result["strategy"]["journal"]
    names = [f"A{i}" for i in range(close.shape[1])]
    compared = 0
    for day in result["allocations"]["dates"]:
        t = int(np.searchsorted(dates, day))
        if t + 1 >= len(dates):
            continue
        d = qb.decision_at(dates, close, as_of=day, assets=names, **sized, **data)
        assert d["rebalances"]
        targets = d["target_quantities"]
        assert set(d["target_quantities_by_asset"]) == set(names)
        for i, target in enumerate(targets):
            if np.isnan(target):
                assert d["target_quantities_by_asset"][names[i]] is None
                continue
            assert target == np.trunc(target)
            cut = [
                status
                for status, a, executed in zip(
                    journal["status"], journal["asset"], journal["execution_date"]
                )
                if a == i and executed == dates[t + 1] and status != "filled"
            ]
            if not cut:
                assert shares[t + 1, i] == target, (day, i)
                compared += 1
    assert compared > 20
    assert "decision day" in result["conventions"]["execution"]
    # Without the option, nothing changes and no target is given.
    plain = qb.decision_at(dates, close, as_of=dates[200], **POLICY, **data)
    assert plain["target_quantities"] is None
    with pytest.raises(qb.Error, match="sizing"):
        qb.run_allocation(dates, close, **dict(POLICY, sizing="open"), **data)


RISK = {"estimator": "window", "window": 15}


@pytest.mark.parametrize("lag", [1, 2, 3])
@pytest.mark.parametrize(
    "triggers",
    [
        {"drift": {"absolute": 0.01, "action": "to_target"}},
        {"drift": {"absolute": 0.01, "action": "to_band_edge"}},
        {"volatility_target": {"target": 0.1, "band": 0.05}, "volatility": RISK},
    ],
    ids=["drift", "band_edge", "volatility_target"],
)
def test_decision_at_does_not_send_a_second_order_while_one_waits(triggers, lag):
    """Issue #90: with days of extra lag, the order decided the day before is
    not in the book yet, and the triggers wait for it, live as in the run."""
    rng = np.random.default_rng(1)
    dates = np.arange("2020-01-01", "2021-12-31", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:160]
    close = 100 * np.cumprod(1 + rng.normal(0, 0.02, (160, 4)), axis=0)
    args = dict(initial_capital=1e6, extra_lag_days=lag, triggers=triggers)
    args |= dict(method="equal_weight", lookback=20, proportional_cost=0.0)
    args |= dict(rebalance=20, rebalance_anchor=dates[20])
    run = qb.run_allocation(dates, close, **args)["allocations"]
    live = [qb.decision_at(dates, close, as_of=d, **args) for d in dates[21:]]
    sent = [d["as_of"] for d in live if d["rebalances"]]
    assert sent == [d for d in run["dates"] if d > dates[20]]
    assert len(sent) > 10


def test_decide_strategy_does_not_send_a_second_order_while_one_waits():
    dates, close, *_ = market()
    script = """strategy "Equal weight, drift"
universe all
schedule rebalance monthly, execute next_close, lag 2d, drift(absolute=0.5%)
portfolio equal_weight(window=20d)
costs proportional(5bp)
"""
    run = qb.run_strategy(script, dates, close, initial_capital=1e6)["allocations"]
    live = [
        qb.decide_strategy(script, dates, close, as_of=d, initial_capital=1e6)
        for d in dates[60:200]
    ]
    sent = [d["as_of"] for d in live if d["rebalances"]]
    assert sent == [d for d in run["dates"] if dates[60] <= d < dates[200]]
    assert len(sent) > 10


def test_decision_at_does_not_read_after_as_of():
    dates, close, data = data_kwargs()
    day = dates[150]
    first = qb.decision_at(dates, close, as_of=day, **POLICY, **data)
    changed = close.copy()
    changed[151:] *= 1.8
    second = qb.decision_at(dates, changed, as_of=day, **POLICY, **data)
    assert np.array_equal(first["held"], second["held"])
    assert first["rebalances"] == second["rebalances"]


def test_decision_at_refuses_a_day_that_is_not_in_the_data():
    dates, close, data = data_kwargs()
    with pytest.raises(qb.Error, match="not a date of the data"):
        qb.decision_at(dates, close, as_of="2020-01-04", **POLICY, **data)


def test_calendar_rules_and_declared_actions():
    dates, close, data = data_kwargs()
    base = dict(POLICY, triggers=None, rebalance_anchor=None, min_trade=0.0)
    for rule, expected in (("weekly", 0), ("monthly", 0), ("quarterly", 0)):
        result = qb.run_allocation(dates, close, **dict(base, rebalance=rule), **data)
        first = result["allocations"]["dates"]
        assert len(first) > expected
    weekly = qb.run_allocation(dates, close, **dict(base, rebalance="weekly"), **data)
    days = weekly["allocations"]["dates"]
    assert (
        days.astype("datetime64[W]").astype(int)[1:]
        != days.astype("datetime64[W]").astype(int)[:-1]
    ).all()
    # Triggers only: built once, then on drift.
    only = qb.run_allocation(
        dates,
        close,
        **dict(
            base,
            rebalance=None,
            triggers={"drift": {"relative": 0.2, "action": "to_target"}},
        ),
        **data,
    )
    causes = [r[0]["cause"] for r in only["allocations"]["reasons"]]
    assert causes[0] == "initial" and set(causes[1:]) == {"drift"}
    # The drift action has no default, and an unknown key is refused.
    with pytest.raises(qb.Error, match="action"):
        qb.run_allocation(
            dates, close, **dict(base, triggers={"drift": {"absolute": 0.05}}), **data
        )
    with pytest.raises(qb.Error, match="unknown key"):
        qb.run_allocation(dates, close, **dict(base, triggers={"drfit": {}}), **data)
    # A gross exposure above one needs borrowing.
    with pytest.raises(qb.Error, match="borrowing"):
        qb.run_allocation(
            dates,
            close,
            **dict(
                base,
                triggers={
                    "volatility_target": {"target": 0.3, "band": 0.2, "max_gross": 1.5},
                    "volatility": {"estimator": "window", "window": 40},
                },
            ),
            **data,
        )


def falling_market(days=400, assets=4, seed=81):
    """Every asset loses 0.4 % a day from day 150 to day 259: over a window
    inside that period, no portfolio has a positive expected excess return."""
    rng = np.random.default_rng(seed)
    dates = np.arange("2015-01-01", "2020-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    growth = 1.0 + rng.normal(0.0006, 0.01, (days, assets))
    growth[150:260] = 0.996 + rng.normal(0.0, 0.004, (110, assets))
    growth[0] = 1.0
    close = 100.0 * np.cumprod(growth, axis=0)
    return dates, close


def test_a_day_without_a_portfolio_follows_the_declared_rule():
    # #24: maximum_sharpe has no portfolio on some days of 2008-like falls.
    dates, close = falling_market()
    common = dict(
        method="maximum_sharpe",
        lookback=60,
        rebalance=20,
        initial_capital=1e6,
        proportional_cost=0.0005,
    )
    with pytest.raises(qb.Error, match="maximum Sharpe ratio is not defined"):
        qb.run_allocation(dates, close, **common)
    with pytest.raises(qb.Error, match="on_undefined"):
        qb.run_allocation(dates, close, on_undefined="skip", **common)
    held = qb.run_allocation(dates, close, on_undefined="hold", **common)
    sold = qb.run_allocation(dates, close, on_undefined="cash", **common)
    for result, rule in ((held, "hold"), (sold, "cash")):
        days = result["undefined_days"]
        assert days["rule"] == rule
        assert days["count"] >= 2 and len(days["messages"]) == days["count"]
        assert "keeps what it holds" in held["conventions"]["strategy"]
    assert np.array_equal(
        held["undefined_days"]["dates"], sold["undefined_days"]["dates"]
    )
    causes = [r[-1]["cause"] for r in sold["allocations"]["reasons"]]
    assert "undefined" in causes
    # Nothing decided on a held day.
    assert not set(held["undefined_days"]["dates"]) & set(held["allocations"]["dates"])
    # The decision on such a day says so, as the backtest does.
    first = held["undefined_days"]["dates"][0]
    decision = qb.decision_at(dates, close, as_of=first, on_undefined="hold", **common)
    assert not decision["rebalances"]
    assert decision["undefined_days"]["count"] == 1


def test_a_grid_completes_when_a_configuration_declares_its_rule():
    # #24: one configuration undefined on one day no longer fails the grid.
    dates, close = falling_market()
    grid = [
        {"method": "minimum_variance", "lookback": 60, "rebalance": 20},
        {"method": "maximum_sharpe", "lookback": 60, "rebalance": 20},
    ]
    common = dict(initial_capital=1e6, proportional_cost=0.0005)
    with pytest.raises(qb.Error, match="configuration 1 of the grid"):
        qb.run_allocation_grid(dates, close, grid=grid, **common)
    grid[1]["on_undefined"] = "hold"
    table = qb.run_allocation_grid(dates, close, grid=grid, threads=2, **common)
    assert table["returns"].shape == (len(dates) - 1, 2)
    assert "keeps what it holds" in table["descriptions"][1]
