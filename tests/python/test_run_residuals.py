# Residual statistical arbitrage (ADR-026) through the wheel: what a run and a
# decision give of the positions.
import numpy as np
import pytest

import quantbacktest as qb

SCRIPT = """strategy "Residuals"
universe all
schedule rebalance none, execute next_close
portfolio stat_arb_residual(sectors=sector, hedges=etf, window=40d, reversion=20d, open_long=1.25,
                            close_long=0.5, open_short=1.25, close_short=0.75, mean=centered,
                            hedge=opening, size=5%)
costs proportional(5bp)
"""


def market(days=260, stocks=10, seed=3):
    """Two sector funds, then stocks around the fund of their sector."""
    rng = np.random.default_rng(seed)
    dates = np.arange("2020-01-01", "2023-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    funds = rng.normal(0.0002, 0.01, (days, 2))
    residual = np.zeros((days, stocks))
    for t in range(1, days):
        residual[t] = 0.8 * residual[t - 1] + rng.normal(0.0, 0.01, stocks)
    steps = np.diff(residual, axis=0, prepend=0.0)
    sector = np.arange(stocks) % 2
    returns = np.hstack(
        [funds, np.linspace(0.7, 1.3, stocks) * funds[:, sector] + steps]
    )
    close = 50.0 * np.cumprod(1.0 + returns, axis=0)
    fee = np.full(close.shape, 0.01 / 252.0)
    fee[100:110, 5] = np.nan  # cannot be borrowed on these days
    kwargs = dict(
        initial_capital=1e6,
        groups={
            "sector": np.concatenate([[-1, -1], sector]),
            "etf": np.concatenate([[0, 1], np.full(stocks, -1)]),
        },
        borrow_rate=fee,
        allow_short=True,
    )
    return dates, close, kwargs


@pytest.fixture(scope="module")
def run():
    dates, close, kwargs = market()
    return dates, close, kwargs, qb.run_strategy(SCRIPT, dates, close, **kwargs)


def test_the_positions_of_a_run_explain_its_weights(run):
    dates, _, _, result = run
    p = result["residuals"]
    n = len(p["asset"])
    assert n > 40
    assert all(len(p[k]) == n for k in p)
    assert (p["asset"] >= 2).all() and np.array_equal(p["other"], p["asset"] % 2)
    assert np.array_equal(p["side"], -np.sign(p["score"]))
    assert (np.abs(p["score"]) > 1.25).all()
    ended = ~np.isnat(p["closed"])
    causes = np.array(p["cause"], dtype=object)
    assert set(causes[ended]) <= {"pair_closed", "pair_broken", "model_rejected"}
    assert all(c is None for c in causes[~ended])

    record = result["allocations"]
    for day, weights in zip(record["dates"], record["weights"]):
        alive = (p["opened"] <= day) & (~ended | (p["closed"] > day))
        legs = np.zeros(12)
        np.add.at(legs, p["asset"][alive], 0.05 * p["side"][alive])
        np.add.at(legs, p["other"][alive], -0.05 * (p["side"] * p["beta"])[alive])
        sent = ~np.isnan(weights)
        assert sent.any()
        assert np.allclose(weights[sent], legs[sent], atol=1e-14)


def test_the_reasons_and_the_conventions(run):
    dates, _, _, result = run
    causes = set()
    for reasons in result["allocations"]["reasons"]:
        for reason in reasons:
            causes.add(reason["cause"])
            assert set(reason) == {"cause", "asset", "observed", "limit", "other"}
            if reason["cause"] == "pair_opened":
                assert reason["limit"] in (-1.25, 1.25)
                assert abs(reason["observed"]) > 1.25
    assert {"pair_opened", "pair_closed"} <= causes
    assert "pairs" not in result
    assert result["buy_and_hold"] is None
    assert "first position to open" in result["conventions"]["buy_and_hold"]
    assert "first trading day of each month" in result["conventions"]["equal_weight"]
    assert "size" in result["conventions"]["strategy"]
    assert result["first_decision"] >= dates[40]
    report = qb.strategy_report(
        result, bootstrap_replications=100, mean_block_length=5.0, seed=1
    )
    assert "Avellaneda and Lee" in report["identity"]["conventions"]["strategy"]


def test_the_decision_is_the_backtest(run):
    dates, close, kwargs, result = run
    record = result["allocations"]
    p = result["residuals"]
    row = {day: k for k, day in enumerate(record["dates"])}
    for t in range(40, len(dates), 7):
        decision = qb.decide_strategy(SCRIPT, dates, close, as_of=dates[t], **kwargs)
        k = row.get(dates[t])
        assert decision["rebalances"] == (k is not None)
        if k is not None:
            assert np.array_equal(
                decision["weights"], record["weights"][k], equal_nan=True
            )
            assert repr(decision["reasons"]) == repr(record["reasons"][k])
        live = decision["residuals"]
        held = live["side"] != 0
        assert np.array_equal(np.isnat(live["opened"]), ~held)
        alive = (p["opened"] <= dates[t]) & (
            np.isnat(p["closed"]) | (p["closed"] > dates[t])
        )
        assert sorted(live["asset"][held]) == sorted(p["asset"][alive])
        assert (live["reversion"][~held] < 20.0).all()


COMPONENTS = SCRIPT.replace(
    "stat_arb_residual(sectors=sector, hedges=etf,",
    "stat_arb_pca(hedges=market, correlation=60d, components=3,",
)


@pytest.mark.parametrize("script", [SCRIPT, COMPONENTS], ids=["sectors", "components"])
def test_a_daily_hedge_follows_the_stocks(script):
    """The hedge decided after each close is minus the beta of the day times the
    value held in the stocks, the size asked for when it is not held yet."""
    dates, close, kwargs = market()
    kwargs["groups"]["market"] = np.where(np.arange(12) == 0, 0, -1)
    script = script.replace("hedge=opening", "hedge=daily")
    result = qb.run_strategy(script, dates, close, **kwargs)
    record = result["allocations"]
    adjusted = [
        r for rs in record["reasons"] for r in rs if r["cause"] == "hedge_adjusted"
    ]
    assert len(adjusted) > 40
    assert {r["asset"] for r in adjusted} == ({0} if "pca" in script else {0, 1})
    held = result["strategy"]["shares"] * close / result["strategy"]["value"][:, None]
    row = {day: k for k, day in enumerate(record["dates"])}
    for t in range(70, len(dates), 11):
        live = qb.decide_strategy(script, dates, close, as_of=dates[t], **kwargs)
        live = live["residuals"]
        is_open = live["side"] != 0
        if not is_open.any():
            continue
        weights = record["weights"][row[dates[t]]]
        stock = held[t, live["asset"]]
        leg = np.where(stock * live["side"] > 0, stock, 0.05 * live["side"])
        for hedge in np.unique(live["other"][is_open]):
            of = is_open & (live["other"] == hedge)
            assert weights[hedge] == pytest.approx(-(leg * live["beta"])[of].sum())


def test_a_script_needs_its_two_tables(run):
    dates, close, kwargs, _ = run
    groups = {"sector": kwargs["groups"]["sector"]}
    with pytest.raises(qb.Error, match="etf"):
        qb.run_strategy(SCRIPT, dates, close, **{**kwargs, "groups": groups})
