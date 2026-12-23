# Pairs trading (ADR-022) through the wheel: what a run and a decision give of
# the pairs, and what the other scripts keep giving.
import numpy as np
import pytest

import quantbacktest as qb

SCRIPT = """strategy "Pairs"
universe members
schedule rebalance every(12d, anchor="{anchor}"), execute next_close
portfolio pairs_distance(formation=25d, trading=3, pairs=3, open_at=1, normalized=trading,
                         end=next_rebalancing, first=fixed_share, outside=close, shared=reset)
costs proportional(5bp)
"""


def market(days=200, couples=4, seed=11):
    """Couples of assets whose log prices differ by a mean-reverting spread."""
    rng = np.random.default_rng(seed)
    dates = np.arange("2020-01-01", "2023-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    close = np.empty((days, 2 * couples))
    for c in range(couples):
        common = np.cumsum(rng.normal(0.0002, 0.012, days))
        spread = np.zeros(days)
        for t in range(1, days):
            spread[t] = 0.85 * spread[t - 1] + rng.normal(0.0, 0.01)
        close[:, 2 * c] = 50.0 * np.exp(common + spread)
        close[:, 2 * c + 1] = 80.0 * np.exp(common)
    members = np.ones(close.shape, dtype=bool)
    members[150:, 2] = False
    fee = np.full(close.shape, 0.01 / 252.0)
    fee[100:110, 5] = np.nan  # cannot be borrowed on these days
    delistings = (np.array([7]), dates[[120]], ["performance"])
    close[120:, 7] = np.nan
    script = SCRIPT.format(anchor=dates[30])
    kwargs = dict(
        initial_capital=1e6,
        universes={"members": members},
        borrow_rate=fee,
        delistings=delistings,
        allow_short=True,
    )
    return script, dates, close, kwargs


@pytest.fixture(scope="module")
def run():
    script, dates, close, kwargs = market()
    return script, dates, close, kwargs, qb.run_strategy(script, dates, close, **kwargs)


def test_the_pairs_of_a_run_explain_its_weights(run):
    _, dates, _, _, result = run
    pairs = result["pairs"]
    n = len(pairs["formed"])
    assert n > 30
    assert all(len(pairs[k]) == n for k in ("asset", "other", "distance", "sigma"))
    assert (pairs["asset"] < pairs["other"]).all()
    assert (pairs["sigma"] > 0).all()
    assert (np.isin(pairs["formed"], dates[30::12])).all()

    openings = pairs["openings"]
    ended = ~np.isnat(openings["closed"])
    assert set(openings["side"]) == {-1, 1}
    assert (openings["opened"][ended] < openings["closed"][ended]).all()
    causes = np.array(openings["cause"], dtype=object)
    assert set(causes[ended]) == {"pair_closed", "pair_ended", "pair_broken"}
    assert all(c is None for c in causes[~ended])

    # Every weight ordered is the sum of the open legs of its asset, each at
    # 1 / (pairs x trading) of the value.
    record = result["allocations"]
    ordered = 0
    for day, weights in zip(record["dates"], record["weights"]):
        legs = np.zeros(8)
        alive = (openings["opened"] <= day) & (~ended | (openings["closed"] > day))
        for k in np.flatnonzero(alive):
            row, side = openings["pair"][k], openings["side"][k]
            legs[pairs["asset"][row]] += side
            legs[pairs["other"][row]] -= side
        sent = ~np.isnan(weights)
        assert np.array_equal(weights[sent], legs[sent] / 9.0)
        ordered += sent.sum()
    assert ordered > 100


def test_the_reasons_name_both_assets(run):
    *_, result = run
    causes = set()
    for reasons in result["allocations"]["reasons"]:
        for reason in reasons:
            causes.add(reason["cause"])
            if reason["cause"].startswith("pair_"):
                assert reason["asset"] < reason["other"]
            if reason["cause"] == "pair_opened":
                assert abs(reason["limit"]) == 1.0
                assert abs(reason["observed"]) > 1.0
    assert {"pair_opened", "pair_closed", "pair_ended", "pair_broken"} <= causes


def test_the_comparisons_say_what_is_left_out(run):
    *_, result = run
    assert result["buy_and_hold"] is None
    assert "first pair to open" in result["conventions"]["buy_and_hold"]
    assert "1/(3 x 3) of the value" in result["conventions"]["strategy"]
    # Nothing before the first formation date, then an equal weight.
    equal = result["equal_weight"]
    assert (equal["value"][:31] == 1e6).all()
    assert np.allclose(equal["exposure"][31] / equal["value"][31], 0.125, atol=1e-3)
    assert result["gross"]["value"][-1] > result["strategy"]["value"][-1]
    report = qb.strategy_report(
        result, bootstrap_replications=100, mean_block_length=5.0, seed=1
    )
    assert "pairs trading" in report["identity"]["conventions"]["strategy"]


def test_the_decision_is_the_backtest_on_every_day(run):
    script, dates, close, kwargs, result = run
    record = result["allocations"]
    pairs = result["pairs"]
    row = {day: k for k, day in enumerate(record["dates"])}
    for t in range(30, len(dates), 7):
        decision = qb.decide_strategy(script, dates, close, as_of=dates[t], **kwargs)
        k = row.get(dates[t])
        assert decision["rebalances"] == (k is not None)
        if k is not None:
            assert np.array_equal(
                decision["weights"], record["weights"][k], equal_nan=True
            )
            for mine, theirs in zip(decision["reasons"], record["reasons"][k]):
                assert mine["cause"] == theirs["cause"]
                assert mine["other"] == theirs["other"]
        # The pairs that can trade that day are the ones of the run, at the
        # side the run gives them.
        live = decision["pairs"]
        openings = pairs["openings"]
        for j in range(len(live["formed"])):
            (p,) = np.flatnonzero(
                (pairs["formed"] == live["formed"][j])
                & (pairs["asset"] == live["asset"][j])
                & (pairs["other"] == live["other"][j])
            )
            assert pairs["sigma"][p] == live["sigma"][j]
            is_open = (
                (openings["pair"] == p)
                & (openings["opened"] <= dates[t])
                & (np.isnat(openings["closed"]) | (openings["closed"] > dates[t]))
            )
            assert is_open.sum() == abs(live["side"][j])
            assert np.isnat(live["opened"][j]) == (live["side"][j] == 0)


def test_the_other_scripts_have_no_key_of_the_pairs(run):
    _, dates, close, _, _ = run
    script = """strategy "Equal"
universe all
schedule rebalance monthly
portfolio equal_weight(window=21d)
costs proportional(5bp)
"""
    close = close[:, :7]
    result = qb.run_strategy(script, dates, close, initial_capital=1e6)
    assert "pairs" not in result
    assert result["buy_and_hold"] is not None
    assert "buy_and_hold" not in result["conventions"]
    assert set(result["allocations"]["reasons"][0][0]) == {
        "cause",
        "asset",
        "observed",
        "limit",
    }
    decision = qb.decide_strategy(
        script, dates, close, as_of=dates[-1], initial_capital=1e6
    )
    assert "pairs" not in decision


def test_a_pair_portfolio_must_be_allowed_to_sell_short(run):
    script, dates, close, kwargs, _ = run
    with pytest.raises(qb.Error, match="holds a short leg"):
        qb.run_strategy(script, dates, close, **{**kwargs, "allow_short": False})
