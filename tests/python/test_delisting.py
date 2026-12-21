"""B17: the delisting return through the wheel (issue #9).

A position held on its asset's delisting day is closed at the last close times
one plus -30 % for a delisting for performance (Shumway 1997), at the last
close otherwise. The decision of one date and the run agree on it.
"""

import numpy as np
import pytest

import quantbacktest as qb


def market():
    """Two assets over eight days; the first is quoted for six, then delisted."""
    dates = np.array(
        [
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
            "2024-01-09",
            "2024-01-10",
            "2024-01-11",
        ],
        dtype="datetime64[D]",
    )
    first = [100.0, 101.0, 100.0, 100.0, 100.0, 50.0, np.nan, np.nan]
    second = [20.0, 21.0, 22.0, 21.0, 22.0, 23.0, 24.0, 25.0]
    return dates, np.array([first, second]).T


DELISTED = np.array(["2024-01-10"], dtype="datetime64[D]")


def run(kind, **overrides):
    dates, close = market()
    kwargs = dict(
        method="equal_weight",
        lookback=2,
        rebalance=2,
        initial_capital=1e6,
        proportional_cost=0.0,
        delistings=([0], DELISTED, [kind]),
    )
    kwargs.update(overrides)
    return qb.run_allocation(dates, close, **kwargs)["strategy"]


@pytest.mark.parametrize(
    "kind, paid", [("performance", 35.0), ("merger", 50.0), ("other", 50.0)]
)
def test_a_position_is_closed_on_its_delisting_day(kind, paid):
    r = run(kind)
    journal = r["journal"]
    delisted = [k for k, s in enumerate(journal["status"]) if s == "delisted"]
    assert len(delisted) == 1
    k = delisted[0]
    assert journal["execution_date"][k] == DELISTED[0]
    assert journal["asset"][k] == 0
    assert journal["price"][k] == pytest.approx(paid)
    held = -journal["quantity"][k]
    assert held > 0 and r["shares"][6, 0] == 0.0
    # The day's P&L: the delisting of the first, the move of the second.
    assert r["position_pnl"][6] == pytest.approx(
        held * (paid - 50.0) + r["shares"][5, 1] * 1.0
    )
    # Conservation through the wheel.
    change = np.diff(r["value"])
    explained = (r["position_pnl"] + r["dividends"] + r["interest"] - r["costs"])[1:]
    assert np.allclose(change, explained, rtol=0, atol=1e-6)


def test_the_rule_is_printed_in_the_conventions():
    dates, close = market()
    with_ = qb.run_allocation(
        dates,
        close,
        method="equal_weight",
        lookback=2,
        rebalance=2,
        initial_capital=1e6,
        proportional_cost=0.0,
        delistings=([0], DELISTED, ["performance"]),
    )
    without = qb.run_allocation(
        dates,
        close,
        method="equal_weight",
        lookback=2,
        rebalance=2,
        initial_capital=1e6,
        proportional_cost=0.0,
    )
    assert "Shumway 1997" in with_["conventions"]["corporate_actions"]
    assert "keeps its last price" in without["conventions"]["corporate_actions"]


def test_an_unknown_kind_is_refused():
    with pytest.raises(Exception, match="delisting kind"):
        run("bankrupt")


def test_a_delisting_dated_on_a_quoted_day_is_refused():
    """The date is the first day out: the last trading day is a mistake."""
    with pytest.raises(Exception, match="delist"):
        run(
            "performance",
            delistings=(
                [0],
                np.array(["2024-01-09"], dtype="datetime64[D]"),
                ["performance"],
            ),
        )


def test_the_decision_before_the_delisting_does_not_see_it():
    dates, close = market()
    common = dict(
        method="equal_weight",
        lookback=2,
        rebalance=2,
        initial_capital=1e6,
        proportional_cost=0.0,
    )
    events = ([0], DELISTED, ["performance"])
    a = qb.decision_at(dates, close, as_of="2024-01-09", delistings=events, **common)
    b = qb.decision_at(dates, close, as_of="2024-01-09", **common)
    assert a["rebalances"] == b["rebalances"]
    assert np.array_equal(np.asarray(a["held"]), np.asarray(b["held"]), equal_nan=True)
