"""Every script of the corpus, through the engine that runs it."""

import numpy as np
import pytest

import quantbacktest as qb

CORPUS = qb.strategy_corpus()
IDS = [entry["script"].split('"')[1] for entry in CORPUS]

DAYS = 1420  # Betting against beta reads 1262 days back.
STOCKS = 44  # Two members for each of the 20 pairs, and a few outside.
PRODUCTS = 4
QUARTER = 63


def calendar(days=DAYS):
    dates = np.arange("2015-01-01", "2021-12-31", dtype="datetime64[D]")
    return dates[np.is_busday(dates)][:days]


def stocks():
    """Stocks with a common factor, and every table a script of the corpus reads."""
    rng = np.random.default_rng(88)
    dates = calendar()
    factors = {
        name: rng.normal(0.0003, 0.006, DAYS) for name in ("mkt_rf", "smb", "hml")
    }
    beta = np.linspace(0.5, 1.5, STOCKS)
    noise = rng.normal(0.0003, np.linspace(0.005, 0.015, STOCKS), (DAYS, STOCKS))
    close = 100.0 * np.cumprod(1.0 + factors["mkt_rf"][:, None] * beta + noise, axis=0)
    members = np.ones(close.shape, dtype=bool)
    members[:, -3:] = False
    filed = dates[::QUARTER]
    which = np.repeat(np.arange(STOCKS), len(filed))
    when = np.tile(filed, STOCKS)
    return (
        dates,
        close,
        dict(
            open=close * (1.0 + rng.normal(0.0, 0.001, close.shape)),
            high=close * 1.01,
            low=close * 0.99,
            volume=rng.uniform(1e5, 1e6, close.shape),
            universes={"sp500_members": members},
            factors=factors,
            groups={"sector": np.arange(STOCKS) % 4},
            fundamentals={
                name: (which, when, rng.uniform(50.0, 150.0, len(which)))
                for name in (
                    "book_equity",
                    "shares_outstanding",
                    "gross_profit",
                    "total_assets",
                )
            },
        ),
    )


def futures():
    """Four products, each with quarterly contracts and a slope of its own."""
    rng = np.random.default_rng(89)
    # The last contracts expire after the data: every day has a next one.
    total = DAYS + 3 * QUARTER
    dates = calendar(total)
    expiries = np.arange(QUARTER, total, QUARTER)
    columns = PRODUCTS * len(expiries)
    close = np.full((total, columns), np.nan)
    settlement = np.empty(columns)
    for p in range(PRODUCTS):
        spot = 1000.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.008, total))
        carry = 0.0002 * (p - 1.5)
        for k, row in enumerate(expiries):
            c = p * len(expiries) + k
            close[:row, c] = spot[:row] * np.exp(carry * (row - np.arange(row)))
            settlement[c] = spot[row]
    return (
        dates[:DAYS],
        close[:DAYS],
        dict(
            instruments={
                "kind": ["future"] * columns,
                "multiplier": [10.0] * columns,
                "expiry": list(np.tile(dates[expiries], PRODUCTS)),
                "final_settlement": list(settlement),
                "initial_margin": [0.06] * columns,
                "maintenance_margin": [0.05] * columns,
            },
            futures_roots={
                f"F{p}": list(range(p * len(expiries), (p + 1) * len(expiries)))
                for p in range(PRODUCTS)
            },
            roll_days_before_expiry=8,
        ),
    )


STOCK_MARKET, FUTURES_MARKET = stocks(), futures()


def arguments(script, allow_short=True, allow_borrowing=True):
    """The data a script runs on, and what its account allows."""
    dates, close, tables = FUTURES_MARKET if "carry()" in script else STOCK_MARKET
    return (
        dates,
        close,
        dict(
            tables,
            initial_capital=1e8,
            cash_rate=np.full(DAYS, 0.02 / 252.0),
            borrow_rate=np.full(DAYS, 0.01 / 252.0),
            allow_short=allow_short,
            allow_borrowing=allow_borrowing,
        ),
    )


@pytest.mark.parametrize("entry", CORPUS, ids=IDS)
def test_every_script_of_the_corpus_runs(entry):
    """Issue #88: the comparison runs took an option of the strategy that an
    equal-weight portfolio refuses, and no test ran the script to see it."""
    dates, close, kwargs = arguments(
        entry["script"], entry["allow_short"], entry["allow_borrowing"]
    )
    result = qb.run_strategy(entry["script"], dates, close, **kwargs)
    assert result["fingerprint"] == entry["fingerprint"]
    assert result["first_decision"] is not None
    assert (result["strategy"]["shares"] != 0.0).any()
    # The comparison is long only and holds the assets that can be held, in
    # equal weights: nothing of the legs, the bands or the limits of the script.
    equal = result["equal_weight"]
    assert (equal["shares"] >= 0.0).all() and (equal["shares"] != 0.0).any()
    assert (result["buy_and_hold"] is None) == ("pairs_distance" in entry["script"])


MONTHLY = 'strategy "t"\nuniverse all\nschedule rebalance monthly\n'
SCORE = MONTHLY + "signal s = momentum(3m, 5d)\n"
LEGS = SCORE + "portfolio long_short(s, long=top 20%, short=bottom 20%, window=63d)\n"
EQUAL = MONTHLY + "portfolio equal_weight(window=63d)\n"
MINIMUM = MONTHLY + "portfolio minimum_variance(window=63d)\n"

# One script for each overlay of the language.
OVERLAYS = {
    "buy_hold_band": LEGS + "overlay buy_hold_band(20%, 40%)\n",
    "max_gross": LEGS + "overlay max_gross(80%)\n",
    "max_weight": LEGS + "overlay max_weight(12%)\n",
    "neutral": LEGS
    + 'overlay neutral(dollar), neutral(beta, by=beta(factor("mkt_rf"), 63d))\n',
    "overlapping": LEGS + "overlay overlapping(3)\n",
    "risk_contribution_cap": MINIMUM + "overlay risk_contribution_cap(30%)\n",
    "risk_managed": LEGS + "overlay risk_managed(12%, 42d, 200%)\n",
    "target_volatility": LEGS + "overlay target_volatility(5%)\n",
    "volatility_cap": EQUAL + "overlay volatility_cap(15%, action=to_cash)\n",
    "volatility_managed": LEGS + "overlay volatility_managed(12%, 21d, 200%)\n",
}


def test_every_overlay_has_its_script():
    overlays = {
        o["name"]
        for o in qb.strategy_grammar()["operators"]
        if o["context"] == "overlay" and o["available"]
    }
    assert set(OVERLAYS) == overlays


@pytest.mark.parametrize("name", OVERLAYS)
def test_every_overlay_runs_with_its_comparisons(name):
    dates, close, kwargs = arguments(OVERLAYS[name])
    result = qb.run_strategy(OVERLAYS[name], dates, close, **kwargs)
    assert result["first_decision"] is not None
    equal = result["equal_weight"]
    assert (equal["shares"] >= 0.0).all() and (equal["shares"] != 0.0).any()


RETURN = MONTHLY + "signal s = return(5d)\n"
MARKET_BETA = MONTHLY + 'signal s = beta(factor("mkt_rf"), 60d)\n'
TS_MOMENTUM = (
    "portfolio ts_momentum(lookback=3m, target=1%, center_of_mass=20d, window={})\n"
)
RESIDUAL = (
    MONTHLY
    + 'signal s = {}(["mkt_rf", "smb", "hml"], {{}})\n'
    + "portfolio long_short(s, long=top 20%, window=21d)\n"
)
CASH = "on_undefined cash\n"

# A script with a window left out, the longest window that no run can use and
# the shortest that one can. Two returns are too few for a covariance without
# shrinkage or for an ex-ante volatility on some days: on_undefined cash.
SHORTEST = {
    "equal_weight": (MONTHLY + "portfolio equal_weight(window={})\n", 1),
    "long_short": (RETURN + "portfolio long_short(s, long=top 20%, window={})\n", 1),
    "rank_weights": (RETURN + "portfolio rank_weights(s, window={})\n", 1),
    "proportional": (RETURN + "portfolio proportional(s, window={})\n" + CASH, 1),
    "betting_against_beta": (
        MARKET_BETA + "portfolio betting_against_beta(s, window={})\n" + CASH,
        1,
    ),
    "ts_momentum": (
        MONTHLY + TS_MOMENTUM + "overlay max_gross(100%)\n" + CASH,
        1,
    ),
    "spread": (EQUAL + "costs spread(abdi_ranaldo, window={}, min_pairs=1)\n", 1),
    "min_pairs": (EQUAL + "costs spread(corwin_schultz, window={})\n", 10),
    "impact": (EQUAL + "costs impact(sqrt, 0.1, window={})\n", 1),
    "residual_volatility": (RESIDUAL.format("residual_volatility"), 4),
    "low_idiosyncratic_volatility": (
        RESIDUAL.format("low_idiosyncratic_volatility"),
        4,
    ),
}


@pytest.mark.parametrize("name", SHORTEST)
def test_a_window_that_no_run_can_use_is_not_valid(name):
    """Issue #102: such a script was valid, and failed on its first day."""
    script, refused = SHORTEST[name]
    allowed = dict(allow_short=True, allow_borrowing=True)
    checked = qb.validate_strategy(script.format(f"{refused}d"), **allowed)
    assert not checked["ok"]
    assert all(e["line"] >= 4 for e in checked["errors"])
    dates, close, kwargs = arguments(script)
    shortest = script.format(f"{refused + 1}d")
    assert qb.validate_strategy(shortest, **allowed)["ok"]
    result = qb.run_strategy(shortest, dates, close, **kwargs)
    assert result["first_decision"] is not None


def first_rows(table, rows):
    """The argument of a run on the first `rows` dates."""
    if isinstance(table, dict):
        return {k: first_rows(v, rows) for k, v in table.items()}
    if isinstance(table, np.ndarray) and table.shape[0] == DAYS:
        return table[:rows]
    return table


def check_every_decision(script, dates, close, kwargs):
    """decide_strategy on every day, against the run over all of them. Returns
    the first row on which it is not refused for want of data."""
    result = qb.run_strategy(script, dates, close, **kwargs)
    record = result["allocations"]
    first = int(np.searchsorted(dates, result["first_decision"]))
    row = {day: k for k, day in enumerate(record["dates"])}

    def decide(t):
        return qb.decide_strategy(script, dates, close, as_of=dates[t], **kwargs)

    for t in range(first, len(dates)):
        decision = decide(t)
        k = row.get(dates[t])
        assert decision["rebalances"] == (k is not None), dates[t]
        if k is not None:
            for mine, theirs in (("weights", "weights"), ("eligible", "eligible")):
                assert np.array_equal(
                    decision[mine], record[theirs][k], equal_nan=True
                ), dates[t]
            # NaN is a value of a reason: compared as text.
            assert repr(decision["reasons"]) == repr(record["reasons"][k])
    # Before it: days without a decision, back to the last one refused.
    for t in range(first - 1, -1, -1):
        try:
            decision = decide(t)
        except qb.Error as error:
            assert "of data before its first decision" in str(error) or (
                "days whose factor values are available" in str(error)
            )
            return t + 1
        assert not decision["rebalances"], dates[t]
    return 0


def months_after(date, months):
    month = date.astype("datetime64[M]")
    later = month + np.timedelta64(months, "M")
    return later.astype("datetime64[D]") + (date - month.astype("datetime64[D]"))


@pytest.mark.parametrize("entry", CORPUS, ids=IDS)
def test_the_decision_is_the_run_on_every_day(entry):
    """Issue #101: decide_strategy refused the first days that run_strategy
    trades, until the data held the lookbacks of all the paths added up. The
    data stop a quarter after that."""
    script = entry["script"]
    allowed = {k: entry[k] for k in ("allow_short", "allow_borrowing")}
    dates, close, kwargs = arguments(script, **allowed)
    warm_up = qb.validate_strategy(script, **allowed)["warm_up"]
    months, days = warm_up["months"], warm_up["days"]
    rows = min(DAYS, 22 * months + days + 70)
    ready = check_every_decision(
        script, dates[:rows], close[:rows], first_rows(kwargs, rows)
    )
    # Not before the longest path is full. In the corpus one path counts
    # months and another days, and the unscaled portfolio of risk_managed is
    # then measured over 126 days.
    unscaled = 126 if "risk_managed" in script else 0
    full = np.searchsorted(dates, months_after(dates[0], months))
    assert ready == max(full, days - unscaled) + unscaled


DAILY = 'strategy "t"\nuniverse all\nschedule rebalance {}\n'
PATHS = {
    # The script of the issue.
    "separate": (
        DAILY.format("every(1d)")
        + "signal r = return(12m)\n"
        + "portfolio equal_weight(where=r > 0, window=20d)\n"
        + CASH,
        "12 months, or 20 trading days, whichever is longer",
    ),
    # Along one path the lookbacks do add up.
    "added": (
        DAILY.format("every(1d)")
        + "signal a = moving_average(lag(volatility(63d), by=1m), 21d)\n"
        + "portfolio equal_weight(where=top(a, 50%), window=21d)\n",
        "1 month and 83 trading days",
    ),
    "betas": (
        DAILY.format("every(1d)")
        + "signal s = return(1m)\n"
        + 'signal b = beta(factor("mkt_rf"), 84d)\n'
        + "portfolio long_short(s, long=top 20%, short=bottom 20%, window=21d)\n"
        + "overlay neutral(beta, by=b)\n",
        "1 month, or 84 trading days, whichever is longer",
    ),
    # The portfolio is formed unscaled, then measured.
    "scaled": (
        DAILY.format("every(1d)")
        + "signal s = return(3m)\n"
        + "portfolio long_short(s, long=top 20%, window=21d)\n"
        + "overlay volatility_managed(10%, 42d, 100%)\n",
        "3 months and 42 trading days, or 63 trading days, whichever is longer",
    ),
    # Selling everything on a day without a portfolio (here, every day) does
    # not wait for the measure.
    "scaled, cash": (
        DAILY.format("every(1d)")
        + "signal s = return(3m)\n"
        + "portfolio equal_weight(where=s > 1000%, window=21d)\n"
        + "overlay volatility_managed(10%, 42d, 100%)\n"
        + CASH,
        "3 months and 42 trading days, or 63 trading days, whichever is longer",
    ),
}


@pytest.mark.parametrize("name", PATHS)
def test_the_first_decision_waits_for_the_longest_path(name):
    script, needs = PATHS[name]
    dates, close, kwargs = arguments(script)
    rows = 280 if "12m" in script else 125
    kwargs = first_rows(kwargs, rows)
    checked = qb.validate_strategy(script, allow_short=True)
    assert checked["warm_up"]["text"] == needs
    assert f"The first decision needs {needs} of data" in checked["read_back"]
    ready = check_every_decision(script, dates[:rows], close[:rows], kwargs)
    result = qb.run_strategy(script, dates[:rows], close[:rows], **kwargs)
    # Rebalanced every day, the run decides on the first day it can.
    assert result["first_decision"] == dates[ready]
    assert ready > 0
    # A run on data that stop the day before is refused too.
    with pytest.raises(qb.Error, match=f"the script needs {needs} of data"):
        qb.run_strategy(
            script,
            dates[:ready],
            close[:ready],
            **first_rows(arguments(script)[2], ready),
        )


@pytest.mark.parametrize("late", [0, 40])
def test_a_published_factor_delays_the_first_decision(late):
    """A regression on a factor published `late` days after its own day waits
    for its window of published values, in the run and at a date."""
    script = (
        DAILY.format("every(1d)")
        + 'signal b = beta(factor("mkt_rf"), 42d)\n'
        + "portfolio long_short(b, long=bottom 20%, window=21d)\n"
    )
    dates, close, kwargs = arguments(script)
    rows = 130
    kwargs = first_rows(kwargs, rows)
    available = dates[:rows] + np.timedelta64(late, "D")
    kwargs["factors"] = {
        "mkt_rf": (dates[:rows], kwargs["factors"]["mkt_rf"], available)
    }
    ready = check_every_decision(script, dates[:rows], close[:rows], kwargs)
    # The first return is that of the second day.
    assert ready == np.searchsorted(dates, available[42])
