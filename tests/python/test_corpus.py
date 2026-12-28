"""Every script of the corpus, through the engine that runs it."""

import re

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
            groups={
                "sector": np.arange(STOCKS) % 4,
                # The first four stocks stand for the four sectors.
                "market_etf": np.where(np.arange(STOCKS) == 0, 0, -1),
                "sector_etf": np.where(np.arange(STOCKS) < 4, np.arange(STOCKS), -1),
            },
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
    assert (result["buy_and_hold"] is None) == any(
        method in entry["script"]
        for method in ("pairs_distance", "stat_arb_residual", "stat_arb_pca")
    )


MONTHLY = 'strategy "t"\nuniverse all\nschedule rebalance monthly\n'
SCORE = MONTHLY + "signal s = momentum(3m, 5d)\n"
LEGS = SCORE + "portfolio long_short(s, long=top 20%, short=bottom 20%, window=63d)\n"
EQUAL = MONTHLY + "portfolio equal_weight(window=63d)\n"
MINIMUM = MONTHLY + "portfolio minimum_variance(window=63d)\n"

# One script for each overlay of the language.
OVERLAYS = {
    "buy_hold_band": LEGS + "overlay buy_hold_band(20%, 40%)\n",
    "max_gross": LEGS + "overlay max_gross(80%)\n",
    "max_turnover": MINIMUM + "overlay max_turnover(20%)\n",
    "max_weight": LEGS + "overlay max_weight(12%)\n",
    "neutral": LEGS
    + 'overlay neutral(dollar), neutral(beta, by=beta(factor("mkt_rf"), 63d))\n',
    "overlapping": LEGS + "overlay overlapping(3)\n",
    "risk_contribution_cap": MINIMUM + "overlay risk_contribution_cap(30%)\n",
    "risk_managed": LEGS + "overlay risk_managed(12%, 42d, 200%)\n",
    "sector_limits": MINIMUM
    + "overlay sector_limits(sector, maximum=40%, minimum=10%)\n",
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


# The two methods whose weights add up to 100 %, with a bound that no
# portfolio satisfies (issue #104), then the nearest one that some data do.
BOUNDS = {
    "max_weight": (
        "min_weight=-100%, max_weight=0%",
        "min_weight=-100%, max_weight=5%",
    ),
    "min_weight": (
        "min_weight=101%, max_weight=200%",
        "min_weight=100%, max_weight=200%",
    ),
}


@pytest.mark.parametrize("method", ["minimum_variance", "maximum_sharpe"])
@pytest.mark.parametrize("name", BOUNDS)
def test_a_bound_that_no_portfolio_satisfies_is_not_valid(method, name):
    refused, accepted = BOUNDS[name]
    script = f"{MONTHLY}portfolio {method}(window=21d, {{}})\n"
    checked = qb.validate_strategy(script.format(refused), allow_short=True)
    assert not checked["ok"]
    assert [e["line"] for e in checked["errors"]] == [4]
    assert f"'{name}' of {method}" in checked["errors"][0]["message"]
    assert qb.validate_strategy(script.format(accepted), allow_short=True)["ok"]


NO_RESIDUAL = '(["mkt_rf", "smb", "hml"], 4d)'
# A regression on three factors and a constant over four days leaves no
# residual: the operator has no value on any day.
WITHOUT_A_VALUE = {
    "not": f"where=not (residual_volatility{NO_RESIDUAL} > 1%)",
    "or": f"where=(residual_volatility{NO_RESIDUAL} > 1%) or (return(5d) > 0)",
    "not top": f"where=not top(low_idiosyncratic_volatility{NO_RESIDUAL}, 20%)",
}


@pytest.mark.parametrize("name", WITHOUT_A_VALUE)
def test_an_operator_without_a_value_is_no_error(name):
    """A comparison with no value is false: these scripts choose assets."""
    script = MONTHLY + f"portfolio equal_weight({WITHOUT_A_VALUE[name]}, window=21d)\n"
    assert qb.validate_strategy(script)["ok"]
    dates, close, kwargs = arguments(script)
    result = qb.run_strategy(script, dates, close, **kwargs)
    assert (result["strategy"]["shares"] != 0.0).any()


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
    # So are the betas of its neutrality.
    "betas, scaled": (
        DAILY.format("every(1d)")
        + "signal s = return(1m)\n"
        + 'signal b = beta(factor("mkt_rf"), 60d)\n'
        + "portfolio long_short(s, long=top 20%, short=bottom 20%, window=21d)\n"
        + "overlay neutral(beta, by=b), risk_managed(10%, 20d, 100%)\n",
        "1 month and 20 trading days, or 80 trading days, whichever is longer",
    ),
    # A window of 60 returns reads 60 values of the series, 59 days back.
    "lagged series": (
        DAILY.format("every(1d)")
        + 'signal b = beta(lag(factor("mkt_rf"), 5d), 60d)\n'
        + "portfolio long_short(b, long=bottom 20%, window=21d)\n",
        "64 trading days",
    ),
    # With a portfolio on every day, on_undefined cash waits like the others.
    "scaled, cash never used": (
        DAILY.format("every(1d)")
        + "portfolio equal_weight(window=20d)\n"
        + "overlay risk_managed(10%, 63d, 100%)\n"
        + CASH,
        "83 trading days",
    ),
    # Nor is holding a decision.
    "scaled, hold": (
        DAILY.format("every(1d)")
        + "portfolio equal_weight(window=20d)\n"
        + "overlay risk_managed(10%, 63d, 100%)\n"
        + "on_undefined hold\n",
        "83 trading days",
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


def stated_row(dates, text):
    """The first row that has behind it all the data a warm-up text names."""
    paths = []
    for path in text.removesuffix(", whichever is longer").split(", or "):
        months = re.search(r"(\d+) month", path)
        days = re.search(r"(\d+) trading day", path)
        paths.append((int(months[1]) if months else 0, int(days[1]) if days else 0))

    def full(row):
        return all(
            np.searchsorted(dates, months_after(dates[row], -months), "right") - 1
            >= days
            for months, days in paths
        )

    return next(row for row in range(len(dates)) if full(row))


@pytest.mark.parametrize("name", PATHS)
def test_the_first_decision_waits_for_the_longest_path(name):
    script, needs = PATHS[name]
    dates, close, kwargs = arguments(script)
    rows = 280 if "12m" in script else 125
    kwargs = first_rows(kwargs, rows)
    checked = qb.validate_strategy(script, allow_short=True)
    assert checked["warm_up"]["text"] == needs
    needs += ", of data" if "whichever" in needs else " of data"
    assert f"The first decision needs {needs} before it." in checked["read_back"]
    ready = check_every_decision(script, dates[:rows], close[:rows], kwargs)
    result = qb.run_strategy(script, dates[:rows], close[:rows], **kwargs)
    # Rebalanced every day, the run decides on the first day it can.
    assert result["first_decision"] == dates[ready]
    assert ready > 0
    if name != "scaled, cash":
        # The text counts the months first, the engine the order of the path:
        # a few consecutive months differ by at most 3 days with their place
        # in the year (89 to 92 days for three).
        mixed = "month and" in needs or "months and" in needs
        stated = stated_row(dates, checked["warm_up"]["text"])
        assert abs(ready - stated) <= (3 if mixed else 0)
    # A run on data that stop the day before is refused too.
    with pytest.raises(qb.Error, match=f"the script needs {needs} before"):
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


def test_a_factor_revised_to_no_value_does_not_undo_the_first_decision():
    """The last day may hold less than an earlier one: after a revision that
    takes a value away, the window starts on the first day, which has no
    return. There is no rebalancing then, which is not a lack of data."""
    script = (
        DAILY.format("every(1d)")
        + 'signal b = beta(factor("mkt_rf"), 42d)\n'
        + "portfolio long_short(b, long=bottom 20%, window=21d)\n"
    )
    dates, close, kwargs = arguments(script)
    rows = 60
    kwargs = first_rows(kwargs, rows)
    days, values = dates[:rows], kwargs["factors"]["mkt_rf"][:43]
    # The factor ends on day 42; the value of day 10 is withdrawn on day 50.
    kwargs["factors"] = {
        "mkt_rf": (
            np.append(days[:43], days[10]),
            np.append(values, np.nan),
            np.append(days[:43], days[50]),
        )
    }
    ready = check_every_decision(script, days, close[:rows], kwargs)
    assert ready == 42
    decided = qb.run_strategy(script, days, close[:rows], **kwargs)["allocations"]
    assert decided["dates"][-1] == days[49]


CURVES = {
    "capacity": lambda script, dates, close, kwargs: qb.strategy_capacity_curve(
        script, dates, close, capitals=[1e6, 1e8], **kwargs
    ),
    "sensitivity": lambda script, dates, close, kwargs: qb.strategy_cost_sensitivity(
        script,
        dates,
        close,
        initial_capital=1e8,
        proportional_costs=[0.0, 0.001],
        **kwargs,
    ),
}


@pytest.mark.parametrize("curve", CURVES)
def test_the_cost_curves_follow_the_rules_of_the_run(curve):
    """A banded script has its curves (#88), and data too short for a decision
    are refused there too, on_undefined cash included (#101)."""
    impact = "costs impact(sqrt, 0.1, window=21d)\n"
    banded = OVERLAYS["buy_hold_band"] + impact
    dates, close, kwargs = arguments(banded)
    del kwargs["initial_capital"]
    points = CURVES[curve](banded, dates, close, kwargs)["points"]
    assert len(points) == 2 and points[0]["annualized_turnover"] > 0.0

    scaled = PATHS["scaled, cash never used"][0].replace(CASH, impact + CASH)
    with pytest.raises(qb.Error, match="the script needs 83 trading days of data"):
        CURVES[curve](scaled, dates[:83], close[:83], first_rows(kwargs, 83))
    assert CURVES[curve](scaled, dates[:120], close[:120], first_rows(kwargs, 120))
