"""scripts/cboe_benchmark.py on a synthetic market, against indices rebuilt here from the formulas of
the Cboe methodologies with the option sold at the close: the scripts must then track them."""

import importlib.util
import math
import pathlib

import numpy as np
import pytest

PATH = pathlib.Path(__file__).parents[2] / "scripts" / "cboe_benchmark.py"
SPEC = importlib.util.spec_from_file_location("cboe_benchmark", PATH)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

VOL, BILL = 0.18, 3.0
CDF = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)))


def third_fridays(first, last):
    months = np.arange(first, last, dtype="M8[M]").astype("M8[D]")
    return np.busday_offset(months, 2, roll="forward", weekmask="Fri")


def put_price(spot, strike, days, discount):
    """Black-76 on a forward without dividends; the call follows by parity."""
    ttm = days / 365.0
    d1 = (np.log(spot / discount / strike) + 0.5 * VOL**2 * ttm) / (VOL * np.sqrt(ttm))
    return discount * strike * CDF(VOL * np.sqrt(ttm) - d1) - spot * CDF(-d1)


@pytest.fixture(scope="module")
def market():
    expiries = third_fridays("2015-01", "2018-02")
    dates = np.arange(expiries[0], expiries[-1] + np.timedelta64(1, "D"), dtype="M8[D]")
    dates = dates[np.is_busday(dates)]
    rng = np.random.default_rng(3)
    moves = VOL / math.sqrt(252.0) * rng.standard_normal(len(dates))
    moves -= moves.mean()  # ends where it starts, inside the strikes quoted
    close = np.round(2000.0 * np.exp(np.cumsum(moves)), 2)
    dividend = np.where(rng.random(len(dates)) < 0.3, 0.4, 0.0)
    dividend[0] = 0.0
    growth = np.ones(len(dates))
    growth[1:] = (close[1:] + dividend[1:]) / close[:-1]
    daily = (1.0 / (1.0 - 91.0 / 360.0 * BILL / 100.0)) ** (1.0 / 91.0)

    chain, terms = [], []
    for day, spot in zip(dates[:-1], close):
        expiry = expiries[np.searchsorted(expiries, day, side="right")]
        days = (expiry - day).astype(int)
        discount = daily**-days
        terms.append((day, expiry, spot / discount, discount))
        strike = np.arange(1000.0, 3500.0, 25.0)
        put = put_price(spot, strike, days, discount)
        for is_call, price in ((0, put), (1, put + spot - discount * strike)):
            price = np.maximum(price, 0.01)
            half = np.minimum(0.05 + 0.01 * price, 0.4 * price)
            for k, p, h in zip(strike, price, half):
                chain.append((day, expiry, is_call, k, p - h, p + h))
    tables = {
        "chain": np.array(chain, dtype=bench.COLUMNS["chain"]),
        "terms": np.array(terms, dtype=bench.COLUMNS["terms"]),
        # The option settles at the close of its expiry, where the next is sold.
        "settlements": np.array(
            list(zip(expiries, close[np.searchsorted(dates, expiries)])),
            dtype=bench.COLUMNS["settlements"],
        ),
        "market": np.array(
            list(
                zip(
                    dates, close, 3000.0 * np.cumprod(growth), np.full(len(dates), BILL)
                )
            ),
            dtype=bench.COLUMNS["market"],
        ),
    }

    # The indices: equations 1 to 8 of the PutWrite methodology with one bill, and section 3.1 of
    # the BuyWrite one, the opening quotation and the average price both being the close.
    put_level, bxm_level = np.empty(len(dates)), np.empty(len(dates))
    bills, puts, level = 100.0, 0.0, 100.0
    for t, (day, spot) in enumerate(zip(dates, close)):
        if t > 0:
            bills *= daily ** (day - dates[t - 1]).astype(int)
            if day in expiries:
                old, call = max(low - spot, 0.0), max(spot - high, 0.0)
                bills, puts = bills - puts * old, 0.0
            else:
                left = (expiry - day).astype(int)
                old = float(put_price(spot, low, left, daily**-left))
                call = float(put_price(spot, high, left, daily**-left))
                call += spot - high * daily**-left
            level *= (spot + dividend[t] - call) / covered
        if day in expiries and day != expiries[-1]:
            expiry = expiries[np.searchsorted(expiries, day, side="right")]
            left = (expiry - day).astype(int)
            low, high = 25.0 * math.floor(spot / 25.0), 25.0 * math.ceil(spot / 25.0)
            old = float(put_price(spot, low, left, daily**-left))
            call = (
                float(put_price(spot, high, left, daily**-left))
                + spot
                - high * daily**-left
            )
            puts = bills / (low * daily**-left - old)
            bills += puts * old
        covered = spot - call
        put_level[t], bxm_level[t] = bills - puts * old, level
    tables["indices"] = np.array(
        list(zip(dates, put_level, bxm_level)), dtype=bench.COLUMNS["indices"]
    )
    return tables


def copied(tables):
    return {k: v.copy() for k, v in tables.items()}


@pytest.mark.parametrize("name, bound", [("PUT", 1e-5), ("BXM", 5e-5)])
def test_the_scripts_track_the_cboe_formulas(market, name, bound):
    tables = copied(market)
    assert bench.withdraw(tables["chain"], tables["terms"]) == (0, 0)
    days, runs, missing = bench.segments(tables)
    assert len(runs) == 1 and len(runs[0]) == 36 and missing == []
    r, counts = bench.compare(tables, name, 0, days, runs)
    assert counts["opened"] == 36 and counts["farther strike"] == 0
    assert r["roll"].sum() == 35
    assert np.abs(r["mine"] - r["index"]).max() < bound
    t = bench.tracking(r["mine"], r["index"], 252.0)
    assert t["error"][0] < 10 * bound
    assert t["error"][1] <= t["error"][0] <= t["error"][2]
    # Paying the spread costs money.
    paid, _ = bench.compare(tables, name, 100, days, runs)
    assert np.mean(paid["mine"]) < np.mean(r["mine"])


def test_what_the_data_lacks_is_left_out_and_counted(market):
    tables = copied(market)
    expiries = tables["settlements"]["expiry"]
    chain = tables["chain"]
    tables["chain"] = chain = chain[chain["expiry"] != expiries[11]]
    day = chain["date"][len(chain) // 2]
    spot = tables["market"]["close"][tables["market"]["date"] == day][0]
    on_day = np.flatnonzero((chain["date"] == day) & (chain["is_call"] == 1))
    at = on_day[np.argmin(np.abs(chain["strike"][on_day] - spot))]
    chain["bid"][at] += 5.0
    chain["ask"][at] += 5.0
    chain["ask"][0] = chain["bid"][0] / 2.0
    assert bench.withdraw(chain, tables["terms"]) == (1, 1)
    assert np.isnan(chain["bid"][at])
    days, runs, missing = bench.segments(tables)
    assert missing == [expiries[10]]
    assert [len(r) for r in runs] == [10, 25]
    r, _ = bench.compare(tables, "PUT", 0, days, runs)
    held = (r["date"] > expiries[10]) & (r["date"] <= expiries[11])
    assert not held.any()
    assert np.abs(r["mine"] - r["index"]).max() < 1e-5


def test_a_month_without_a_settlement_is_not_run_as_one_long_period(market):
    tables = copied(market)
    settlements = tables["settlements"]
    lost, before, after = (settlements["expiry"][k] for k in (10, 9, 11))
    tables["settlements"] = np.delete(settlements, 10)
    # As the export does: the front expiry is then the next one whose settlement is known.
    for name in ("chain", "terms"):
        rows = tables[name]["expiry"] == lost
        tables[name]["expiry"][rows] = after
    _, runs, missing = bench.segments(tables)
    assert missing == [before]
    assert [(run[0][0], run[-1][1]) for run in runs] == [
        (settlements["expiry"][0], before),
        (after, settlements["expiry"][-1]),
    ]


def test_rounded_levels_do_not_add_dividends():
    rng = np.random.default_rng(0)
    close = 4000.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(2000)))
    none = bench.index_dividends(np.round(close, 2), np.round(2.0 * close, 2))
    assert (none >= 0.0).all() and none.sum() < 0.05


def test_a_run_the_engine_refuses_is_left_out_with_its_reason(market):
    tables = copied(market)
    chain = tables["chain"]
    expiries = tables["settlements"]["expiry"]
    # No quote for the last nine days of one option: older than the default limit.
    silent = (chain["expiry"] == expiries[20]) & (
        chain["date"] > expiries[20] - np.timedelta64(11, "D")
    )
    chain["bid"][silent] = np.nan
    days, runs, _ = bench.segments(tables)
    r, counts = bench.compare(tables, "PUT", 0, days, runs)
    assert len(r["mine"]) == 0 and "declared limit of 5" in counts["stopped"][0]
    r, counts = bench.compare(tables, "PUT", 0, days, runs, max_model_mark_age=10)
    assert counts["stopped"] == [] and counts["model"] > 5
    assert np.abs(r["mine"] - r["index"]).max() < 1e-5


def test_the_roll_day_difference_is_read_on_the_move_of_the_afternoon(capsys):
    rolls = third_fridays("2019-01", "2021-12")
    dates = np.arange(rolls[0], rolls[-1], dtype="M8[D]")
    dates = dates[np.is_busday(dates)]
    rng = np.random.default_rng(5)
    close = 3000.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(dates))))
    move = 0.01 * rng.standard_normal(len(rolls))
    on_roll = np.searchsorted(dates, rolls[:-1])
    index = 0.01 * rng.standard_normal(len(dates))
    gap = 1e-5 * rng.standard_normal(len(dates))
    gap[on_roll] -= 0.5 * move[:-1]
    soq = np.append(close[on_roll] / (1.0 + move[:-1]), 3000.0)
    tables = {
        "market": np.array(
            list(zip(dates, close, close, close)), dtype=bench.COLUMNS["market"]
        ),
        "settlements": np.array(
            list(zip(rolls, soq)), dtype=bench.COLUMNS["settlements"]
        ),
    }
    r = {
        "date": dates,
        "mine": index + gap,
        "index": index,
        "roll": np.isin(dates, rolls),
        "cycle": rolls[:-1],
        "cycle_mine": np.full(len(rolls) - 1, 0.02),
        "cycle_index": np.full(len(rolls) - 1, 0.01),
    }
    bench.explain(r, tables)
    printed = capsys.readouterr().out
    assert "slope -0.50" in printed and "R2 1.00" in printed
    assert printed.count("roll period +1.0") == 12


@pytest.mark.parametrize("name, limit", [("PUT", 0.034), ("BXM", 0.023)])
def test_a_tracking_error_above_its_threshold_is_said(capsys, name, limit):
    assert bench.within_threshold(name, limit)
    assert "within" in capsys.readouterr().out
    assert not bench.within_threshold(name, limit + 1e-4)
    assert "EXCEEDED" in capsys.readouterr().out
    assert not bench.within_threshold(name, float("nan"))


@pytest.mark.parametrize("limits, code", [(None, 0), ({"PUT": 1.0, "BXM": -1.0}, 1)])
def test_the_exit_code_says_whether_the_thresholds_hold(
    market, monkeypatch, capsys, limits, code
):
    monkeypatch.setattr("sys.argv", ["cboe_benchmark.py", "unused"])
    monkeypatch.setattr(bench, "read", lambda _: copied(market))
    if limits:
        monkeypatch.setattr(bench, "MAX_TRACKING_ERROR", limits)
    assert bench.main() == code
    assert "what the engine did: none" in capsys.readouterr().out
