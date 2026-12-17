"""The strategy report (work package B14, ADR-016)."""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import quantbacktest as qb

GOLDEN = Path(__file__).parent / "golden" / "strategy_report.json"


def market(days=700, assets=6, seed=3):
    rng = np.random.default_rng(seed)
    dates = np.arange("2019-01-01", "2023-12-31", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    common = rng.normal(0.0003, 0.008, days)
    returns = common[:, None] + rng.normal(0.0001, 0.012, (days, assets))
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    gap = np.diff(dates).astype("int64")
    cash = np.concatenate([[0.0], 0.02 * gap / 360.0])
    benchmark = np.concatenate(
        [[0.0], np.diff(close.mean(axis=1)) / close.mean(axis=1)[:-1]]
    )
    return dates, close, cash, benchmark


def allocation(dates, close, cash, **overrides):
    kwargs = dict(
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        initial_capital=1e6,
        proportional_cost=0.0005,
        cash_rate=cash,
        max_weight=0.4,
    )
    kwargs.update(overrides)
    return qb.run_allocation(dates, close, **kwargs)


def report(run, cash, benchmark, **overrides):
    kwargs = dict(
        cash_rate=cash,
        benchmark=benchmark,
        bootstrap_replications=200,
        mean_block_length=5.0,
        seed=11,
        drawdown_paths=500,
    )
    kwargs.update(overrides)
    return qb.strategy_report(run, **kwargs)


@pytest.fixture(scope="module")
def full():
    dates, close, cash, benchmark = market()
    run = allocation(dates, close, cash)
    grid = qb.run_allocation_grid(
        dates,
        close,
        grid=[
            {
                "method": "minimum_variance",
                "lookback": 60,
                "rebalance": 20,
                "max_weight": 0.4,
            },
            {"method": "equal_weight", "lookback": 60, "rebalance": 20},
            {
                "method": "minimum_variance",
                "lookback": 120,
                "rebalance": 20,
                "max_weight": 0.4,
            },
            {"method": "risk_parity", "lookback": 60, "rebalance": 20},
        ],
        initial_capital=1e6,
        proportional_cost=0.0005,
        cash_rate=cash,
    )
    factors = np.column_stack([benchmark - cash, np.roll(benchmark, 1) - cash])
    out = report(
        run,
        cash,
        benchmark,
        factors=factors,
        factor_names=["market", "lagged"],
        market_factor="market",
        trials=grid["returns"],
        chosen_trial=0,
        crises=[
            {"name": "covid", "start": "2020-02-19", "end": "2020-03-23"},
            ("late", "2030-01-01", "2030-02-01"),
        ],
        validation={"train": 200, "test": 60, "blocks": 8},
    )
    return dates, close, cash, benchmark, run, out


def test_every_section_is_there_and_every_figure_carries_its_convention(full):
    *_, out = full
    assert out["sections"] == [
        "identity",
        "headline",
        "wealth",
        "drawdowns",
        "rolling",
        "calendar",
        "distribution",
        "smoothing",
        "manipulation_proof",
        "exposure",
        "attribution",
        "costs",
        "crises",
        "validation",
        "data_quality",
    ]
    for name in out["sections"][:-1]:
        section = out[name]
        for figure, e in section["figures"].items():
            assert e["method"] and e["convention"] and e["unit"], (name, figure)
            assert e["confidence"] == 0.95
        for chart, s in section["charts"].items():
            assert len(s["x"]) == len(s["y"]), (name, chart)
            assert s["unit"] and s["convention"]
    assert out["crises"]["omitted"]["late"].startswith("the window")
    assert "covid return" in out["crises"]["figures"]
    assert "run capacity_curve" in out["omitted"]["costs.capacity"]
    assert "run cost_sensitivity" in out["omitted"]["costs.cost_sensitivity"]
    assert out["identity"]["omitted"]["script"]
    assert out["identity"]["build_info"]["version"] == qb.__version__
    # B15: the four trials against cash, corrected for their number.
    validation = out["validation"]
    for figure in (
        "reality_check_p_value",
        "spa_p_value",
        "stepm_discoveries",
        "model_confidence_set_size",
        "haircut_sharpe_ratio_bhy",
        "effective_trials",
        "minimum_backtest_length",
    ):
        assert figure in validation["figures"], figure
    assert (
        "3 other trials" in validation["figures"]["haircut_sharpe_ratio_holm"]["method"]
    )
    assert len(validation["tables"]["trials"]["values"]["mcs_p_value"]) == 4


def test_charts_agree_with_the_figures(full):
    dates, close, cash, benchmark, run, out = full
    value = run["strategy"]["value"]
    under = out["drawdowns"]["charts"]["underwater"]
    assert under["y"][-1] == out["drawdowns"]["figures"]["current_drawdown"]["value"]
    assert under["y"].min() == out["drawdowns"]["figures"]["max_drawdown"]["value"]
    assert under["x"][-1] == dates[-1]
    peak = np.maximum.accumulate(value)
    assert math.isclose(under["y"].min(), (value / peak - 1.0).min(), rel_tol=1e-12)

    monthly = out["calendar"]["tables"]["monthly"]["values"]
    months = np.column_stack(
        [
            monthly[m]
            for m in (
                "jan",
                "feb",
                "mar",
                "apr",
                "may",
                "jun",
                "jul",
                "aug",
                "sep",
                "oct",
                "nov",
                "dec",
            )
        ]
    )
    years = np.nanprod(1.0 + months, axis=1) - 1.0
    assert np.allclose(years, monthly["year_return"], rtol=0, atol=1e-12)
    assert math.isclose(
        np.prod(1.0 + monthly["year_return"]), value[-1] / value[0], rel_tol=1e-9
    )

    wealth = out["wealth"]["charts"]
    assert set(wealth) == {
        "strategy",
        "gross",
        "equal_weight",
        "buy_and_hold",
        "benchmark",
    }
    assert math.isclose(
        wealth["strategy"]["y"][-1], math.log(value[-1] / value[0]), rel_tol=1e-12
    )
    for chart in wealth.values():
        assert len(chart["x"]) <= math.ceil(len(dates) / 252 * 52) + 5


def test_the_engine_reports_the_exposure_of_each_position(full):
    dates, close, cash, benchmark, run, out = full
    s = run["strategy"]
    assert np.allclose(s["exposure"], s["shares"] * close, rtol=1e-12, atol=1e-9)
    gross = (np.abs(s["exposure"]).sum(axis=1) / s["value"]).mean()
    assert math.isclose(
        out["exposure"]["figures"]["average_gross_exposure"]["value"],
        gross,
        rel_tol=1e-12,
    )


def test_validation_needs_more_than_one_trial():
    dates, close, cash, benchmark = market(days=400)
    run = allocation(dates, close, cash)
    without = report(run, cash, benchmark, bootstrap_replications=0, drawdown_paths=0)
    assert without["validation"]["figures"] == {}
    assert "deflated_sharpe_ratio" in without["validation"]["omitted"]
    returns = np.diff(run["strategy"]["value"]) / run["strategy"]["value"][:-1]
    one = report(
        run,
        cash,
        benchmark,
        trials=returns[:, None],
        bootstrap_replications=0,
        drawdown_paths=0,
    )
    assert "one trial" in one["validation"]["omitted"]["deflated_sharpe_ratio"]
    # No bootstrap: the figures with only a bootstrap interval are omitted.
    assert "mppm" in without["manipulation_proof"]["omitted"]
    assert "expected_max_drawdown" in without["drawdowns"]["omitted"]


def test_trials_on_other_windows_add_to_the_number_of_trials():
    """Issue #739 of quant-modeling: other_trials add to N (Bailey and Lopez
    de Prado 2014, eq. 2), not to the dispersion of the Sharpe ratios."""
    dates, close, cash, benchmark = market(days=400)
    run = allocation(dates, close, cash)
    returns = np.diff(run["strategy"]["value"]) / run["strategy"]["value"][:-1]
    rng = np.random.default_rng(739)
    trials = np.column_stack([returns, rng.normal(0.0, 0.01, (returns.size, 3))])

    def validation(**kwargs):
        out = report(
            run,
            cash,
            benchmark,
            trials=trials,
            chosen_trial=0,
            bootstrap_replications=0,
            drawdown_paths=0,
            **kwargs,
        )
        return out["validation"]["figures"]

    aligned, wider = validation(), validation(other_trials=5)
    assert aligned["trials"]["value"] == 4
    assert wider["trials"]["value"] == 9
    assert "5 trials on other windows" in wider["trials"]["convention"]
    assert (
        wider["expected_maximum_sharpe"]["value"]
        > aligned["expected_maximum_sharpe"]["value"]
    )
    assert (
        wider["deflated_sharpe_ratio"]["value"]
        < aligned["deflated_sharpe_ratio"]["value"]
    )
    with pytest.raises(qb.Error, match="needs 'trials'"):
        report(
            run,
            cash,
            benchmark,
            other_trials=2,
            bootstrap_replications=0,
            drawdown_paths=0,
        )


def test_series_are_aligned_by_date_and_a_missing_date_is_an_error():
    dates, close, cash, benchmark = market(days=400)
    run = allocation(dates, close, cash)
    ten = np.timedelta64(10, "D")
    longer = np.arange(dates[0] - ten, dates[-1] + ten, dtype="datetime64[D]")
    position = np.searchsorted(longer, dates)
    wide_cash = np.zeros(len(longer))
    wide_cash[position] = cash
    wide_bench = np.zeros(len(longer))
    wide_bench[position] = benchmark
    a = report(run, cash, benchmark, bootstrap_replications=0, drawdown_paths=0)
    b = report(
        run,
        wide_cash,
        wide_bench,
        dates=longer,
        bootstrap_replications=0,
        drawdown_paths=0,
    )
    assert (
        a["headline"]["figures"]["sharpe_ratio"]
        == b["headline"]["figures"]["sharpe_ratio"]
    )
    with pytest.raises(qb.Error, match="no value on"):
        report(
            run,
            cash[1:],
            benchmark[1:],
            dates=dates[1:],
            bootstrap_replications=0,
            drawdown_paths=0,
        )
    with pytest.raises(qb.Error, match="give the dates"):
        report(run, cash[1:], benchmark[1:], bootstrap_replications=0, drawdown_paths=0)


def test_reference_crises():
    crises = qb.reference_crises()
    assert [c["name"] for c in crises] == [
        "global_financial_crisis",
        "us_downgrade_2011",
        "covid_crash",
        "inflation_2022",
    ]
    assert all(c["start"] < c["end"] for c in crises)


# ---- Golden report ----


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        if x.dtype.kind == "M":
            return [None if np.isnat(v) else str(v) for v in x]
        return [jsonable(float(v)) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.datetime64):
        return str(x)
    return x


def compare(expected, actual, path=""):
    assert type(expected) is type(actual) or (
        isinstance(expected, (int, float)) and isinstance(actual, (int, float))
    ), path
    if isinstance(expected, dict):
        assert sorted(expected) == sorted(actual), path
        for k in expected:
            compare(expected[k], actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for k, (e, a) in enumerate(zip(expected, actual)):
            compare(e, a, f"{path}[{k}]")
    elif isinstance(expected, float) or isinstance(actual, float):
        assert math.isclose(
            expected, actual, rel_tol=1e-9, abs_tol=1e-12
        ), f"{path}: {expected} != {actual}"
    else:
        assert expected == actual, path


def test_factors_that_end_before_the_run_are_regressed_on_the_common_window(full):
    """Issue #63: published factors end before the run; NaN rows are left out
    of the regressions, never filled, and the window is stated."""
    dates, close, cash, benchmark, run, _ = full
    factors = np.column_stack([benchmark - cash, np.roll(benchmark, 1) - cash])
    factors[-150:] = np.nan
    out = report(
        run,
        cash,
        benchmark,
        bootstrap_replications=0,
        factors=factors,
        factor_names=["market", "lagged"],
        market_factor="market",
    )
    alpha = out["attribution"]["figures"]["alpha"]
    assert "periods where every factor is given" in alpha["convention"]
    assert alpha["unit"] == "annualised return"
    assert "beta market" in out["attribution"]["figures"]


def test_golden_report(full):
    """A fixed synthetic run gives a stored report. A change of any figure fails
    here and is explained in the PR; QB_UPDATE_GOLDEN=1 rewrites the file."""
    *_, out = full
    actual = jsonable(out)
    del actual["identity"]["build_info"]
    if os.environ.get("QB_UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n")
    expected = json.loads(GOLDEN.read_text())
    compare(expected, actual)
    # The report stays small enough for the page and the audit event.
    assert len(json.dumps(actual)) < 400_000


def test_the_costs_section_lays_out_the_curves_of_b16():
    dates, close, cash, benchmark = market()
    volume = np.random.default_rng(5).uniform(1e5, 1e6, close.shape)
    settings = dict(
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        cash_rate=cash,
        max_weight=0.4,
        volume=volume,
    )
    run = qb.run_allocation(
        dates,
        close,
        initial_capital=1e6,
        proportional_cost=0.0005,
        impact_coefficient=0.5,
        **settings,
    )
    capitals = [1e6, 1e8, 1e10]
    capacity = qb.capacity_curve(
        dates,
        close,
        capitals=capitals,
        proportional_cost=0.0005,
        impact_coefficient=0.5,
        **settings,
    )
    sensitivity = qb.cost_sensitivity(
        dates,
        close,
        initial_capital=1e6,
        proportional_costs=[0.0, 0.0005, 0.001],
        impact_coefficient=0.5,
        **settings,
    )
    out = report(
        run,
        cash,
        benchmark,
        bootstrap_replications=0,
        capacity=capacity,
        cost_sensitivity=sensitivity,
    )
    costs = out["costs"]
    chart = costs["charts"]["capacity"]
    assert list(chart["x"]) == capitals
    assert chart["x_unit"] == "currency"
    assert list(chart["y"]) == [p["sharpe"]["value"] for p in capacity["points"]]
    assert list(chart["lower"]) == [p["sharpe"]["lower"] for p in capacity["points"]]
    assert "capacity_excess_return" in costs["charts"]
    assert list(costs["charts"]["cost_sensitivity"]["x"]) == [0.0, 0.0005, 0.001]
    table = costs["tables"]["capacity"]
    assert list(table["values"]["annual_cost_bps"]) == [
        p["annual_cost_bps"] for p in capacity["points"]
    ]
    if capacity["break_even_capital"] is None:
        assert costs["omitted"]["break_even_capital"] == capacity["break_even_omitted"]
    else:
        assert costs["figures"]["break_even_capital"]["unit"] == "currency"
    assert "costs.capacity" not in out["omitted"]
    assert "costs.cost_sensitivity" not in out["omitted"]

    # The curves are drawn with the report's band: another level is refused.
    with pytest.raises(qb.Error, match="confidence"):
        report(
            run,
            cash,
            benchmark,
            bootstrap_replications=0,
            capacity=capacity,
            confidence=0.9,
        )
    with pytest.raises(qb.Error, match="needs the key"):
        report(run, cash, benchmark, bootstrap_replications=0, capacity={"points": []})
