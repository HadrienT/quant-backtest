import numpy as np
import pytest

import quantbacktest as qb


def market(days=400, assets=6, seed=3, drift=0.002):
    rng = np.random.default_rng(seed)
    dates = np.arange("2020-01-01", "2023-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:days]
    volatility = rng.uniform(0.01, 0.03, assets)
    returns = rng.normal(drift, volatility, (days, assets))
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    volume = rng.uniform(1e5, 1e6, (days, assets))
    gap = np.diff(dates).astype("int64")
    cash = np.concatenate([[0.0], 0.03 * gap / 360.0])
    return dates, close, volume, cash


# A minimum-variance portfolio rebalanced every day on 20 days of returns:
# its weights move a lot, so its costs catch up with its excess return.
ALLOCATION = dict(method="minimum_variance", lookback=20, rebalance=1)
CAPITALS = list(np.logspace(5, 11, 7))


def test_the_capacity_curve_falls_with_capital_and_finds_its_break_even():
    dates, close, volume, cash = market()
    curve = qb.capacity_curve(
        dates,
        close,
        **ALLOCATION,
        capitals=CAPITALS,
        proportional_cost=0.0,
        impact_coefficient=1.0,
        volume=volume,
        cash_rate=cash,
        threads=4,
    )
    points = curve["points"]
    assert [p["capital"] for p in points] == CAPITALS
    excess = [p["excess_return"]["value"] for p in points]
    assert all(b < a for a, b in zip(excess, excess[1:]))
    assert points[0]["excess_return"]["unit"] == "annualised return"
    assert points[-1]["participation"]["median"] > points[0]["participation"]["median"]
    assert points[-1]["annual_impact_bps"] == pytest.approx(
        points[-1]["annual_cost_bps"]
    )

    breakeven = curve["break_even_capital"]
    assert curve["break_even_omitted"] is None
    assert breakeven["lower"] < breakeven["value"] < breakeven["upper"]
    assert breakeven["unit"] == "currency"
    assert "test inversion" in breakeven["method"]
    assert curve["bisection_runs"] > 0
    assert "square-root" in curve["costs"]

    # The same curve on one thread.
    alone = qb.capacity_curve(
        dates,
        close,
        **ALLOCATION,
        capitals=CAPITALS,
        proportional_cost=0.0,
        impact_coefficient=1.0,
        volume=volume,
        cash_rate=cash,
    )
    for key in ("value", "lower", "upper"):
        assert alone["break_even_capital"][key] == breakeven[key]
    # A test inversion gives bounds, not a standard error.
    assert np.isnan(breakeven["standard_error"])


def test_a_grid_that_does_not_bracket_the_break_even_says_why():
    dates, close, volume, cash = market()
    curve = qb.capacity_curve(
        dates,
        close,
        **ALLOCATION,
        capitals=[1e4, 1e5],
        proportional_cost=0.0,
        impact_coefficient=1.0,
        volume=volume,
        cash_rate=cash,
    )
    assert curve["break_even_capital"] is None
    assert "above the grid" in curve["break_even_omitted"]
    with pytest.raises(qb.Error, match="strictly increasing"):
        qb.capacity_curve(
            dates,
            close,
            **ALLOCATION,
            capitals=[1e6, 1e5],
            proportional_cost=0.0,
            impact_coefficient=1.0,
            volume=volume,
        )
    with pytest.raises(qb.Error, match="volume"):
        qb.capacity_curve(
            dates,
            close,
            **ALLOCATION,
            capitals=[1e5, 1e6],
            proportional_cost=0.0,
            impact_coefficient=1.0,
        )


def test_the_cost_sensitivity_falls_with_the_cost():
    dates, close, volume, cash = market(drift=0.0006)
    costs = [0.0, 0.001, 0.002]
    curve = qb.cost_sensitivity(
        dates,
        close,
        **ALLOCATION,
        initial_capital=1e6,
        proportional_costs=costs,
        cash_rate=cash,
    )
    points = curve["points"]
    assert [p["proportional_cost"] for p in points] == costs
    assert points[0]["annual_cost_bps"] == 0.0
    excess = [p["excess_return"]["value"] for p in points]
    assert excess[0] > excess[1] > excess[2]
    assert points[0]["participation"] is None
    assert curve["other_costs"] == "none"


SCRIPT = """strategy "Minimum variance"
universe all
schedule rebalance every(1d), execute next_close
portfolio minimum_variance(window=20d)
costs impact(sqrt, coefficient=1)
"""


def test_a_script_gives_the_curves_of_its_built_in_method():
    dates, close, volume, cash = market()
    common = dict(volume=volume, cash_rate=cash)
    scripted = qb.strategy_capacity_curve(
        SCRIPT, dates, close, capitals=CAPITALS[:3], **common
    )
    built_in = qb.capacity_curve(
        dates,
        close,
        **ALLOCATION,
        capitals=CAPITALS[:3],
        proportional_cost=0.0,
        impact_coefficient=1.0,
        **common,
    )
    for a, b in zip(scripted["points"], built_in["points"]):
        assert a["final_value"] == b["final_value"]
    assert scripted["fingerprint"] == qb.validate_strategy(SCRIPT)["fingerprint"]

    sensitivity = qb.strategy_cost_sensitivity(
        SCRIPT,
        dates,
        close,
        initial_capital=1e6,
        proportional_costs=[0.0, 0.001],
        **common,
    )
    assert (
        sensitivity["points"][1]["annual_cost_bps"]
        > sensitivity["points"][0]["annual_cost_bps"]
    )
    assert "square-root" in sensitivity["other_costs"]

    without = SCRIPT.replace(
        "costs impact(sqrt, coefficient=1)", "costs proportional(5bp)"
    )
    with pytest.raises(qb.Error, match="declare it in the costs"):
        qb.strategy_capacity_curve(
            without, dates, close, capitals=CAPITALS[:2], **common
        )
