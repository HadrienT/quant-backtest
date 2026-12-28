"""The ex-ante risk of a run by the factor risk model, and its place in the
report (ADR-025)."""

import numpy as np
import pytest
from test_factor_risk import MODEL, market

import quantbacktest as qb

ARGS = dict(MODEL, lookback=150, newey_west_lags=0)


@pytest.fixture(scope="module")
def book():
    """A minimum variance book on the last 260 of 400 rows, whose first 60 rows
    hold nothing."""
    (returns, *rest), _, _ = market(3, periods=400)
    close = 100 * np.cumprod(1 + returns, axis=0)
    dates = np.arange("2018-01-01", "2021-01-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:400]
    run = qb.run_allocation(
        dates[140:],
        close[140:],
        method="minimum_variance",
        lookback=60,
        rebalance=20,
        initial_capital=1e6,
        proportional_cost=0.0005,
        max_weight=0.2,
    )
    returns[1:] = close[1:] / close[:-1] - 1
    return run, dates, (returns, *rest)


def test_risk_of_a_run_is_that_of_its_weights(book):
    run, dates, tables = book
    risk = qb.strategy_factor_risk(run, *tables, dates=dates, **ARGS)
    s = run["strategy"]
    assert risk["dates"][0] == dates[150] and risk["dates"][-1] == dates[398]
    weights = np.zeros((400, 80))
    weights[140:] = s["exposure"] / s["value"][:, None]
    held = np.abs(weights[150:399]).sum(axis=1) > 0
    assert risk["idle"] == (~held).sum() > 0
    assert risk["omitted"] == 0
    np.testing.assert_array_equal(risk["volatility"] > 0, held)
    np.testing.assert_allclose(
        risk["realized"], (weights[150:399] * tables[0][151:]).sum(axis=1), atol=1e-15
    )
    parts = risk["factor_contributions"].sum(axis=1) + risk["specific_contribution"]
    np.testing.assert_allclose(parts, risk["volatility"], rtol=1e-12)
    model = {k: v for k, v in ARGS.items() if k != "newey_west_lags"}
    for row in (260, 398):
        m = qb.factor_risk_model(
            *tables, as_of=row, portfolios=weights[row][None], **model
        )
        (p,) = m["portfolios"]
        assert risk["volatility"][row - 150] == p["volatility"]
        np.testing.assert_array_equal(risk["exposures"][row - 150], p["exposures"])
        np.testing.assert_array_equal(
            risk["factor_contributions"][row - 150], p["factor_contributions"]
        )
    z = (risk["realized"] / np.where(held, risk["volatility"], 1.0))[held]
    assert risk["bias"]["value"] == pytest.approx(z.std(), rel=0.01)


def test_nothing_after_the_run_is_read(book):
    run, dates, tables = book
    s = run["strategy"]
    short = {k: s[k][:220] for k in ("dates", "value", "exposure")}
    a = qb.strategy_factor_risk(short, *tables, dates=dates, **ARGS)
    changed = [t.copy() for t in tables]
    changed[0][360:] = 0.5
    changed[1][360:] = 7.0
    changed[2][360:] = 9
    changed[3][360:] = 0.0
    b = qb.strategy_factor_risk(short, *changed, dates=dates, **ARGS)
    np.testing.assert_array_equal(a["volatility"], b["volatility"])
    assert a["bias"] == b["bias"]


def report(run, **overrides):
    args = dict(bootstrap_replications=0, mean_block_length=5.0, seed=1)
    return qb.strategy_report(run, **dict(args, drawdown_paths=0, **overrides))


def test_report_lays_the_risk_out(book):
    run, dates, tables = book
    names = dict(industry_names=list("abcd"), style_names=["size", "value"])
    risk = qb.strategy_factor_risk(run, *tables, dates=dates, **names, **ARGS)
    out = report(run, factor_risk=risk, points_per_year=252)
    section = out["exposure"]
    figures = section["figures"]
    bias = figures["risk_bias_statistic"]
    assert "it leaves out 0 dates" in bias["convention"]
    assert dict(bias, convention=risk["bias"]["convention"]) == risk["bias"]
    held = risk["volatility"] > 0
    shares = [
        figures[f"risk_share_{k}"]["value"]
        for k in ("market", "industries", "styles", "specific")
    ]
    assert sum(shares) == pytest.approx(1.0)
    by_factor = risk["factor_contributions"][held] / risk["volatility"][held, None]
    assert shares[0] == pytest.approx(by_factor[:, 0].mean())
    assert shares[1] == pytest.approx(by_factor[:, 1:5].sum(axis=1).mean())
    assert shares[2] == pytest.approx(by_factor[:, 5:].sum(axis=1).mean())
    chart = section["charts"]["ex_ante_volatility"]
    np.testing.assert_allclose(chart["y"], risk["volatility"] * np.sqrt(252))
    assert figures["average_ex_ante_volatility"]["value"] == pytest.approx(
        risk["volatility"].mean() * np.sqrt(252)
    )
    assert len(section["charts"]["risk_share_market"]["x"]) == held.sum()
    exposures = section["tables"]["factor_exposures"]["values"]
    assert list(exposures) == ["market", *"abcd", "size", "value"]
    size = risk["exposures"][held, 5]
    np.testing.assert_allclose(exposures["size"], [size.mean(), size.min(), size.max()])
    risks = section["tables"]["factor_risk_shares"]["values"]
    assert sum(v[0] for v in risks.values()) == pytest.approx(1.0)
    assert "exposure.ex_ante_risk" not in out["omitted"]
    for e in figures.values():
        assert e["method"] and e["convention"] and e["unit"]


def test_dates_without_a_model_are_left_out(book):
    run, dates, (returns, equity, industries, styles) = book
    equity = equity.copy()
    equity[300:310] = np.where(np.arange(80) == 4, np.nan, equity[300:310])
    exposure = np.ones((260, 80)) * 1000.0
    flat = dict(dates=dates[140:], value=np.full(260, 1e5), exposure=exposure)
    tables = (returns, equity, industries, styles)
    risk = qb.strategy_factor_risk(flat, *tables, dates=dates, **ARGS)
    assert risk["omitted"] == 10
    assert np.isnan(risk["volatility"]).sum() == 10
    assert np.isnan(risk["volatility"][150:160]).all()
    figures = report(flat, factor_risk=risk)["exposure"]["figures"]
    assert "leaves out 10 dates" in figures["risk_bias_statistic"]["convention"]
    assert "239 dates held and covered" in figures["risk_share_market"]["convention"]


def test_a_missing_next_return_does_not_change_the_forecast(book):
    """The volatility is known before the return, so it cannot depend on it."""
    run, dates, (returns, *rest) = book
    flat = dict(
        dates=dates[140:],
        value=np.full(260, 1e5),
        exposure=np.where(np.arange(80) % 2, 1000.0, -500.0) * np.ones((260, 1)),
    )
    whole = qb.strategy_factor_risk(flat, returns, *rest, dates=dates, **ARGS)
    returns = returns.copy()
    returns[301, 4] = np.nan
    risk = qb.strategy_factor_risk(flat, returns, *rest, dates=dates, **ARGS)
    assert (risk["omitted"], risk["unrealized"], risk["idle"]) == (0, 1, 0)
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(risk["realized"])), [150])
    np.testing.assert_array_equal(risk["volatility"][:151], whole["volatility"][:151])
    weights = flat["exposure"][10:259] / 1e5
    np.testing.assert_allclose(risk["weights"], weights)
    monthly = report(flat, factor_risk=risk, periods_per_year=12)["exposure"]
    assert monthly["figures"]["average_ex_ante_volatility"]["value"] == pytest.approx(
        risk["volatility"].mean() * np.sqrt(12)
    )


def test_decomposition_over_a_longer_horizon():
    tables, _, _ = market(2, periods=400)
    w = np.full((1, 80), 1 / 80)
    r = qb.factor_risk_backtest(*tables, portfolios=w, horizon=4, **ARGS)
    parts = r["factor_contributions"].sum(axis=2) + r["specific_contribution"]
    np.testing.assert_allclose(parts, r["volatility"], rtol=1e-12)


def test_the_report_refuses_an_altered_risk(book):
    run, dates, tables = book
    risk = qb.strategy_factor_risk(run, *tables, dates=dates, **ARGS)

    def altered(key, change):
        value = np.array(risk[key], copy=True)
        change(value)
        return dict(risk, **{key: value})

    def put(at, x):
        return lambda a: a.__setitem__(at, x)

    for key, at, x in (
        ("factor_contributions", (100, 2), np.nan),
        ("specific_contribution", 100, np.nan),
        ("exposures", (100, 2), np.inf),
        ("volatility", 100, np.inf),
        ("volatility", 100, -1.0),
        ("volatility", 100, 0.5),
    ):
        with pytest.raises(qb.Error, match="do not sum"):
            report(run, factor_risk=altered(key, put(at, x)))
    for other in ("equal_weight", "buy_and_hold"):
        with pytest.raises(qb.Error, match="another book"):
            report(run[other], factor_risk=risk)
    with pytest.raises(qb.Error, match="dates in order"):
        report(run, factor_risk=dict(risk, dates=risk["dates"][::-1]))
    with pytest.raises(qb.Error, match="not a number"):
        report(run, factor_risk=dict(risk, bias=dict(risk["bias"], value=np.nan)))
    for names in (["market", "a"], ["specific", "a"], ["a", "a"]):
        risk = qb.strategy_factor_risk(
            run, *tables, dates=dates, style_names=names, **ARGS
        )
        with pytest.raises(qb.Error, match="different names"):
            report(run, factor_risk=risk)


def test_a_book_or_a_calendar_that_makes_no_sense_is_refused(book):
    run, dates, tables = book
    s = {k: run["strategy"][k].copy() for k in ("dates", "value", "exposure")}
    with pytest.raises(qb.Error, match="increasing"):
        wrong = np.r_[dates[:140][::-1], dates[140:]]
        qb.strategy_factor_risk(s, *tables, dates=wrong, **ARGS)
    s["value"][100] = 0.0
    with pytest.raises(qb.Error, match=str(dates[240])):
        qb.strategy_factor_risk(s, *tables, dates=dates, **ARGS)


def test_what_does_not_fit_the_run_is_refused(book):
    run, dates, tables = book
    assert "strategy_factor_risk" in report(run)["omitted"]["exposure.ex_ante_risk"]
    with pytest.raises(qb.Error, match="consecutive rows"):
        gap = np.r_[dates[:200], dates[201:], dates[-1:] + np.timedelta64(1, "D")]
        qb.strategy_factor_risk(run, *tables, dates=gap, **ARGS)
    with pytest.raises(qb.Error, match="one row per date"):
        qb.strategy_factor_risk(run, *tables, **ARGS)
    with pytest.raises(qb.Error, match="one column per asset"):
        cut = [t[:, :70] for t in tables]
        qb.strategy_factor_risk(run, *cut, dates=dates, **ARGS)
    with pytest.raises(qb.Error, match="'style_names' must have 2 names"):
        qb.strategy_factor_risk(run, *tables, dates=dates, style_names=["a"], **ARGS)
    risk = qb.strategy_factor_risk(run, *tables, dates=dates, **ARGS)
    with pytest.raises(qb.Error, match="confidence"):
        report(run, factor_risk=risk, confidence=0.9)
    s = run["strategy"]
    other = {k: s[k][:200] for k in ("dates", "value", "exposure")}
    with pytest.raises(qb.Error, match="not computed on this run"):
        report(other, factor_risk=risk)
