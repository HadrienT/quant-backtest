import numpy as np
import pytest

import quantbacktest as qb

MODEL = dict(
    lookback=250,
    volatility_half_life=120.0,
    correlation_half_life=250.0,
    specific_half_life=120.0,
    volatility_lags=0,
    correlation_lags=0,
    specific_lags=0,
    minimum_observations=60,
    eigenfactor_simulations=0,
    seed=1,
)


def market(seed, periods=501, assets=80, industries=4, styles=2):
    """Returns whose covariance is known: exposures that do not move."""
    rng = np.random.default_rng(seed)
    equity = np.exp(rng.normal(size=assets))
    code = np.arange(assets) % industries
    raw = rng.normal(size=(assets, styles))
    style = (raw - equity @ raw / equity.sum()) / raw.std(axis=0)
    exposures = np.column_stack([np.ones(assets), np.eye(industries)[code], style])
    volatility = np.r_[0.01, np.full(industries, 0.005), np.full(styles, 0.003)]
    specific = 0.015 * np.exp(0.3 * rng.normal(size=assets))
    factors = rng.normal(size=(periods, len(volatility))) * volatility
    returns = factors @ exposures.T + rng.normal(size=(periods, assets)) * specific
    tables = (
        returns,
        np.tile(equity, (periods, 1)),
        np.tile(code, (periods, 1)),
        np.tile(raw, (periods, 1, 1)),
    )
    covariance = (exposures * volatility**2) @ exposures.T + np.diag(specific**2)
    return tables, exposures, covariance


def test_model_gives_the_known_risk_and_its_decomposition():
    ratios = []
    for seed in range(12):
        tables, exposures, covariance = market(seed)
        w = np.random.default_rng(seed).dirichlet(np.ones(80))
        m = qb.factor_risk_model(*tables, portfolios=w[None], **MODEL)
        assert m["as_of"] == 500
        assert (m["industries"], m["styles"]) == (4, 2)
        np.testing.assert_allclose(m["exposures"], exposures, atol=1e-12)
        assert m["factor_returns"].shape == (250, 7)
        assert not m["structural"].any()
        (risk,) = m["portfolios"]
        x = w @ m["exposures"]
        variance = x @ m["factor_covariance"] @ x + w**2 @ m["specific_volatility"] ** 2
        assert risk["volatility"] == pytest.approx(np.sqrt(variance), rel=1e-12)
        total = risk["factor_contributions"].sum() + risk["specific_contribution"]
        assert total == pytest.approx(risk["volatility"], rel=1e-12)
        assert risk["asset_contributions"].sum() == pytest.approx(total, rel=1e-12)
        ratios.append(w @ covariance @ w / variance)
    assert np.sqrt(np.mean(ratios)) == pytest.approx(1.0, abs=0.04)


def test_backtest_bias_is_one_and_doubles_with_the_returns():
    tables, _, _ = market(3)
    w = np.full((1, 80), 1.0 / 80)
    args = dict(alphas=np.ones((1, 80)), newey_west_lags=0, threads=2, **MODEL)
    r = qb.factor_risk_backtest(*tables, portfolios=w, **args)
    assert r["as_of"][0] == 250 and len(r["as_of"]) == 250
    for bias in r["bias"] + r["optimized_bias"]:
        assert bias["value"] == pytest.approx(1.0, abs=3 * bias["standard_error"])
    assert r["optimized_weights"].shape == (250, 1, 80)
    np.testing.assert_allclose(r["realized"][:, 0], tables[0][251:].mean(axis=1))
    again = qb.bias_statistic(
        2 * r["realized"][:, 0], r["volatility"][:, 0], newey_west_lags=0
    )
    assert again["value"] == pytest.approx(2 * r["bias"][0]["value"])
    # The same weights, date by date.
    dated = np.broadcast_to(w[:, None, :], (1, 501, 80))
    same = qb.factor_risk_backtest(*tables, portfolios=dated, **args)
    np.testing.assert_array_equal(same["volatility"], r["volatility"])


def test_rows_after_the_date_are_not_read():
    tables, _, _ = market(5, periods=320)
    before = qb.factor_risk_model(*tables, as_of=300, **MODEL)
    cut = [t[:301] for t in tables]
    after = qb.factor_risk_model(*cut, **MODEL)
    np.testing.assert_array_equal(
        before["factor_covariance"], after["factor_covariance"]
    )


def test_unusable_inputs_are_refused():
    (returns, equity, industries, styles), _, _ = market(1, periods=251)
    with pytest.raises(TypeError):
        qb.factor_risk_model(returns, equity, industries, styles)
    for bad in (
        (returns, equity, industries.astype(float), styles),
        (returns, equity, industries + 100, styles),
        (returns, equity, industries, styles[:, :, 0]),
        (returns, equity[1:], industries, styles),
        (returns, -equity, industries, styles),
    ):
        with pytest.raises(Exception, match="must|industries"):
            qb.factor_risk_model(*bad, **MODEL)
    with pytest.raises(Exception, match="as_of"):
        qb.factor_risk_model(returns, equity, industries, styles, as_of=-1, **MODEL)
    # Without industries, without styles: the market alone.
    alone = qb.factor_risk_model(returns, equity, None, None, **MODEL)
    assert alone["factor_covariance"].shape == (1, 1)
