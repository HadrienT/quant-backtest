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
    regime_lookback=0,
    regime_half_life=0.0,
)


def market(seed, periods=501, assets=80, industries=4, styles=2, quiet=None):
    """Returns whose covariance is known: exposures that do not move."""
    rng = np.random.default_rng(seed)
    equity = np.exp(rng.normal(size=assets))
    code = np.arange(assets) % industries
    raw = rng.normal(size=(assets, styles))
    style = (raw - equity @ raw / equity.sum()) / raw.std(axis=0)
    exposures = np.column_stack([np.ones(assets), np.eye(industries)[code], style])
    volatility = np.r_[0.01, np.full(industries, 0.005), np.full(styles, 0.003)]
    specific = 0.015 * np.exp(0.3 * rng.normal(size=assets))
    if quiet is not None:
        specific[quiet] *= 0.02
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


def bartlett(x, weights, lags):
    x = x * np.sqrt(weights)[:, None]
    out = x.T @ x
    for lag in range(1, lags + 1):
        cross = x[lag:].T @ x[:-lag]
        out += (1 - lag / (lags + 1)) * (cross + cross.T)
    return out


def decay(periods, half_life):
    w = 0.5 ** (np.arange(periods)[::-1] / half_life)
    return w / w.sum()


def design(tables, row):
    """Exposures at a row, shares of the industries, and a basis of the factor
    returns whose industries sum to zero: any basis gives the same regression."""
    _, equity, industries, styles = tables
    e, raw, code = equity[row], styles[row], industries[row]
    style = (raw - e @ raw / e.sum()) / raw.std(axis=0)
    count = industries.max() + 1
    x = np.column_stack([np.ones(len(e)), np.eye(count)[code], style])
    share = np.bincount(code, e) / e.sum()
    constraint = np.r_[0.0, share, np.zeros(styles.shape[2])]
    return x, share, np.linalg.svd(constraint[None])[2][1:].T


def centre(share, factors):
    """Moves the mean of the industries to the market."""
    shift = np.eye(factors)
    shift[0, 1 : 1 + len(share)] = share
    shift[1 : 1 + len(share), 1 : 1 + len(share)] -= share
    return shift


def dense_model(tables, model):
    """The estimator of ADR-025 written with assets x assets matrices and a
    linear solve, for data whose specific variances all come out positive."""
    returns, equity, industries, styles = tables
    periods, assets = returns.shape
    lookback = model["lookback"]
    count = industries.max() + 1

    factors = 1 + count + styles.shape[2]
    today, share, _ = design(tables, periods - 1)
    shift = centre(share, factors)
    f, u, seen, loadings, squares = [], [], [], [], []
    for row in range(periods - lookback, periods):
        x, _, basis = design(tables, row - 1)
        w = np.sqrt(equity[row - 1]) * ~np.isnan(returns[row])
        r = np.nan_to_num(returns[row])
        xb = x @ basis
        b = basis @ np.linalg.solve((xb.T * w) @ xb, xb.T * w)
        kept = w > 0
        f.append(shift @ b @ r)
        u.append((r - x @ b @ r) * kept)
        seen.append(kept)
        loadings.append(shift @ b)
        squares.append(((np.eye(assets) - x @ b) ** 2) * np.outer(kept, kept))

    def specific(half_life, lags):
        w = decay(lookback, half_life)
        total = w @ np.array(seen)
        observed = np.diag(bartlett(np.array(u), w, lags)) / total
        system = np.tensordot(w, np.array(squares), 1) / total[:, None]
        out = np.linalg.solve(system, observed)
        assert (out > 0).all()
        return out

    own = specific(model["specific_half_life"], model["specific_lags"])
    noise = specific(model["volatility_half_life"], model["volatility_lags"])
    f = np.array(f)
    v = decay(lookback, model["volatility_half_life"])
    c = bartlett(
        f, decay(lookback, model["correlation_half_life"]), model["correlation_lags"]
    )
    scale = np.sqrt(np.diag(bartlett(f, v, model["volatility_lags"])) / np.diag(c))
    c = shift @ (c * np.outer(scale, scale)) @ shift.T
    c -= sum(k * (b * noise) @ b.T for k, b in zip(v, loadings))
    values, vectors = np.linalg.eigh(c)
    covariance = (vectors * np.maximum(values, 0)) @ vectors.T
    return today, covariance, np.sqrt(own)


@pytest.mark.parametrize("lags", [(0, 0, 0), (3, 2, 4)])
def test_model_is_the_dense_estimator(lags):
    tables, _, _ = market(8, periods=301)
    rng = np.random.default_rng(8)
    returns, equity, industries, styles = (t.copy() for t in tables)
    # Market values and styles that move, and an asset not quoted for a while.
    equity *= np.exp(np.cumsum(0.02 * rng.normal(size=equity.shape), axis=0))
    styles += np.cumsum(0.02 * rng.normal(size=styles.shape), axis=0)
    returns[100:140, 3] = np.nan
    model = dict(
        MODEL,
        volatility_half_life=60.0,
        specific_half_life=150.0,
        volatility_lags=lags[0],
        correlation_lags=lags[1],
        specific_lags=lags[2],
    )
    m = qb.factor_risk_model(returns, equity, industries, styles, **model)
    exposures, covariance, specific = dense_model(
        (returns, equity, industries, styles), model
    )
    np.testing.assert_allclose(m["exposures"], exposures, atol=1e-10)
    np.testing.assert_allclose(m["specific_volatility"], specific, rtol=1e-7)
    np.testing.assert_allclose(
        m["factor_covariance"], covariance, atol=1e-8 * covariance.max()
    )
    # The industry constraint costs no eigenvalue, and it holds.
    assert m["clipped_eigenvalues"] == 0
    share = np.bincount(industries[-1], equity[-1]) / equity[-1].sum()
    assert share @ m["factor_covariance"][1:5, 1:5] @ share < 1e-15


def test_regime_multipliers_are_the_mean_of_the_squared_surprises():
    """Eq. 4.3, 4.4, 5.10 and 5.11 of USE4 written from the factor returns and
    residuals of regressions made here."""
    (returns, equity, industries, styles), _, _ = market(5, periods=201)
    returns = returns * np.r_[np.ones(170), np.full(31, 2.0)][:, None]
    returns[50:70, 7] = np.nan
    returns[100:180, 9] = np.nan
    # Market values move between industries, so the constraint does too.
    equity = equity * np.exp(np.outer(np.linspace(0, 1, 201), industries[0] == 2))
    model = dict(MODEL, lookback=100, minimum_observations=40, specific_half_life=60.0)
    plain = qb.factor_risk_model(returns, equity, industries, styles, **model)
    model.update(regime_lookback=80, regime_half_life=20.0)
    m = qb.factor_risk_model(returns, equity, industries, styles, **model)
    tables = (returns, equity, industries, styles)
    f, u, shifts = [np.zeros(7)], [np.zeros(80)], [np.eye(7)]
    for t in range(1, 201):
        x, share, basis = design(tables, t - 1)
        kept = ~np.isnan(returns[t])
        xb, w = (x @ basis)[kept], np.sqrt(equity[t - 1][kept])
        f.append(basis @ np.linalg.solve((xb.T * w) @ xb, xb.T * w @ returns[t][kept]))
        u.append(returns[t] - x @ f[-1])
        shifts.append(centre(share, 7))
    f, u = np.array(f), np.array(u)
    factor, specific = [], []
    for t in range(121, 201):
        past = slice(t - 100, t)
        read = decay(100, model["volatility_half_life"])
        factor.append(np.mean(f[t] ** 2 / (read @ (f[past] @ shifts[t].T) ** 2)))
        w = decay(100, model["specific_half_life"])[:, None] * ~np.isnan(u[past])
        own = np.nansum(w * u[past] ** 2, axis=0) / w.sum(axis=0)
        used = ~np.isnan(u[t]) & ((~np.isnan(u[past])).sum(axis=0) >= 40)
        value = equity[t - 1][used]
        specific.append(value @ (u[t] ** 2 / own)[used] / value.sum())
    weights = decay(80, 20.0)
    assert m["factor_multiplier"] == pytest.approx(np.sqrt(weights @ factor))
    assert m["specific_multiplier"] == pytest.approx(np.sqrt(weights @ specific))
    assert m["factor_multiplier"] > 1.2 and m["specific_multiplier"] > 1.2
    assert plain["factor_multiplier"] == plain["specific_multiplier"] == 1.0
    np.testing.assert_allclose(
        m["factor_covariance"], plain["factor_covariance"] * (weights @ factor)
    )
    np.testing.assert_allclose(
        m["specific_volatility"],
        plain["specific_volatility"] * m["specific_multiplier"],
    )


def test_regime_leaves_out_an_asset_that_made_its_industry():
    """Alone in its industry an asset has no residual but rounding noise; the
    others then join it."""
    (returns, equity, industries, styles), _, _ = market(5, periods=401)
    equity = equity.copy()
    members = np.flatnonzero(industries[0] == 3)
    equity[:320, members[1:]] = np.nan
    equity[:, members[0]] = 1.0
    model = dict(MODEL, lookback=70, minimum_observations=40)
    model.update(regime_lookback=100, regime_half_life=42.0)
    w = np.full((1, 80), 1 / 80)
    args = dict(first=370, newey_west_lags=0)
    m = qb.factor_risk_model(returns, equity, industries, styles, **model)
    assert m["specific_multiplier"] == pytest.approx(1.0, abs=0.1)
    r = qb.factor_risk_backtest(
        returns, equity, industries, styles, portfolios=w, **args, **model
    )
    assert r["bias"][0]["value"] == pytest.approx(1.0, abs=0.4)


def test_regime_backtest_is_the_model_of_each_date():
    (returns, equity, industries, styles), _, _ = market(6, periods=200)
    industries = industries.copy()
    industries[:10, ::9] = 4  # an industry that only the regime reads
    w = np.full((1, 80), 1 / 80)
    model = dict(MODEL, lookback=100, regime_lookback=60, regime_half_life=20.0)
    r = qb.factor_risk_backtest(
        returns[8:],
        equity[8:],
        np.where(industries == 4, 0, industries)[8:],
        styles[8:],
        portfolios=w,
        newey_west_lags=0,
        **model,
    )
    assert r["as_of"][0] == 160
    for f in (0, 15, 30):
        m = qb.factor_risk_model(
            returns[8:],
            equity[8:],
            np.where(industries == 4, 0, industries)[8:],
            styles[8:],
            as_of=160 + f,
            portfolios=w,
            **model,
        )
        assert r["volatility"][f, 0] == m["portfolios"][0]["volatility"]
    # An industry of the rows that only the regime reads is not ignored.
    for call, extra in (
        (qb.factor_risk_model, dict(as_of=165)),
        (qb.factor_risk_backtest, dict(portfolios=w, newey_west_lags=0, first=165)),
    ):
        with pytest.raises(qb.Error, match="industry 4 has no asset"):
            call(returns, equity, industries, styles, **extra, **model)


def test_regime_adjustment_changes_little_when_volatility_does_not_move():
    model = dict(MODEL, regime_lookback=250, regime_half_life=42.0)
    multipliers = []
    for seed in range(20):
        m = qb.factor_risk_model(*market(seed)[0], **model)
        multipliers.append([m["factor_multiplier"], m["specific_multiplier"]])
    np.testing.assert_allclose(np.mean(multipliers, axis=0), 1.0, atol=0.03)


def test_regime_adjustment_needs_its_history():
    tables, _, _ = market(1, periods=300)
    with pytest.raises(qb.Error, match="row 350"):
        qb.factor_risk_model(
            *tables, **dict(MODEL, regime_lookback=100, regime_half_life=42.0)
        )
    with pytest.raises(qb.Error, match="before the data"):
        qb.factor_risk_backtest(
            *tables,
            portfolios=np.full((1, 80), 1 / 80),
            newey_west_lags=0,
            **dict(MODEL, regime_lookback=2**64 - 100, regime_half_life=42.0),
        )
    for lookback, half_life in ((10, 0.0), (0, 42.0), (10, np.nan)):
        wrong = dict(MODEL, regime_lookback=lookback, regime_half_life=half_life)
        with pytest.raises(qb.Error, match="zero for both"):
            qb.factor_risk_model(*tables, **wrong)


def test_noise_is_read_with_the_weights_of_the_factors():
    """The market calms down: a slow specific half-life must not make the model
    take off more noise than its fast factor covariance holds. Industries hold
    the most: twenty assets each."""
    ratios = []
    for seed in range(10):
        (returns, *rest), _, _ = market(seed)
        returns[:300] *= 3.0
        model = dict(MODEL, volatility_half_life=40.0, specific_half_life=250.0)
        m = qb.factor_risk_model(returns, *rest, **model)
        ratios.append(np.diag(m["factor_covariance"])[1:5] / 0.005**2)
    assert 0.6 < np.mean(ratios) < 1.6


def test_recent_listings_and_quiet_assets_do_not_stop_the_model():
    quiet = []
    for seed in range(100):
        (returns, *rest), _, _ = market(seed, periods=251, quiet=9)
        returns[:-1, :5] = np.nan
        m = qb.factor_risk_model(returns, *rest, **MODEL)
        assert m["structural"][:5].all()
        assert np.isfinite(m["specific_volatility"]).all()
        assert (m["specific_volatility"] > 0).all()
        quiet.append(m["structural"][9])
    # The residual of an asset with hardly any risk of its own is the noise of
    # the others: its variance is sometimes read as zero, and is then replaced.
    assert 0 < np.mean(quiet) < 1


def test_an_industry_keeps_its_risk_whatever_its_rank():
    """Two industries of the same market value but for one part in a million, or
    for nothing at all: which one is the largest changes no forecast. The first
    one has a volatility of its own, then a shock."""
    rng = np.random.default_rng(0)
    code = np.tile(np.arange(80) % 4, (251, 1))
    factors = rng.normal(size=(251, 5)) * [0.01, 0.015, 0.003, 0.004, 0.004]
    factors[-40:, 1] *= 3.0
    returns = factors[:, :1] + factors[:, 1:][:, code[0]]
    returns += rng.normal(size=returns.shape) * 0.015
    w = (code[0] == 0) / 20 - (code[0] == 1) / 20
    model = dict(MODEL, volatility_half_life=40.0, portfolios=w[None])
    risks = []
    for change in (-1e-6, 0.0, 1e-6):
        equity = np.full((251, 80), 0.5)
        equity[:, code[0] == 0] = np.tile([1.0, 3.0], 10)
        equity[:, code[0] == 1] = 2.0 + change
        m = qb.factor_risk_model(returns, equity, code, None, **model)
        risks.append(m["portfolios"][0]["volatility"])
    np.testing.assert_allclose(risks, risks[1], rtol=1e-4)
    realized = np.sqrt(decay(250, 40.0) @ (returns[1:] @ w) ** 2)
    assert risks[1] == pytest.approx(realized, rel=0.1)


@pytest.mark.parametrize("others", [1, 2])
def test_departed_assets_do_not_stop_the_model(others):
    """An industry held one or two assets, which left before the date."""
    (returns, equity, industries, styles), _, _ = market(1, periods=251)
    returns, equity = returns.copy(), equity.copy()
    members = np.flatnonzero(industries[0] == 3)
    returns[:100, members[others:]] = np.nan
    returns[100:, members[:others]] = np.nan
    equity[100:, members[:others]] = np.nan
    equity[:100, members[:others]] = 1.0
    m = qb.factor_risk_model(returns, equity, industries, styles, **MODEL)
    assert np.isnan(m["specific_volatility"][members[:others]]).all()
    assert (m["specific_volatility"][members[others:]] > 0).all()
    assert np.isfinite(m["factor_covariance"]).all()


def test_structural_volatility_follows_the_exposures():
    rng = np.random.default_rng(4)
    (returns, equity, industries, styles), exposures, _ = market(4, periods=251)
    volatility = 0.01 * np.exp(0.5 * exposures[:, -1])
    factors = rng.normal(size=(251, exposures.shape[1])) * 0.004
    returns = factors @ exposures.T + rng.normal(size=returns.shape) * volatility
    recent = np.array([np.argmin(exposures[:, -1]), np.argmax(exposures[:, -1])])
    returns[:-20, recent] = np.nan
    m = qb.factor_risk_model(returns, equity, industries, styles, **MODEL)
    assert list(np.flatnonzero(m["structural"])) == sorted(recent)
    np.testing.assert_allclose(
        m["specific_volatility"][recent], volatility[recent], rtol=0.15
    )


def test_eigenfactor_adjustment_is_the_measured_bias():
    """Against simulations written here, eigenvector by eigenvector."""
    tables, _, _ = market(6, periods=251)
    model = dict(MODEL, lookback=60, minimum_observations=30)
    model.update(volatility_half_life=1e9, correlation_half_life=1e9)
    model["specific_half_life"] = 1e9
    plain = qb.factor_risk_model(*tables, **model)
    model["eigenfactor_simulations"] = 2000
    adjusted = qb.factor_risk_model(*tables, **model)
    f = plain["factor_returns"]
    raw = f.T @ f / 60
    values, vectors = np.linalg.eigh(raw)
    values, vectors = values[1:], vectors[:, 1:]  # the industry constraint
    rng = np.random.default_rng(0)
    ratios = []
    for _ in range(2000):
        draws = rng.normal(size=(60, len(values))) * np.sqrt(values)
        simulated, u = np.linalg.eigh(draws.T @ draws / 60)
        ratios.append(np.einsum("ik,i,ik->k", u, values, u) / simulated)
    expected = (vectors * values * (np.mean(ratios, axis=0) - 1)) @ vectors.T
    change = adjusted["factor_covariance"] - plain["factor_covariance"]
    assert np.mean(ratios, axis=0)[0] > 1.1
    along = np.einsum("ik,ij,jk->k", vectors, change, vectors)
    wanted = np.einsum("ik,ij,jk->k", vectors, expected, vectors)
    np.testing.assert_allclose(along / values, wanted / values, atol=0.03)


def test_industries_are_those_of_the_rows_read():
    (returns, equity, industries, styles), _, _ = market(2, periods=320)
    industries = industries.copy()
    industries[310:, :10] = 4  # a new industry, later
    m = qb.factor_risk_model(
        returns, equity, industries, styles, as_of=300, **dict(MODEL, lookback=200)
    )
    assert m["industries"] == 4


def test_short_samples_are_refused():
    with pytest.raises(qb.Error, match="30 periods"):
        qb.bias_statistic(np.ones(29), np.ones(29), newey_west_lags=0)
    tables, _, _ = market(1, periods=60)
    with pytest.raises(qb.Error, match="more periods than there are factors"):
        qb.factor_risk_model(*tables, **dict(MODEL, lookback=7, minimum_observations=2))
