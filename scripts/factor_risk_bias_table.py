#!/usr/bin/env python3
"""Print the tables of ADR-025: the factor risk model on simulated markets.

Three tables on markets whose risk is known, then three other measures:
1. what a forecast of the model leaves out, against the true covariance, with and
   without the corrections of the model, over independent markets;
2. the bias statistic on the returns that follow, one market per row;
3. the same when the volatility of the market moves, which the model does not know;
4. the risk of the next day when the volatility moves and when it does not, with
   and without the volatility regime adjustment;
5. what is left of a shock on the volatility of one industry;
6. how often the interval of the bias statistic holds 1 when the forecasts are right.

It needs the quantbacktest wheel (scripts/build_wheel.sh).

    python scripts/factor_risk_bias_table.py --threads 4
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import quantbacktest as qb

INDUSTRIES, STYLES = 11, 5
LOOKBACK = 500
MODEL = dict(
    lookback=LOOKBACK,
    volatility_half_life=126.0,
    correlation_half_life=252.0,
    specific_half_life=126.0,
    volatility_lags=0,
    correlation_lags=0,
    specific_lags=0,
    minimum_observations=60,
    seed=1,
)
# USE4S reads its volatility regime with a half-life of 42 days (USE4, table 4.1).
NO_REGIME = dict(regime_lookback=0, regime_half_life=0.0)
REGIME_LOOKBACK = 252
SIMULATIONS = 50
NAMES = [
    "market",
    "30 assets, long",
    "30 assets against the market",
    "one industry",
    "one style",
    "minimum variance",
    "optimized, random alpha",
    "optimized, factor alpha",
]


class Market:
    """r = X f + u, exposures fixed, factors and specific returns Gaussian."""

    def __init__(self, assets, periods, seed, regimes=False):
        rng = np.random.default_rng([seed, assets])
        self.rng = rng
        factors = 1 + INDUSTRIES + STYLES
        equity = np.exp(0.7 * rng.normal(size=assets))
        code = np.arange(assets) % INDUSTRIES
        raw = rng.normal(size=(assets, STYLES))
        style = (raw - equity @ raw / equity.sum()) / raw.std(axis=0)
        x = np.column_stack([np.ones(assets), np.eye(INDUSTRIES)[code], style])
        volatility = np.r_[
            0.01,
            rng.uniform(0.004, 0.008, INDUSTRIES),
            rng.uniform(0.0015, 0.004, STYLES),
        ]
        mix = 0.3 * rng.normal(size=(factors, 3))
        c = mix @ mix.T + np.eye(factors)
        scale = volatility / np.sqrt(np.diag(c))
        covariance = c * np.outer(scale, scale)
        specific = 0.015 * np.exp(0.35 * rng.normal(size=assets))
        self.true = x @ covariance @ x.T + np.diag(specific**2)
        # Regimes: every volatility is multiplied by a common factor, whose
        # logarithm reverts with a half-life of 60 periods.
        level = np.ones(periods)
        if regimes:
            decay, log = 0.5 ** (1 / 60), 0.0
            for t in range(periods):
                log = decay * log + 0.4 * np.sqrt(1 - decay**2) * rng.normal()
                level[t] = np.exp(log)
        f = rng.multivariate_normal(np.zeros(factors), covariance, periods)
        u = rng.normal(size=(periods, assets)) * specific
        self.returns = (f @ x.T + u) * level[:, None]
        self.level = level
        self.equity, self.code, self.raw, self.x = equity, code, raw, x
        # The regression of the model, for the portfolios of its factors and
        # for the version without corrections.
        w = np.sqrt(equity)
        share = np.bincount(code, equity)
        reduce = np.delete(np.eye(factors), INDUSTRIES, axis=1)
        reduce[INDUSTRIES, 1:INDUSTRIES] = -share[:-1] / share[-1]
        xr = x @ reduce
        self.pure = reduce @ np.linalg.solve((xr.T * w) @ xr, xr.T * w)

    def tables(self):
        periods = len(self.returns)
        return (
            self.returns,
            np.tile(self.equity, (periods, 1)),
            np.tile(self.code, (periods, 1)),
            np.tile(self.raw, (periods, 1, 1)),
        )

    def given(self):
        market = self.equity / self.equity.sum()
        basket = np.zeros(len(market))
        basket[self.rng.choice(len(market), 30, replace=False)] = 1 / 30
        return np.array([market, basket, basket - market, self.pure[1], self.pure[-1]])

    def alphas(self):
        assets, factors = self.x.shape
        return np.array(
            [
                np.ones(assets),
                self.rng.normal(size=assets),
                self.x @ self.rng.normal(size=factors),
            ]
        )


def uncorrected(market):
    """The model without its corrections: the residuals and the factor returns of
    the regression are taken for the specific and factor returns."""

    def weights(half_life):
        w = 0.5 ** (np.arange(LOOKBACK)[::-1] / half_life)
        return w / w.sum()

    r = market.returns[-LOOKBACK:]
    f = r @ market.pure.T
    u = r - f @ market.x.T
    w = weights(MODEL["correlation_half_life"])
    c = (f.T * w) @ f
    v = weights(MODEL["volatility_half_life"]) @ f**2
    scale = np.sqrt(v / np.diag(c))
    specific = weights(MODEL["specific_half_life"]) @ u**2
    return market.x @ (c * np.outer(scale, scale)) @ market.x.T + np.diag(specific)


def risk_ratios(assets, seed):
    """True over forecast variance, one row per version of the model."""
    market = Market(assets, LOOKBACK + 1, seed)
    given, alphas = market.given(), market.alphas()
    covariances = [uncorrected(market)]
    for simulations in (0, SIMULATIONS):
        m = qb.factor_risk_model(
            *market.tables(), eigenfactor_simulations=simulations, **NO_REGIME, **MODEL
        )
        x = m["exposures"]
        covariances.append(
            x @ m["factor_covariance"] @ x.T + np.diag(m["specific_volatility"] ** 2)
        )
    ratios = []
    for v in covariances:
        held = np.vstack([given, np.linalg.solve(v, alphas.T).T])
        true = np.einsum("pi,pi->p", held @ market.true, held)
        ratios.append(true / np.einsum("pi,pi->p", held @ v, held))
    return ratios


def known_risk(assets, worlds, threads):
    """Square root of the mean of true over forecast variance: the bias
    statistic of an endless sample, with its standard error over the markets."""
    with ThreadPoolExecutor(threads) as pool:
        ratios = np.array(
            list(pool.map(lambda seed: risk_ratios(assets, seed), range(worlds)))
        )
    mean = ratios.mean(axis=0)
    error = ratios.std(axis=0, ddof=1) / np.sqrt(worlds)
    return np.sqrt(mean), error / (2 * np.sqrt(mean))


def bias(assets, forecasts, seed, regimes, threads):
    market = Market(assets, LOOKBACK + forecasts + 1, seed, regimes)
    r = qb.factor_risk_backtest(
        *market.tables(),
        portfolios=market.given(),
        alphas=market.alphas(),
        newey_west_lags=20 if regimes else 0,
        eigenfactor_simulations=0,
        threads=threads,
        **NO_REGIME,
        **MODEL,
    )
    return r["bias"] + r["optimized_bias"]


def moving_risk(seed, half_life, regimes, threads, assets=200, forecasts=100):
    """Forecasts every 10 periods against the volatility the market really has the
    day after: mean of true over forecast variance, and mean squared error of the
    logarithm of the volatility, per portfolio."""
    step, first = 10, LOOKBACK + REGIME_LOOKBACK
    market = Market(assets, first + step * forecasts + 1, seed, regimes)
    regime = dict(regime_lookback=REGIME_LOOKBACK, regime_half_life=half_life)
    given, alphas = market.given(), market.alphas()
    r = qb.factor_risk_backtest(
        *market.tables(),
        portfolios=given,
        alphas=alphas,
        first=first,
        horizon=step,
        newey_west_lags=0,
        eigenfactor_simulations=0,
        threads=threads,
        **(regime if half_life else NO_REGIME),
        **MODEL,
    )
    given = np.broadcast_to(given, (forecasts, *given.shape))
    held = np.concatenate([given, r["optimized_weights"]], axis=1)
    true = np.einsum("tpi,ij,tpj->tp", held, market.true, held, optimize=True)
    true *= market.level[r["as_of"] + 1][:, None] ** 2
    ratio = true / (r["volatility"] ** 2 / step)
    return ratio.mean(axis=0), (np.log(ratio) ** 2).mean(axis=0) / 4


def moving(half_life, regimes, worlds, threads):
    both = np.array(
        [moving_risk(2000 + k, half_life, regimes, threads) for k in range(worlds)]
    )
    mean = both.mean(axis=0)
    error = both[:, 0].std(axis=0, ddof=1) / np.sqrt(worlds) / (2 * np.sqrt(mean[0]))
    return [
        f"{np.sqrt(mean[0, p]):.3f} ({error[p]:.3f}); {np.sqrt(mean[1, p]):.0%}"
        for p in range(len(NAMES))
    ]


def industry_shock(seed, factor, half_life, assets=200, length=60):
    """Forecast volatility of the largest industry less the market, over the
    volatility of that portfolio read with the same half-life. The industry
    return is multiplied by `factor` over the last `length` periods."""
    market = Market(assets, LOOKBACK + 1, seed)
    total = np.bincount(market.code, market.equity)
    members = market.code == total.argmax()
    # The returns of the industry factor, from the regression of the model.
    own = market.returns @ market.pure[1 + total.argmax()]
    market.returns[-length:, members] += (factor - 1) * own[-length:, None]
    held = members / members.sum() - market.equity / market.equity.sum()
    model = dict(MODEL, volatility_half_life=half_life, specific_half_life=half_life)
    m = qb.factor_risk_model(
        *market.tables(),
        eigenfactor_simulations=0,
        portfolios=held[None],
        **NO_REGIME,
        **model,
    )
    w = 0.5 ** (np.arange(LOOKBACK)[::-1] / half_life)
    past = market.returns[-LOOKBACK:] @ held
    return m["portfolios"][0]["volatility"] / np.sqrt(w @ past**2 / w.sum())


def coverage(periods, samples=5000):
    """Share of the 95 % intervals that hold 1, for exact Gaussian forecasts."""
    z = np.random.default_rng(periods).normal(size=(samples, periods))
    ones = np.ones(periods)
    held = 0
    for row in z:
        b = qb.bias_statistic(row, ones, newey_west_lags=0)
        held += b["lower"] <= 1 <= b["upper"]
    return held / samples


def show(title, columns, rows):
    print(f"\n{title}\n")
    print("| portfolio | " + " | ".join(columns) + " |")
    print("|---|" + "---|" * len(columns))
    for name, row in zip(NAMES, rows):
        print(f"| {name} | " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worlds", type=int, default=100)
    parser.add_argument("--forecasts", type=int, default=1000)
    parser.add_argument("--moving-worlds", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    for assets in (200, 500):
        value, error = known_risk(assets, args.worlds, args.threads)
        show(
            f"Known risk, {assets} assets, {args.worlds} markets",
            ["no correction", "model", "model + eigenfactor adjustment"],
            [
                [f"{value[k, p]:.3f} ({error[k, p]:.3f})" for k in range(3)]
                for p in range(len(NAMES))
            ],
        )
    columns = []
    for seed, regimes in ((1000, False), (1001, False), (1002, True)):
        b = bias(200, args.forecasts, seed, regimes, args.threads)
        columns.append(
            [f"{e['value']:.3f} [{e['lower']:.3f}, {e['upper']:.3f}]" for e in b]
        )
    show(
        f"Bias statistic, 200 assets, {args.forecasts} forecasts of one period",
        ["market A", "market B", "volatility that moves"],
        list(zip(*columns)),
    )
    for regimes in (True, False):
        show(
            "Risk of the next day, bias (standard error); typical error of a forecast,"
            f" 200 assets, {args.moving_worlds} markets, volatility that"
            + (" moves" if regimes else " does not move"),
            ["model", "regime, half-life 42", "regime, half-life 21"],
            list(
                zip(
                    *(
                        moving(h, regimes, args.moving_worlds, args.threads)
                        for h in (0.0, 42.0, 21.0)
                    )
                )
            ),
        )
    print(
        "\nLargest industry less the market, forecast over its own recent"
        f" volatility, 200 assets, {args.worlds} markets\n"
    )
    for half_life in (MODEL["volatility_half_life"], 40.0):
        for factor in (1.0, 4.0):
            with ThreadPoolExecutor(args.threads) as pool:
                ratio = np.array(
                    list(
                        pool.map(
                            lambda seed: industry_shock(seed, factor, half_life),
                            range(args.worlds),
                        )
                    )
                )
            error = ratio.std(ddof=1) / np.sqrt(len(ratio))
            print(
                f"volatility half-life {half_life:.0f}, industry volatility x"
                f" {factor:.0f}: {ratio.mean():.3f} ({error:.3f})"
            )
    print("\nCoverage of the 95 % interval of the bias statistic, 5000 samples\n")
    for periods in (30, 60, 125, 250, 1000):
        print(f"{periods} forecasts: {coverage(periods):.3f}")


if __name__ == "__main__":
    main()
