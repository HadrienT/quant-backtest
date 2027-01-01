"""Time and figures of the requests of the hedging page (ADR-033).

Each request is the one the page of quant-modeling makes: several hedges at 50 dates,
then one hedge at 10, 25, 50, 100 and 200 dates on paths drawn on 200 dates.
With a wheel that has hedging_backtests, one call for each group; otherwise one call per
run, as before ADR-033. To compare two versions of the engine, in two environments:

    python scripts/hedging_page_speed.py --save old.pkl
    python scripts/hedging_page_speed.py --against old.pkl

The second prints the largest change of a path's P&L and of a mean or standard deviation,
the latter in Monte-Carlo standard errors. About one minute on 4 cores for the old one.
"""

import argparse
import pickle
import time

import numpy as np

import quantbacktest as qb

HESTON = dict(
    model="heston",
    spot=100.0,
    rate=0.03,
    dividend_yield=0.01,
    v0=0.04,
    kappa=2.0,
    theta=0.04,
    xi=0.5,
    rho=-0.7,
)
JUMPS = dict(jump_intensity=0.8, jump_mean=-0.08, jump_deviation=0.12)
WORLDS = {
    "heston": HESTON,
    "steep heston": {**HESTON, "kappa": 0.6, "xi": 1.2},
    "bates": {**HESTON, "model": "bates", **JUMPS},
    "merton": dict(
        model="merton",
        spot=100.0,
        rate=0.03,
        dividend_yield=0.01,
        volatility=0.2,
        **JUMPS,
    ),
}
DEFAULT = ("black_scholes_implied", "skew_adjusted", "true_model")
ALL = ("black_scholes_fixed", *DEFAULT, "minimum_variance")
REQUESTS = {
    "heston, 3 hedges, 5,000 paths": ("heston", DEFAULT, 5000),
    "heston, 5 hedges, 5,000 paths": ("heston", ALL, 5000),
    "steep heston, 3 hedges, 1,000 paths": ("steep heston", DEFAULT, 1000),
    "bates, 5 hedges, 1,000 paths": ("bates", ALL, 1000),
    "merton, 5 hedges, 5,000 paths": ("merton", ALL, 5000),
}
FREQUENCIES = (10, 25, 50, 100, 200)


def request(world, hedges, paths, threads):
    common = dict(strike=100.0, maturity=0.5, paths=paths, seed=1, threads=threads)
    common |= dict(side="seller", cost_rate=5e-4)
    runs = [dict(hedge=hedge, rebalances=50) for hedge in hedges]
    for run in runs:
        if run["hedge"] == "black_scholes_fixed":
            run["hedge_volatility"] = 0.2
    grid = [dict(hedge=DEFAULT[0], rebalances=n) for n in FREQUENCIES]
    fit = dict(seed=1_000_004, rebalances=50) if "minimum_variance" in hedges else None
    if hasattr(qb, "hedging_backtests"):
        first = qb.hedging_backtests(world, runs=runs, fit=fit, **common)
        second = qb.hedging_backtests(world, runs=grid, path_steps=200, **common)
        return first["results"] + second["results"]
    if fit is not None:
        estimate = qb.fit_minimum_variance_delta(
            world, strike=100.0, maturity=0.5, paths=paths, threads=threads, **fit
        )
        runs[-1]["coefficients"] = estimate
    return [qb.hedging_backtest(world, **common, **run) for run in runs] + [
        qb.hedging_backtest(world, path_steps=200, **common, **run) for run in grid
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save")
    parser.add_argument("--against")
    options = parser.parse_args()
    before = {}
    if options.against:
        with open(options.against, "rb") as file:
            before = pickle.load(file)
    kept = {}
    for name, (world, hedges, paths) in REQUESTS.items():
        start = time.perf_counter()
        results = request(WORLDS[world], hedges, paths, options.threads)
        seconds = time.perf_counter() - start
        kept[name] = (
            seconds,
            [
                {
                    k: r[k]
                    for k in ("pnl", "mean", "standard_deviation", "uncalibrated_steps")
                }
                for r in results
            ],
        )
        line = f"{name:38} {seconds:6.2f} s"
        if name in before:
            old_seconds, old = before[name]
            pnl = max(
                np.abs(a["pnl"] - b["pnl"]).max()
                for a, b in zip(old, kept[name][1], strict=True)
            )
            figure = max(
                abs(a[key]["value"] - b[key]["value"]) / a[key]["standard_error"]
                for a, b in zip(old, kept[name][1], strict=True)
                for key in ("mean", "standard_deviation")
            )
            line += f", before {old_seconds:6.2f} s; P&L {pnl:.1e}, figures {figure:.1e} s.e."
        print(line, flush=True)
    if options.save:
        with open(options.save, "wb") as file:
            pickle.dump(kept, file)


if __name__ == "__main__":
    main()
