#!/usr/bin/env python3
"""Print the tables of section 11.5 of docs/companion.md on jumps, local
volatility and buckets (issue #15, ADR-026).

It needs the quantbacktest wheel (scripts/build_wheel.sh).

    python scripts/hedging_worlds_table.py lives --threads 16
    python scripts/hedging_worlds_table.py buckets --threads 16
"""

import argparse

import quantbacktest as qb

COMMON = dict(spot=100.0, rate=0.01, dividend_yield=0.0)
SMILE = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, substeps=4)
JUMPS = dict(jump_intensity=1.0, jump_mean=-0.1, jump_deviation=0.1)
WORLDS = {
    "Heston": dict(model="heston", **SMILE, **COMMON),
    "Merton": dict(model="merton", volatility=0.15, **JUMPS, **COMMON),
    "Bates": dict(model="bates", **SMILE, **JUMPS, **COMMON),
}
HEDGES = [
    "black_scholes_implied",
    "skew_adjusted",
    "minimum_variance",
    "local_volatility",
    "true_model",
]
# One week: the local volatility reads the smile from there on.
SHORTEST = 5 / 252
DATES_PER_YEAR = 252.0


def arguments(world, hedge, threads):
    """What the hedge needs besides its name."""
    if hedge == "local_volatility":
        return dict(shortest_quoted_maturity=SHORTEST)
    if hedge == "minimum_variance":
        fitted = qb.fit_minimum_variance_delta(
            world,
            strike=100.0,
            maturity=0.25,
            rebalances=63,
            paths=2000,
            seed=99,
            threads=threads,
        )
        return dict(coefficients=fitted)
    return {}


def lives(args):
    print("world | hedge | std (se) | 1 % quantile | kurtosis | noise | repricing")
    for name in args.worlds or WORLDS:
        world = WORLDS[name]
        for hedge in HEDGES:
            r = qb.hedging_backtest(
                world,
                strike=100.0,
                maturity=0.25,
                hedge=hedge,
                rebalances=63,
                paths=args.paths,
                seed=11,
                threads=args.threads,
                **arguments(world, hedge, args.threads),
            )
            std, error = r["standard_deviation"], r["repricing_error"]
            row = [
                f"{name} ({r['premium']:.2f})",
                hedge,
                f"{std['value']:.3f} ({std['standard_error']:.3f})",
                f"{r['quantiles']['0.01']:+.2f}",
                f"{r['kurtosis']:.1f}",
                f"{r['discretisation_noise']:.2f}",
                f"{error:.4f}" if error is not None else "-",
            ]
            print(" | ".join(row), flush=True)


def buckets(args):
    print("world | hedge | years left | strike / forward | n | std (se) | std / noise")
    options = [dict(strike=k, maturity=0.5, is_call=True) for k in (90.0, 100.0, 110.0)]
    for name in args.worlds or ("Heston", "Bates"):
        for hedge in ("black_scholes_implied", "local_volatility", "true_model"):
            table = qb.hedging_buckets(
                WORLDS[name],
                options=options,
                hedge=hedge,
                dates_per_year=DATES_PER_YEAR,
                paths=args.paths // 4,
                seed=11,
                moneyness_edges=[0.85, 0.95, 1.05, 1.15],
                maturity_edges=[0.0, 21 / 252, 63 / 252, 126 / 252],
                threads=args.threads,
                **arguments(WORLDS[name], hedge, args.threads),
            )
            for b in table["buckets"]:
                std = b["standard_deviation"]
                row = [
                    name,
                    hedge,
                    "{:.3f}-{:.3f}".format(*b["maturity"]),
                    "{:.2f}-{:.2f}".format(*b["moneyness"]),
                    str(b["observations"]),
                    f"{std['value']:.4f} ({std['standard_error']:.4f})",
                    f"{std['value'] / b['discretisation_noise']:.2f}",
                ]
                print(" | ".join(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", choices=["lives", "buckets"])
    parser.add_argument("--worlds", nargs="+", choices=list(WORLDS))
    parser.add_argument("--paths", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    {"lives": lives, "buckets": buckets}[args.table](args)


if __name__ == "__main__":
    main()
