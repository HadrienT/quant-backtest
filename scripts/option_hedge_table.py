#!/usr/bin/env python3
"""Print the table of section 11.3 of docs/companion.md (issue #15, ADR-023).

Standard deviation of the hedging error with and without options in the hedge,
in the two simulated worlds, without and with costs. It needs the quantbacktest
wheel (scripts/build_wheel.sh); 4 000 paths take about two minutes on 16 threads.

    python scripts/option_hedge_table.py --threads 16
"""

import argparse

import numpy as np

import quantbacktest as qb

COMMON = dict(spot=100.0, rate=0.01, dividend_yield=0.0)
WORLDS = {
    "Black-Scholes": dict(model="black_scholes", volatility=0.2, **COMMON),
    "Heston": dict(
        model="heston",
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        substeps=4,
        **COMMON,
    ),
}
RUNS = [
    ("Black-Scholes", "black_scholes_implied"),
    ("Heston", "black_scholes_implied"),
    ("Heston", "true_model"),
]
# At the money, in years: the option hedged, then the hedging options.
STRIKE = 100.0
MATURITY = 0.25
HEDGING_MATURITIES = (0.5, 1.0)
GREEKS = ([], ["gamma"], ["vega"], ["gamma", "vega"])
DATES = 63
MAX_POSITION = 10.0
SHARE_COST = 0.0002
OPTION_COST = 0.01


def hedge_with(greeks, costs):
    if not greeks:
        return {}
    options = [
        dict(strike=STRIKE, maturity=t, is_call=True)
        for t in HEDGING_MATURITIES[: len(greeks)]
    ]
    return dict(
        hedging_options=options,
        neutralize=greeks,
        max_option_position=MAX_POSITION,
        option_cost_rate=OPTION_COST if costs else 0.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    print(
        "world | greeks of the hedger | neutralised | costs | std (se) | mean (se) | "
        "kurtosis | worst path | std without the worst 1 % | largest quantity | "
        "kept dates | cost of the options"
    )
    for world, hedge in RUNS:
        for greeks in GREEKS:
            for costs in (False, True):
                r = qb.hedging_backtest(
                    WORLDS[world],
                    strike=STRIKE,
                    maturity=MATURITY,
                    hedge=hedge,
                    rebalances=DATES,
                    paths=args.paths,
                    seed=args.seed,
                    threads=args.threads,
                    cost_rate=SHARE_COST if costs else 0.0,
                    **hedge_with(greeks, costs),
                )
                std, mean, h = r["standard_deviation"], r["mean"], r["option_hedge"]
                pnl = np.sort(r["pnl"])
                row = [
                    world,
                    hedge,
                    "+".join(["delta", *greeks]),
                    "yes" if costs else "no",
                    f"{std['value']:.3f} ({std['standard_error']:.3f})",
                    f"{mean['value']:+.3f} ({mean['standard_error']:.3f})",
                    f"{r['kurtosis']:.1f}",
                    f"{pnl[0]:.2f}",
                    f"{pnl[len(pnl) // 100:].std(ddof=1):.3f}",
                    f"{h['largest_quantity']:.2f}" if h else "-",
                    f"{h['kept_fraction']:.2%}" if h else "-",
                    f"{h['option_costs']['value']:.3f}" if h else "-",
                ]
                print(" | ".join(row), flush=True)


if __name__ == "__main__":
    main()
