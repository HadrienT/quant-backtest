"""Put-write and buy-write scripts on SPX monthlies against the Cboe PUT and BXM indices (B18, lot 3).

    python scripts/cboe_benchmark.py DIRECTORY

Needs the wheel. DIRECTORY holds five CSV files with a header, a missing number written `nan`:

    chain.csv        date,expiry,is_call,strike,bid,ask     one AM-settled SPX monthly per date: the
                                                            first to expire after it
    terms.csv        date,expiry,forward,discount           accepted parity fits only, same expiry
    settlements.csv  expiry,value                           the special opening quotation
    market.csv       date,close,total_return,bill_rate      S&P 500, its total return index, and the
                                                            13-week bank discount rate in percent (a
                                                            missing rate repeats the last published)
    indices.csv      date,put,bxm                           the levels Cboe publishes

What the scripts do and the indices do not (blueprint/wp/B18-option-strategies.md, section 6): the
strike is chosen and the option sold at the close of the roll day, not on the value before 11:00 and
at the average price of the following half-hour (two hours for BXM since 2010-11-19); the cash earns
the 13-week bill only. The run at the mid is therefore the one to compare, and the others show what
the quoted spread costs.

Nothing is repaired. A roll whose option has too few usable days is left out, and the run is cut
there; a pair of quotes that breaks put-call parity beyond its spreads is withdrawn, so that the
engine marks the position with its model; both are counted. Only aggregates are printed.

The exit code is 1 when a daily tracking error at the mid is above its threshold, or not measured.
"""

import argparse
import collections
import pathlib

import numpy as np

import quantbacktest as qb

SCRIPTS = {
    "PUT": """strategy "Put-write, SPX monthly"
underlying SPX
schedule roll at_expiry
options short put(expiry=first_after, days=0, strike=atm_below)
size collateral_with_premium(100%)
costs fill(half_spread={fill}%)
""",
    "BXM": """strategy "Buy-write, SPX monthly"
underlying SPX
schedule roll at_expiry
options short call(expiry=first_after, days=0, strike=atm_above)
size covered(100%)
costs fill(half_spread={fill}%)
""",
}
FILLS = (0, 50, 100)
# Large enough for whole contracts not to show.
INITIAL_EQUITY = 1e9
# A roll period needs its first day and this share of its sessions.
LEAST_COVERAGE = 0.85
# Third Fridays are 28 or 35 days apart, a day more or less around a holiday.
LONGEST_PERIOD = np.timedelta64(40, "D")
# Highest daily tracking error a year at the mid. Set by the maintainer on 2026-12-29 at the top of the
# intervals measured on 2010-2026, with those results in view: a guard against a regression, not a
# validation (blueprint/wp/B18-option-strategies.md, 6.5).
MAX_TRACKING_ERROR = {"PUT": 0.034, "BXM": 0.023}
REPLICATIONS, SEED = 2000, 1
DAY = "M8[D]"
COLUMNS = {
    "chain": [
        ("date", DAY),
        ("expiry", DAY),
        ("is_call", "i1"),
        ("strike", "f8"),
        ("bid", "f8"),
        ("ask", "f8"),
    ],
    "terms": [("date", DAY), ("expiry", DAY), ("forward", "f8"), ("discount", "f8")],
    "settlements": [("expiry", DAY), ("value", "f8")],
    "market": [
        ("date", DAY),
        ("close", "f8"),
        ("total_return", "f8"),
        ("bill_rate", "f8"),
    ],
    "indices": [("date", DAY), ("put", "f8"), ("bxm", "f8")],
}


def read(directory):
    """The five tables, each sorted by its first column."""
    tables = {}
    for name, columns in COLUMNS.items():
        path = pathlib.Path(directory) / f"{name}.csv"
        with open(path) as file:
            header = file.readline().strip().split(",")
            if header != [c for c, _ in columns]:
                raise SystemExit(
                    f"{path}: the header must be {[c for c, _ in columns]}"
                )
            table = np.loadtxt(file, delimiter=",", dtype=columns, ndmin=1)
        tables[name] = table[np.argsort(table[columns[0][0]], kind="stable")]
        if name != "chain":
            key = tables[name][columns[0][0]]
            if (key[1:] == key[:-1]).any():
                raise SystemExit(f"{path}: a date is given twice")
    return tables


def bill_returns(dates, rate):
    """The simple return of a 13-week bill over the period that ends on each date, at the bank
    discount rate known at its start (Cboe PutWrite methodology, equation 4)."""
    growth = 1.0 / (1.0 - 91.0 / 360.0 * rate[:-1] / 100.0)
    days = np.diff(dates).astype(float)
    return np.concatenate([[0.0], growth ** (days / 91.0) - 1.0])


def index_dividends(close, total_return):
    """The dividends in index points that take the price index to its total return index.

    A published level is rounded, so a day without a dividend may give a small negative number: it
    is taken off the next dividends, which keeps their sum."""
    raw = close[:-1] * total_return[1:] / total_return[:-1] - close[1:]
    out, owed = np.zeros(len(close)), 0.0
    for t, value in enumerate(raw, start=1):
        value += owed
        out[t] = max(value, 0.0)
        owed = min(value, 0.0)
    return out


def withdraw(chain, terms):
    """Turns into missing quotes, in place, those with an ask below the bid and the calls and puts of
    a strike that break parity beyond their half-spreads. Returns the number of each."""
    crossed = chain["ask"] < chain["bid"]
    chain["bid"][crossed] = chain["ask"][crossed] = np.nan
    order = np.lexsort((chain["is_call"], chain["strike"], chain["date"]))
    s = chain[order]
    pair = np.flatnonzero(
        (s["date"][1:] == s["date"][:-1])
        & (s["strike"][1:] == s["strike"][:-1])
        & (s["is_call"][:-1] == 0)
        & (s["is_call"][1:] == 1)
    )
    put, call = s[pair], s[pair + 1]
    at = np.searchsorted(terms["date"], put["date"])
    known = at < len(terms)
    known[known] = terms["date"][at[known]] == put["date"][known]
    at = np.where(known, at, 0)
    gap = ((call["bid"] + call["ask"] - put["bid"] - put["ask"]) / 2.0) - terms[
        "discount"
    ][at] * (terms["forward"][at] - put["strike"])
    band = (call["ask"] - call["bid"] + put["ask"] - put["bid"]) / 2.0
    usable = known & (put["bid"] > 0.0) & (call["bid"] > 0.0)
    broken = usable & (np.abs(gap) > band)
    for rows in (order[pair[broken]], order[pair[broken] + 1]):
        chain["bid"][rows] = chain["ask"][rows] = np.nan
    return int(crossed.sum()), int(broken.sum())


def segments(tables):
    """The runs: lists of consecutive roll periods whose option is quoted, each as (first day, end),
    the end being the last expiry, not included. Also the roll days left out.

    Two settlements further apart than LONGEST_PERIOD hide a monthly expiry whose settlement value is
    missing. The index rolls there and the script would hold one option for two months: the period is
    left out."""
    market, terms = tables["market"], tables["terms"]
    expiries = tables["settlements"]["expiry"]
    quoted = np.isin(terms["date"], tables["chain"]["date"])
    following = np.searchsorted(expiries, terms["date"], side="right")
    known = following < len(expiries)
    right = np.zeros(len(terms), bool)
    right[known] = terms["expiry"][known] == expiries[following[known]]
    days = terms["date"][quoted & right]
    days = days[np.isin(days, market["date"][np.isfinite(market["close"])])]
    runs, missing = [], []
    for start, end in zip(expiries[:-1], expiries[1:]):
        if start < terms["date"][0] or start > terms["date"][-1]:
            continue
        sessions = ((market["date"] >= start) & (market["date"] < end)).sum()
        held = ((days >= start) & (days < end)).sum()
        hidden = end - start > LONGEST_PERIOD
        if hidden or start not in days or held < LEAST_COVERAGE * sessions:
            missing.append(start)
        elif runs and runs[-1][-1][1] == start:
            runs[-1].append((start, end))
        else:
            runs.append([(start, end)])
    return days, runs, missing


def compare(tables, name, fill, days, runs, max_model_mark_age=5):
    """Returns of the script and of the index over the same periods, by day and by roll period, and
    counts. A run the engine refuses is left out, with its message in counts["stopped"].
    """
    chain, terms, market = tables["chain"], tables["terms"], tables["market"]
    settlements = tables["settlements"]
    level = tables["indices"][name.lower()]
    level_dates = tables["indices"]["date"][np.isfinite(level)]
    level = level[np.isfinite(level)]
    out = {
        k: []
        for k in ("date", "mine", "index", "roll", "cycle", "cycle_mine", "cycle_index")
    }
    unusable = collections.Counter()
    counts = {
        "unusable": unusable,
        "model": 0,
        "mid": 0,
        "opened": 0,
        "farther strike": 0,
        "stopped": [],
    }
    for run in runs:
        dates = days[(days >= run[0][0]) & (days < run[-1][1])]
        rows = np.searchsorted(market["date"], dates)
        quotes = chain[np.isin(chain["date"], dates)]
        fits = terms[np.isin(terms["date"], dates)]
        try:
            result = qb.option_strategy(
                {
                    "dates": dates,
                    "close": market["close"][rows],
                    "cash_rate": bill_returns(dates, market["bill_rate"][rows]),
                    "dividend": index_dividends(
                        market["close"][rows], market["total_return"][rows]
                    ),
                },
                {k: quotes[k] for k in quotes.dtype.names},
                {k: fits[k] for k in fits.dtype.names},
                {"expiry": settlements["expiry"], "value": settlements["value"]},
                script=SCRIPTS[name].format(fill=fill),
                facts={
                    "initial_equity": INITIAL_EQUITY,
                    "max_model_mark_age": max_model_mark_age,
                },
            )
        except qb.Error as error:
            counts["stopped"].append(f"run from {run[0][0]}: {error}")
            continue
        counts["model"] += result["marks"]["model"]
        counts["mid"] += result["marks"]["mid"]
        listed_days = result["unusable_days"]
        unusable.update(zip(listed_days["reason"], listed_days["action"]))
        journal = result["journal"]
        for k in np.flatnonzero(np.array(journal["event"]) == "opened"):
            counts["opened"] += 1
            listed = quotes["strike"][quotes["date"] == journal["date"][k]]
            spot = market["close"][np.searchsorted(market["date"], journal["date"][k])]
            nearest = (
                listed[listed <= spot].max()
                if name == "PUT"
                else listed[listed >= spot].min()
            )
            counts["farther strike"] += nearest != journal["strike"][k]

        kept = np.isin(dates, level_dates)
        d, mine = dates[kept], result["equity"][kept]
        index = level[np.searchsorted(level_dates, d)]
        rolls = np.array([start for start, _ in run])
        out["date"].append(d[1:])
        out["mine"].append(mine[1:] / mine[:-1] - 1.0)
        out["index"].append(index[1:] / index[:-1] - 1.0)
        # A period between two dates that holds a roll day, the first of the run left out: the
        # option is sold at its close.
        out["roll"].append(np.diff(np.searchsorted(rolls, d, side="right")) > 0)
        ends = [np.searchsorted(d, r) for r in rolls if len(d) and d[0] <= r]
        ends = [min(e, len(d) - 1) for e in ends] + [len(d) - 1]
        for a, b in zip(ends[:-1], ends[1:]):
            if b > a:
                out["cycle"].append(d[[a]])
                out["cycle_mine"].append([mine[b] / mine[a] - 1.0])
                out["cycle_index"].append([index[b] / index[a] - 1.0])
    return {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}, counts


def tracking(mine, index, per_year):
    """Tracking error and mean difference per year, each with its 95 % interval by the stationary
    bootstrap of Politis and Romano, the correlation and the beta on the index."""
    gap = mine - index
    n = len(gap)

    def figures(x):
        return x.std(axis=-1, ddof=1) * np.sqrt(per_year), x.mean(axis=-1) * per_year

    error, mean = figures(gap)
    block = max(qb.optimal_block_length(gap), qb.optimal_block_length(np.abs(gap)), 1.0)
    rng = np.random.default_rng(SEED)
    errors, means = np.empty(REPLICATIONS), np.empty(REPLICATIONS)
    for r in range(REPLICATIONS):
        starts = rng.integers(n, size=n)
        fresh = rng.random(n) < 1.0 / block
        fresh[0] = True
        begin = np.maximum.accumulate(np.where(fresh, np.arange(n), 0))
        errors[r], means[r] = figures(gap[(starts[begin] + np.arange(n) - begin) % n])
    covariance = np.cov(mine, index)
    return {
        "error": (error, *np.quantile(errors, [0.025, 0.975])),
        "mean": (mean, *np.quantile(means, [0.025, 0.975])),
        "correlation": np.corrcoef(mine, index)[0, 1],
        "beta": covariance[0, 1] / covariance[1, 1],
        "observations": n,
    }


def explain(r, tables):
    """Where the difference comes from: the roll days against the move of the index between the
    opening quotation and the close, and the year 2020 by roll period.

    The index holds its new option from about noon of the roll day, the script from the close. Over
    those hours the written put gains about half the move of the index and the written call loses
    it, so script less index has a slope near -0.5 for PUT and +0.5 for BXM on the move since the
    sale. The data has no price at noon. On the move since the opening quotation, which counts hours
    where neither holds an option, the slope is smaller: only its sign is known in advance.
    """
    gap = r["mine"] - r["index"]
    market, settlements = tables["market"], tables["settlements"]
    roll = r["roll"] & np.isin(r["date"], settlements["expiry"])
    dates = r["date"][roll]
    close = market["close"][np.searchsorted(market["date"], dates)]
    soq = settlements["value"][np.searchsorted(settlements["expiry"], dates)]
    move, y = close / soq - 1.0, gap[roll]
    if move.std() > 0.0:
        slope, constant = np.polyfit(move, y, 1)
        left = y - constant - slope * move
        centred = move - move.mean()
        error = np.sqrt((centred**2 * left**2).sum()) / (centred**2).sum()
        print(
            f"  roll days, on the move from the opening quotation to the close: slope {slope:.2f}"
            f" (White standard error {error:.2f}), R2 {1.0 - left.var() / y.var():.2f}, {len(y)} days"
        )
    print(
        f"  share of the sum of squared daily differences: roll days {100 * (y**2).sum() / (gap**2).sum():.0f}%,"
        f" the ten largest days {100 * np.sort(gap**2)[-10:].sum() / (gap**2).sum():.0f}%"
    )
    print(
        "  2020, script less index, in %: the roll day, then its close to the close of the next roll day (included):"
    )
    cycle_gap = r["cycle_mine"] - r["cycle_index"]
    for start, value in zip(r["cycle"], cycle_gap):
        if start.astype("M8[Y]") == np.datetime64("2020"):
            on_roll = gap[r["date"] == start]
            day = f"{100 * on_roll[0]:+.1f}" if len(on_roll) else "none"
            print(f"    {start}: roll day {day}, roll period {100 * value:+.1f}")
    spring = (r["date"] >= np.datetime64("2020-02-22")) & (
        r["date"] <= np.datetime64("2020-05-15")
    )
    if spring.any():
        line("0%, no spring", tracking(r["mine"][~spring], r["index"][~spring], 252.0))
        print(
            "    (daily, without 2020-02-22 to 2020-05-15: to show its weight, not a result)"
        )


def line(label, t):
    def interval(values):
        return "{:7.2f}% [{:6.2f}, {:6.2f}]".format(*(100.0 * v for v in values))

    print(
        f"  {label:<14}{t['observations']:6d}  {interval(t['error'])}  {interval(t['mean'])}"
        f"  {t['correlation']:7.4f}  {t['beta']:6.3f}"
    )


def within_threshold(name, error):
    """Prints and returns whether the daily tracking error at the mid is within its threshold."""
    limit = MAX_TRACKING_ERROR[name]
    within = bool(error <= limit)
    print(
        f"  threshold on the daily tracking error at the mid, {100 * limit:.1f}%:"
        f" {'within' if within else 'EXCEEDED'}"
    )
    return within


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory")
    parser.add_argument(
        "--max-model-mark-age",
        type=int,
        default=5,
        help="trading days a position may be marked by the model before its run is refused",
    )
    arguments = parser.parse_args()
    tables = read(arguments.directory)
    rows = len(tables["chain"])
    crossed, broken = withdraw(tables["chain"], tables["terms"])
    days, runs, missing = segments(tables)
    print(
        f"{rows} quotes; withdrawn: {crossed} with ask < bid, {broken} pairs that break parity"
    )
    print(f"{sum(len(r) for r in runs)} roll periods in {len(runs)} runs:")
    for run in runs:
        print(f"  {run[0][0]} to {run[-1][1]}, {len(run)}")
    print("roll days left out: " + (", ".join(map(str, missing)) or "none"))
    expiries = tables["settlements"]["expiry"]
    hidden = [
        d for d in missing if d in expiries[:-1][np.diff(expiries) > LONGEST_PERIOD]
    ]
    print(
        "  of which followed by a month without a settlement value: "
        + (", ".join(map(str, hidden)) or "none")
    )
    if not runs:
        raise SystemExit("no roll period can be run")

    passed = True
    for name in SCRIPTS:
        print(f"\n{name}: script less index, a year, with 95 % intervals")
        print(
            "  fill, period       n  tracking error              mean difference             corr.    beta"
        )
        for fill in FILLS:
            r, counts = compare(
                tables, name, fill, days, runs, arguments.max_model_mark_age
            )
            for message in counts["stopped"]:
                print(f"  {fill}%: LEFT OUT, {message}")
            if len(r["mine"]) < 30 or len(r["cycle_mine"]) < 30:
                print("  fewer than 30 common periods: nothing is measured")
                passed = False
                break
            daily = tracking(r["mine"], r["index"], 252.0)
            line(f"{fill}%, days", daily)
            line(f"{fill}%, rolls", tracking(r["cycle_mine"], r["cycle_index"], 12.0))
            if fill == 0:
                at_mid, at_mid_counts, error = r, counts, daily["error"][0]
        else:
            passed = within_threshold(name, error) and passed
            c, r = at_mid_counts, at_mid
            gap = r["mine"] - r["index"]
            print(
                f"  at the mid: {c['opened']} options sold, {c['farther strike']} not at the nearest listed strike;"
                f" marks: {c['mid']} at the mid, {c['model']} by the model"
            )
            print(
                "  days whose data could not be used, and what the engine did: "
                + (
                    ", ".join(
                        f"{reason} {action} {n}"
                        for (reason, action), n in sorted(c["unusable"].items())
                    )
                    or "none"
                )
            )
            print("  root mean square of the daily difference, in basis points:")
            print(
                f"    roll days {1e4 * np.sqrt(np.mean(gap[r['roll']] ** 2)):.1f} ({r['roll'].sum()}),"
                f" other days {1e4 * np.sqrt(np.mean(gap[~r['roll']] ** 2)):.1f} ({(~r['roll']).sum()})"
            )
            explain(r, tables)
            years = r["date"].astype("M8[Y]")
            for year in np.unique(years):
                y = years == year
                print(
                    f"    {year}: {1e4 * np.sqrt(np.mean(gap[y] ** 2)):6.1f}   returns over the {y.sum()} common"
                    f" periods: script {100 * (np.prod(1 + r['mine'][y]) - 1):7.2f}%, index"
                    f" {100 * (np.prod(1 + r['index'][y]) - 1):7.2f}%"
                )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
