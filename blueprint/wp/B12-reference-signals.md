# B12 — Reference signals

| | |
|---|---|
| **Status** | Delivered (five pull requests, section 6); pairs and residual statistical arbitrage left for B19 (ADR-022, proposed) |
| **Depends on** | B11 (the operators), B13 (the portfolios of the papers), B10 for futures signals, `data-ingest` for fundamentals |
| **Decision** | [ADR-013](../decisions.md#adr-013--a-named-signal-is-built-as-its-paper-builds-it) |

Each named signal is an operator of the language, written with the B11 operators, with its paper in
the registry and in the read-back. The **construction** column is what the paper does. The
**parameters** column lists the parameters that have no default: the assistant has to ask for them,
and the read-back prints them.

Page numbers come from the documents in the knowledge base (`kbase search`, collection `quant`,
checked 2026-12-14). They are the pages of the version ingested, which can differ from the journal
pagination.

## 1. What a named signal is

- **An operator of the family `signal`** in the registry of B11: its name, its parameters, the paper
  it follows. `strategy_grammar()` lists it with the others, and says it is `available`.
- **No default for what the paper chose.** The formation period of momentum, the window of a
  volatility, the lag of the market equity: the paper fixed them, a user who departs from the paper
  must say so, and an assistant must ask. A parameter with a default is one the paper does not
  discuss.
- **Written with the B11 operators.** The checker attaches to the call its **expansion**, a tree of
  B11 operators, and the interpreter evaluates that tree. The "no future" test, the lookback and the
  names of the data a signal reads are those of its expansion: a signal cannot read what its
  operators cannot. A signal whose construction is itself a primitive (momentum, a compounded
  return between two dates) is evaluated directly, and has its own no-future test.
- **The canonical form keeps the name.** `value(price_lag=6m)` is stored as such, not as its
  expansion: the fingerprint says which construction was asked for, and a change of the expansion
  (a bug fixed) is a change of the language version, not of the strategy.
- **Oriented so that the paper's long side has the highest scores.** `reversal` is minus the past
  return, `low_volatility` minus the volatility: `top 10%` of any named signal is the leg the paper
  buys. The read-back says it.
- **Every signal has a read-back that names its paper.**

## 2. The signals

| Signal | Construction | Parameters | Reference | PR |
|---|---|---|---|---|
| `momentum(lookback, skip)` | Compounded total return from `lookback` ago to `skip` ago. The holding period K and the overlapping portfolios are the construction (PR 4) | `lookback` (J), `skip` (S) | Jegadeesh & Titman (1993); the (J, S, K) notation as in Korajczyk & Sadka (2004, §I, p. 4, and p. 6) | 1 |
| `reversal(horizon)` | Minus the total return over the last month (Jegadeesh) or week (Lehmann) | `horizon` | Jegadeesh (1990), Lehmann (1990), as cited by Jegadeesh & Titman (1993, p. 2) | 1 |
| `low_volatility(window)` | Minus the volatility of the daily total returns over the window | `window` | Ang, Hodrick, Xing & Zhang (2006); the variants of Hou, Xue & Zhang (2020, appendix A.6.3, p. 120) | 1 |
| `low_idiosyncratic_volatility(factors, window)` | Minus the volatility of the residuals of the daily excess returns regressed on the factors (Fama-French three factors in the paper) over the window (one month in the paper) | `factors`, `window` | Ang, Hodrick, Xing & Zhang (2006) | 1 |
| `value(price_lag)` | Book equity over market equity, where book equity is positive. The market equity is the shares outstanding times the close `price_lag` before the day, the shares adjusted for the splits since their filing | `price_lag` (6 months in Novy-Marx, 0 for the "current" price of Asness & Frazzini 2013) | Fama & French (1993); the lag convention as written by Novy-Marx (2013, §4.1, p. 13) | 2 |
| `profitability()` | Gross profits over total assets | — | Novy-Marx (2013) | 2 |
| `volatility_managed(target, window, max_gross)` (overlay) | The portfolio scaled by $(\sigma^* / \hat\sigma)^2$, $\hat\sigma^2$ the realized variance of **its own** daily returns, unscaled, over the window (the previous month in the paper), demeaned | `target`, `window`, `max_gross` | Moreira & Muir (2017) | 3 |
| `risk_managed(target, window, max_gross)` (overlay) | The portfolio scaled by $\sigma^* / \hat\sigma$, $\hat\sigma^2$ the mean of the squared daily returns of the unscaled portfolio over the window (126 days and a 12 % target in the paper) | `target`, `window`, `max_gross` | Barroso & Santa-Clara (2015, p. 4, p. 18) | 3 |
| `overlapping(holding)` (overlay) | Winners minus losers with overlapping holding periods: the portfolio held is the mean of the last K formed on the calendar, each kept K rebalancings; until K are formed, the mean of those formed; an asset of an earlier one that can no longer be held goes to cash | `holding` (K) | Jegadeesh & Titman (1993, §I) | 4 |
| `shrunk_beta(to, volatility, correlation, shrink)` | $\rho \, \sigma_i / \sigma_m$, the volatilities of the daily log returns over `volatility`, the correlation of the overlapping three-day log returns over `correlation`, then shrunk: $w \hat\beta + (1 - w)$. Every return of the windows is required (the paper accepts 120 and 750 valid days) | `to`, `volatility` (252d), `correlation` (1260d), `shrink` (0.6) | Frazzini & Pedersen (2014, §3.1, equations 14 and 15) | 4 |
| `betting_against_beta(beta)` (portfolio) | Rank weights of minus the betas, each leg levered to a beta of one with those betas; a leg whose beta is not positive is a day without a portfolio | `beta` | Frazzini & Pedersen (2014, §3.2, equations 16 and 17) | 4 |
| `ts_momentum(lookback, target, center_of_mass)` (portfolio) | Each asset long when its total return over the lookback is above that of cash, short when below, sized at the target over its ex-ante volatility, divided by the number of assets; the volatility is exponentially weighted with $\delta / (1 - \delta)$ the centre of mass, around the weighted mean, annualised with 261 days, over the window (the paper sums to infinity) | `lookback` (12m), `target` (40 %), `center_of_mass` (60d) | Moskowitz, Ooi & Pedersen (2012, §2.4 and §4.1, equation 5) | 4 |
| `carry()` | Return of the futures if prices stay the same, $(S - F) / F$ for a one-month future, the spot and that future taken on the curve through the active contract and the next one, log-linear in the time to expiry, as the paper extrapolates and interpolates for commodities: $(F_1 / F_2)^{\text{1 month} / (T_2 - T_1)} - 1$, a month being 365.25 / 12 days. NaN for an equity and without a next contract. The paper uses the spot index for equities and zero-coupon rates for bonds, which the engine does not have | — | Koijen, Moskowitz, Pedersen & Vrugt (2018, §2, p. 9; §2.3, equation 9, p. 12) | 5 |
| `pairs_distance(formation, trading, pairs, open_at, normalized, end, first, outside, shared)` (portfolio) | On each rebalancing day, the closest pairs by the sum of squared deviations of normalized prices over the formation period, among the assets quoted on each of its days; a pair opens when the two prices are `open_at` standard deviations of their difference apart, long the lower and short the higher, and closes when they cross, at the end of its set, or on an event of a leg. Rules, departures and what the paper leaves open: ADR-022 | all: `formation` (12m), `trading` (6, monthly), `pairs` (5 and 20), `open_at` (2); the other five name a departure or a silence of the paper | Gatev, Goetzmann & Rouwenhorst (2006, §2.1 and §2.2, p. 10-12 of the version of February 2006) | B19 (section 6) |
| `stat_arb_residual(sectors, hedges, window, reversion, open_long, close_long, open_short, close_short, mean, hedge, size)` (portfolio) | Each day, the residual of each stock on the ETF of its sector as an Ornstein-Uhlenbeck process, traded on its s-score against that ETF. Rules, departures and what the paper leaves open: ADR-026 | all: `window` (60d), `reversion` (30d), `open_long` and `open_short` (1.25), `close_long` (0.5), `close_short` (0.75), `mean` (centered), `size` (2%); `hedge` names a departure | Avellaneda & Lee (2010, §2.3, §4, §5 and appendix, p. 44-46) | B19 (section 6) |
| `stat_arb_pca(hedges, correlation, components, window, reversion, open_long, close_long, open_short, close_short, mean, hedge, size)` (portfolio) | The same on the first eigenportfolios of the correlation matrix, with one market ETF as the hedge of every stock. Rules: ADR-029 | those of `stat_arb_residual`, and `correlation` (252d), `components` (15), `hedge` (daily) | Avellaneda & Lee (2010, §2.1, §4, §5 and appendix) | B19 (section 6) |
| `quality` | Profitability, growth, safety and payout, each a z-score of ranks | components | Asness, Frazzini & Pedersen (2019) | later |

Momentum crashes (Daniel & Moskowitz 2016, p. 4) are not a signal. They are a check: the report of
a momentum script shows its conditional beta in bear markets (B14).

**Why the two volatility overlays are not `target_volatility`.** `target_volatility` (ADR-018)
estimates the volatility **ex ante**: the weights of today times the covariance of the assets over
the window. Moreira & Muir and Barroso & Santa-Clara scale a factor by the realized volatility of
**the factor itself**, a portfolio whose composition changed during the window. For momentum, whose
holdings turn over each month, the two differ. The engine therefore keeps an unscaled shadow of the
portfolio, rebalanced at each full target and drifting between them, and measures its returns. It
holds nothing until that shadow has a full window of returns: the warm-up of the script adds the
window to that of the portfolio. Moreira & Muir choose their constant $c$ on the whole sample, which
is not point in time; here $c$ is $\sigma^{*2}$, so that the exposure is one when the realized
volatility is the target.

## 3. The data the fundamental signals read

`fundamental` reads one value per filing (B11). The signals of PR 2 name their tables, and expect
them built as follows by the caller (`quant-modeling`, from `fundamentals.items` of `data-ingest`):

| Table | What one filing gives | Source |
|---|---|---|
| `book_equity` | the book equity of the latest balance sheet of the filing (Fama & French 1993; Davis, Fama & French 2000) | item `book_equity` |
| `shares_outstanding` | the common shares outstanding on the cover page of the filing | `dei:EntityCommonStockSharesOutstanding` in `fundamentals.sec_facts`; not an item yet |
| `gross_profit` | revenue minus cost of goods sold over the fiscal year of an annual report | item `gross_profit`, duration of a year |
| `total_assets` | the total assets at the end of that fiscal year | item `total_assets` |

A figure becomes known on its filing date, never at the end of its period: this is stricter than the
June rule of Fama & French, which waits six months because filing dates were not known. The
universe of `sec-fundamentals` is today's S&P 500 (`data-ingest#60`): a value or profitability
script on it has a survivorship bias that its conventions state.

## 4. After B13

PR 4 uses the constructions of B13: a short leg, rank weights, and legs levered to a beta, which it
adds (`AllocationConfig::leg_beta`). It also adds a construction of its own: the time-series
portfolio, whose weights are the signed sizes of the script divided by the number of assets, with no
fixed gross exposure. Its construction tests are those of the acceptance: planted betas for
`betting_against_beta` (each leg at a beta of one against the betas it estimates exactly, and
against the planted betas within the error of their estimate), a planted trend for `ts_momentum`
(the sign of each drift, and each size within the error of the volatility estimate), and the mean of
the last portfolios for `overlapping`. Betting against beta and an unbounded time-series portfolio
borrow: the run must allow it. PR 5 needs a new path of data, the next contract of a futures curve at
each date, since a product of B10 exposes only its rolled index: `RootMarket` now gives the strategy
the curve of each product (its active contract and the next one, as closed that day) through
`MarketView::curve`, which reads no later day. Time-series momentum needed nothing more: the index of
a product is the return of a collateralised position, so its excess over cash is the excess return
of the future. Pairs and residual statistical
arbitrage need a state in the language (a position opened at one threshold and closed at another),
which is an ADR of its own (ADR-022, proposed): they leave B12 for B19.

## 5. Acceptance

- **No future** on each signal (it inherits the B11 test, and adds the fundamentals path: a filing
  is invisible before its `filed` date).
- **Construction tests on synthetic data** with a known answer: a planted trend for `ts_momentum`,
  planted betas for `betting_against_beta` (the legs have beta one), mean-reverting pairs for
  `pairs_distance`; a known market equity across a split for `value`; a shadow return equal to the
  unscaled run for the volatility overlays.
- **Replication against a public factor**: on the S&P 500 since 1996, the cross-sectional momentum
  with the parameters of the Fama-French `UMD` factor correlates positively with `UMD` (already in
  `data-ingest`). The test states the correlation measured; it does not assert a threshold that the
  narrower universe could not reach. It reads the database, which this repository does not: it runs
  in `quant-modeling`, on the wheel.
- Every signal has a read-back template that names its paper.

## 6. Delivery

| PR | Content | Needs |
|---|---|---|
| 1 | This specification; the family `signal` and its expansion; `momentum` without defaults, `reversal`, `low_volatility`, `low_idiosyncratic_volatility`; language version 2 | — |
| 2 | `market_equity`, `value`, `profitability`, with the tables of section 3 | — |
| 3 | `volatility_managed`, `risk_managed`: the shadow portfolio and its realized volatility | — |
| 4 | `overlapping`, `shrunk_beta`, `betting_against_beta`, `ts_momentum` (delivered) | B13 |
| 5 | `carry`, `ts_momentum` on futures products; ADR-013 accepted (delivered) | PR 4, the curve of a product |

`pairs_distance`, `stat_arb_residual` and `stat_arb_pca` need a state in the language: they are B19 (issue #61), whose
rules and acceptance tests are in ADR-022 and ADR-026. Both are written. The replication against `UMD` reads Postgres: it is a
test of `quant-modeling`, on the wheel (`quant-modeling#674`).

**Language version 2.** In version 1, `momentum` had defaults (`lookback=12m`, `skip=1m`), against
ADR-013. Version 2 removes them; the generic block closest to it is `lag(return(11m), 1m)` (the same months, counted from the skipped date). The version is in the
canonical form, so every fingerprint changes with it: no script had been stored yet.
