# B16 — Costs and capacity

| | |
|---|---|
| **Status** | Delivered (issue #38): PR 1 to PR 4, section 8 |
| **Depends on** | B2 (the square-root impact of `costs/`), B11 (the language reserves `buy_hold_band`), B14 (the report omits `costs.capacity` until this package) |
| **Blocks** | Nothing; the borrow fees on real data wait for HadrienT/data-ingest#91 (section 5) |
| **Decision** | No ADR: the three choices of section 7 add to the contract without changing what exists |

A backtest at one capital says what a small trader could have earned. A fund wants to know how
the result degrades as it grows, from what capital it stops paying, and how much a cheaper trading
rule buys back. B16 answers with what `costs/` already holds: the square-root impact of
Almgren, Thum, Hauptmann and Li (2005), the trailing volatility and dollar volume, and the share of
the daily volume traded. It adds no new cost model.

## 1. The capacity curve

`capacity_curve` reruns one strategy at a list of capitals, with the same data, the same costs and
an impact coefficient $Y$ that must be given. The square-root law makes the cost of an order of
amount $A$ grow as $A^{3/2}$, so its share of the capital grows as $\sqrt{C}$: the net result
falls with capital, which a run at one capital cannot show.

- The capitals are positive and strictly increasing; at least two.
- Each capital is one run of `run_allocation` (or `run_strategy` for a script, section 1.3) with
  `initial_value` set to it and nothing else changed. The runs are independent, run in parallel,
  and the result does not depend on the number of threads (principle 8).
- `impact_coefficient` is required (for a script, an `impact` in its costs). With $Y = 0$ the
  curve is flat by construction (section 6), and a call that asks for it gets a flat curve, not an
  error: the flat curve is the check.
- A run that fails at one capital (the costs of the first portfolio exceed what the cash can pay)
  fails the call, with the capital in the message.

For each capital the result gives:

| Field | Meaning | Uncertainty |
|---|---|---|
| `capital` | The initial value of the run | exact |
| `sharpe` | Annualised Sharpe ratio of the net excess returns over cash | the interval of `sharpe_estimate` (Lo 2002, Mertens 2002) |
| `excess_return` | Mean daily net excess return over cash, times 252 | Newey-West interval, lag of `newey_west_lag` |
| `annual_cost_bps` | Costs paid over the value, per year | exact (a sum over the run) |
| `annual_impact_bps` | The part of those costs that is square-root impact, recomputed order by order from the journal | exact |
| `annualized_turnover` | Annualised one-sided turnover | exact |
| `participation` | Median and maximum share of the daily dollar volume of the executions (section 5.2 of the companion) | exact |
| `not_filled` | Orders not executed as asked (rejected, scaled down, liquidated), by journal status | exact |
| `final_value` | The value on the last day | exact |

Every figure carries its unit and its convention, as in B14.

### 1.1 The break-even capital

The break-even capital $C^\ast$ is the capital at which the net excess return is zero. This is the
"break-even capacity" of Frazzini, Israel and Moskowitz: the fund size "calibrated so that trading
costs would be large enough to fully erode the expected return of the strategy" (FIM 2018,
conclusion, about their companion study of anomalies). It is not the capacity of
Novy-Marx and Velikov (2016, section 6), which is the capital new traders can add before the
**last** of them loses money; that one needs a model of who trades first, which this engine does
not have.

- **Point estimate.** On the grid, find the first pair of consecutive capitals where the net
  excess return changes sign. Bisect on $\log C$ between them, running the strategy at each
  midpoint, until the bracket is narrower than 0.1 % in capital or after 30 runs. The result is the
  midpoint of the last bracket.
- **Interval.** The capitals at which each bound of the interval of the excess return crosses zero,
  found the same way: the lower bound gives the lower end, the upper bound gives the upper end.
  This is the set of capitals at which a zero excess return is not rejected (test inversion). The
  three bisections run in parallel. A test inversion gives bounds, not a standard error: the
  `standard_error` of the figure is NaN.
- **Omitted, with the reason**, never extrapolated (principle 3):
  - the net excess return does not change sign on the grid: "positive (or negative) at every
    capital of the grid, from C_min to C_max";
  - it changes sign more than once: "not monotone in capital on the grid";
  - the lower bound is already negative at the smallest capital, or the upper bound still positive
    at the largest: the interval is not bounded on the grid, and the figure is omitted with which
    side is unbounded.

### 1.2 The cost sensitivity curve

Section 5.2 of the companion asks for the net Sharpe ratio as a function of the assumed cost, "a
curve, not a point". `cost_sensitivity` reruns the strategy at one capital over a list of
proportional costs (in basis points of the amount traded), with the same runner as section 1. It
gives, for each cost, `sharpe` and `excess_return` with their intervals and `annual_cost_bps`. It
stands next to `break_even_cost` of the cost report, which is the point where that curve's excess
return crosses zero.

### 1.3 Allocations and scripts

The four entry points mirror `run_allocation` and `run_strategy`:

| Python | Strategy |
|---|---|
| `capacity_curve(..., capitals=...)` | the built-in allocation, same arguments as `run_allocation` |
| `strategy_capacity_curve(script, ..., capitals=...)` | a script, same arguments as `run_strategy` |
| `cost_sensitivity(..., proportional_costs=...)` | the built-in allocation |
| `strategy_cost_sensitivity(script, ..., proportional_costs=...)` | a script |

`sizing`, `whole_shares`, the futures and the margins pass through unchanged. With `whole_shares`,
a small capital holds fewer assets than a large one. For a script, the proportional costs of the
sensitivity curve take the place of the one the script declares; its other costs stay.

## 2. In the report

`strategy_report` gains `capacity=` and `cost_sensitivity=`, which take the dictionaries returned
by section 1 as they are. The report does not run the strategy again: it lays out what it is given,
like `trials=` for the validation section.

- The costs section gains the figure `break_even_capital` (or its omission with the reason of
  section 1.1); the charts `capacity` (net Sharpe and its interval against capital, best on a log
  scale), `capacity_excess_return` (the net excess return and its interval, which crosses zero at
  the break-even capital) and `cost_sensitivity` (net Sharpe and its interval against the
  proportional cost); and the tables `capacity` and `cost_sensitivity`, one row per point with its
  costs, turnover and participation.
- Without `capacity=`, `capacity` and `break_even_capital` are omitted with "the capacity curve was
  not given: run capacity_curve on this strategy and pass its result as capacity", in place of
  "comes with work package B16"; `cost_sensitivity` likewise.
- The bands of the charts are the intervals of the curves: a curve computed at another confidence
  level than the report's is refused.
- The golden report changes only by those keys.

## 3. The buy/hold spread

Novy-Marx and Velikov (2016, section 5.1) find that a buy/hold spread is the most effective single
way to cut the costs of an anomaly: "traders buy into a stock when it enters the buy range (e.g.,
highest 10% on some signal), but do not sell the stock until it falls out of the hold range, which
is larger than the buy range". On the short side the same rule holds from the bottom. Their
momentum factor with a 10 %/20 % rule keeps a net return of 0.51 % a month against 0.31 % and
0.37 % for the two other techniques (their Table 5).

The overlay `buy_hold_band(buy, hold)` is already declared in the language. B16 runs it:

- It applies to a `long_short` portfolio whose legs are given as fractions (`top 10%`,
  `bottom 10%`). The checker refuses it, at its position, on any other portfolio and on a leg
  given as a count.
- `buy` must equal the fraction of each leg, and `hold` must be at least `buy`. The checker says
  which one is wrong. Writing the fraction twice is redundant, but the alternative, letting one
  override the other, is a silent choice (principle 3).
- With a short leg, `buy + hold` is at most 100 %, so that the hold range of one leg never meets
  the buy range of the other: an asset is never in both legs.
- It acts on the legs, before any overlay acts on the weights. The language sorts its overlays, so
  their order in the script means nothing.
- **The rule, at each rebalancing.** An asset is in the long leg if it ranks in the top `buy`
  fraction of the score, or if it is held long at the decision close and ranks in the top `hold`
  fraction. The short leg is the same from the bottom. The hold count is the fraction of the
  candidates rounded to the nearest count, at least one, ties in the order of the assets, as for
  the legs. The weights of each leg are then those of `long_short` (`equal`, `rank`,
  `proportional`) over the assets of the leg. A long leg alone in equal weights goes through the
  long-short construction when it has a band; without spread it gives the same weights bit for
  bit.
- **State.** "Held long" is read from the book of the strategy (`BookView`), a position above zero
  at the decision close. The language gains no state of its own, so this does not wait for the ADR
  on state of #61, and `decision_at` gives the same decision as the run on that day.
- **What it does not do.** Novy-Marx and Velikov choose the thresholds so that the number of names
  matches the decile portfolio (their Appendix C.1). The overlay takes the thresholds as given: the
  number of names varies, and the report shows it in the exposure section.

The corpus of B11 gains a script with the band (momentum with the 10 %/20 % rule), its
fingerprint pinned. `operators.cpp` drops `.later("B16", "#38")` for `.delivered("B16")`: no
operator of the language is refused for a later package any more.

## 4. Calibrating the impact coefficient on real executions

Frazzini, Israel and Moskowitz (2018) measure the costs of $1.7 trillion of trades of one large
manager. Their model (Table VII, column 5) predicts the market impact, in basis points, from the
size of the order as a percentage of the daily dollar volume, $x$. Their Table X, Panel A compares
it to the costs reported by three brokers (2008-2011):

| %DTV | Brokers' average (bp) | FIM model (bp) | FIM model $/\sqrt{x}$ |
|---|---|---|---|
| 0.25-0.5 % | 5.50 | 5.85 | 9.55 |
| 0.5-1 % | 10.67 | 8.24 | 9.51 |
| 1-1.5 % | 13.00 | 10.75 | 9.62 |
| 1.5-2 % | 13.00 | 12.79 | 9.67 |
| 2-5 % | 17.25 | 17.97 | 9.61 |
| 5-10 % | 22.00 | 27.28 | 9.96 |

(The last column divides by the square root of the middle of each bucket.) Their model is very
close to a pure square root, $\text{MI} \approx 9.6\sqrt{x}$ bp with $x$ in percent. Our law gives
$10^4\, Y \sigma_d \sqrt{x/100} = 10^3\, Y \sigma_d \sqrt{x}$ bp. The two agree when

$$Y \sigma_d \approx 0.96\,\% .$$

For a large capitalisation with a daily volatility of 1.5 % to 2 %, that is $Y \approx 0.5$ to
$0.65$, half the "order of 1" of the companion. FIM also show that models fitted on TAQ data
overstate these costs two to five times at large sizes (their section IV and Table X), which is the
direction of the warning on the spread estimators in section 5.1 of the companion.

Decision 2 (section 7): this is a **documented calibration**, not a second model. The engine keeps
one impact law and no default $Y$. The spec, the companion and the docstring of
`impact_coefficient` give the calibration and its limits:

- FIM's volume is the average over one year; ours is the trailing window `impact_window`.
- In FIM the volatility adds to the cost; in our law it multiplies it. The calibration holds for an
  asset of the given volatility, not across assets of different volatilities.
- FIM's impact is measured against the price at the order, before commissions.

The test of section 6 runs one order per bucket through `SquareRootImpactCost` with
$Y \sigma_d = 0.96\,\%$ and checks that the cost is within 5 % of the FIM model column and within a
factor of 1.5 of the brokers' average.

## 5. Borrow fees by asset

Today a short position pays one `borrow_rate` series, the same for every asset. The companion
(section 5.1) puts the fee at 0.25 % to 0.5 % a year for an easy stock and several tens of percent
for a hard one, so one series hides exactly the stocks a short leg picks.

- `MarketData` gains an optional table `borrow_fee`, one row per date and one column per asset,
  with the convention of `borrow_rate`: the simple fee of the period that ends at the row's date,
  on the value of the shares borrowed at the **previous** close (the position held over the
  period, valued when it was taken). In Python, `borrow_rate` takes either one rate per date or
  this table (dates × assets): a second argument would have to be threaded through every call that
  takes market data, for no gain in clarity.
- Giving both `borrow_rate` and `borrow_fee` is an error: one would silently win.
- **NaN means not borrowable**, never "use the average" (principle 3):
  - a sale executing on a day whose fee is NaN is cut to what borrows nothing, with the status
    `rejected_no_borrow`: a long is still sold down to zero, the short part is not executed, and the
    journal keeps the line with the quantity requested and the quantity executed;
  - a short held into a day whose fee is NaN is **recalled**: the shares are bought back at the
    execution price of that day with the status `recalled` and its cost, before any other order
    of the day. Its decision date is that day: the lender decides, not the strategy. No fee is
    charged for the period that ends that day. Without a price that day, the position stays and
    the recall is tried again at the next execution.
- Point in time: the row of day $t$ must be known before the open of $t$. The data source decides
  if it can promise that; data-ingest states it in its table description.
- A short future borrows nothing, as today.
- The conventions say which input was used: one rate for every asset, or a fee per asset and what
  a missing fee does; the journal holds the rejected and recalled orders.
- The quality report refuses an infinite fee, and a table whose shape is not dates × assets.
- **Data**: there is no source of borrow fees in Postgres today. The engine support ships without
  it, and HadrienT/data-ingest#91 asks for one (decision 1).

## 6. Acceptance

- **Decreasing.** On a synthetic market where the strategy trades, the net excess return and the
  net Sharpe ratio decrease with capital, with $Y > 0$ (property test, several seeds).
- **Flat.** With $Y = 0$ and no cost that depends on size, every capital gives the same returns:
  bit for bit for capitals that differ by a power of two (the scaling of every amount is then
  exact) and without whole shares.
- **Root.** The net excess return of a run at the break-even capital is zero within the tolerance of
  the bisection; the interval contains the point estimate; a strategy with a positive excess return
  at every capital has no break-even capital and says why.
- **Threads.** The curve is the same with one thread and with eight.
- **Cost sensitivity.** The excess return falls about linearly with the proportional cost, and
  crosses zero near `break_even_cost` of the cost report (which ignores that costs paid shrink the
  book they are paid from).
- **Calibration.** The FIM test of section 4.
- **Band.** `buy_hold_band(buy=b, hold=b)` gives the run of `long_short` without the overlay, bit
  for bit. With `hold > buy`, every asset bought ranks inside the buy fraction, every asset sold
  ranks outside the hold fraction, and the turnover on a persistent synthetic signal is lower than
  without the band. `decision_at` agrees with the run on every day.
- **Borrow fees.** A short in an asset with a NaN fee is rejected and the journal says why; a short
  held into a NaN is recalled at that day's price; the book stays balanced (the conservation test
  of section 16 of the companion) with fees that differ by asset; a single-rate run is unchanged
  bit for bit.

## 7. Decisions

1. **Borrow fees.** B16 delivers the engine support for a table by asset (section 5). The data
   source is HadrienT/data-ingest#91.
2. **Frazzini, Israel and Moskowitz** calibrate $Y$ (section 4). Their regression is not added as a
   second impact model: it needs the idiosyncratic volatility, the VIX and the market capitalisation
   on each order, and it would give two answers to the same question.
3. **Capacity is a separate call**, `capacity_curve`, whose output the report takes through
   `capacity=`. A report that ran the strategy at ten capitals would take ten times as long and
   would hide the runs it made.

## 8. Delivery

| PR | Content |
|---|---|
| 0 | This specification |
| 1 | `capacity_curve`, the break-even capital, `cost_sensitivity`, their script versions, their property tests; the FIM calibration test and its note in the companion |
| 2 | The report: `capacity=` and `cost_sensitivity=`, the costs section, the golden report |
| 3 | `buy_hold_band` in the engine and the language, its corpus entry |
| 4 | `borrow_fee` by asset, `rejected_no_borrow` and `recalled`, the contract |

PR 2 needs PR 1. PR 3 and PR 4 are independent of the others.

## References

- Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005), "Direct Estimation of Equity Market
  Impact", *Risk* 18(7).
- Frazzini, A., Israel, R. and Moskowitz, T. J. (2018), "Trading Costs", working paper, SSRN 3229719.
- Novy-Marx, R. and Velikov, M. (2016), "A Taxonomy of Anomalies and Their Trading Costs", *Review of
  Financial Studies* 29(1), pp. 104-147.
- Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud, J.-P.
  (2011), "Anomalous Price Impact and the Critical Nature of Liquidity in Financial Markets",
  *Physical Review X* 1, 021006.
