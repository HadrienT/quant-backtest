# B14 — The strategy report

| | |
|---|---|
| **Status** | Delivered (issue #36); the procedures of B15 are in its validation section (issue #37); the capacity curve and the cost sensitivity of B16 are laid out in its costs section (`capacity=`, `cost_sensitivity=`) |
| **Depends on** | B3, B5 (delivered); B15 and B16 add sections as they arrive |
| **Blocks** | the report page in `quant-modeling` |
| **Decision** | [ADR-016](../decisions.md#adr-016--the-report-is-data-the-drawing-is-done-by-the-page) |

## 1. One call

`strategy_report(run, *, trials=None, benchmark, cash_rate, factors=None, periods=None, …)` takes
the result of `run_strategy` (or `run_allocation`). With `trials`, the table of returns of every
trial of the research family (ADR-014), it adds the validation section. It returns a dictionary
with the sections below. Every figure is an `Estimate` (value, interval, method) or is listed under
`omitted` with the reason. Every chart is a series (`x`, `y`, `unit`, `convention`).

## 2. Sections

| Section | Figures | Charts (as series) | Reference |
|---|---|---|---|
| **Identity** | Script, canonical form, fingerprint, data window, wheel `build_info` and `fingerprint`, conventions | — | contract §4 |
| **Headline** | Annualized return, volatility, Sharpe (analytical and bootstrap), Sortino, max drawdown, Calmar, skewness, kurtosis, VaR, ES, PSR, minimum track record | — | existing `performance_report` |
| **Wealth** | — | Log wealth of the strategy, of the gross run, of 1/N, of buy-and-hold, of the benchmark | companion §6.3 |
| **Drawdowns** | Five deepest: start, trough, recovery, depth, length; the max drawdown against its expected value for a Brownian motion with the same drift and volatility | Underwater curve | Magdon-Ismail, Atiya, Pratap & Abu-Mostafa (2004, p. 1, p. 7) |
| **Rolling** | — | Sharpe, volatility, beta over a declared window, with bands | — |
| **Calendar** | Returns by year (already in `performance_report`) | Month × year table | — |
| **Distribution** | Hit rate, average gain over average loss | Histogram, QQ quantiles against the normal | — |
| **Smoothing** | Autocorrelations of returns; the Sharpe ratio adjusted for smoothing when they are significant | Autocorrelogram | Getmansky, Lo & Makarov (2004, §6.5, p. 65) |
| **Manipulation-proof** | MPPM at a declared risk aversion | — | Goetzmann, Ingersoll, Spiegel & Welch (2007, p. 4) |
| **Exposure** | Average gross and net exposure, leverage, number of positions, turnover | Gross, net, number of positions, weights by asset or sector over time | — |
| **Attribution** | Factor alphas and loadings with Newey-West intervals (existing `factor_regression`); market timing | Rolling loadings | Fama & French (1993, 2015); Carhart (1997); Treynor & Mazuy (1966) and Henriksson & Merton (1981), as set side by side by Goetzmann et al. (2007, appendix D, p. 31) |
| **Costs** | Existing `cost_summary`; capacity curve and break-even capital, cost sensitivity (B16, given by the caller) | Gross against net, cumulative costs; net Sharpe and net excess return against capital; net Sharpe against the proportional cost | Frazzini, Israel & Moskowitz (2018); Novy-Marx & Velikov (2016) |
| **Crises** | Return, drawdown and beta in each named period the caller passes (2008, August 2011, March 2020, 2022) | Wealth over each window | — |
| **Validation** | Walk-forward, CPCV, PBO, deflated Sharpe ratio with the number of trials, and the procedures of B15 | IS against OOS scatter; bootstrap distribution of the Sharpe ratio | Bailey et al. (2014, 2017); Bailey & López de Prado (2014) |
| **Data quality** | Existing `quality` list | — | — |
| **Omitted** | Each metric that was not returned, and why | — | principle 9 |

## 3. Acceptance

- **Every chart is consistent with a figure**. The last point of the underwater curve is the
  current drawdown, its minimum is the max drawdown, and the sum of the monthly table equals the
  compounded annual returns. These are property tests on the report itself.
- **Golden report**: a fixed synthetic run gives a stored report. Any change of a figure fails the
  test and has to be explained in the PR.
- **Every section works without its optional inputs**: without `trials`, the validation section is
  `omitted` with its reason, and it never shows a deflated Sharpe ratio computed on one trial as if
  it were corrected.
- The size of the dictionary is bounded (charts sampled to a declared number of points per year),
  so that the page and the audit event stay small.
