# B15 — Multiple testing and forecast evaluation

| | |
|---|---|
| **Status** | Not started |
| **Depends on** | B3, B5 (delivered) |
| **Blocks** | the validation section of B14, the trial ledger in `quant-modeling` |
| **Decision** | [ADR-014](../decisions.md#adr-014--every-trial-is-counted-outside-the-engine-and-the-count-cannot-shrink) |

What exists: the deflated Sharpe ratio of the best of $N$ columns, the PBO by CSCV, and the
Sharpe-difference test of Ledoit & Wolf (2008). What a search over many scripts also needs is
below. All the procedures take the table of returns of **every** trial (ADR-014) and a benchmark,
and resample with the stationary bootstrap already in `inference/`.

## 1. Data-snooping tests

| Procedure | Question answered | Reference |
|---|---|---|
| Reality check | Does the best trial beat the benchmark, given every trial made? | White (2000) |
| Superior predictive ability (SPA) | Same question, studentized, less sensitive to poor trials | Hansen (2005, §2.4, p. 7) |
| StepM | **Which** trials beat the benchmark, with familywise error control | Romano & Wolf (2005) |
| Model confidence set | The set of trials that contains the best one at a given level, with MCS p-values | Hansen, Lunde & Nason (2011, §2.3, p. 10; §3.1.2, p. 14) |
| FDR | Benjamini-Hochberg; Benjamini-Yekutieli under arbitrary dependence | Benjamini & Hochberg (1995); Benjamini & Yekutieli (2001) |
| Haircut Sharpe ratio | The Sharpe ratio after Bonferroni, Holm or BHY adjustment of its p-value | Harvey & Liu (2015, p. 8, exhibit 5 p. 12); Harvey, Liu & Zhu (2016) |
| Effective number of trials | Number of clusters of correlated trials, to feed the deflated Sharpe ratio | López de Prado & Lewis (2019, §8.1, p. 9) |
| Minimum backtest length | The length of history under which $N$ trials can produce the observed Sharpe ratio by chance | Bailey, Borwein, López de Prado & Zhu (2014, p. 5) |

## 2. Forecast evaluation, for signals that forecast returns

| Test | Use | Reference |
|---|---|---|
| Out-of-sample $R^2$ | The signal's forecast against the historical mean | Campbell & Thompson (2008, p. 8); Goyal & Welch (2008) |
| Diebold-Mariano | Equal accuracy of two non-nested forecasts | Diebold & Mariano (1995) |
| Clark-West | Equal accuracy when the benchmark is nested (the historical mean) | Clark & West (2007, §2, p. 6) |
| Giacomini-White | Conditional predictive ability, with rolling estimation windows | Giacomini & White (2006, §2.1, p. 5) |

## 3. Acceptance

- **Empirical size**: on trials simulated with zero true Sharpe ratio, each test rejects at its
  nominal level within the Monte Carlo error. With $N$ = 1, 10 and 100 trials, at 5 %, over enough
  replications for a ±1 point band. This is the property test of companion §16 for statistical
  tests.
- **Power check**: one trial with a planted Sharpe ratio among null trials is detected by StepM and
  kept in the MCS at the rate the simulation predicts.
- **Agreement with published examples**: the haircut Sharpe ratio reproduces exhibit 5 of Harvey &
  Liu (2015) for its stated inputs (120 monthly observations, Sharpe 1.0).
- **Determinism**: same seed, same p-values, whatever the thread count (principle 8).
