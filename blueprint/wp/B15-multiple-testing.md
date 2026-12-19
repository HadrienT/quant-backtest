# B15 — Multiple testing and forecast evaluation

| | |
|---|---|
| **Status** | Delivered (issue #37) |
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

## 4. As delivered

Modules: `validation/multiple_testing` (reality check, SPA, StepM, model confidence set, adjusted
p-values, haircut Sharpe ratio, minimum backtest length), `validation/effective_trials` (ONC), and
`inference/forecast_evaluation` (out-of-sample R², Diebold-Mariano, Clark-West, Giacomini-White).
The Python functions are listed in §5 of the contract. The validation section of the report (B14)
gains the figures of each procedure and a `trials` table, comparing every trial with cash.

Choices the papers leave open, and what was done:

- **Ties count against rejection.** Hansen's p-value counts bootstrap statistics strictly above
  the sample one. When every trial is below the benchmark, both are zero and the strict rule
  rejects; a tie counts as "at least as large".
- **StepM is studentized**, and its standard error is recomputed on every resample (Romano and Wolf,
  algorithm 4.2): the resample's standard deviation times the sample ratio of Hansen's long-run
  deviation to the plain one. Keeping the sample standard error (their footnote 22) oversizes the
  test by two to four points at 250 periods and 100 trials.
- **SPA keeps Hansen's fixed ω̂** (his p. 8), the closed-form variance under the stationary
  bootstrap.
- **The model confidence set** uses the stationary bootstrap, with the same draws at every step,
  and bootstrap variances. These need about 1000 replications; with 200, the set is too small too
  often.
- **The haircut Sharpe ratio** simulates the other tests over 240 months, HLZ's sample. The paper
  does not give a length; 240 reproduces exhibit 5, while 120 (the strategy's length) gives a BHY
  p-value of 0.27 instead of 0.169. When the table of trials is known, the real p-values replace
  the simulation (the report does this). The number of tests is every strategy tried (Harvey & Liu
  2015, p. 8: "assuming that N other strategies have been tried", the N + 1 p-values are adjusted
  together). A trial of the family run on another window is one of them, so the report's haircut
  counts the same N as the deflated Sharpe ratio (decision of HadrienT/quant-modeling#767); its
  p-value is not known on the run's periods and is drawn from the model, as the paper does for the
  tests it does not observe. The effective number of trials clusters returns on one window: it stays
  on the aligned columns, and its figure says how many trials are left out.
- **Effective number of trials**: the snippet of the paper's appendix is followed wherever it
  differs from the prose: the acceptance rule of the recursion, at most two clusters redone, and
  inverse-variance weights within a cluster. A cluster without dispersion of its silhouettes is
  never redone. Fewer than three trials are each their own cluster.
- **Diebold-Mariano** uses the uniform window over h − 1 lags. When that variance is not positive,
  the test is not returned; the paper's alternative, automatic rejection, is not used. The
  Harvey-Leybourne-Newbold correction is returned alongside.
- **Clark-West** uses Newey-West weights for h > 1; the paper only asks for an
  autocorrelation-consistent error.
- **Giacomini-White**: the test function uses the loss differential `horizon` periods back, the last
  one known when the forecast is made.

Acceptance, as tested (`tests/testMultipleTesting.cpp`, 2000 replications of 250 periods each):

- the empirical size of the reality check, SPA_c and StepM is within ±1 point plus the Monte Carlo
  band, for 1, 10 and 100 trials;
- the same holds for the model confidence set (2, 10 and 100 models, T_max; 10 models, T_R),
  Benjamini-Hochberg (1, 10 and 100 tests), Diebold-Mariano and Giacomini-White;
- Clark-West stays between 1 and 5 %, as its authors find;
- the power check passes: StepM finds a planted trial at least as often as Bonferroni would, keeps
  its familywise error on the others, and the model confidence set keeps it at its level;
- exhibit 5 of Harvey and Liu is reproduced: Bonferroni exactly, Holm and BHY within simulation
  noise. So are their six-strategy example and the minimum backtest lengths of Bailey et al.;
- the results are deterministic whatever the number of threads.

The sanitizer build runs a tenth of the replications, with bands widened to match, and skips the
100-model confidence set. It looks for memory errors, runs about a hundred times slower, and would
otherwise exceed the CI time limit. The ±1 point is enforced by the optimised builds.

