# B12 — Reference signals

| | |
|---|---|
| **Status** | Not started |
| **Depends on** | B11 (the operators), B13 (the portfolios), B10 for futures signals, `data-ingest` for fundamentals |
| **Decision** | [ADR-013](../decisions.md#adr-013--a-named-signal-is-built-as-its-paper-builds-it) |

Each named signal is a function of the language, written with the B11 operators, with the paper and
the page in its comment. The **construction** column is what the paper does. The **parameters**
column lists the parameters that have no default: the assistant has to ask for them, and the
read-back prints them.

Page numbers come from the documents in the knowledge base (`kbase search`, collection `quant`,
checked 2026-12-14). They are the pages of the version ingested, which can differ from the journal
pagination.

| Signal | Construction | Parameters | Reference |
|---|---|---|---|
| `momentum` (cross-sectional) | Triplet (J, S, K): ranking on the J-month return, skip S, hold K; winners minus losers | J, S, K, the quantile | Jegadeesh & Titman (1993); the (J, S, K) notation as in Korajczyk & Sadka (2004, §I, p. 4, and p. 6) |
| `ts_momentum` | Sign of the 12-month excess return; each position sized at $40\% / \sigma_{t-1}$, $\sigma$ the ex-ante volatility; equal weights across instruments | lookback, holding, target volatility per position | Moskowitz, Ooi & Pedersen (2012, §4.1, p. 17) |
| `reversal` | Last month's (or week's) return, sign reversed | horizon | Jegadeesh (1990), Lehmann (1990), as cited by Jegadeesh & Titman (1993, p. 2) |
| `low_volatility`, `idiosyncratic_volatility` | Total volatility; or volatility of the residual of a regression on the Fama-French factors over the past month | window, factor model | Ang, Hodrick, Xing & Zhang (2006); the variants of Hou, Xue & Zhang (2020, appendix A.6.3, p. 120) |
| `betting_against_beta` | Betas shrunk toward the cross-sectional mean; low and high legs weighted by rank, each leg rescaled to a beta of one; long low, short high | window of volatilities and correlations, shrinkage weight | Frazzini & Pedersen (2014, §3.1 and §3.2, p. 10) |
| `value` | Book equity over market equity, with the market equity lagged as in the paper | lag rule, definition of book equity | Fama & French (1993); the lag convention as written by Novy-Marx (2013, §4.1, p. 13) |
| `profitability` | Gross profits over assets | — | Novy-Marx (2013) |
| `quality` | Profitability, growth, safety and payout, each a z-score of ranks | components | Asness, Frazzini & Pedersen (2019) |
| `carry` | Return of the futures if prices stay the same | — | Koijen, Moskowitz, Pedersen & Vrugt (2018, §2, p. 9) |
| `volatility_managed` | Exposure scaled by the inverse of the past variance | window, target | Moreira & Muir (2017) |
| `momentum_risk_managed` | Momentum scaled by its realized volatility over the past six months, to a constant target (12 % a year in the paper) | window, target | Barroso & Santa-Clara (2015, p. 4, p. 18) |
| `pairs_distance` | Pairs formed on the sum of squared deviations of normalized prices over a formation period; open when the spread passes two historical standard deviations | formation and trading periods, threshold | Gatev, Goetzmann & Rouwenhorst (2006, §III.1, p. 8) |
| `stat_arb_residual` | Residuals on factors modeled as Ornstein-Uhlenbeck processes; trade on the s-score | factor model, window, thresholds | Avellaneda & Lee (2010, appendix, p. 44) |

Momentum crashes (Daniel & Moskowitz 2016, p. 4) are not a signal. They are a check: the report of
a momentum script shows its conditional beta in bear markets (B14).

## Acceptance

- **No future** on each signal (it inherits the B11 test, and adds the fundamentals path: a filing
  is invisible before its `filed` date).
- **Construction tests on synthetic data** with a known answer: a planted trend for `ts_momentum`,
  planted betas for `betting_against_beta` (the legs have beta one), mean-reverting pairs for
  `pairs_distance`.
- **Replication against a public factor**: on the S&P 500 since 1996, the cross-sectional momentum
  with the parameters of the Fama-French `UMD` factor correlates positively with `UMD` (already in
  `data-ingest`). The test states the correlation measured; it does not assert a threshold that the
  narrower universe could not reach.
- Every signal has a read-back template that names its paper.
