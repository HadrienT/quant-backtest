# B18 — Listed option strategies on historical chains

| | |
|---|---|
| **Status** | Not started |
| **Depends on** | B6 (delivered), B10 (expiries, multipliers); option chains in Postgres (`data-ingest`); references of AgenticEnv#118 |
| **Decision** | [ADR-017](../decisions.md#adr-017--listed-option-strategies-live-in-hedging) |
| **Continues** | #15 ("Hedging backtest: what B6 leaves out", historical surfaces) |

## 1. Why now

A history of option chains now exists on the server, outside Postgres. OptionsDX goes up to 2023,
a GitHub mirror up to 2025, and ThetaData's free end-of-day chains cover SPX, SPXW, XSP, SPY, QQQ
and IWM from 2023-06 (data-ingest#50). Once these are ingested into one table with the same
contract identity as `options.chain_snapshot`, the protocol of companion §11.3 can run on real
data.

## 2. Scope

- **Option book** in `hedging/`: listed contracts held in quantity × multiplier. Each day the book
  is marked at the mid of a usable quote, or at the model when the quote is not usable, and the
  mark says which was used. At expiry, the book settles in cash (index) or by delivery (ETF, with
  the assignment rule declared by the strategy). The conservation test of §16 is extended to this
  book.
- **Strategies** as scripts (B11), with option operators (`select(expiry ≈ 30d, delta ≈ -0.25)`,
  `roll monthly`, `delta_hedge(daily)`):
  - put-write and buy-write, against the Cboe PUT and BXM indices as benchmarks (Whaley 2002);
  - delta-hedged long or short options, whose P&L measures the volatility risk premium (Bakshi &
    Kapadia 2003, §4, p. 20; Carr & Wu 2009);
  - straddles and the zero-beta straddle (Coval & Shumway 2001).
- **Costs**: fill at a declared fraction of the quoted half-spread. The default is not set here
  but will cite Muravyev & Pearson (2020), whose effective spreads are well under the quoted ones.
  The convention is printed, never implicit.

## 3. References not yet in the knowledge base

On 2026-12-14, the searches found Bakshi & Kapadia (2003), Constantinides, Jackwerth & Savov
(2013) and the Cboe VIX methodology. They did **not** find Coval & Shumway (2001), Muravyev &
Pearson (2020), Whaley (2002) or the Cboe PutWrite and BuyWrite methodologies. Those are listed in
AgenticEnv#118; this work package cites them only once they are ingested.

## 4. Acceptance

- **Benchmark replication**: the put-write script, on SPX monthlies with the Cboe rules, tracks the
  PUT index over the overlapping period. The tracking error is reported; a threshold is set once it
  has been measured.
- **Put-call parity** on the marks of each day, within the quoted spreads (a data check that fails
  the day, never a silent repair).
- **Delta-hedged P&L sign**: in the simulated world of B6, the sign of the P&L of a delta-hedged
  short option is the sign of implied minus realized variance (§16). The same test runs on real
  data as a report figure, not as an assertion.
