# B18 — Listed option strategies on historical chains

| | |
|---|---|
| **Status** | In progress: design accepted on 2026-12-21 (section 5); lots 1 and 2 delivered (`option_strategy()` from a specification or a script); lots 3 and 4 wait for data (§5.8) |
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

## 5. Design (accepted, 2026-12-21)

The decisions are in §5.10.

### 5.1 What the data gives, and what it lacks

Checked in `data-ingest` on 2026-12-21:

| Input | Where | Coverage | Enough for |
|---|---|---|---|
| Quotes (bid, ask, sizes, last, volume, open interest, underlying price) | `options.chain_history` | SPX and SPXW 2010-2026 (OptionsDX to 2023-12, ThetaData from 2023-06); SPY, QQQ, IWM from 2008 (GitHub mirror); XSP from 2023-06 | the book, the marks, the selection |
| Forward and discount of each (date, expiry), from parity | `options.chain_iv_expiries` | **2026-09 onwards only**: the history is part 2 of data-ingest#51 | implied vols and deltas over the history: **blocking for lots 3 and 4** |
| Final settlement value (SET of the AM-settled SPX monthlies) | `refdata.final_settlements` | SPX 1998-07 to 2026-11; SPXW and XSP from 2022-05 | cash settlement at expiry |
| Contract terms (multiplier, exercise style, settlement type and time) | `refdata.contracts` | the listed contracts | the declaration of each contract |
| Cboe PUT and BXM index levels | **nowhere** | none | the benchmark of lot 3: data-ingest#110 |

The engine does not clean or infer any of these. The forward and the discount are inputs, as the
`cash_rate` already is; an unusable quote is marked as such by the caller's data and the engine
refuses to guess.

### 5.2 Where the code goes (ADR-017, made precise)

- **Core (`script/`, no `quantModeling`)** parses the option lines of a script (§5.6) into a plain
  `OptionStrategySpec`: roots, selection rules, roll, size, hedge, fill rule. Parsing needs no
  model, so Principle 6 holds.
- **`hedging/`** executes it: `run_option_strategy(underlying, chain, spec, control)`. It is the only
  code that computes implied vols and greeks, with `quantModeling`'s Black-76 and its implied-vol
  inversion.
- `run_strategy` refuses a script that holds option lines, with a message that names
  `run_option_strategy`. The two runs share the accounting of the core (cash at `cash_rate`, costs,
  columnar journal, conventions, quality report), not a second copy of it.
- **As delivered in lot 1**: `run_option_strategy` keeps its own small ledger (one option position at
  a time, cash at `cash_rate`, the half-spread cost, its journal), with the conventions of the core
  but not its code. Joining the core's accounting comes with the underlying leg (the buy-write of
  lot 3, the delta hedge of lot 4), and two positions at once with the straddles of lot 4.

### 5.3 Inputs

`OptionChain`, columnar, one row per (date, contract), in the shape of `options.chain_history`:
`date`, `root`, `expiry`, `option_type`, `strike`, `bid`, `ask`, `bid_size`, `ask_size`,
`underlying_price`. Per (date, root, expiry), `forward` and `discount` (from
`chain_iv_expiries`). Per root, the contract terms: `multiplier`, `exercise` (European only in
lots 1 to 4), `settlement` (`cash_am`, `cash_pm`), and the final settlement value of each expiry.

The caller pre-filters the chain (the files are large: SPX alone is 30 M rows). The filter is
declared in the spec (an expiry window in calendar days and a band of log-moneyness), printed in
the conventions, and checked: a selection that lands on the edge of the band is an error, because
the right contract may lie outside what was passed.

### 5.4 The book

- A position is a contract (root, expiry, type, strike) held in a signed whole quantity; its value
  is quantity × multiplier × mark.
- **Mark of the day**: the mid when the quote is usable (bid > 0, ask ≥ bid, both present);
  otherwise Black-76 at the contract's last usable implied vol, with the day's forward and
  discount. Each mark records its source (`mid` or `model`) and its age in days. A model mark older
  than a declared limit is an error, not a stale value carried on (§5.10, decision 4).
- **Fill**: a purchase at mid + f × half-spread, a sale at mid − f × half-spread, where f is the
  declared fraction (§2, Costs). No fill on a model mark: the order is refused with
  `rejected_no_quote`, as for equities.
- **Collateral**: a short put of strike K holds K × multiplier × quantity of cash aside (the cash
  earns `cash_rate`, as all cash does); a short call is covered by the underlying held
  (buy-write). A strategy whose shorts are not covered is refused at the opening of the position,
  with the shortfall in the message. Portfolio margin and Reg-T are out of scope.
- **Settlement at expiry** in cash: quantity × multiplier × payoff(final settlement value), the
  SET for `cash_am`, the underlying close for `cash_pm`. The journal gets a line with a new status
  `settled` (the option counterpart of `expired` for futures).
- **Conservation** (§16 of the companion): every day, cash + Σ positions at mark − the previous
  day's same total = mark-to-market P&L + settlements + financing − costs, to rounding. Tested on
  every synthetic run.

### 5.5 Data checks (quality report)

- **Put-call parity** on each strike where the book holds or selects a contract and both the call
  and the put are usable: |C − P − D(F − K)| ≤ the sum of the two half-spreads. A violation makes
  the day unusable for that contract (§5.11); the run does not repair the quote.
- A quote with ask < bid is not usable, and is counted. An expiry without its final settlement value
  is an error.
- Counts in the report: marks by source, model marks by age, fills refused for lack of a quote.

### 5.6 Script syntax (B11 grammar, new lines; delivered in lot 2)

```
strategy "Put-write, SPX monthly"
underlying SPX
schedule roll at_expiry
options short put(expiry=first_after, days=0, strike=atm_below)
size collateral(100%)
costs fill(half_spread=50%)
```

```
strategy "Delta-hedged short 25-delta put"
underlying SPX
schedule roll every(21d)
options short put(expiry=nearest, days=30, strike=delta, value=-0.25, within=0.05)
size notional(100%)
hedge delta(daily)
costs fill(half_spread=50%)
```

- A script names either a `universe` (a portfolio of assets) or an `underlying` (options); the
  declarations of one kind are refused in the other. A script over options gives, in order,
  `underlying`, `schedule`, `options`, `size`, an optional `hedge`, and `costs`.
- `schedule` takes `roll at_expiry` or `roll every(Nd)` (trading days, no anchor) and
  `execute same_close`, the only execution of this version.
- `options` takes `long` or `short`, then `put(...)` or `call(...)` (`straddle(...)` parses and is
  refused until lot 4). **Expiry**: `expiry=nearest` or `first_after` with `days=`, a whole number of
  **calendar** days (the `d` unit of the language counts trading days, so the design's `30d` was
  replaced). **Strike**: `strike=atm`, `atm_below`, `atm_above`, `moneyness` with `value=95%`, or
  `delta` with `value=-0.25` and `within=0.05`; a value given to a rule that takes none is an error.
- `size` is `collateral(x%)` (short puts only), `notional(x%)` or `contracts(n)`.
- `hedge delta(daily | weekly)` parses and is refused until lot 4.
- `costs` is exactly one `fill(half_spread=x%)`, which has **no default** (§5.10, decision 2); the
  costs of a script over assets are refused there, and `fill` is refused in a script over assets.
- A short call is refused until the buy-write of lot 3.
- The canonical form of a script over options has its own keys (`contract`, `costs`, `hedge`,
  `language`, `schedule`, `side`, `size`, `title`, `underlying`): the canonical forms and fingerprints
  of the scripts over assets are unchanged, so the language version stays 2.
- `validate_strategy`, `describe_strategy` and `strategy_grammar()` read these lines;
  `run_strategy` refuses a script over options, and `option_strategy(script=..., facts=...)` runs it,
  `facts` holding what the data says (multiplier, settlement, age limit of a model mark, band of the
  filtered chain, initial equity). The evaluation corpus of the assistant has no option script yet:
  it is added when quant-modeling runs them.

### 5.7 Report

Per run: equity curve, P&L split into premium, mark-to-market, settlement, hedge, financing and
costs; for delta-hedged runs, the explanation of §11.7 (gamma × (realized − implied variance),
vega, residual) with `PnlExplanation`, which B6 already defines. Marks by source, parity
violations, refused fills.

### 5.8 Lots

| Lot | Content | Needs |
|---|---|---|
| 1 | `OptionChain`, the book, marks, fills, collateral, cash settlement, status `settled`, conservation and parity checks; `run_option_strategy` from a C++ spec; Python binding. Tests on a synthetic Black-Scholes chain (parity holds to rounding, a held put settles to its payoff, conservation every day) | nothing: can start after this review |
| 2 | Script lines of §5.6, checker, read back, catalogue, golden report | lot 1 |
| 3 | Put-write and buy-write against PUT and BXM: tracking error measured, then a threshold set | data-ingest#51 part 2 (forwards), PUT and BXM levels (data-ingest#110), the Cboe methodologies and Whaley (2002) in the knowledge base (AgenticEnv#118) |
| 4 | Delta-hedged options, straddles; the sign test in the simulated world of B6; the real-data figure in the report | lot 2; data-ingest#51 part 2; Coval & Shumway (2001) in the knowledge base for the zero-beta straddle |
| 5 | ETF options: American exercise, physical delivery, the declared assignment rule | lot 4; a decision on early assignment |

quant-modeling then reads the chain, the forwards and the settlements for the API (an issue there
after lot 2).

### 5.9 What this design leaves out

Intraday fills: the Cboe indices fill their new options at an intraday average price, as far as
the methodology is remembered, and the chains here are end of day. That is checked against the
methodology once it is ingested, and it is a known source of tracking error, reported as such.
Early assignment, portfolio margin, and model marks from a fitted surface (the last usable implied
vol is enough while the book holds a few liquid contracts) are out as well.

### 5.10 Decisions (taken by the maintainer on 2026-12-21)

1. ADR-017 is accepted with the split of §5.2 (core parses, `hedging/` executes).
2. The fill fraction has no default: the script declares it, while Muravyev & Pearson (2020) is not
   in the knowledge base.
3. Lots 1 to 4 cover European cash-settled index options only; ETFs come in lot 5.
4. A model mark may be at most 5 trading days old by default; the limit is declared and printed.

### 5.11 A day whose data cannot be used (ADR-031, proposed)

Until ADR-031 any of these stopped the whole run, and a long window rarely reached its end. The run
now goes on, does not trade the contract concerned, and lists the day in `unusable_days` with the reason
and what was done:

| That day | Held contract | Opening or sale back |
|---|---|---|
| Put-call parity fails beyond the spreads for the contract (`parity`) | the quote is not used: marked by the model at the last implied volatility | waits for the next close |
| It fails on more than half of the strikes of the expiry that can be checked (`forward_off_parity`) | the forward is the suspect: marked at the mid | waits for the next close |
| No forward and discount for the expiry (`no_forward`) | marked at the mid if the quote is usable, otherwise by the model on a forward that follows the close of the index (`marked_on_index`) | waits for the next close |
| No usable quote (`no_quote`): of the held contract, at all for the type, or the one the rules choose is crossed | by the model | an opening waits; a sale is refused and journaled |
| No close of the underlying (`no_close`) | as on any day | a sale goes on; an opening waits |

- **The last mark is carried only when nothing else is possible** (no close, or a volatility too old). It
  hides a crash until the quotes return: in the spring of 2020 a put-write showed a worst day of -8.8 %
  that way, and -11.1 % on the index. The forward keeps its last ratio to the close and its last rate.
- A checked quote at or below the discounted intrinsic value, as deep in the money a few days before
  expiry, gives no implied volatility: the last one is kept and its age starts again, as before. The price
  then hardly depends on it.
- The volatility behind a model mark and a mark that is carried are at most `max_model_mark_age` trading
  days old, and an opening or a renewal waits at most as many: beyond, the run stops with the reason of
  the last day. A day without a close does not count, as before.
- **A renewal is one decision.** The held contract is sold only on a day that also gives the next one:
  otherwise both legs wait, and the book stays exposed rather than going to cash. A day without a close
  is the exception, unchanged.
- The rules choose among the usable quotes of the day, as before, and the crossed ones, so that a crossed
  quote makes the opening wait rather than sending the run silently to another strike or expiry. A strike
  that has no quote at all, or no bid, is not a candidate, as before.
- A run that reached its end before keeps its equity and its journal, to the bit: only days that stopped
  it are concerned. It now also lists the days it was marked by the model or had no close.
- Still errors: a rule that nothing meets (the delta tolerance), a choice at the edge of the filtered
  chain, a missing final settlement value, a shortfall of cash.
