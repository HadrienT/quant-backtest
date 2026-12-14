# B11 — The strategy language

| | |
|---|---|
| **Status** | Not started |
| **Depends on** | B9 (the decision at one date shares the entry point) |
| **Blocks** | B12, B13, the assistant and the promotion in `quant-modeling`, the registry in `quant-trading` |
| **Decision** | [ADR-012](../decisions.md#adr-012--a-strategy-is-a-script-that-the-engine-parses-checks-and-runs) |
| **Precedent** | `quant-modeling` WP 16, payoff scripting after Andreasen & Savine, *Modern Computational Finance*, Wiley 2021 |

## 1. What a script looks like

```
strategy "Momentum 12-1, top decile, volatility target"
universe  sp500_members                      # point-in-time membership
schedule  rebalance monthly, execute next_close
signal    mom   = momentum(lookback=12m, skip=1m)       # Jegadeesh & Titman (1993)
score     s     = rank(mom) within universe
portfolio long_short(s, long=top 10%, short=none, weights=equal)
overlay   target_volatility(10%, estimator=realized(126d))  # Barroso & Santa-Clara (2015)
costs     proportional(5bp), impact(sqrt, coefficient=0.1)
on_undefined hold
```

The **read-back** generated from it by the engine:

> Each month, after the close, rank the S&P 500 members of that day by their return from 12 months
> ago to 1 month ago. Buy the top 10 % in equal weights, at the next close. Scale the portfolio so
> that its volatility, estimated over the last 126 days, is 10 % a year. Pay 5 bp per trade plus a
> square-root impact with coefficient 0.1. If no portfolio can be formed on a rebalancing day, keep
> the previous one.

## 2. Grammar and types (v1)

- **Declarations only**, in a fixed order: `universe`, `schedule`, `signal`, `score`,
  `portfolio`, `overlay`, `costs`, `on_undefined`. There is no loop, no recursion and no user
  function. A script always terminates, and its cost is known.
- **Types**: a scalar per date, a cross-section (one value per asset and date), a boolean mask, a
  portfolio. `rank(mom)` is a cross-section, `top 10%` turns it into a mask, and the type checker
  refuses a cross-section where a scalar is expected.
- **Durations carry their unit** (`d` trading days, `m` months, `y` years), and the conversion
  follows the calendar of the data, never a constant 21.
- **Every operator declares its lookback.** The warm-up of the script is the maximum lookback
  along each path, and the first decision date is computed before running.

## 3. The operators of v1

| Family | Operators |
|---|---|
| Data | `price`, `total_return`, `volume`, `fundamental(name, as_of=filed)`, `factor(name)`, `membership(index)` |
| Time series | `return(n)`, `momentum(lookback, skip)`, `volatility(n)`, `ewma_volatility(halflife)`, `beta(to, n)`, `residual_volatility(model, n)`, `moving_average(n)`, `lag(n)` |
| Cross-section | `rank`, `zscore`, `winsorize(p)`, `demean`, `neutralize(by)`, `within(group)` |
| Selection | `top p`, `bottom p`, `quantile(k of n)`, `where(mask)`, `min_price`, `min_dollar_volume` |
| Portfolio | the four existing methods (`equal_weight`, `minimum_variance`, `maximum_sharpe`, `risk_parity`), `long_short`, `rank_weights`, `proportional`, `neutral(dollar | beta | sector)` |
| Overlay | `target_volatility`, `max_gross`, `max_weight`, `buy_hold_band` (Novy-Marx & Velikov 2016) |
| Named signals | the B12 library, written with the operators above |

`fundamental(name, as_of=filed)` is the only door to accounting data. It reads the value of the
latest filing made **on or before** the decision date (`sec_fundamentals.filed` in `data-ingest`).

## 4. The pipeline

1. **Lexer and parser** → a tree with the position of every node (line, column).
2. **Type checker** → typed tree, or a list of errors, each with its position and a message written
   for a reader. The assistant of `quant-modeling` feeds them back to the LLM.
3. **Domain checker** → refuses what is well typed but meaningless: a lookback longer than the
   data, a `short` leg with `allow_short` off, `neutral(beta)` without a benchmark, a signal that no
   portfolio uses.
4. **Canonical form** → the tree in JSON, keys sorted, defaults written out. Its SHA-256 is the
   **fingerprint of the strategy**, the identity used by the trial ledger, the audit and the live
   registry.
5. **Read-back** → plain text, generated from the canonical form by a visitor. One template per
   operator, which cites the paper for named signals.
6. **Interpreter** → a `Strategy` (engine/strategy.hpp). It evaluates the tree on the
   `MarketView` of the day and writes a `Decision`.

## 5. Python interface

| Function | Returns |
|---|---|
| `validate_strategy(script)` | `{ok, errors: [{line, column, message}], canonical, fingerprint, warm_up, read_back}` |
| `describe_strategy(script)` | the read-back alone |
| `run_strategy(script, data…)` | the same dictionary as `run_allocation`, plus `fingerprint` and `canonical` |
| `decide_strategy(script, data…, as_of)` | the decision at one date (B9) |

The data arguments are those of `run_allocation`, plus the fundamentals and the factors as plain
tables.

## 6. Acceptance

- **Equivalence**: the scripts of the four existing methods give the same result as
  `run_allocation`, bit for bit.
- **No future, per operator**: for every operator, a test changes the data after $t$ and checks
  that the decision at $t$ does not move (companion §16). A new operator cannot be merged without
  it.
- **Fuzzing**: random scripts produced by the grammar either validate or return located errors.
  They never crash, never hang, and never reach the interpreter without validating (ASan preset).
- **Fingerprint stability**: two scripts that differ only in spacing, comments or the order of
  commutative arguments have the same fingerprint; any semantic change gives a different one.
- **Read-back round trip**: for every script in the test corpus, the read-back names every
  parameter the canonical form holds (no parameter is silently dropped).
- Contract §5 updated, through an ADR.
