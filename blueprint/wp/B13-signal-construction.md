# B13 — Portfolio construction for signals

| | |
|---|---|
| **Status** | Delivered (issue #35; three pull requests, section 6) |
| **Depends on** | B11 (the language reserves the operators of this package) |
| **Blocks** | B12 parts 4 to 7 (WML, betting against beta, time-series momentum, carry) |
| **Decision** | [ADR-015](../decisions.md#adr-015--linear-equality-constraints-in-the-optimizer-supersedes-the-limit-of-adr-010) |

B11 parses and type checks every operator of this package and refuses it with its position. B13
makes them run, without changing their syntax, so that no fingerprint changes.

## 1. Equality constraints

The primal active set of ADR-010 solves the budget-and-bounds problem. It needs a feasible start,
which it builds by filling weights up to the budget. With a second equality (a beta of zero, a net
weight of zero in each sector) no such fill exists, and finding a feasible point is a linear
program of its own.

B13 adds the **dual active-set method of Goldfarb and Idnani** (1983, *Mathematical Programming*
27, pp. 1-33). It solves

$$\min_w \tfrac12 w^\top G w - c^\top w \quad\text{s.t.}\quad A w = b,\; l \le w \le u,$$

with $G$ positive definite. It starts from the unconstrained minimum, which needs no feasible point.
It adds the most violated constraint at each step and drops the ones whose multipliers would change
sign. It stops either at the exact optimum or with a proof that the constraints have no common point.

- The factorisation is updated by Givens rotations ($J = L^{-\top} Q$ and the triangle $R$ of
  section 3 of the paper). An iteration costs $O(n^2)$, not a new factorisation.
- At the end, a weight at an active bound **is set to** that bound, as in ADR-010.
- The equalities hold to rounding: $|A w - b| \le 10^{-12}$ relative.
- An infeasible problem raises `Undefined` (section 4), never a best effort.
- The budget-only problem keeps the primal method of ADR-010, so a run without a neutrality
  constraint is unchanged bit for bit. A property test checks that both methods agree on it.

## 2. The constructions

All three are portfolios of the language. Weights sum per leg; a long leg sums to $+1$, a short leg
to $-1$; the gross exposure is the sum of the legs.

| Operator | Weights | Reference |
|---|---|---|
| `long_short(score, long, short, weights)` | The legs are chosen on the score among the assets that can be held (`top 10%`, `bottom 10%`, `bottom 50`). The two legs may not overlap. `weights=equal`: $1/k$ in each leg. `weights=rank`: in proportion to the distance of the rank of the score from the mean rank of the candidates (the rank weights of Frazzini and Pedersen inside the legs). `weights=proportional`: in proportion to the distance of the score from the mean score of the candidates. With rank or proportional weights, an asset of a leg on the other side of the mean weighs zero | Jegadeesh & Titman (1993) |
| `rank_weights(score)` | $w_i = \kappa\,(z_i - \bar z)$ where $z_i$ is the rank of the score among the assets that can be held (ties take their average rank) and $\kappa$ makes each leg sum to one in absolute value | Frazzini & Pedersen (2014, §3.2, eq. 16, p. 10) |
| `proportional(score)` | The assets with a positive score form the long leg in proportion to it, those with a negative score form the short leg; each leg sums to one in absolute value | — |

`long_short` with `short=none` and `weights=equal` stays the equal-weight portfolio of the long leg,
as in B11.

A **short leg needs `allow_short`**: the checker says so at the position of the leg.

## 3. Overlays

| Overlay | Effect |
|---|---|
| `neutral(dollar)` | $\sum_i w_i = 0$ |
| `neutral(beta, by=beta(...))` | $\beta^\top w = 0$, where $\beta$ is the cross-section given by `by`, read on the decision day |
| `neutral(sector, by=<groups>)` | $\sum_{i \in g} w_i = 0$ in each group $g$; an asset without a group is left out of the constraint; with a table of groups by date, the groups of the decision day (issue #69) |
| `max_gross(maximum)` | The weights are scaled down so that $\sum_i \lvert w_i \rvert$ is at most the maximum |

Several `neutral` overlays combine; each `to` may appear once.

**How a signal portfolio is made neutral.** The neutral portfolio is the nearest one to the signal
portfolio $w^0$:

$$\min_w \tfrac12 \lVert w - w^0 \rVert^2 \quad\text{s.t. the neutrality equalities},\quad \sum_i \operatorname{sign}(w^0_i)\, w_i = \sum_i \lvert w^0_i \rvert,$$

with each weight kept on its side ($0 \le w_i \le$ `max_weight` in the long leg, $-$`max_weight`
$\le w_i \le 0$ in the short leg) and the assets outside the legs held at zero. The legs, their
signs and the gross exposure are those of the signal. This is the neutralisation **inside** the
optimisation that ADR-015 asks for, not the subtraction of the mean after the fact, which breaks
the bounds.

**An optimised portfolio** (`minimum_variance`) takes `neutral(beta)` as one more equality of its
problem, next to the budget. `neutral(dollar)` and `neutral(sector)` contradict a budget of 100 %
and are refused there with their position. `maximum_sharpe` with an equality is refused: its search
along the frontier needs the portfolio of highest expected return, which with equalities is a linear
program that the engine does not solve (a later package if it is needed).

## 4. Days without a solution

A day has no portfolio when:

- `maximum_sharpe` has no admissible portfolio with a positive expected excess return (#24);
- a neutrality has no solution;
- a leg or a selection is empty;
- `proportional` has no asset with a non-zero score.

These raise `Undefined`, a kind of `Error`. The script declares what the run does then:

| `on_undefined` | The run |
|---|---|
| `fail` (default) | stops with the message, located at the date |
| `hold` | keeps what it holds, trades nothing |
| `cash` | sells everything |

Every such day is recorded with its message, and the result returns them (`undefined_days`). The
report counts them, and its conventions state the rule. `run_allocation` and `run_allocation_grid`
take the same keyword. A grid whose configuration uses `hold` or `cash` no longer fails because of
one day (#24).

Any other error (a covariance that is not positive definite, a cap too low for the number of
assets) still stops the run: it is a configuration that cannot work, not a day that has no answer.

## 5. Acceptance

- **Solver.** It matches the primal method on budget-only problems, beats every random admissible
  portfolio under equalities, satisfies the KKT conditions with multipliers of the right sign, and
  proves infeasibility on a problem built to have none.
- **Beta neutral.** A beta-neutral portfolio has an ex-ante beta of zero to solver precision.
- **Long-short.** A quantile long-short portfolio on a synthetic signal has weights that sum to zero
  and a gross exposure equal to the declared one.
- **Rank weights.** The rank weights of Frazzini and Pedersen sum to zero, each leg sums to one, and
  they are invariant to a monotone transform of the score.
- **Neutralisation.** A neutralised portfolio keeps its legs, its signs and its gross exposure, and is
  the nearest such portfolio: no admissible perturbation is closer to $w^0$.
- **Undefined days.** On a day where `maximum_sharpe` is undefined, the run follows the declared rule
  and counts the day; a grid with such a day completes.

## 6. Delivery

| PR | Content |
|---|---|
| 1 | This specification, ADR-015 updated; the Goldfarb-Idnani solver, `minimum_variance` under equalities, the neutralisation of a signal portfolio, as C++ functions with their property tests |
| 2 | The constructions of section 2 and the overlays of section 3 in the engine and in the language |
| 3 | `Undefined`, `on_undefined hold \| cash`, the undefined days in the result, the report and the grid; closes #24 |
