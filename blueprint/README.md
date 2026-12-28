# Blueprint — quant-backtest

Spécification du chantier. Les lots et leurs critères d'acceptation sont au
[§15 du compagnon](../docs/companion.md#15-les-lots) ; ce fichier en donne la
vue d'ensemble et le graphe de dépendances. Les arbitrages, avec leurs
alternatives écartées, sont dans [`decisions.md`](decisions.md) ; la frontière
avec `quant-modeling` dans [`../docs/contract.md`](../docs/contract.md).

Quand un lot devient assez gros pour mériter sa propre spécification, elle va
dans `wp/<lot>-<nom>.md` et le tableau ci-dessous y renvoie.

> **Origine.** Ce dépôt est né du lot 24 de `quant-modeling`, qui plaçait le
> backtest dans son API, en Python. Le texte de ce lot est devenu
> [`docs/companion.md`](../docs/companion.md), canonique ici. Côté
> `quant-modeling`, le lot 24 ne décrit plus que sa moitié : le branchement du
> wheel et la page.

## 1. Pourquoi ce dépôt existe

Deux raisons, données par le mainteneur le 11 octobre 2026.

- **La performance** : la validation d'une stratégie répète le même run des
  centaines ou des milliers de fois, et le backtest de couverture enchaîne
  chemins, dates et recalibrations autour d'une lib de pricing déjà en C++.
- **Ne pas charger le dépôt de pricing** : `quant-modeling` est une lib de
  pricing de dérivés ; un moteur comptable, des statistiques de performance et
  des tests de surajustement n'en font pas partie.

La règle qui départage « même dépôt » et « dépôt séparé » est celle de
`quant-platform` : deux choses vivent dans le même dépôt si elles changent
ensemble et doivent être livrées de façon atomique ; sinon elles se parlent par
un contrat versionné. Le moteur de backtest ne change pas avec un pricer.

## 2. Les lots

| Lot | Titre | Dépôt | Résumé |
|---|---|---|---|
| B0 | Socle | ici | CMake, presets, vcpkg, GoogleTest, clang-format, CI, squelette du wheel, `quantModeling` épinglé |
| B1 | Données | `data-ingest` | Prix bruts et événements, indice dividendes réinvestis, facteurs, composition historique du S&P 500 |
| B2 | Moteur comptable et coûts | ici | Positions en titres, espèces, dividendes et divisions, chronologie déclarée, journal des ordres, coûts |
| B3 | Métriques et inférence | ici | Métriques de performance, erreurs-types, PSR, bootstrap stationnaire, régression factorielle |
| B4 | Construction et points de comparaison | ici | 1/N, variance minimale, Sharpe maximal, Ledoit-Wolf, parité de risque, test de différence de Sharpe |
| B5 | Validation | ici | Marche en avant, CPCV, Sharpe déflaté, PBO |
| B6 | Backtest de couverture | ici | Monde simulé puis surfaces historiques ; delta de Black-Scholes contre variance minimale ; explication du P&L |
| B7 | Backtest des modèles de risque | ici | Kupiec, Christoffersen, feux tricolores |
| B8 | Branchement et page | `quant-modeling` | Wheel dans l'image, lecture en base, routeur, tâche annulable, audit et replay, page `/backtest` remise en ligne |

## 3. Graphe de dépendances

```mermaid
graph TD
    B0[B0 · Socle]
    B1[["B1 · Données<br/>data-ingest"]]
    B2[B2 · Moteur comptable et coûts]
    B3[B3 · Métriques et inférence]
    B4[B4 · Construction]
    B5[B5 · Validation]
    B6[B6 · Couverture]
    B7[B7 · Modèles de risque]
    B8[["B8 · Branchement et page<br/>quant-modeling"]]

    B0 --> B2
    B0 --> B3
    B0 --> B7
    B2 --> B4
    B3 --> B4
    B4 --> B5
    B2 --> B6
    B3 --> B6
    B3 --> B8
    B1 --> B8
    B5 --> B8
    B6 --> B8
    B7 --> B8
```

À lire ainsi :

- **B0 débloque tout** ce qui est ici.
- **B2, B3 et B7 sont indépendants** entre eux : B3 et B7 ne travaillent que
  sur des séries de rendements ou de P&L.
- **B1 ne bloque aucun lot d'ici** : le moteur est testé sur des données
  construites dans les tests. B1 bloque la remise en ligne de la page sur des
  données réelles. Il est livré depuis le 11 octobre 2026 (`data-ingest#14`).
- **B6 est le lot qui a le plus de valeur** : c'est le seul qui exerce la lib
  de pricing. Il ne dépend que de B2 (la comptabilité) et de B3 (les
  statistiques de l'erreur de couverture).
- **B8 peut se faire par tranches** : un onglet de la page dès que le lot qui
  le nourrit est livré. La flèche de B3 est le minimum pour un premier onglet.

## 4. Définition de « fait »

Un lot est fait quand :

1. ses critères d'acceptation du §15 du compagnon passent, sous forme de tests ;
2. les constats du §2 qui lui sont attribués ont chacun leur test ;
3. `clang-format` et la CI sont verts, y compris le preset `asan` ;
4. `CLAUDE.md` (état du dépôt, commandes) et `docs/contract.md` (si l'interface
   Python a changé) sont à jour ;
5. son issue est fermée avec le commit.

---

## 5. Phase 2: from a sentence to a verdict

*Written in English, like all new content (see `CLAUDE.md`). Decided with the maintainer on
2026-12-14.*

### 5.1 The goal

A researcher describes a strategy in a sentence: "buy the 10 % of S&P 500 stocks with the best
12-month return, skipping the last month, rebalance monthly, target 10 % volatility". They get back
every figure and every chart a desk needs to judge its **real** performance. That means costs,
uncertainty, the number of trials made to find it, where the return comes from, and the capacity.
Once validated, the same strategy, with the same code, can be paper traded by `quant-trading`.

Phase 1 (B0 to B8) built the engine, the statistics and the page. Phase 2 adds four things:

1. **a strategy language**, so that a sentence becomes a program the engine can check and run, and
   never weights computed elsewhere (ADR-012);
2. **a library of reference signals**: "momentum" means the construction of the paper that defined
   it, with the deviations stated (ADR-013);
3. **a complete report**: every chart is returned as data, with its convention (ADR-016);
4. **honest selection**: every trial is counted, and the multiple-testing corrections use that count
   (ADR-014).

### 5.2 The flow, and who owns each step

```mermaid
graph LR
    U([Sentence]) --> A["assistant<br/>quant-modeling"]
    A -->|script| V["validate_strategy<br/>describe_strategy<br/>here"]
    V -->|"read-back, in plain words"| U
    V --> R["run_strategy<br/>strategy_report<br/>here"]
    L[("trial ledger<br/>quant-modeling")] --> R
    D[("point-in-time data<br/>data-ingest")] --> R
    R --> P["report page<br/>quant-modeling"]
    R -->|"backtest.run"| Q["audit<br/>quant-platform"]
    P -->|promote| T["registry<br/>quant-trading"]
    T -->|"decide at t, same script"| V
```

- **The LLM never computes anything.** It writes a script. The engine parses it and refuses it with
  located errors, or runs it. Then it returns a **read-back**: a plain-language description
  generated from the parsed script by the engine, not by the LLM. The user checks that the read-back
  says what they meant.
- **The script is the unit of everything**: one script means one fingerprint, the same in the trial
  ledger, in the audit, in the report and in the live registry.

### 5.3 The work packages

| WP | Title | Issue | Spec | Summary |
|---|---|---|---|---|
| B9 | Decision at one date | #29 | delivered | The decision of a strategy (built-in or scripted) at one date, bit-identical to the backtest at that date. Unblocks `quant-trading` |
| B10 | Futures in the accounting engine | #30 | delivered | Multiplier, variation margin, settlement mark, expiry and roll as a strategy decision |
| B11 | Strategy language | #33 | delivered ([`wp/B11-strategy-language.md`](wp/B11-strategy-language.md)) | Grammar, typed AST, validation with located errors, read-back, interpreter as a `Strategy`; point-in-time by construction |
| B12 | Reference signals | #34 | [`wp/B12-reference-signals.md`](wp/B12-reference-signals.md) | Momentum (cross-sectional and time-series), reversal, low volatility, betting against beta, value, profitability and quality, carry, volatility scaling: each as its paper builds it |
| B13 | Construction for signals | #35 | [`wp/B13-signal-construction.md`](wp/B13-signal-construction.md) | Quantile long-short, rank weights, signal-proportional weights, dollar and beta neutrality (general linear equalities, which supersedes the limit of ADR-010), a declared rule for days without a solution (#24) |
| B14 | The strategy report | #36 | delivered ([`wp/B14-strategy-report.md`](wp/B14-strategy-report.md)) | One call that returns every metric with its interval and every chart as series: wealth, drawdowns, rolling statistics, monthly table, distribution, exposures, attribution, costs, crises, validation |
| B15 | Multiple testing and forecast evaluation | #37 | delivered ([`wp/B15-multiple-testing.md`](wp/B15-multiple-testing.md)) | White's reality check, Hansen's SPA, Romano-Wolf, model confidence set, FDR, Harvey-Liu-Zhu haircut, effective number of trials; Diebold-Mariano, Clark-West, Giacomini-White |
| B16 | Costs and capacity | #38 | [`wp/B16-costs-capacity.md`](wp/B16-costs-capacity.md) | Capacity curve (net Sharpe against capital, square-root impact), break-even capital, trading rules that cut costs (buy/hold spread), borrow cost from data |
| B17 | Data biases | #9 | delivered (ADR-021) | Delisting returns once the data exists, fundamentals read at their filing date, liquidity filters as script operators |
| B18 | Listed option strategies on historical chains | #15 | [`wp/B18-option-strategies.md`](wp/B18-option-strategies.md) | Option book accounting, put-write and buy-write against the Cboe benchmarks, delta-hedged options, costs as a share of the quoted spread |
| B19 | Pairs and residual statistical arbitrage | #61 | delivered ([ADR-022](decisions.md); [ADR-026](decisions.md); [ADR-029](decisions.md)) | The state of a position opened at one threshold and closed at another; `pairs_distance` (Gatev, Goetzmann & Rouwenhorst 2006), then `stat_arb_residual` and `stat_arb_pca` (Avellaneda & Lee 2010) |
| B20 | Equity factor risk model | #113 | [ADR-025](decisions.md), **proposed** | Exposures to the market, industries and styles, factor covariance, specific risk, decomposition of the risk of a portfolio, judged by the bias statistic; the ex-ante risk of a run in its report. Simulated markets only so far |
| B21 | Limits and expected returns in the optimizer | #9 | [ADR-027](decisions.md), **proposed** | Sector limits and a turnover limit as constraints of the optimisation; expected returns from a signal (Grinold 1994); mean-variance and Black-Litterman portfolios |

**B13**. Accepted when: a quantile long-short portfolio on a synthetic signal has weights that sum
to zero and gross exposure equal to the declared one; a beta-neutral portfolio has an ex-ante beta
of zero to solver precision; on a day where `maximum_sharpe` is undefined, the run follows the rule
the script declares (`hold`, `cash` or `fail`) and the report counts those days. A grid no longer
fails because one configuration has one undefined day (#24). References: Jegadeesh & Titman (1993)
for quantile portfolios; Frazzini & Pedersen (2014, §3.2, p. 10) for rank weights; Nocedal & Wright
(2006, §16.5) for the active set with equality constraints.

**B16**. Accepted when: the capacity curve decreases with capital (property test); with zero impact
it is flat; the break-even capital is the root of the net-of-cost excess return. References: Almgren
et al. (2005) and Tóth et al. (2011) for the square-root law already in `costs/`; Frazzini, Israel &
Moskowitz (2018) for the level of costs on real executions; Novy-Marx & Velikov (2016) for the
buy/hold spread.

**B17**. Accepted when: a delisted asset gets its delisting return from data, or the rule of Shumway
(1997) declared in the conventions, never its last price silently; a fundamental is invisible
before its `filed` date (the "no future" test of §16 on the fundamentals path).

### 5.4 Dependency graph

```mermaid
graph TD
    B9[B9 · Decision at one date]
    B10[B10 · Futures]
    B11[B11 · Strategy language]
    B12[B12 · Reference signals]
    B13[B13 · Construction]
    B14[B14 · Report]
    B15[B15 · Multiple testing]
    B16[B16 · Costs and capacity]
    B17[B17 · Data biases]
    B18[B18 · Option strategies]
    B19[B19 · Pairs, residual arbitrage]
    B21[B21 · Limits, expected returns]
    QMa[["quant-modeling<br/>assistant and read-back"]]
    QMb[["quant-modeling<br/>trial ledger"]]
    QMc[["quant-modeling<br/>report page"]]
    QMd[["quant-modeling<br/>promotion"]]
    QT[["quant-trading<br/>registry"]]
    DIf[["data-ingest<br/>fundamentals"]]
    DIo[["data-ingest<br/>option chains"]]
    DIs[["data-ingest#44<br/>futures settlements"]]
    DId[["data-ingest<br/>delistings"]]

    B9 --> B11
    B11 --> B12
    B11 --> B13
    B10 --> B12
    DIs --> B10
    DIf --> B12
    B13 --> B12
    B11 --> QMa
    B14 --> QMc
    B15 --> QMb
    B15 --> B14
    B16 --> B14
    QMb --> QMc
    B11 --> QMd
    B9 --> QT
    QMd --> QT
    DId --> B17
    DIo --> B18
    B10 --> B18
    B12 --> B19
    B13 --> B19
    B13 --> B21
```

How to read it:

- **B9 to B16 are delivered ([`wp/B16-costs-capacity.md`](wp/B16-costs-capacity.md); the borrow fees on real data wait for HadrienT/data-ingest#91).** Pairs and residual statistical arbitrage, taken out of
  B12, are B19 (issue #61): ADR-022, on state in the language, and ADR-026, on the residuals, are
  accepted. Both strategies are written.
- **B11 is the keystone** of the natural-language path. The assistant, the read-back, the
  promotion and the live decision all go through the script.
- **B12 needs data that partly exists**: prices, `sec_fundamentals` with its `filed` date, and the
  French factors with `UMD`, are already in `data-ingest`. Carry and time-series momentum on futures
  run in the engine; on real data they wait for the settlements.
- **B18 waits for the option chains to be in Postgres.** The raw history exists on the server
  (OptionsDX, a GitHub mirror, ThetaData from 2023-06), but it has not been ingested.

### 5.5 Issues

Umbrella: #39. Each work package has its issue here, and each dependency in another repository has
its issue there.

| Repository | Issue | For |
|---|---|---|
| quant-modeling | [#622](https://github.com/HadrienT/quant-modeling/issues/622) strategy assistant and read-back | B11 |
| quant-modeling | [#623](https://github.com/HadrienT/quant-modeling/issues/623) trial ledger | B15, ADR-014 |
| quant-modeling | [#624](https://github.com/HadrienT/quant-modeling/issues/624) report page | B14 |
| quant-modeling | [#625](https://github.com/HadrienT/quant-modeling/issues/625) promotion to quant-trading | B11 |
| data-ingest | [#44](https://github.com/HadrienT/data-ingest/issues/44) futures settlements | B10 |
| data-ingest | [#51](https://github.com/HadrienT/data-ingest/issues/51) historical option chains in Postgres | B18 |
| data-ingest | [#52](https://github.com/HadrienT/data-ingest/issues/52) fundamentals, delistings, public factors | B12, B17 |
| quant-trading | [#15](https://github.com/HadrienT/quant-trading/issues/15) strategy registry by fingerprint | B9, B11 |
| AgenticEnv | [#123](https://github.com/HadrienT/AgenticEnv/issues/123), [#118](https://github.com/HadrienT/AgenticEnv/issues/118) references still to ingest | B15, B18 |
