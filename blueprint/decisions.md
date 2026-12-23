# Décisions d'architecture

Chaque décision : ce qui est retenu, pourquoi, et **ce qui est écarté**. Une
décision qui change devient une nouvelle entrée qui la remplace ; on ne réécrit
pas l'historique.

---

## ADR-001 — Un dépôt séparé de `quant-modeling`

**Décision.** Le moteur de backtest vit dans ce dépôt. `quant-modeling` ne
garde que ce qui est du site : la page `/backtest`, un routeur FastAPI mince,
la lecture en base, l'événement d'audit.

**Pourquoi.** Demande du mainteneur (11 octobre 2026) : ne pas charger le dépôt
de pricing avec un moteur comptable et des statistiques de performance. Le
moteur ne change pas avec un pricer et n'a pas à être livré avec lui. Onze des
douze modules ne dépendent pas de la lib de pricing du tout.

**Écarté.**
- *Un dossier `backtest/` dans `quant-modeling`* : plus simple (une CI, un
  build, pas d'épinglage), mais c'est exactement ce que le mainteneur ne veut
  pas, et cela mélange deux cycles de vie.
- *Sortir aussi le site de `quant-modeling`* : c'est le site, plus que le
  backtest, qui lie les choses ; mais c'est un autre chantier, bien plus gros,
  sans rapport avec celui-ci.

**Coût assumé.** Une seconde CI, un second jeu de presets, et une montée de
version à faire à la main quand `quantModeling` change (ADR-003).

---

## ADR-002 — Le moteur est en C++, pas dans l'API en Python

**Décision.** Tout le calcul est en C++20. Python ne fait que passer des
tableaux.

**Pourquoi.** Un run isolé sur des données quotidiennes (500 titres, 26 ans)
est petit. Ce qui coûte, c'est la répétition : marche en avant avec
ré-optimisation sur une grille de paramètres, CPCV, PBO, bootstrap ; et la
couverture en monde simulé, où une boucle Python autour d'appels au wheel de
pricing serait le goulot. C'était un ordre de grandeur ; les chiffres du lot B2 sont ci-dessous.

**Mesuré au lot B2** (11 octobre 2026, `scripts/bench.sh`, un cœur d'un Xeon
E5-2680 v4, données simulées de 500 titres sur 6 552 jours, soit 26 ans).

| Calcul | Temps |
|---|---|
| Un run, équipondéré rebalancé chaque mois, coût proportionnel | 81 ms |
| Le même avec un coût d'écart estimé (table déjà calculée) | 70 ms |
| Un run rebalancé chaque jour (3,3 millions d'ordres au journal) | 0,97 s |
| Calcul vectorisé du rebalancement quotidien, sans livre ni coûts | 4,5 ms |
| Contrôles de qualité des données, une fois par jeu de données | 236 ms |
| Table des écarts estimés (Corwin-Schultz), une fois par jeu de données | 300 ms |

Mille runs mensuels d'une grille de validation tiennent donc en moins d'une
minute et demie sur un cœur. **Ce qui n'est pas mesuré** : l'équivalent en
Python. L'ancien code n'a pas été repris et aucune boucle Python comparable
n'a été écrite ; l'écart avec Python reste un ordre de grandeur supposé. Deux
choses apprises en mesurant : les contrôles de qualité coûtent trois fois un
run mensuel, d'où `data_already_checked` pour ne les faire qu'une fois ; et
estimer l'écart à chaque ordre multipliait le temps par vingt, d'où une table
calculée une fois (`estimated_spreads`).

**Écarté.**
- *Python vectorisé (numpy) dans l'API*, comme le prévoyait d'abord le lot 24
  de `quant-modeling` : suffisant pour un run, et beaucoup moins de code ;
  mais le moteur événementiel (une boucle sur le temps, par construction) et
  la validation y sont lents, et la boucle de couverture y traverse pybind11 à
  chaque pas.
- *Python accéléré (numba)* : règle la boucle, pas l'appel à la lib de pricing,
  et ajoute une dépendance lourde à l'image.

---

## ADR-003 — `quantModeling` est une dépendance C++ épinglée sur un commit

**Décision.** Le module `hedging/` consomme la lib `quantModeling` par
`FetchContent`, avec un `GIT_TAG` qui est un **SHA de commit**, jamais une
branche. Les autres modules ne l'incluent pas.

**Pourquoi.** Un build doit être reproductible : le même commit d'ici doit
toujours construire contre le même pricing. `quantModeling` laisse déjà ses
tests, ses bindings, ses benchmarks et son binaire derrière des options
éteintes par défaut (`QM_BUILD_TESTS`, `QM_BUILD_PYTHON`, …), ce qui le rend
en principe consommable comme sous-projet. **À vérifier au lot B0** : qu'il se
configure sans être le projet racine, et qu'il expose une cible utilisable. Si
ce n'est pas le cas, la correction se fait par une issue et une PR dans
`quant-modeling`.

**Vérifié au lot B0** (11 octobre 2026, commit `fdc1a10` de `quant-modeling`).
Il se configure comme sous-projet sans modification : ses chemins partent de
`PROJECT_SOURCE_DIR`, ses options sont éteintes par défaut, et la cible
`quantModeling` porte ses en-têtes et Eigen. Aucune issue à ouvrir là-bas. Deux
conséquences : Eigen entre dans `vcpkg.json` d'ici, parce que la lib le
cherche ; et `FetchContent` clone tout le dépôt (site compris), un SHA ne
pouvant pas être tiré en clone superficiel.

**Écarté.**
- *Sous-module git* : même épinglage, mais une manipulation de plus à chaque
  clone et à chaque montée de version, pour un mainteneur qui veut un clone
  qui se construit sans étape manuelle.
- *Port vcpkg en overlay* : la solution la plus propre à terme (une ligne dans
  `vcpkg.json`), mais elle demande à `quantModeling` des règles d'installation
  et d'export qu'il n'a pas. À reconsidérer si un troisième projet veut
  consommer la lib.
- *Chemin local vers `~/quant-modeling`* : ne se construit ni en CI ni sur un
  autre clone, et dépend de la branche ouverte dans le dossier voisin.

---

## ADR-004 — Un wheel importé par l'API, pas un service

**Décision.** Le moteur est livré comme un wheel pybind11 `quantbacktest`, que
l'API de `quant-modeling` importe dans son propre process.

**Pourquoi.** L'API possède déjà l'authentification, la piste d'audit, la
télémétrie, le contrat OpenAPI et le déploiement. Un wheel n'en duplique
aucun.

**Écarté.**
- *Un service à part* (son conteneur, nginx qui route `/api/backtest`) :
  isole davantage et se redéploie seul, mais oblige à refaire ici l'auth JWT,
  l'émission d'audit, la télémétrie et un second contrat OpenAPI, et ajoute un
  conteneur à exploiter. À reconsidérer seulement si les runs longs gênent
  l'API au point de devoir tourner sur un autre process.

---

## ADR-005 — L'interface Python ne porte que des données simples

**Décision.** Les fonctions du wheel prennent et rendent des tableaux numpy,
des nombres, des chaînes et des dictionnaires. Un modèle de pricing est décrit
par son nom et ses paramètres ; le moteur construit lui-même l'objet C++.

**Pourquoi.** Les wheels `quantmodeling` et `quantbacktest` lient chacun leur
propre copie de la lib `quantModeling`. Faire passer un objet C++ de l'un à
l'autre dépendrait de l'ABI, de la version de pybind11 et de l'égalité exacte
des deux commits : fragile, et faux en silence quand cela casse. Des données
simples rendent aussi le run **rejouable** : la requête entière se sérialise
dans l'événement d'audit.

**Écarté.**
- *Partager les types pybind11 entre les deux modules* : possible, mais lie
  les deux wheels à la même version au commit près.

---

## ADR-006 — Repartir de zéro, sans reprendre l'ancien code

**Décision.** Rien de l'ancien routeur Python de `quant-modeling`
(`api/app/routers/backtest.py`) ni de l'ancienne page n'est repris. La page a
été masquée le 11 octobre 2026 en attendant.

**Pourquoi.** Les écarts de l'ancien code tiennent à sa conception (un Sharpe
maximisé sur une seule fenêtre, des poids au lieu d'un livre), pas à des
détails ; aucune ligne de pandas ne survit au passage en C++ ; et corriger
d'abord l'ancien code aurait été du travail jeté. Ce qu'on garde, ce sont ses
**quinze constats** (§2 du compagnon), qui deviennent des tests.

**Écarté.**
- *Corriger d'abord l'ancien code* (l'ancien « lot B0 ») pour que la page reste
  en ligne avec des chiffres justes : plusieurs jours sur un code condamné.
- *Laisser la page en ligne avec un bandeau* : des chiffres faux restent
  affichés.

---

## ADR-007 — Le moteur ne lit aucune donnée lui-même

**Décision.** Aucun accès à Postgres, à un fichier ou au réseau dans ce dépôt.
L'appelant fournit des tableaux ; le moteur les contrôle (`quality/`) et
refuse ceux qui sont inutilisables.

**Pourquoi.** C'est la règle de `quantModeling` (« aucun instrument ne lit de
donnée de marché ») appliquée ici. Elle rend le moteur testable sans base,
déterministe, et laisse à un seul endroit (`quant-modeling`, `api/app/db.py`)
la connaissance du schéma de `data-ingest`.

**Écarté.**
- *Un paquet Python de lecture dans ce dépôt* : placerait la logique
  point-in-time à côté du moteur, mais ferait dépendre ce dépôt du schéma de
  `data-ingest` et d'identifiants de base. Les ajustements qui relèvent du
  métier (créditer un dividende, appliquer une division) sont faits par le
  moteur, à partir des prix bruts et des événements reçus ; il ne reste à
  l'appelant que du SQL.

---

## ADR-008 — `hedging/` est une cible CMake à part

**Décision.** Deux cibles : `quantBacktest` (tous les modules sauf la
couverture), qui ne lie pas `quantModeling`, et `quantBacktest_hedging`, qui le
lie. Deux exécutables de test suivent le même découpage. L'option
`QB_BUILD_HEDGING=OFF` (preset `no-hedging`) retire la seconde, et la CI
construit les deux configurations.

**Pourquoi.** La règle « seul `hedging/` inclut `quantModeling` » est alors
tenue par le build et non par la relecture : un fichier de `quantBacktest` qui
inclurait un en-tête de pricing ne compile pas, faute de chemin d'inclusion.
Le preset `no-hedging` donne aussi une boucle de travail courte pour les lots
B2 à B5 et B7, qui n'ont pas à recompiler la lib de pricing.

**Écarté.**
- *Une seule lib, la règle vérifiée par un script sur les `#include`* : moins
  de cibles, mais une règle de plus à maintenir hors du build.

**Dans le même lot.** pybind11 vient de l'environnement de build Python
(`pyproject.toml`) et non de vcpkg, dont le port tire son propre Python ; et
`vcpkg.json` fixe un `builtin-baseline`, pour que les versions d'Eigen et de
GoogleTest ne dépendent pas de la date du clone de vcpkg.

---

## ADR-009 — Un générateur aléatoire à nous, un flux par réplication

**Décision.** Tout tirage passe par `core/random.hpp` (SplitMix64), jamais par
les distributions de `<random>`. Chaque réplication d'un bootstrap tire dans
son propre flux, dérivé de la graine et du numéro de la réplication. Les
premiers tirages du générateur sont épinglés par un test.

**Pourquoi.** Le contrat demande les mêmes chiffres au bit près pour les mêmes
entrées et la même graine, quel que soit le nombre de threads, et sur toute
machine. Les distributions de la bibliothèque standard ne garantissent pas la
même suite d'une implémentation à l'autre ; et un générateur partagé entre
threads donnerait un résultat qui dépend de l'ordonnancement.

**Écarté.**
- *`std::mt19937_64` et `std::uniform_real_distribution`* : le moteur est
  spécifié, pas la distribution.
- *Un générateur par thread* : déterministe pour un nombre de threads donné,
  mais le résultat change quand ce nombre change.

**Dans le même lot (B3).** Eigen entre dans la lib principale (régression,
puis optimisation au lot B4), en dépendance privée : aucun en-tête public ne
l'expose. Le nombre de retards de Newey-West et la longueur de bloc du
bootstrap n'ont pas de valeur par défaut : ce sont des choix que l'appelant
déclare, et que le résultat répète.

---

## ADR-010 — Le solveur d'optimisation est écrit ici

**Décision.** Les portefeuilles optimisés sont calculés par deux algorithmes
écrits dans `construction/`, sur Eigen :

- un **ensemble actif primal** (Nocedal & Wright 2006, §16.5) pour le problème
  quadratique à budget et à bornes, $\min \tfrac12 w^\top \Sigma w - c^\top w$
  sous $\sum_i w_i = 1$ et $l \le w \le u$. Il sert à la variance minimale et,
  par recherche de racine le long de la frontière efficiente, au Sharpe
  maximal ;
- une **itération de Newton** sur la formulation convexe de Spinu (2013) pour
  la parité de risque.

**Pourquoi.** Le lot B4 demande que les contraintes soient tenues **dans**
l'optimiseur et qu'un problème sans solution échoue explicitement (constat 5).
Un ensemble actif rend un poids à sa borne *égal* à sa borne, pas à 1e-6 près,
et l'infaisabilité se décide avant de résoudre, par une somme. Les problèmes
sont petits et denses (de quelques titres à quelques centaines), et un
portefeuille long à bornes n'a que peu de poids strictement intérieurs : le
système à résoudre à chaque itération est de la taille de ces poids-là.

**Écarté.**
- *OSQP* (port vcpkg) : robuste et rapide, mais c'est une méthode ADMM, dont la
  solution respecte les bornes à une tolérance près. Il faudrait rogner et
  renormaliser après coup, ce qui est exactement le défaut du constat 5.
- *Un solveur quadratique général* (Goldfarb-Idnani, `eigen-quadprog`) : exact
  lui aussi, mais il ajoute une dépendance pour une classe de contraintes
  (inégalités linéaires quelconques) dont on n'a pas l'usage aujourd'hui.
- *Reprendre SLSQP* par NLopt : une dépendance lourde, et un solveur local
  dont le succès doit être testé à chaque appel.

**Limites assumées.** Seules les bornes par titre et le budget sont des
contraintes : ni secteur, ni neutralité au marché, ni limite de rotation
(§4.5). Les ajouter demandera des inégalités générales, donc de revenir sur
cette décision. La covariance doit être définie positive : celle de
l'échantillon ne l'est pas avec moins de périodes que de titres, et elle est
alors refusée avec un message qui renvoie à l'estimateur contracté.

---

## ADR-011 — Dans la couverture, `quantModeling` valorise ; le monde simulé est écrit ici

**Décision.** Le backtest de couverture en monde simulé demande à
`quantModeling` les prix et les grecques (Black-Scholes par le registre,
Heston par la méthode COS, volatilité implicite), et simule lui-même les
trajectoires du marché, avec le générateur de l'ADR-009 : un pas exact en
Black-Scholes, un schéma d'Euler à troncature complète en Heston.

**Pourquoi.** Une couverture a besoin, à chaque date, de l'état complet du
monde (le spot **et** la variance) ; le cadre de simulation de `quantModeling`
est fait pour valoriser un produit, et n'expose que ce que le produit lit.
Simuler ici garde aussi le déterminisme sous notre contrôle : un flux par
trajectoire, donc le même résultat quel que soit le nombre de threads.

**Écarté.**
- *Passer par `ISimulationModel` de `quantModeling`* : il faudrait y déclarer
  une ligne de temps et un produit factice pour lire les spots, et la variance
  n'en sortirait pas.
- *Écrire aussi les pricers ici* : c'est précisément ce que ce dépôt ne fait
  pas. No pricing computation is added here; the only one there was, a
  guard, has been removed (below).

**Guard removed.** Until December 17, 2026, `hedging/` did not call
`heston_cos_price` beyond eight standard deviations from the strike and took the
intrinsic value instead, because the pricer returned wrong prices when the strike
fell outside its integration range (issue `quant-modeling#168`). The defect is
fixed in `quant-modeling` (PR 187) and the pinned commit was moved past it: the
pricer is called everywhere and returns the intrinsic value by itself.

---

*The decisions below belong to phase 2 ([`README.md`](README.md) §5). They are written in English,
like all new content. A decision marked **proposed** becomes **accepted** when the work package that
carries it is merged.*

---

## ADR-012 — A strategy is a script that the engine parses, checks and runs

**Status.** Accepted (B11, issue #33).

**Decision.** A strategy described in natural language becomes a **script** in a small declarative
language defined here. The engine parses it into a typed tree, checks it, refuses it with located
errors, and runs it through an interpreter that implements `Strategy`. The language has no loop, no
user function and no way to read data after the decision date. Every operator declares its lookback,
so the warm-up of a script is known before it runs. The engine also returns a **read-back**, a
plain-language description generated from the tree, so that the user can check what will run.

**Why.**
- The point-in-time guarantee holds **by construction**. The interpreter reads only through
  `MarketView`, which throws on a later row, and no operator can reach past it. A script cannot
  bypass point-in-time any more than a built-in strategy can.
- The same script runs in backtest, in `decide` at one date (B9) and in `quant-trading`. Live and
  backtest then share one code path (quant-trading ADR-004).
- It is the approach `quant-modeling` took for payoffs, after Andreasen & Savine (2021): a
  description in text, a tree, visitors that check and transform it, one evaluator. Its WP 16 is the
  precedent, and the assistant that writes payoff scripts is the template for the one that will
  write strategy scripts.

**Set aside.**
- *The LLM writes C++ that is compiled.* That means compiling code at run time on the server, with
  no guarantee that it respects point-in-time, and code that no test has seen.
- *Python callbacks.* The wheel refuses weights computed in Python (contract §5), for the same
  reason.
- *A fixed menu of templates with parameters (JSON).* It is safe, but it is too rigid for the
  variety of what people describe. The canonical form of a script will still be a JSON tree, so
  that it can be stored, compared and fingerprinted.

**Cost accepted.** A parser, a type checker and an interpreter to write and maintain. Each new
operator needs a "no future" test of its own.

**As delivered.**
- **The LLM stays outside the deterministic boundary.** Whatever writes the script, a person or an
  assistant, the engine only sees the text. The script is stored and never regenerated; its
  identity is the **fingerprint**, the SHA-256 of the canonical form (JSON with sorted keys,
  commutative operands sorted, defaults written out) without the title. Two scripts that say the
  same thing in another layout or order have the same fingerprint.
- **Two guards for an assistant.** `strategy_grammar()` exports the EBNF and every operator with its
  parameters, read from the registry the type checker uses, so the grammar given to an assistant
  cannot drift from the one that checks. `strategy_corpus()` is an evaluation set of sentences with
  the fingerprint their translation must have; an assistant is measured on it before it is trusted.
- **Operators of later work packages parse but are refused** (`runs_in` of the registry), with the
  issue that will run them: the language is complete for B12, B13 and B16, the engine runs only
  what it can.
- **The interpreter lowers a script to the built-in allocation**, with one new hook, an
  `AssetSelection` evaluated at each rebalancing. A script whose method is a built-in one gives the
  same run bit for bit; the decision at a date goes through the same path as B9.
- **Contract.** §5 of `docs/contract.md` gains `validate_strategy`, `describe_strategy`,
  `strategy_grammar`, `strategy_corpus`, `run_strategy` and `decide_strategy`. The data beyond
  prices (named universes, factors, groups, fundamentals with their filing date) are simple arrays
  and dictionaries (principle 7); a fundamental is read only from its filing date on.

---

## ADR-013 — A named signal is built as its paper builds it

**Status.** Accepted (B12, issue #34): every named signal of `blueprint/wp/B12-reference-signals.md`
§2 is delivered, its paper in the registry and in the read-back. The replication against `UMD`
reads Postgres and runs in `quant-modeling`.

**Decision.** An operator that bears the name of a known signal (momentum, time-series momentum,
reversal, betting against beta, value, profitability, carry, volatility scaling) follows the
construction of the paper that defined it. The paper and the page are cited in the code. Every
deviation is a named parameter with no default, and it is printed in the read-back and in the
conventions of the report. For example, the paper's skip month, or a universe narrower than
CRSP's.

**Why.** "Momentum" means a dozen different things in practice. A desk reports which one it ran.
Principle 10 ("stay close to the sources") applied to signals. It is also what makes a replication
test possible: on the data the paper used, or a public version of its factor, the signal must
correlate with the published factor.

**Set aside.** *Signals as generic building blocks only* (`return(252)`, `rank`, `zscore`), with
names left to the user. Those blocks remain in the language, and a named signal is written with
them. But a user who asks for "momentum" must get the momentum of the literature, not whatever the
assistant improvised.

---

## ADR-014 — Every trial is counted, outside the engine, and the count cannot shrink

**Status.** Accepted on the engine side (B15, issue #37): every procedure takes the table of every trial. The ledger itself is quant-modeling#623.

**Decision.** A trial is a run of a script on a research question. Trials are recorded in a ledger
owned by `quant-modeling`, append-only, grouped by research family. The engine computes no count:
the deflated Sharpe ratio, the PBO and the multiple-testing procedures of B15 take as input the
table of returns of **every** trial of the family. A report on a strategy chosen among $N$ trials
shows $N$, and when it is absent the report says so and returns no corrected figure.

**Why.** Overfitting is a fact about the search, not about the strategy (companion §9). Bailey et
al. (2014) show that the minimum backtest length grows with the number of trials. Harvey, Liu & Zhu
(2016) show that a t-statistic of 2 is no longer enough once hundreds of factors have been tried. A
system in which a sentence becomes a backtest in seconds makes trials cheap. That is the very
situation these papers warn about. The engine is a pure function (principle 1), so it cannot keep
the count itself.

**Set aside.** *The user declares the number of trials.* It is honest only if the user remembers
every attempt. A ledger written by the system on every run does not depend on memory.

---

## ADR-015 — Linear equality constraints in the optimizer (supersedes the limit of ADR-010)

**Status.** Accepted (B13, issue #35; [`wp/B13-signal-construction.md`](wp/B13-signal-construction.md)).

**Decision.** The optimizer accepts general linear **equality** constraints next to the budget and
the bounds: dollar neutrality ($\sum_i w_i = 0$), beta neutrality ($\beta^\top w = 0$), and sector
neutrality. General linear inequalities (a sector cap, a turnover limit) stay out until a work
package needs them.

A problem with an equality other than the budget is solved by the **dual active-set method of
Goldfarb and Idnani** (1983), written in `construction/` on Eigen, with the Givens updates of
section 3 of the paper. The budget-only problem keeps the primal method of ADR-010, so that the runs
of B4 to B12 are unchanged bit for bit, and a test checks that both methods agree on it.

**Why.** Long-short signal portfolios (B12, B13) are defined neutral by their papers. For example,
betting against beta is beta-neutral by construction (Frazzini & Pedersen 2014, §3.2). Equalities
keep the exactness ADR-010 chose the active set for.

The primal method needs a feasible start. With the budget alone it fills weights up to 100 %. With
a beta of zero or one net weight per sector, a feasible point is a linear program of its own. The
dual method starts from the unconstrained minimum and needs none, and it proves infeasibility when
it fails, which is what a day without a solution must report (B13 §4). ADR-010 set Goldfarb-Idnani
aside as a dependency, `eigen-quadprog`, for constraints it had no use for. B13 has that use, and
the method is short enough to write here.

**Set aside.**
- *Neutralizing after the fact* by subtracting the mean or the beta from the weights. The bounds no
  longer hold afterwards. That is finding 5 again.
- *A phase 1 for the primal method* (a linear program for a feasible start). It needs a second
  algorithm, where the dual method needs none.
- *Replacing the primal method everywhere.* It would change every optimised run of B4 to B12 by
  rounding, for no gain on the problems it already solves.

---

## ADR-016 — The report is data; the drawing is done by the page

**Status.** Accepted (B14, issue #36).

**Decision.** `strategy_report()` returns, in one call, every figure with its interval and its
convention, and every chart **as series**: x, y, the unit and the convention. It returns no image.
`quant-modeling` draws them.

**Why.** Principle 9: a chart is a figure like the others, and it carries its convention. Returning
data keeps the engine free of any plotting dependency, lets the page change its look without a new
wheel, and lets tests check a chart, since its series is a number.

**Set aside.** *Images rendered by the engine* (PNG or SVG). They are untestable, and the
presentation would be tied to the release of the engine.

---

## ADR-017 — Listed option strategies live in `hedging/`

**Status.** Accepted (B18), decided by the maintainer on 2026-12-21.

**Decision.** The book of listed options (contracts, multiplier, expiry, cash or physical
settlement, the assignment rule that the strategy declares) and the option strategies (put-write,
buy-write, delta-hedged options) are written in the `quantBacktest_hedging` target. It is already
the only target that links `quantModeling`, which provides the implied volatilities and greeks that
these strategies need.

**Why.** Principle 6 stays as it is: only one target depends on the pricing library. An option
strategy is a hedge backtest on market data instead of a simulated world. That is exactly the step
that issue #15 leaves for later.

**Set aside.** *A third target `options/`* that also links `quantModeling`. That would mean two
targets to keep apart from the rest instead of one, for no gain.

**Made precise by the B18 design (2026-12-21).** The core parses the option lines of a
script into a plain specification that needs no model; `hedging/` executes it in
`run_option_strategy` and is the only code that computes implied vols and greeks. `run_strategy`
refuses a script with option lines. See `wp/B18-option-strategies.md`, section 5.2.

---

## ADR-018 — Rebalancing is a declared policy: a dated calendar, triggers with bands, caps on every target

**Status.** Accepted (B9, issue #29).

**Decision.** When and how a portfolio is rebalanced is a `RebalancePolicy`, separate from the
allocation method, made of:

- **a calendar anchored on dates**, never on the row of the data: every N trading days counted from a
  declared date of the data, or the first trading day of each week, month or quarter. No calendar is
  allowed: the portfolio is then built once after the warm-up and moved by its triggers only. The
  last trading day of a period is not offered: knowing that a day is the last one needs the next one;
- **triggers checked after every close**, each with a tolerance band so that a value hovering around
  a limit does not trade every day:
  - *drift*: a weight further from its target than an absolute width or a share of the target. Its
    action is declared, without default: back to the target, back to the edge of the band (the
    no-transaction region of Davis-Panas-Zariphopoulou as analysed by Whalley and Wilmott 1997,
    section 3.3), or a new estimation;
  - *volatility cap*: an asset whose ex-ante volatility is above the cap has its weight multiplied by
    cap / volatility, the inverse-volatility sizing of Moskowitz, Ooi and Pedersen (2012, section
    4.1) used as a limit. As a trigger it fires once the volatility is above cap (1 + band) **and**
    has risen by more than the band since the position was last sized;
  - *risk-contribution cap*: no asset carries more than a share of the portfolio variance (Maillard,
    Roncalli and Teïletche 2010). Long portfolios only; with n positions one carries at least 1/n,
    so a cap below that stops the run;
  - *volatility target*: the portfolio is scaled to an ex-ante volatility, within a gross limit
    (Harvey et al. 2018; Moreira and Muir 2017). Above 100 % gross the run must allow borrowing.
- **ex-ante risk** from a declared estimator: a window (sample or Ledoit-Wolf, as the allocation) or
  the exponentially weighted RiskMetrics estimator (zero mean, decay 0.94 for daily data);
- **what is traded**. A full target (calendar, first portfolio, drift to the target or new
  estimation) goes through every cap in a fixed order: volatility cap, risk-contribution cap,
  volatility target. A partial rebalancing moves only what its rule moves and leaves the other
  assets untouched (NaN in the decision); the risk-contribution cap, a hard limit, is enforced on
  the result. The weight taken away by a cap goes to the other assets in proportion, within their
  upper bound, or to cash, as declared. A change smaller than `min_trade` is not traded, except a
  full exit. In every case the engine trades only the difference between the new weight and what
  is held: the new distribution is computed first, then only the net quantity is sold or bought.
- **a cooldown** in trading days after a rebalancing, during which the triggers are not checked;
  and the triggers are never checked while a decision waits for its execution (`BookView::pending`):
  the book does not show it yet.

Every rebalancing records its **reasons**: the cause, the asset, the value observed and the limit.

The decision at one date (`decide_at`, `decision_at` in Python) **replays** the strategy from the
first day of the data up to that date. The calendar position, the target and the volatility at which
each position was sized depend on the path: replaying is the only way the decision is bit-identical
to the backtest on that day.

**Why.**
- A calendar counted in rows (`t % N`) rebalances on dates that change with the first row of the
  data: two runs on the same market, one of them starting a week later, did not trade on the same
  days. A desk rebalances on dates.
- A calendar alone ignores what happens between two dates. Desks combine a calendar with tolerance
  bands (calendar-and-threshold) and with risk limits; bands without hysteresis churn.
- The caps are the standard risk sizings of the literature cited, each used as a limit rather than
  as a method, so that any allocation method can be combined with them.

**Set aside.**
- *A "volatility jump" trigger* (sudden rise of an asset's volatility with no level): no reference
  defines it; the volatility cap with its band covers the case of a position that became too risky.
- *Serialising the state of the strategy* so that `decision_at` starts from yesterday's state: faster,
  but two code paths, and a stored state that can drift from the code. To revisit if replays become
  too slow.
- *Optimal no-trade regions* (Leland 2000; Gârleanu and Pedersen 2013): they need a cost model inside
  the optimiser. The band-edge action is the simple form of the same idea.

**Cost accepted.** `decision_at` costs a full backtest up to the date. A strategy with triggers is
path dependent: its decisions cannot be computed for one date without its history.

**References not yet in the knowledge base** (requested from AgenticEnv): RiskMetrics Technical
Document (J.P. Morgan and Reuters, 1996); Leland (2000) on optimal portfolio rebalancing with
transaction costs; Donohue and Yip (2003); Masters (2003); Sun et al. (2006).

---

## ADR-019 — Futures: one column per contract, variation margin in cash, margins declared or historical, products rolled by an adapter

**Status.** Accepted (B10, issue #30).

**Decision.**

- **One column per contract and expiry**, described by an `InstrumentSpec` (kind, multiplier,
  expiry, final settlement, margins). Its `close` is the **daily settlement price**. There is no
  continuous series in the data: the roll stays a decision.
- **Accounting.** Buying a future exchanges no cash. Each change of quantity × multiplier ×
  settlement, the variation margin, is paid into or out of cash when the price is marked, at an
  execution or at the close. A futures position therefore counts nothing in the value, and the
  conservation of §16 holds unchanged. The cash posted as margin earns the cash rate: collateral in
  bills is the institutional practice, and it is what makes a future equal to its financed
  underlying up to the basis. A short future needs no borrow rate. The commission per contract is a
  `PerUnitCost`, and every cost reads the amount as contracts × multiplier × price.
- **Whole contracts, rounded to the nearest position.** Rounding towards zero would drop a target of
  0.6 contract entirely. A close is always exact. Property tests may switch the rounding off.
- **Margins, two declarations, one per instrument.** The basic one is a rate of the notional,
  initial and maintenance, declared per instrument. It follows the price level over a long history,
  which a fixed amount per contract does not. The historical one is a table per day and contract, in
  currency per contract, as the clearing house published it. Giving both for one instrument is
  refused. A missing value of the table while a position is open stops the run: it is never filled
  in (principle 3). The maintenance margin is at most the initial one (Hull, 11th edition, 2.4,
  quotes about 75 %).
- **Opening is limited by the initial margin.** The trades that add exposure are scaled down together
  until the cash left after them covers the initial margin of the book (with borrowing, until the
  value covers it), then truncated to whole contracts.
- **A margin call is a forced liquidation.** When the value at a close is below the maintenance
  margin, every future that can trade is reduced at the next execution by the same fraction, in whole
  contracts rounded up, back to the initial margin, as a broker does. The journal records it as
  `liquidated` and the day is listed in `margin_calls`.
- **Expiry.** A contract cannot be traded on or after its expiry, the day of its final settlement.
  An order then is `rejected_expired`. A position still open is settled in cash, before any
  execution of the day, at the declared final settlement price. Without that price the run stops.
- **Products and roll.** A strategy over products (ES, NQ) decides on a `RootMarket`: the equities,
  then one column per product, whose close is a collateralised total-return index chained on the
  contract active at the previous close (excess return of the future plus the cash rate; Moskowitz,
  Ooi and Pedersen 2012, 2.1). The **active contract** is the first one whose expiry is more than
  `roll_days` **calendar** days away. Calendar days are known in advance; trading days of the data
  would need the future calendar. A `FuturesAdapter` puts the target weight of a product on its
  active contract and closes the others. On a day the strategy leaves the product alone, it rolls a
  position that is no longer in the active contract, at the same notional as a fraction of the
  value. The engine nets and costs both legs. **When the new active contract is outside the universe
  that day, the position is closed instead** (decided on 2026-12-19, issue #78): the product has left
  the universe, and keeping it would mean buying a contract outside it. An equity that leaves the
  universe is held until the next rebalancing, because holding it buys nothing. A product that comes
  back is bought again by the next rebalancing only. The allocations, `run_with_comparisons` (buy
  and hold rolls too), the grid and `decide_at` take the book of products.

**Why.**
- quant-trading paper-trades index futures with the same code as the backtest (its ADR-004), and B12
  (carry, time-series momentum) and B18 build on the chain of contracts.
- Keeping contracts as columns keeps point-in-time and the roll explicit. A back-adjusted continuous
  series rewrites the past at each roll.

**Set aside.**
- *A continuous back-adjusted series in the data*: it rewrites past prices and hides the cost and the
  date of the roll.
- *Rolling on volume or open interest*: it needs both series per contract, which the data do not
  have yet (data-ingest#44). The calendar rule is the one the indices use.
- *Margin without interest*: more conservative for a small account, but it breaks the replication
  identity and does not match collateral in bills. Possible later as an option.
- *A run that stops at a margin call*: the liquidation is what happens to the account, and the
  journal and `margin_calls` make it visible.

**References.** Hull, *Options, Futures and Other Derivatives*, 11th edition, 2.4 (margin accounts,
daily settlement), 3.4 (impact of daily settlement, tailing) and 3.6 (stack and roll); Cornell and
French (1983) and MacKinlay and Ramaswamy (1988) for the basis; Moskowitz, Ooi and Pedersen (2012),
2.1. The CME contract specifications and roll calendar, and a history of CME margins, are not in
the knowledge base yet.

---

## ADR-020 — The tables of a script are read as they were known on the decision day

**Status.** Accepted on 2026-12-19 (issues #68, #69 and #77). Both shapes below are additions to §5 of the contract: the
shapes `quant-modeling` sends today are read as before, bit for bit.

**Decision.**

- **Groups by date.** A group (a sector) is either one integer per asset, for a classification that
  does not move over the run, or a table (dates × assets) like a universe. A decision on day $s$ reads
  row $s$, the classification in force at its close; a signal that looks back (`lag`,
  `moving_average`) reads the row of each day it is evaluated on. `neutral(sector)` takes the groups
  of the decision day.
- **Factors with an availability date.** A factor is either one return per date, read on its own day
  as a close is, or three arrays (day, value, date from which the value was available), as
  fundamentals have a filing date. A regression at decision $s$ uses the last `window` days whose
  values were available on $s$, the returns of the assets aligned on the same days. The window then
  ends before $s$ by the publication lag, and a run can go past the last factor date: later decisions
  reuse the last window, and `conventions.factors` says from when. Revisions are kept: a day may have
  several values, the latest one available on $s$ is read.
- **Availability is judged on the day a cross-section is taken.** `lag(beta(...), 10d)` is the beta a
  desk would have computed ten days ago, as `fundamental` already reads a lagged filing. A series
  inside a regression is read with what is known on the day of the regression.
- **A day without a value is left out, not filled**: the window reaches further back (principle 3).
  With the first shape, a missing value still makes the regression undefined.
- **Over futures products, a table is read through the contract behind the column** (issue #77). The
  tables have one column per column of `close`; the strategy sees a `RootMarket` (ADR-019), whose
  columns are others. On each day an equity reads its own column and a product that of its active
  contract, the rule ADR-019 already applies to the universe of the run. `RootMarket` states the
  correspondence once (`MarketData::source`) and every reader goes through `MarketView::table_column`.

**Why.**
- Kenneth French rebuilds his library about once a month, one to two months behind. Read on its own
  day, a factor return gives a decision of $s$ data no one had on $s$, and a run had to stop at the
  last factor date (issue #68).
- A static classification has to be today's, a look-ahead for a decision of 2015, or that of one date,
  wrong after it: GICS split real estate from financials in 2016 and created communication services in
  2018 (issue #69).

**Set aside.**
- *A `publication_lag` in days per factor*: one number does not describe a monthly publication (the lag
  runs from one to two months within a batch), and `data-ingest` stores the date of each vintage. A
  caller who only knows a lag writes `available_from = dates + lag`.
- *Keeping the window at $s$ and dropping its unpublished end*: the regression would have fewer days
  than the script says, and a number of days that changes through the month.
- *Groups as events* (asset, date, group), as fundamentals are given: smaller, but the caller already
  builds dates × assets tables for the universes, and a table has no rule to state for the days before
  the first event.

---

## ADR-021 — A delisting is a dated event with its kind; the engine applies Shumway's rule

**Status.** Accepted (B17, issue #9), decided by the maintainer on 2026-12-21.

**Context.** An asset that stops trading kept its last price for ever, flagged `SeriesEnds` in the
quality report. Shumway (1997) shows that the delisting returns missing from CRSP average about
−30 % for delistings for performance (table V), and recommends replacing the missing ones with −0.3
(section IV); Jensen, Kelly and Pedersen (2023, section C) apply the same rule. `data-ingest` now
knows why each S&P 500 member stopped trading (`prices.sp500_delistings`, the reason of its Form 25
under Rule 12d2-2), but no free source gives what a holder received.

**Decision.**
- The calls that take `dividends` also take `delistings`: (asset indices, dates, kinds). Its date
  is the first day the asset no longer trades. Its kind is `performance`, `merger` or `other`.
- On that day, before any execution, a position still held is closed in cash at the last close
  times one plus the delisting return. The return is −30 % for `performance` and zero for the
  others (the last price, for want of the deal's terms). The journal records it with status
  `delisted`, and the conventions print the rule.
- A quote on or after the delisting day is a quality error: the date is not the last trading day.
  A delisted future is an error, since a future expires.
- The mapping from a Form 25 to a kind belongs to the caller, `quant-modeling`. The exchange's
  removal (12d2-2(b)) is `performance`; a substitution or an extinguishment (12d2-2(a)(3), (a)(4))
  is `merger`; anything else is `other`.

**Set aside.**
- *A return given by the caller*: the rule would then live outside the engine, unprinted, and
  differ from one caller to the next.
- *Shumway and Warther's (1999) −55 % for Nasdaq*: the maintainer did not adopt it. Our universe
  is the S&P 500, mostly NYSE.
- *The offer price of a merger*: no source gives it.

---

## ADR-023 — In the simulated world, hedging options trade at the world's price and are held to the hedged expiry

**Status.** Proposed (issue #15). `docs/contract.md` changes, by additions only.

**Context.** The hedging backtest of B6 hedges with the underlying only, which leaves the risk of
volatility (companion, section 11.5). Section 11.3 asks for one or two liquid options in the hedge,
for the vega and the gamma.

**Decision.**
- The caller declares one option per Greek to bring to zero next to the delta: gamma, vega, or both
  (Hull, 11th edition, sections 19.6 and 19.8). Strike, maturity and type have no default.
- **Prices are the world's, quantities are the hedger's.** A hedging option trades at the price of
  the simulated world, plus a cost proportional to that price. Its quantity comes from the Greeks of
  the hedger's model (`hedge`), as the delta does today. The error of the model stays in the hedge
  and never invents a gain. A Black-Scholes hedger uses the implied volatility of each option on the
  date: its vega is neutral only if they all move by the same amount (Hull, section 19.8), which a
  Heston world does not do.
- **Minimum-variance delta: the coefficients are those of the hedged option's type.** Hull and White
  (2017, section 5, p. 4) fit one set to all strikes and maturities, separately for puts and calls.
  A hedging option of the same type uses them as they are. One of the other type is corrected at the
  delta of its counterpart, the option of the same strike and maturity and of the hedged type: its
  own delta plus or minus `e^(-q tau)`. By put-call parity the two have the same vega and the same
  correction in any model. This last step is our derivation, not Hull and White's.
- **No roll.** A hedging option must not expire before the hedged one. It is rebalanced on the same
  dates, sold back at the world's price at the last one, or settled in cash if it expires on it.
- **A hedge that cannot be built is not built in silence.** The caller gives the largest quantity of
  a hedging option it accepts per option hedged, without default. When the Greeks to use have
  vanished, when the two options are collinear, or beyond that quantity: an error at inception;
  later, the quantities of the day before are kept, the delta of the whole book is still brought to
  zero, and the date is counted (`singular_steps`, `limited_steps`, `kept_fraction`). The Greeks
  reported as left in the book include those dates.
- A run without hedging options is unchanged, to the bit. `explanation` stays that of the hedged
  option; the same five terms for the hedging options are in `option_hedge`.

**Set aside.**
- *Rolling a short option into the next one*: it needs a rule for the strike and the maturity of the
  next option and adds the cost of the roll to the comparison. An option that outlives the hedged one
  answers the question of section 11.3 without it.
- *Capping the quantity at the limit*: the position would be neither the hedge that was asked nor a
  trade avoided, and it would pay the cost of trading at the very dates when the ratio jumps.
- *Closing the hedging options on such a date*: it pays the spread for a hedge that may come back at
  the next date.
- *Pricing the hedging options with the hedger's model*: when that model is wrong, trading at its
  prices creates a P&L that no market would pay.
- *Refusing a hedging option of the other type with the minimum-variance delta*: safe, but it forbids
  the put that a desk would use against a call, for a correction that parity gives exactly.
- *One set of coefficients per type, given by the caller*: closer to the article, and more to
  estimate. In a simulated world parity holds exactly and links the two sets, so a second one would
  bring only its own estimation error.
- *Least squares over many options*: no longer a hedge that a formula of the literature defines.
