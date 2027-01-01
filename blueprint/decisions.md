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
cette décision (done since: ADR-015 for the equalities, ADR-027 for the inequalities). La covariance doit être définie positive : celle de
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
package needs them (they are in ADR-027 since B21).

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
    so a cap below that stops the run, and a cap of 1/n (to 0.1 %) gives equal risk contributions,
    fully invested when the action is to redistribute (issue #120);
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
- **an asset that left the universe** since the last estimation: a trigger that would trade it sells
  it, whole, since the engine refuses any positive target outside the universe. Its weight goes to
  cash until the next estimation, even if it is a member again before. An asset that no rule moves,
  or moves by less than `min_trade`, is kept, and receives nothing of what a partial rebalancing
  takes from the others (issue #110). The sale can leave fewer positions than the risk-contribution
  cap needs: the run then stops, as above. Like any order, a sale that finds no quote is not sent
  again before a rule or the calendar asks for it. Keeping it until the next estimation in every case was set aside: the caps
  would not act on it, and an action `reestimate` already sells it;
- **a cooldown** in trading days after a rebalancing, during which the triggers are not checked;
  and the triggers are never checked while a decision waits for its execution (`BookView::pending`):
  the book does not show it yet. A decision waits even when it is due after the last day of the
  data: with days of extra lag, the replay cut on a day must see the order decided the day before
  (issue #90).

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

## ADR-022 — A state is a fold over the past data, hidden in a named operator

**Status.** Accepted, all ten choices as recommended, by the maintainer on 2026-12-23 (issue #61). Nothing is implemented here: `pairs_distance`
is written in draft PR #93, stacked on this one. References to the code are at commit `b119018`.

**In one paragraph.** Pairs trading and residual arbitrage hold a position opened at one threshold
until another threshold is reached: it depends on the days before, which a script cannot say today.
The proposal computes that side from the past data alone, inside a named operator, `pairs_distance`
then `stat_arb_residual`. The user writes no state variable, nothing is stored or passed between
calls, and the decision of one date stays the one of the backtest.

**What the maintainer decides.** The rest of the text takes the option in the third column, which is
also the one recommended.

| | Question | Taken here | Otherwise | Why |
|---|---|---|---|---|
| 1 | A general `latch(x, open, close)` in the language | Not now: two named operators | Expose it too; the core function is the same | No third strategy needs it, and each user would write their own rule for a missing quote or a delisting |
| 2 | Base of the normalised prices while trading; the paper does not say (§2.1, p. 10) and its figure 1 (p. 43) fits both | A required parameter, `normalized=formation` or `trading` | Fix one of the two | It matters: 5,308 openings with the first, 4,663 with the second, on the same data. For the replication, `formation`: the only normalisation the paper describes |
| 3 | A leg leaves the universe | `outside=close`: the pair closes | Keep it until its own end, closer to the paper | The engine refuses any positive target outside the universe, even a smaller one (`engine/backtest.cpp:672`), so keeping it means changing the engine. One pair in 3,480 |
| 4 | An asset held by several pairs, when one of them changes side | `shared=reset`: each of its open legs goes back to its initial size | Each leg keeps its own size, which adds a memory of the book's value at each opening; or one pair per asset, which departs from the paper | Three trades in four are in that case, yet the total traded moves by −0.5 % only |
| 5 | A pair closed by an event (delisting, recall, universe) | Out until its set ends | May open again after the next crossing | Matters mostly after a recall. The paper only says the position closes (§3.9, p. 29). An asset recalled once may be recalled again, and reopening needs a rule no source gives |
| 6 | The spread jumps from beyond one threshold to beyond the other in one day | The position reverses that day | It closes, and opens on a later day | Both rules of the paper hold that day. 80 openings in 5,308 |
| 7 | The end of a trading period | `end=next_rebalancing`: closed on the first day of the next period | Count trading days (`trading=126d`): the exact day, but the number of live sets varies | The last trading day of a month is not known on the day. One day late, for the 54 % of openings still open at the end |
| 8 | The first sets, before `trading` of them are alive | `first=fixed_share`: each set has 1/`trading` of the capital from the start | The mean of the sets formed so far, as `overlapping` does and as averaging the paper's staggered strategies would | With the mean, each new set resizes every open leg. For a replication, leave out the first `trading` − 1 periods |
| 9 | The `buy_and_hold` comparison run | Omitted (`None`), with its reason in the conventions | An equal-weight portfolio bought on the first formation date | Today it keeps the first decision (`construction/allocation_strategy.cpp:77-95`): here the first pair to open, two legs of 1/120. It would compare nothing |
| 10 | Choices 3, 4, 7 and 8 depart from the paper | Named parameters without default (ADR-013), each with one accepted value today | Printed only, an exception to ADR-013 | If a second value comes later, the scripts written before keep their meaning and their fingerprint |

The numbers come from the rules below run on the closes of the S&P 500 members in `data-ingest`: 174
monthly sets from 2012 to 2026, 20 pairs, 6 months. They are counts, not a result on the strategy: only
52 of the 337 members removed since 2012 have closes there. For the same reason a single pair had a leg
leaving the index: the events of point 6 rest on synthetic tests only.

**Context.** *What the two papers do.* Pages are those of the versions read (see the references).

| | Gatev, Goetzmann & Rouwenhorst (2006) | Avellaneda & Lee (2010) |
|---|---|---|
| Observed each day | the difference between two prices normalised as total return indices (§2.1, p. 10) | the s-score of a stock: the distance of its cumulated residual from its mean, in equilibrium standard deviations (§4.1, eq. 15, p. 18) |
| Estimated on | a formation period of 12 months, then frozen for a trading period of 6 months, both "chosen arbitrarily" (§2, p. 10) | the last 60 days, every day (§3, p. 17; §5, p. 21) |
| Selection | stocks traded every day of the formation period; for each, the partner with the smallest sum of squared deviations; the 5 or 20 closest pairs (§2.1 and §2.2, p. 10-11) | every stock whose residual reverts fast enough, $\kappa > 252/30$ (§4, p. 18; appendix, p. 45) |
| Opens | beyond two standard deviations of the formation period (§2.2, p. 11-12): one dollar long in the lower price, one dollar short in the higher | $s < -1.25$ buys, $s > 1.25$ sells short (§4.1, eq. 16, p. 18; cutoffs p. 19) |
| Closes | at the next crossing of the prices, or at the end of the trading period (§2.2, p. 12) | a long when $s > -0.50$, a short when $s < 0.75$ (eq. 16), either when $\kappa$ is too slow (§5, p. 21) |
| Between the two | no trade: each leg grows with its own return (§2.3, eq. 2-3, p. 13) | no trade, "bang-bang" (§5, p. 22) |
| Broken position | a delisted stock closes the pair, at its delisting return or last price (§2.2, p. 12); a recalled short closes the pair (§3.9, p. 29) | not discussed |
| Overlap | a new set of pairs every month, six live at once (§2.3, p. 13-14) | none |

Both are the same object, a **latch**: a side in $\{-1, 0, +1\}$ that opens at one threshold and closes
at another.

*What the engine remembers today.* The memory is in the strategy, never in the script: the last target
and the volatilities of the bands and caps, the last rebalancing of the cooldown, the shadow portfolio
of `risk_managed`, the portfolios of `overlapping` (`construction/allocation_strategy.hpp:279-293`).
`buy_hold_band` remembers nothing and reads the side from the book (`allocation_strategy.cpp:365-370`).
A selection "holds no state" (`allocation_strategy.hpp:102-105`). `decide_at` rebuilds all of it by
replaying the run from its first day (`allocation_strategy.cpp:1300`, ADR-018).

**Decision.**

1. **The side of a pair is a fold over the past data.** For a pair formed on day $f$ it is a function
   of the rows from the start of its formation period to the day, never of the book or of the fills.
   It is read through `MarketView`, which throws on a later row. It is 0 on $f$. On each day after:
   - it is +1 or −1 if that side opens that day;
   - else 0, if the side of the day before closes that day;
   - else the side of the day before.

   Let $d$ be the index of A minus the index of B, and $c$ the value of `open_at`. Side +1 (long A,
   short B) opens when $d < -c\sigma$ and closes when $d \ge 0$. Side −1 opens when $d > c\sigma$ and
   closes when $d \le 0$. A side opens only if its short leg can be borrowed that day. A difference under
   $10^{-12}$ counts as zero: an index is a product of daily returns, rounded twice a day, so two prices
   back where their indices start can differ by $10^{-16}$, and a pair whose prices meet must close.
   On one day, the rules apply in this order: the end of the set, then the events of point 6, then the
   step. An open pair whose short leg cannot be borrowed on the day it crosses is closed by the event,
   and stays out.
   The step is one function, shared with eq. 16. The strategy may keep the pairs and their sides from
   one day to the next, because recomputing every set each day is slow: a cache, that a test holds to
   the fold.
2. **The indices and σ.** An index is the total return since its base. The base is the close of the
   last trading day on or before $f$ minus `formation` (the calendar rule of `momentum`) or, with
   `normalized=trading`, the close of $f$ itself: both indices are 1 there, and the first comparison is
   the day after. σ always comes from the formation period: the sample standard deviation (n − 1) of
   $d$ over the days after the base, whose own difference is zero by construction. It needs two daily
   returns: a shorter formation period (`formation=1m` on monthly rows) stops the run, even with
   `on_undefined hold`: the parameter is wrong for these data, not the day.
   **A missing close is never filled in.** That day there is no comparison and the side stays. The next
   quoted close takes the whole return since the last quoted one, with the splits and dividends of the
   gap: $(Q_t P_t + \sum_k Q_k D_k) / P_s$, where $s$ is the last quoted day, $k$ runs over the days
   after $s$ up to $t$, and $Q_k$ is the product of the split ratios from $s$ to $k$. It is what the
   holder of a share gets, and the daily return of the engine when there is no gap.
3. **The calendar forms the pairs.** On a rebalancing day $f$, the eligible assets are in the universe
   and quoted on every day of the formation period, its base included. Each is matched with the one at
   the smallest sum of squared deviations, and the `pairs` closest distinct pairs are kept: (A, B) and
   (B, A) are one pair, equalities go to the first columns, an asset may be in several pairs. A pair
   with σ under $10^{-12}$ (the same series twice, up to rounding) is skipped and the next pair of the
   ranking takes its place; its two assets are not matched again with their second nearest. Fewer pairs
   than asked is a day without a portfolio: with `on_undefined hold` this set is empty and the others go
   on; with `cash` every set ends that day and every asset gets a zero target. That last rule belongs to
   the strategy: the fold of one set does not read the formations of the others.
   A set formed on a rebalancing day ends on the `trading`-th one after it, so `trading` sets are alive
   at once. A run starts with no pair: the sets a longer run would have formed before are not traded.
   `every(n)` must give its `anchor`: without one it counts from the first date of the data
   (`construction/rebalance_policy.cpp:281`), and two runs whose data start one day apart would form
   different pairs.
4. **The sides are read after every close, whatever orders are waiting.** The triggers of ADR-018 are
   not checked while a decision waits (`allocation_strategy.cpp:395`), because they compare the book
   with a target. Here the side of today is compared with that of yesterday. With `lag=1d`, a crossing
   the day after an opening must send the closing, although the book does not hold the pair yet.
5. **Sizes: the committed capital of the paper** (§2.3, p. 13). A leg opens at 1 / (`pairs` ×
   `trading`) of the value; what is not open stays in cash. On a day when a pair changes
   side, each of its two assets gets one target: the sum of its open legs over all the pairs, at their
   initial size. Every other asset is `NaN`, untouched, so its legs grow with their returns as in the
   paper. The paper's *fully invested* return divides by the number of pairs that will open during the
   period, unknown on the day: it is refused as a size.
6. **Events.** All are read from the data up to the day.

   | Event | Rule |
   |---|---|
   | A leg is delisted | The engine pays the delisting return (`engine/backtest.cpp:357-378`). The pair, open or flat, is out until its set ends (choice 5): its side is 0. |
   | A leg leaves the universe | Same rule (choice 3). |
   | The short leg of an open pair cannot be borrowed (`borrow_fee` is `NaN`) | The engine buys the short back (`backtest.cpp:222-246`). Same rule. |
   | A reversal whose new short leg cannot be borrowed | The old side closes, the new one does not open. The pair stays in its set. |
   | An order is not filled in full: no quote (`backtest.cpp:731`, `:752`), no cost estimate (`:858`, `:907`), not enough cash (`:955`), reduced for its margin | The engine drops the rest of the order. The strategy sends the target of that asset again, at the first close with a quote where no order waits for it. Without this, a dropped closing would leave a position no rule closes. |

   `MarketView` gains two readings, delisted and can be borrowed, that stop at its day like the others.
   `BookView` gains the assets whose last order was not filled in full and that have no order waiting:
   the engine knows it, the strategy remembers nothing, and the replay finds it again. An order cut
   because the asset cannot be borrowed is not in the list (the pair closes), nor one rounded by
   `whole_shares` (it is filled), nor one on a contract that has expired (no later day would fill it).
   "No order waiting" is counted per asset, from the day each order is due; `BookView::pending` counts
   the decisions of the whole book. Both hold the orders due after the last day of the data
   (issue #90): the replay cut on a day sees the order the full run sees.
7. **In the language**, a pair is a portfolio:

   ```
   strategy "Pairs, Gatev, Goetzmann and Rouwenhorst"
   universe sp500_members
   schedule rebalance monthly, execute next_close
   portfolio pairs_distance(formation=12m, trading=6, pairs=20, open_at=2, normalized=formation,
                            end=next_rebalancing, first=fixed_share, outside=close, shared=reset)
   ```

   `execute next_close` is the paper's one-day waiting, `same_close` its other variant (§3.1, p. 14-15).
   No parameter has a default, and the text of each quotes the paper or says that it departs from it.
   The canonical form holds the call and never a state; the language version and the fingerprints of
   existing scripts do not change. The read-back and the conventions of the run print the paper, every
   parameter, and the two rules on which the paper is silent (choices 5 and 6). The warm-up is
   `formation`; the memory is `formation` plus `trading`, known before the run. The checker refuses,
   with its position: every overlay, `drift`, `cooldown`, `min_trade` (they could block a closing),
   `rebalance none` and `every(n)` without `anchor`. A run over futures products is refused for now, at
   its first decision: a script does not say what its assets are, so the checker cannot know.
8. **The results print the state and no call accepts one.** A table `pairs`, one row per pair: formation
   date, the two assets, distance, σ. In it a table `openings`, one row per position: its pair, its side,
   its two decision dates and the cause of its end. `decide_strategy` gives the pairs alive on `as_of`,
   with their side, the date of their opening and $d / \sigma$; a pair closed by an event is no longer
   alive. `reasons` gains the causes `pair_opened`, `pair_closed`, `pair_ended`, `pair_broken` and
   `resent`, and a key `other`, the second asset. `observed` is $d / \sigma$ and `limit` $-c$ when side
   +1 opens, $+c$ when side −1 opens, 0 for a crossing; both are `NaN` for the other causes. A reversal is two
   reasons, `pair_closed` then `pair_opened`; a day sold by `cash` is `undefined`, then one `pair_ended`
   per open pair. `eligible` is the number of assets that could be matched, 0 on a day that forms no pair.
   The equal-weight comparison holds the assets eligible for formation, from the first formation date
   on. It is a strategy of its own, since `equal_weight` counts its window in days: a formation day
   without any eligible asset holds nothing until the next one.
9. **`stat_arb_residual` has no set.** Its side starts flat on the first day the run can decide and
   forgets that start on the first day the s-score is outside $[-1.25, -0.50]$ and $[0.75, 1.25]$:
   everywhere else eq. 16 gives the side whatever the side before (derived here). There is no bound on
   the wait: on 1,200 simulated residuals it was at most 5 days in 95 % of the paths, and the longest
   seen, in 4,500 others, was 18 days. The events of point 6 apply, but the stock may open again when it
   can be held and borrowed again. Its factor model, its hedging leg and its parameters are specified
   with its own lot.

**Why.**
- Point-in-time still comes from `MarketView` alone (ADR-012), and the no-future test extends to the
  state without a new mechanism.
- The side of a pair can be computed for any date without running a backtest, and does not depend on
  when the run started: the complaint ADR-018 made about calendars counted in rows.
- The book cannot give it: in the sample every set had an asset in several pairs, 55 to 58 % of the
  positions carried several legs, and 5 % netted to zero while their pairs were open.

**Set aside**, as definitions of the state.
- *Carried by the strategy and defined by the replay only.* The simplest code, and `decide_at` is exact.
  But the state has no definition outside a run: it is tested through whole backtests only, and may
  depend on the first date of the data.
- *Read from the book*, as `buy_hold_band` does. No memory. But the book nets the pairs, a dropped
  order looks like a closed pair, and σ and $f$ are not in it.
- *Serialised, or passed in by the caller.* The fastest live decision. ADR-018 set it aside: two code
  paths, and a stored state that drifts from the code. `quant-trading` would have to version and audit
  it.
- *State variables or a recurrence in the language.* Covers any strategy. But the lookback is no longer
  known before the run (ADR-012), and the read-back can only paraphrase the code.

**What the consumers see.** Accepting this ADR accepts these changes to §5 of `docs/contract.md`. No
signature changes and no existing result moves.
- One more portfolio in `strategy_grammar()` and `validate_strategy()`, whose `read_back` gives the text;
  `describe_strategy()` gives it with `allow_short=True` (issue #91). For these
  scripts only, the additions of point 8 in `run_strategy()` and `decide_strategy()`, and `buy_and_hold`
  at `None`, which `strategy_report` already reads as not given. The run needs `allow_short` and a
  borrow cost.
- `quant-modeling` runs its page with `ALLOW_SHORT = False` (`api/app/backtest/script.py`), so it refuses
  these scripts until that changes; its response also requires a `buy_and_hold`. Its assistant reads the
  catalogue from the wheel and needs an example.
- `quant-trading` changes nothing to read the decision: it asks for one every session and reads
  `rebalances: False` as nothing to do. A decision may now come on any day. An order the broker rejects
  is not seen by the replayed book, as today. Its loader only reads futures.

**Cost accepted.** A leg can stay alone while the order of the other one is not filled, or when
`whole_shares` rounds it to nothing. `decide_at` still costs a full backtest.

**Acceptance**, on synthetic data. σ is computed in the test from the formation rows.
1. *The step alone.* For each side before and $d / \sigma$ in {−2.1, −2, −1, 0, 1, 2, 2.1}, with
   `open_at=2`: nothing opens at exactly ±2, both sides close at 0. The same table for eq. 16, at each
   threshold and on both sides of it, its signal being written in the test: the step is shared, the
   residuals are the second lot. Two prices in cents that come back where the indices start close the
   pair that day, with both values of `normalized`.
2. *A planted spread.* Trading rows at $d / \sigma$ = 1.9, 2.1, 1.0, 0.1, −0.1, −1.9, −2.1, 2.5, 1.0 give
   the sides 0, −1, −1, −1, 0, 0, +1, −1, −1, then 0 on the day the set ends.
3. *The base.* On $f$, $d = 1.5\,\sigma$; the next day it is $2.5\,\sigma$. With `normalized=formation` the
   side is −1, with `trading` it is 0. With `trading`, a jump of $2.5\,\sigma$
   on the day after $f$ opens the pair: that day's return is not lost.
4. *The pairs.* On 12 random assets, one the noisy copy of another, the pairs, their order and σ equal a
   direct computation in the test. An asset with one missing quote in the formation period is in no
   pair. Two identical columns are not a pair, and the next closest takes the place.
5. *A gap.* B stays at 100, σ = 0.02, and A closes at 100, 101, 105, 105, none, 99, 99, 100, 101, 100,
   99, 97, 95.5, 95 after a base of 100. The sides are 0, 0, −1, −1, −1, 0, 0, 0, 0, 0, 0, 0, +1, +1. They
   are the same when A splits two for one on the missing day, its later closes halved, and when it pays
   a dividend of 1 on that day and its later closes are 1 lower.
6. *The cache is the fold*, on every day of a run with several live sets, whatever the first day of the
   data.
7. *No future.* For every $t$, the pairs and sides are the same on the full data, on the data cut at
   $t$, and with every table scrambled after $t$: closes, splits, dividends, delistings, universe, borrow
   fees.
8. *`decide_strategy` is the backtest on every day*, bit for bit: `rebalances`, weights, `reasons`, `held`
   and `pairs`, with `lag=0d` and `lag=1d`. The market contains an opening, a crossing, a reversal, the
   end of a set, a delisting, a recall, an exit from the universe and an order not filled; the test first
   asserts that each cause appears in the run.
9. *Memory is bounded.* On a market where every order is filled, two runs whose books open 50 days apart
   have the same pairs and sides from the close of the `trading`-th rebalancing after the later opening,
   and emit the same weights bit for bit on every day after it, for `trading` more rebalancings.
10. *Sizes.* Each target is the sum of the sides of the live pairs of the asset, recomputed by the test,
    over `pairs` × `trading`, from the first set on. Between two orders its number of shares does not
    move, splits aside.
11. *The profit of one pair*, without cost, interest or dividend, `execute same_close`: the change in
    value is the leg times the difference of the two returns (§2.3, eq. 2-3).
12. *Waiting.* When every order is filled, `same_close`, `next_close` and `next_close` with `lag=1d`
    decide on the same days with the same weights, and execute 0, 1 and 2 days later. With `lag=1d`, a
    crossing the day after an opening ends flat.
13. *Each event of point 6*: the pair closes that day, the other leg is sold at the next execution, and
    nothing opens before the next set although the spread stays beyond the threshold. After the refused
    reversal the pair is flat, and opens once the leg can be borrowed. A recall on the day of a crossing
    is `pair_broken`; on the day the set ends, `pair_ended`; a threshold passed on that day opens nothing.
14. *Orders not filled.* One opening and one closing dropped for want of a quote, then for want of a cost
    (`costs impact` and a missing volume), and a purchase cut for lack of cash, when a reversal cannot
    sell its other leg because it has no quote: the book reaches the target. With `lag=1d` one `resent`
    order is sent, not one a day until it executes. A leg that `whole_shares` rounds to zero is not sent
    again.
15. *Too few pairs.* `fail` stops the run; `hold` leaves that set empty and the others unchanged; `cash`
    sells everything, and the next formation starts again. A formation period of one return stops the run
    under the three.
16. *The language.* Each missing parameter and each refusal of point 7 is a located error. The
    fingerprints of the corpus do not change. The read-back and the conventions contain every line that
    point 7 lists.
17. *The whole call.* `run_strategy` runs with its comparisons (a `buy_hold_band` script fails there today,
    issue #88): `buy_and_hold` is `None` with its reason, `strategy_report` accepts the result,
    `equal_weight` holds $1/n$ of each eligible asset and nothing before the first formation date, `gross`
    has the sides of the strategy. 1 and 8 runs in parallel on one configuration agree.
18. *The residuals* (second lot). A planted Ornstein-Uhlenbeck residual gives the sides of eq. 16 applied
    by hand to its s-score. $\kappa \le 252 / 30$ closes and prevents an opening. Two runs with different
    starts agree from the first day the s-score is outside both intervals of point 9.

**References.** Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006), "Pairs Trading: Performance
of a Relative-Value Arbitrage Rule", *Review of Financial Studies* 19(3), 797-827, read in the version
of February 2006 (Yale ICF working paper 08-03; the knowledge base holds the NBER version of 1999, whose
sections differ and which has no rule for a delisting). Avellaneda, M. and Lee, J.-H. (2010),
"Statistical arbitrage in the US equities market", *Quantitative Finance* 10(7), 761-782, read in the
authors' copy of June 2009.

---

## ADR-023 — In the simulated world, hedging options trade at the world's price and are held to the hedged expiry

**Status.** Accepted by the maintainer on 2026-12-23 (issue #15). `docs/contract.md` changes, by additions only.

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

---

## ADR-024 — The minimum-variance coefficients carry the type of option they were estimated on

**Status.** Accepted by the maintainer on 2026-12-26 (issue #98). `docs/contract.md` changes, and a
call that was accepted is now refused.

**Context.** Hull and White (2017, section 5) estimate the coefficients of the minimum-variance delta
separately for puts and calls. `fit_minimum_variance_delta` returned `a`, `b` and `c` only, so
coefficients estimated on calls, its default, were accepted to hedge a put. The delta of a put is
about one below that of the call: the quadratic was read at the wrong point, without a word.

**Decision.**
- The coefficients hold their type, `is_call`, in C++ (`MinimumVarianceCoefficients`) and in the dict
  returned to Python.
- `hedging_backtest(hedge="minimum_variance")` refuses coefficients of the other type, and
  coefficients without a type. A dict written by hand has to name it.
- The other hedges do not read `coefficients`, and do not check them.

**Set aside.**
- *Accepting a dict without the type*: no existing call breaks, but the error stays silent for the
  very callers who drop the key.
- *Converting the coefficients to the other type*: by put-call parity the correction of a put is the
  one of the call read at the delta of that call, as ADR-023 does for a hedging option. A caller who
  passes the wrong type has more likely made a mistake than asked for that.

---

## ADR-025 — An equity factor risk model: exposures are given, estimation noise is taken off, and the bias statistic judges it

**Status.** Proposed on 2026-12-27; the maintainer waits for the trial on real data before accepting
it. `docs/contract.md` changes: new functions, whose arguments have no default, so an argument added later
(the volatility regime) breaks their callers. There is none yet.

**Context.** Without a risk model, the profit of a strategy cannot be told apart from a bet on the
market, a sector or a style before it is realised: `factor_regression` only says it afterwards. The
covariances of `construction/covariance.hpp` have no factor to name either. "USE4" below is Menchero,
Orr and Wang, *The Barra US Equity Model (USE4), Methodology Notes*, MSCI, August 2011.

**Decision.**
1. **A fundamental model.** $V = X F X^\top + \mathrm{diag}(\delta^2)$, where the exposures $X$ (market,
   industries, styles) are known and the factor returns come from one regression across assets per
   period, weighted by the square root of the market value, the industry returns summing to zero by
   market value (USE4, section 3.1, p. 13).
2. **The caller gives the characteristics, the engine standardises them** (USE4, section 2.3, p. 9). A
   row is what is known at its close and explains the returns of the next row. A missing value takes
   the asset out of that cross-section; nothing is filled in.
3. **Exponential weights and Newey-West lags**, with every half-life, lag and lookback given by the
   caller: the wheel has no default for them.
4. **The noise of the estimation is taken off.** This departs from USE4. A factor return is estimated
   by a portfolio, so its variance holds specific risk that $\mathrm{diag}(\delta^2)$ counts a second time;
   and a residual varies less than the specific return, because the factors absorbed a part of it. Both
   are linear in the true $\delta^2$, which is solved for (Hartley, Rao and Kiefer 1969), without ever
   letting a variance fall below zero. The noise taken off $F$ is read with the half-life and the lags of
   the factor volatilities, since it is the noise $F$ holds. An eigenvalue of $F$ that falls below zero is
   set to zero and counted in the result.
   Volatilities and correlations read with different half-lives break the constraint on the industries:
   the mean of the industries then goes to the market, which changes the risk of no asset. Leaving the
   largest industry out and deducing it from the others was tried, and lost a part of its shocks.
5. **The eigenfactor adjustment is an option, left out with `eigenfactor_simulations=0`** (USE4,
   appendix B, p. 40-42, without the scaling of eq. B8). The tables say why.
   **So is the volatility regime adjustment** (USE4, sections 4.3 and 5.3, p. 25 and 32), left out with
   `regime_lookback=0`: one multiplier for the factor volatilities and one for the specific ones, read
   from how large the last returns were against their forecasts, one period at a time and so without the
   Newey-West lags. An asset that weighed half of its regression or more is left out of the specific one.
   It is measured below.
6. **The judge is the bias statistic** (USE4, appendix A, p. 36), with an interval that holds for fat
   tails and serial dependence, on portfolios given by the caller **and** on portfolios optimized with
   the model itself, where its errors show first.
7. **An asset that weighs too much in its industry is refused** (a mean regression leverage of one half
   or more), with a message that asks to merge the industry: the data do not separate its own risk from
   that of the industry. An industry needs three assets at least, more when one of them is large.
8. **An asset without a usable specific variance of its own takes that of the assets that look like it**
   (USE4, eq. 5.3 and 5.4, p. 29) and is marked `structural`: too short a history, or a residual that the
   noise of the factor returns explains alone.
9. **Fewer than 30 forecasts give no bias statistic.** Its interval is asymptotic. With exact Gaussian
   forecasts, the 95 % interval holds 1 in 89.2 % of samples of 30 forecasts, 91.9 % at 60, 93.3 % at
   125, 94.4 % at 250 and 94.0 % at 1,000 (5,000 samples each, same script).
10. **The report shows the risk of the book, and does not compute it.** `strategy_factor_risk` runs the
   model on the holdings of a run, date after date, and `strategy_report(factor_risk=...)` lays its result
   out: the volatility before the fact, the shares of the market, the industries, the styles and the
   specific risk, and the bias statistic of these very forecasts. The report takes no market table, as
   for the capacity curve (B16). The shares are contributions to the volatility, so they sum to one and a
   hedge is negative. A date whose book holds an asset without a model is left out and counted. A
   holding without a next return, such as a delisting whose return is not given, keeps its forecast but
   leaves the bias statistic, which is then too kind: the report says how many.

**What it gives**, on simulated markets of 11 industries and 5 styles, Gaussian, whose risk is known.
Written by `python scripts/factor_risk_bias_table.py --threads 4` (seeds in the script): lookback of 500
periods, half-lives of 126 for the volatilities and 252 for the correlations.

*Forecast against the true covariance*: the square root of the mean of true over forecast variance, which
is the bias statistic of an endless sample. Mean over 100 independent markets, standard error in
brackets. Above 1, the risk is under-forecast. "No correction" takes the estimated factor returns and the
residuals as they come. First with 200 assets:

| portfolio | no correction | model | model + eigenfactor adjustment |
|---|---|---|---|
| market | 0.995 (0.004) | 1.001 (0.004) | 1.031 (0.005) |
| 30 assets, long | 0.994 (0.004) | 1.001 (0.004) | 1.028 (0.004) |
| 30 assets against the market | 1.003 (0.002) | 1.002 (0.001) | 0.999 (0.001) |
| one industry | 0.875 (0.004) | 0.996 (0.004) | 0.989 (0.004) |
| one style | 0.920 (0.005) | 1.005 (0.004) | 0.977 (0.004) |
| minimum variance | 1.008 (0.004) | 1.040 (0.005) | 1.055 (0.005) |
| optimized, random alpha | 1.003 (0.001) | 1.011 (0.001) | 1.010 (0.001) |
| optimized, factor alpha | 0.903 (0.004) | 1.060 (0.004) | 1.019 (0.004) |

Then with 500 assets:

| portfolio | no correction | model | model + eigenfactor adjustment |
|---|---|---|---|
| market | 0.996 (0.004) | 0.999 (0.004) | 1.027 (0.004) |
| 30 assets, long | 0.996 (0.003) | 0.999 (0.003) | 1.024 (0.004) |
| 30 assets against the market | 1.000 (0.001) | 1.001 (0.001) | 0.998 (0.001) |
| one industry | 0.921 (0.004) | 0.999 (0.004) | 0.989 (0.004) |
| one style | 0.960 (0.004) | 1.004 (0.004) | 0.976 (0.004) |
| minimum variance | 1.021 (0.004) | 1.039 (0.004) | 1.056 (0.004) |
| optimized, random alpha | 0.997 (0.001) | 1.007 (0.000) | 1.007 (0.000) |
| optimized, factor alpha | 0.958 (0.004) | 1.049 (0.004) | 1.012 (0.004) |

*Bias statistic* on the returns that follow, 200 assets, 1,000 forecasts of one period, 95 % interval.
In the last column the volatility of the whole market moves (its logarithm has a standard deviation of
0.4 and a half-life of 60 periods):

| portfolio | market A | market B | volatility that moves |
|---|---|---|---|
| market | 1.012 [0.967, 1.056] | 1.009 [0.965, 1.052] | 1.095 [0.995, 1.196] |
| 30 assets, long | 1.015 [0.972, 1.059] | 1.012 [0.969, 1.056] | 1.092 [0.996, 1.187] |
| 30 assets against the market | 0.967 [0.923, 1.010] | 1.010 [0.966, 1.053] | 1.069 [0.988, 1.150] |
| one industry | 0.999 [0.958, 1.041] | 1.005 [0.959, 1.052] | 1.083 [1.000, 1.166] |
| one style | 1.003 [0.959, 1.048] | 1.003 [0.956, 1.050] | 1.080 [0.997, 1.164] |
| minimum variance | 1.064 [1.018, 1.111] | 1.067 [1.020, 1.114] | 1.172 [1.060, 1.283] |
| optimized, random alpha | 1.027 [0.982, 1.071] | 1.023 [0.976, 1.070] | 1.087 [0.990, 1.184] |
| optimized, factor alpha | 1.053 [1.009, 1.097] | 1.049 [1.002, 1.096] | 1.184 [1.087, 1.280] |

- For portfolios that are not optimized, the model is within 0.5 % of the true volatility. Without the
  corrections, the volatility of an industry portfolio is over-forecast by about 14 % with 200 assets
  and 9 % with 500, that of a style portfolio by 9 % and 4 %.
- **Optimized portfolios stay under-forecast**, by 4 % for the minimum variance one and by 5 to 6 % for an
  alpha made of factors. **The version without corrections is closer to 1 for the minimum variance
  portfolio (1.008 and 1.021) and for the random alpha (1.003 and 0.997), at both sizes, and for the
  factor alpha with 500 assets (0.958)**: there its double count offsets the error of the optimizer. The
  corrections are kept because that offset is an accident of the number of assets, and because the
  industry and style volatilities they repair are the ones a user reads.
- The eigenfactor adjustment brings the factor alpha from 1.060 to 1.019 and from 1.049 to 1.012, and
  takes the market portfolio from 1.00 to 1.03: it is for portfolios optimized on factors, not for all.
- **When the volatility moves**, that market shows a risk under-forecast by 7 to 18 %, with intervals of 8
  to 11 % on each side: the model follows with the delay of its half-life.
- *Volatility that moves, over ten markets.* The column above is a single market. The next table compares
  the forecast with the volatility the market really has the day after (100 dates per market, one every
  10 periods, 200 assets). First the bias, with its standard error over the markets; then the typical
  error of a forecast, the root mean square of the logarithm of true over forecast volatility. The regime
  is read over 252 periods; USE4S uses a half-life of 42 days (table 4.1, p. 19).

| portfolio | model | regime, half-life 42 | regime, half-life 21 |
|---|---|---|---|
| market | 0.992 (0.012); 34% | 1.007 (0.008); 26% | 1.005 (0.006); 21% |
| 30 assets, long | 0.990 (0.012); 34% | 1.006 (0.008); 26% | 1.004 (0.006); 21% |
| 30 assets against the market | 0.986 (0.012); 35% | 1.002 (0.009); 26% | 0.999 (0.007); 21% |
| one industry | 0.983 (0.013); 35% | 1.001 (0.014); 27% | 0.998 (0.012); 22% |
| one style | 0.998 (0.011); 34% | 1.014 (0.010); 26% | 1.011 (0.008); 21% |
| minimum variance | 1.061 (0.012); 33% | 1.074 (0.010); 26% | 1.072 (0.009); 21% |
| optimized, random alpha | 1.004 (0.012); 34% | 1.018 (0.008); 26% | 1.015 (0.006); 21% |
| optimized, factor alpha | 1.073 (0.016); 33% | 1.087 (0.016); 26% | 1.084 (0.015); 21% |

  When the volatility does not move:

| portfolio | model | regime, half-life 42 | regime, half-life 21 |
|---|---|---|---|
| market | 1.004 (0.005); 4% | 1.003 (0.005); 4% | 1.004 (0.004); 4% |
| 30 assets, long | 1.003 (0.005); 3% | 1.002 (0.005); 4% | 1.003 (0.005); 4% |
| 30 assets against the market | 0.997 (0.002); 1% | 0.994 (0.002); 2% | 0.994 (0.002); 2% |
| one industry | 1.007 (0.009); 5% | 1.005 (0.009); 5% | 1.005 (0.009); 5% |
| one style | 1.008 (0.006); 4% | 1.007 (0.006); 5% | 1.007 (0.006); 5% |
| minimum variance | 1.042 (0.006); 5% | 1.041 (0.006); 6% | 1.042 (0.006); 6% |
| optimized, random alpha | 1.009 (0.001); 1% | 1.006 (0.001); 1% | 1.006 (0.001); 1% |
| optimized, factor alpha | 1.056 (0.006); 7% | 1.055 (0.006); 7% | 1.055 (0.007); 7% |

- **The regime adjustment makes each forecast more exact, with no measurable change of the bias**: the typical error
  falls from 33-35 % to 26-27 % with a half-life of 42, and to 21-22 % with 21. When the volatility does not
  move it costs one point at most. Averaged over the ten markets, the model without it is not biased for
  the portfolios that are not optimized: its errors go both ways, too low when the volatility rises, too
  high when it falls. **This is the best case for it**: one level moves every volatility of the simulated
  market, which is what one multiplier per block can follow and what a single day of 200 returns shows,
  so the shorter half-life wins. It says nothing of a volatility that moves in one industry or style.
  Real data must choose the half-life.
- *A shock on one industry*, its volatility multiplied by 4 over the last 60 periods: for the largest
  industry less the market (200 assets, 100 markets), the forecast is 0.994 (0.001) of the volatility of
  that portfolio read with the same half-life, against 1.002 (0.002) without a shock. With a half-life of
  40 for the volatilities it is 0.970 (0.001) against 1.006 (0.003): the correlations, slower, still
  describe the time before the shock. The largest industry weighs 12 % of these markets on average; the loss
  is larger when one industry weighs more.

**Set aside.**
- *Time-series betas on published factors* (Fama-French): one regression per asset, whose betas are noisy
  and late. A characteristic is known on the day.
- *Statistical factors* (principal components): no exposure to give, and no name on the risk.
- *Bayesian shrinkage of the specific volatilities* (USE4, eq. 5.6 to 5.9, p. 30-31): it rests on
  volatilities that revert to the mean of their size group. The simulated market has no such reversion,
  so it cannot judge it.
- *Computing size, momentum or value here from prices*: the signals of `script/` exist, but a style is a
  choice of the model's user. The caller passes them until a lot connects the two.

**Limits.** Nothing was run on real data. The simulated market follows the structure of the model
(exposures known without error, no missing factor), so these figures show that the estimation is right,
not that the structure is. An asset with almost no risk of its own (a fifth of the usual or less) is
sometimes read as zero and then gets the specific volatility of its peers, which is far too high for it. One
classification into industries must hold over all the rows of a backtest. A backtest keeps every
regression in memory: 16 bytes per row, asset and factor, so about 0.7 GB for 5,000 days, 500 assets and
17 factors.

**References.** Hartley, H. O., Rao, J. N. K. and Kiefer, G. (1969), "Variance Estimation with One Unit per
Stratum", *Journal of the American Statistical Association* 64 (cited for the method, not read here; the
equation is derived in `risk_models/factor_risk.hpp`).

---

## ADR-026 — Residual arbitrage: one tradable hedge per sector, a beta fixed at the opening

**Status.** Accepted, all seven choices as taken here, by the maintainer on 2026-12-27 (issue #61). `docs/contract.md` changes, by additions only.

**Context.** ADR-022 decided how a position that opens at one threshold and closes at another is held:
a fold over the past data. It left to this lot the factor model of `stat_arb_residual`, its hedging leg
and its parameters. Avellaneda and Lee (2010) test two families of factors: the ETF of the sector of
each stock (sections 2.3 and 5) and the principal components of the correlation matrix (section 2.1 and 5).

**What the maintainer decides.**

| | Question | Taken here | Otherwise | Why |
|---|---|---|---|---|
| 1 | The factors | The ETF of the sector (**chosen by the maintainer**) | 15 principal components; the factor risk model of ADR-025 | The hedge is one order per position. A component is a portfolio of every stock; the model of ADR-025 gives returns nobody can trade directly, and set time-series betas aside |
| 2 | How the script names the hedges | Two tables of `groups` in the same codes: `sectors` for the stocks, `hedges` for the ETFs | A mapping from stock to ETF; a list of names in the script | A script does not know the columns of the data. Both tables may change over time |
| 3 | The hedge between opening and closing | `hedge=opening`: the beta of the opening day, and the ETF goes back to the initial sizes of its open positions when one of them opens or closes | The paper hedges the book every day | A daily hedge orders every ETF every day. The cost of this choice is a residual exposure to the sector, which grows as the legs drift |
| 4 | A model that no longer reverts fast enough | The position closes | Only refuse new positions, the other rule the paper gives (p. 21) | Its s-score has no meaning left to close it on |
| 5 | A missing close | Nothing that day, then no model until the window is full again, which closes the position | Regress on the days that remain | No source gives a rule for a window with holes |
| 6 | After an event (delisting, universe, recall, change of sector) | May open again from the next day | Out for a while, as a pair is until its set ends | A stock has no set. Already in ADR-022, point 9 |
| 7 | The number of positions | Not bounded; `size` is that of one position | A cap on the gross exposure | A cap needs a rule for which position to refuse, which the paper does not give. Without `allow_borrowing`, the engine scales purchases down to the cash |

**Decision.**

1. **The model of a stock, every day** (appendix, p. 44-45), on the total returns of the last `window` days,
   $R^S_n = \beta_0 + \beta R^I_n + \epsilon_n$, then $X_k = \sum_{j \le k} \epsilon_j$ and
   $X_{n+1} = a + b X_n + \zeta_{n+1}$. It gives
   $m = a / (1 - b)$, $\sigma_{eq} = \sqrt{\mathrm{Var}(\zeta) / (1 - b^2)}$ and $1/\kappa = -1 / \ln b$ in trading days.
   $\mathrm{Var}(\zeta)$ is the sample variance ($n - 1$) over the `window` − 1 steps. There is no model when
   $b \notin (0, 1)$, when the ETF does not move, or when the residual is zero up to rounding. The model is
   kept when $1/\kappa$ < `reversion`: 30 days in the paper, written $\kappa > 252/30$.
2. **The s-score** is $s = -m / \sigma_{eq}$, since the last $X$ is zero by construction. With `mean=centered`,
   $m$ is taken around its mean over the stocks whose model is kept that day (appendix, p. 46). The paper does
   not say over which stocks: a rejected model can have a mean as large as one likes, $b$ being close to 1.
3. **The sides** follow equation 16, with the step of ADR-022: a long opens at $s$ < −`open_long` and closes
   at $s$ > −`close_long`; a short opens at $s$ > `open_short` and closes at $s$ < `close_short`. A side opens only
   if its short leg can be borrowed: the stock, or the ETF of a long whose beta is positive.
4. **The legs.** `size` of the value in the stock, −`size` × beta in the ETF. The stock is not traded until
   the position closes. The ETF nets all its positions.
5. **What can be traded.** A stock and its hedge are both in the universe and quoted on every day of the
   window. The hedge must be in the universe because the engine refuses a positive target outside it,
   and a sector short on balance is hedged by buying its ETF. An asset with a sector in `hedges` is
   never traded for its own residual. Two hedges for one sector on one day are an error.
6. **No calendar.** The script writes `rebalance none`. The equal-weight comparison, which has none to
   follow, holds the same stocks from the first day of the month after the first full window, rebalanced
   monthly.
7. **The results** have a table `residuals`, one row per position. The causes are those of the pairs,
   a stock and its hedge being one, and `model_rejected`.

**What the s-score measures** (derived here, checked by
`ResidualModelFit.RecoversAPlantedProcess`). The constant $\beta_0$ of the first regression takes off the
residual a straight line from its first to its last value: that is why the last $X$ is zero. The mean of
what is left is, for a residual $x$ whose own mean over the window is $\bar x$,
$m \approx \bar x - (x_0 + x_n)/2$. So $-m$ is the distance to the mean of **the average of the two ends of the
window**, not of its last day: a stock that was far from its mean 60 days ago and is back there today still
has an s-score of about half of that distance. On 20,000 simulated residuals whose beta is known, windows
of 60 days (`python scripts/residual_score_study.py`), correlations:

| $1/\kappa$ | s-score and first day | s-score and last day | s-score and next 5 days | last day and next 5 days |
|---|---|---|---|---|
| 5 days | 0.57 | 0.59 | −0.33 | −0.56 |
| 10 days | 0.47 | 0.49 | −0.22 | −0.44 |
| 20 days | 0.33 | 0.34 | −0.12 | −0.33 |

The s-score foresees the next move about half as well as the last residual itself would, or less. This is
the construction of the paper, kept as it is. A variant without the constant would be another signal, to
be tried and counted as one.

**Set aside.**
- *The factor risk model of ADR-025.* Its factors are characteristics known on the day and its factor returns
  come from regressions across stocks. The residual of Avellaneda and Lee is a regression in time on
  something that can be sold. Its styles would need a portfolio per factor to be hedged.
- *The modified s-score with the drift* (section 4.2, eq. 17): the authors find that it changes little and
  show no backtest with it.
- *Trading time*, the returns scaled by the volume (section 6): another signal, with its own parameters.
- *A hedge by an equal-weight portfolio of the sector*, for data without ETFs: every opening would trade
  every stock of the sector.

**Limits.** Nothing was run on real data. In the tests the residuals are mean-reverting by construction, so a
profit there says that the accounting is right, not that the strategy earns anything. The paper was
read through a tool that extracts its text (the site of the authors is not open to this session): the
equations above were derived again from the definition of the process, but the page numbers and the
wording of the paper are to be checked against the document. The state is recomputed from the first day of the data
by `decide_at`, as for the pairs.

**Acceptance**, on synthetic data, in `tests/testResiduals.cpp` unless another file is named.
1. The model equals a direct computation, and recovers planted parameters on a long window.
2. The step of equation 16 at each threshold and on both sides of it.
3. The sides of planted residuals are those of equation 16 applied by hand to s-scores computed by the
   test, with both values of `mean`; a model rejected closes and prevents an opening.
4. What the strategy keeps is the fold, on every third day of a run with every event; nothing after the day is
   read, by cutting the data and by scrambling them.
5. Two runs whose data start on different days agree on a stock from the first day its s-score is outside
   $[-1.25, -0.50]$ and $[0.75, 1.25]$ (ADR-022, point 9).
6. `decide_at` is the backtest on every day, bit for bit, with `lag=0d` and `lag=1d`, in a run that holds
   every cause.
7. Each event closes the position that day; a loan refused on the long leg does not; a missing close
   keeps it that day, then keeps the stock out for a window.
8. Each target is the sum of the open legs; the profit of one position is that of its two legs.
9. Each missing parameter and each refusal is a located error (`tests/testScriptChecker.cpp`); the read-back
   says every rule; the script is the engine, bit for bit.

**References.** Avellaneda, M. and Lee, J.-H. (2010), "Statistical arbitrage in the US equities market",
*Quantitative Finance* 10(7), 761-782, in the authors' copy of June 16, 2009.

---

## ADR-027 — Sector and turnover limits inside the optimizer; expected returns come from a signal

**Status.** Accepted, all choices as taken here, by the maintainer on 2026-12-28 (B21, issue #9). It
supersedes the sentence of ADR-015 that leaves general linear inequalities out. `docs/contract.md`
changes by additions only.

**Context.** A sector limit or a turnover limit applied after the optimisation breaks the other
constraints (§4.5 of the companion, finding 5). And `maximum_sharpe` reads its expected returns from
past means, which §6.1 of the companion warns against.

**Decision.**
1. **The dual method of ADR-015 also takes inequalities** $a^\top w \le b$. A sector limit is one row per
   sector and side.
2. **The turnover limit** $\sum_i \lvert w_i - h_i \rvert \le 2\tau$, with $h$ the weights held at the close of
   the decision, is the intersection of $2^n$ half-spaces, one per vector of signs. The method only ever
   needs the most violated one, whose signs are those of $w - h$, so the rows are made on demand. The
   solution is exact, with no extra variable and no tolerance on the trades.
3. **Nothing that ran before changes.** A problem with bounds and a budget alone keeps the primal method
   of ADR-010, and the beta-neutral minimum variance keeps its path of B13. A test pins the runs of the
   corpus to the bit.
4. **The highest Sharpe ratio under limits is one convex quadratic problem**, by the change of variables
   $y = \kappa w$, $\mu^\top y = 1$ (Cornuejols and Tütüncü 2007, section 8.2). It has a solution when an
   admissible portfolio has a positive expected excess return; otherwise the day has none.
5. **What the turnover limit covers.** It is one-way, as the turnover of the engine. The sale of an asset
   that can no longer be held counts. It does not apply while nothing is held, or the first portfolio
   could not be built. When no admissible portfolio is within the limit, the day has no portfolio, and
   `on_undefined` says what the run does. The weights are fixed at the close of the decision, so the
   trades at the execution price differ by the move of the prices in between.
6. **What would trade or move weight after the optimisation is refused with the limits**: for the
   turnover, the volatility and risk-contribution rules, `max_gross`, overlapping portfolios, and drift
   bands that trade back to the target; for the sectors, overlapping portfolios and the caps that
   redistribute weight. The checker says so with its position.
7. **An asset without a sector is in no limit**, as it is in no neutrality (B13). The classification is
   the one of the decision day.
8. **Expected returns from a signal**: `grinold_alpha`, the volatility times the information coefficient
   times the score (Grinold 1994), annualised by the square root of the number of horizons in a year.
   The information coefficient has no default. It must be measured on data that come before the
   backtest, and the read-back shows it; the engine cannot check where it was measured.
9. **Black-Litterman with one view per asset.** The prior is $\Pi = \delta \Sigma w_{mkt}$. A view says that the
   expected return of an asset is its equilibrium one plus its alpha; an asset without an alpha has no
   view. The uncertainty is $\Omega = \frac{1-c}{c}\,\mathrm{diag}(P \tau \Sigma P^\top)$, with $c$ the confidence, so
   $\tau$ cancels and is not a parameter. A confidence of 50 % is the choice of He and Litterman (1999).
10. **The new behaviours are new operators** (`grinold_alpha`, `mean_variance`, `black_litterman`,
    `sector_limits`, `max_turnover`), so no script changes fingerprint. They exist in scripts only:
    `run_allocation` does not take them.

**Departure from the paper.** He and Litterman optimise with $\Sigma$ plus the posterior covariance of the
expected returns. Here the optimisation uses $\Sigma$ alone: without any view or binding limit, the
portfolio is then exactly the market portfolio, which is the property the method is built for, and a
test checks it.

**Set aside.**
- *Splitting each trade into a purchase and a sale* to make the turnover limit linear: three times the
  variables, and a covariance that is no longer positive definite.
- *A penalty on trades* instead of a limit: its unit is a cost, which `costs` already declares, and the
  turnover it gives is only known afterwards.
- *OSQP or another solver*: the reasons of ADR-010 still hold.
- *Views on portfolios* ("this sector beats that one"): the language has no way to write one yet, and an
  alpha per asset covers a signal.

**Limits.** `maximum_sharpe` with a beta neutrality is still refused; the method of point 4 could now
solve it. The information coefficient is one number for the whole run. The limits hold on the target
weights: a minimum trade (`min_trade`) that leaves a small position in place, or whole shares, moves
what is held away from them by as much.

**References.** Cornuejols, G. and Tütüncü, R. (2007), *Optimization Methods in Finance*. Goldfarb, D. and
Idnani, A. (1983), *Mathematical Programming* 27. Grinold, R. (1994), "Alpha is Volatility Times IC Times
Score", *Journal of Portfolio Management* 20(4). Black, F. and Litterman, R. (1992), "Global Portfolio
Optimization", *Financial Analysts Journal* 48(5). He, G. and Litterman, R. (1999), "The Intuition Behind
Black-Litterman Model Portfolios", Goldman Sachs.

---

## ADR-028 — Jumps in the simulated world, a local volatility recalibrated on the whole smile, errors by bucket

**Status.** Proposed (issue #15). `docs/contract.md` changes, by additions only.

**Context.** Issue #15 lists what the hedging backtest of B6 leaves out. Three items need no history
of option prices: jumps in the world, a hedge by a recalibrated local volatility, and the error by
moneyness and maturity that section 11.3 of the companion asks for.

**Decision.**
- **Jumps are added to either world**, log-normal and at a constant rate: Merton (1976) on the
  Black-Scholes world, Bates (1996) on the Heston one. They are priced without a premium, so no hedge
  earns anything on average and what is measured stays a risk. `quantModeling` prices them, by its COS
  method on the characteristic function of the world.
- **The true delta with jumps is the one of least variance over the next instant**, jumps included. No
  delta removes the risk of a jump.
- **The local volatility is calibrated on the smile of the world itself**, every strike and every
  maturity, without a fit in between. What is measured is then the error of the model (Hull and Suo
  2002), not that of a parametrisation. Dupire's formula is read on the characteristic function, and
  the option is valued by the finite differences of `quantModeling`. `repricing_error` says what the
  calibration leaves; the position is marked at the price of the world.
- **With jumps, the caller declares the shortest maturity quoted.** In a jump world the local variance
  off the money grows as $1/T$ when $T$ goes to zero (Friz, Gerhold and Yor 2013, equation 1.2). The
  model still gives back the prices, but its delta does not exist: measured here, the gamma at the
  spot doubled when the mesh was halved. Markets quote no maturity of zero: before the first
  one, the total implied variance is linear in time, the convention of the surfaces of
  `quantModeling`. The delta then converges, and depends on that maturity: there is no default.
- **The table by bucket counts intervals, not lives.** An option changes bucket as it ages and as the
  spot moves, as in section 11.3. All options see the same paths. The errors of one path are not
  independent, so the standard errors are clustered by path.
- **The vega of the local volatility, for a hedge with options, is that of Black-Scholes**: a vanilla
  is repriced exactly after a parallel move of the implied volatilities and a new calibration. Its
  gamma is that of the model.

**What was not checked against the primary text.** Merton, Bates, Dupire, Gatheral, and Cont and
Tankov were not at hand. The formulas are derived in the comments and checked by numbers: the Merton
price against the Poisson mixture, the moments of a jump against a quadrature, the local volatility by
the prices it gives back. Friz, Gerhold and Yor was read (arXiv 1302.5548).

**Set aside.**
- *Fitting eSSVI or SVI slices each day, then the Dupire grid of `quantModeling`*: that is what the
  site does, and it is the right test of the site's chain. Here it would mix the error of the fit with
  that of the model. It fits the version on historical surfaces.
- *A cap on the local volatility instead of a first maturity*: the delta would depend on a number that
  no market shows.
- *Simulating with a premium for the risk of jumps*: the drift of the P&L would then come from a
  parameter that nothing here can estimate.
- *Rough Bergomi as the truth*: it has no characteristic function, so each price of each date is a
  simulation. It stays in issue #15.

---

## ADR-029 — Residual arbitrage on principal components, and a hedge set every day

**Status.** Accepted, all six choices as taken here, by the maintainer on 2026-12-27 (issue #119). `docs/contract.md` changes, by additions only: a new portfolio
of the script language, a second value of a parameter, a new cause. A script written before keeps its fingerprint
and its results.

**Context.** ADR-026 runs the residuals on sector ETFs, with a hedge fixed at the opening. Avellaneda and Lee (2010)
also take the residual on principal components, and they set the hedge every day. With actual ETFs, they "hedge
the portfolio daily, on each sector", so that it is neutral to each (p. 43). With components, they do **not** sell
the eigenportfolios: they hedge "the overall portfolio beta using SPY" (p. 43). ADR-026 set the components aside for
want of a cheap hedge: this is the one of the paper.

**What the maintainer decides.**

| | Question | Taken here | Otherwise | Why |
|---|---|---|---|---|
| 1 | The hedge of the components | One asset of the universe, marked by the table `hedges` | One order per stock and per eigenportfolio | It is what the paper trades. The strategy stays exposed to the components other than the market |
| 2 | Which beta to the market | That of each stock on the hedge alone, over `window`, summed over the positions | A beta over another window, or of the whole portfolio | The paper does not say. This one adds no parameter, and is known on the day |
| 3 | The size of a daily hedge | Minus the beta of the day times **the value held** in each stock | The initial size of the position | A stock is not traded between its opening and its closing: its leg drifts, and only the value held makes the book neutral |
| 4 | A stock whose order is still waiting | Hedged at the size asked for | Not hedged before it is held | Both legs of an opening then go out on the same day, as in ADR-026 |
| 5 | The hedge of an opening day (`hedge=opening`) | Kept, for both strategies | Only the daily hedge, as in the paper | Existing scripts do not change, and the two can be compared on one run |
| 6 | The number of components | A number, `components` (15 in the paper) | As many as explain a share of the variance (55 % in the paper) | The paper finds the fixed number slightly better |

**Decision.**

1. **The components** (section 2.1, p. 6-10). After every close, the daily total returns of the last `correlation` days
   (252) of every stock in the universe and quoted on each of them are standardised, and their correlation matrix
   $\rho$ gives its `components` largest eigenvalues $\lambda_j$ and eigenvectors $v^{(j)}$. The return of the
   eigenportfolio $j$ is $F_j = \sum_i (v^{(j)}_i / \sigma_i) R_i$. When there are fewer days than stocks, the eigenvectors are
   computed on the matrix of the days, which has the same positive eigenvalues.
2. **The residual.** The returns of each stock over the last `window` days (60) are regressed, with a constant, on the
   $F_j$ of **that day's** eigenvectors. The rest is ADR-026 unchanged: the process, the filter on the speed, the s-score, the
   thresholds and the events.
3. **No model** for anyone on a day when the matrix has fewer than `components` positive eigenvalues, or when the hedge does
   not move. The script refuses a `window` under `components` + 4 days and a `correlation` under `window`.
4. **The daily hedge** is sent after each close at which its asset is quoted and has an open position to hedge. The reason
   is `hedge_adjusted` (`observed`: the weight held, `limit`: the weight asked for), unless the hedge is already sent for
   an opening or a closing.
5. **What stays a fold.** The sides and the betas still read the data alone (ADR-022, point 1). The size of a daily hedge
   reads the book. `decide_at` gives the same bits as the run, since it runs the same days.

**What it costs.**
- *A missing close* takes a stock out for `correlation` days, a year, instead of `window`. It follows from the rule that
  nothing is filled in.
- *Time.* The matrix is solved again every day. On 510 simulated assets and 3,500 days, with costs, `run_strategy` took 86 s
  on this work's machine, against 1.4 s with sectors (one measurement, no script kept). Half of it is the second run
  without costs.

**Limits.** Nothing was run on real data. The paper was read through a text extraction: the quotes and the page numbers
are to be checked against the PDF. With components, the other ETFs of the data must be outside the universe: an asset
that `hedges` does not mark is a stock like any other.

**Acceptance**, on synthetic data, in `tests/testResiduals.cpp` unless another file is named.
1. The eigenportfolios satisfy $\rho v = \lambda v$, have unit length and uncorrelated returns of variance $\lambda$, with more
   days than assets and with fewer.
2. The model on components equals a direct computation by normal equations.
3. For the four strategies (sectors or components, hedge at the opening or every day): the cache is the fold, nothing after
   the day is read, and `decide_at` is the backtest on every day, bit for bit, in a run that holds every cause.
4. With a daily hedge and no delay, the book is neutral to every hedge after every close; with one at the opening it is not.
5. The hedge of a stock that is not bought yet is that of the size asked for.
6. The scripts are checked, read back and run as the engine does (`tests/testScript*.cpp`, `tests/python/test_run_residuals.py`,
   `tests/python/test_corpus.py`).

**References.** Avellaneda and Lee (2010), as in ADR-026.

---

## ADR-030 — The paths of a hedging run share the coefficients of the world's prices

**Status.** Proposed (issue #127). No change of `docs/contract.md`.

**Context.** Under Heston, the option was priced for each path on each date by a separate call to the
COS method of `quantModeling`. Since its commit `5143f50` that method takes as many terms as the
characteristic function asks for, thousands in a world far from the Feller condition: right prices,
but a run up to 17 times slower.

**Decision.** The characteristic function of the world is $E(u) e^{D(u) v}$, $v$ being the variance of
the path. All paths stand at the same distance from the maturity on a date, so `SharedSmile` computes
$E$ and $D$ once per date.
- **The model stays in `quantModeling`.** $E$ and $D$ are read on its characteristic function, at a zero
  variance and at a zero long-run variance. Only the sum of the cosine series is written here, with
  its range and its largest number of terms.
- **The variance is cut into bands**, since the range of the series depends on it. A band takes a range
  that holds those of its two ends.
- **A price depends on its arguments only.** What does not fit in the memory allowed (128 MB per option) is
  computed again, to the same bits, so a run still does not depend on the number of threads.
- **The derivative in the variance is that of the series**, term by term, instead of a difference of
  1 % of the variance. The delta of the true model moves by a few millionths; nothing else does by
  more than 1e-8 for a spot of 100 in the worlds tested.
- **The series stops on a bound that falls with the frequency.** The characteristic function of
  frequent jumps of nearly one size dips and comes back up; stopped in the dip, the price was wrong by
  up to 1e-2. `quantModeling` stops on the function itself.

**Limits.**
- With jumps, the average over the jump that the true delta needs is still priced path by path.
- The range of a band is wider than that of one variance, so its cap of terms is the 8,192 of
  `quantModeling` in proportion. In extreme worlds both series stop at their cap, with errors of the
  same size.
- The memory allowed is per option: the run by buckets has one set of coefficients for each.

**Set aside.**
- *A looser tolerance of the series*: where the characteristic function decays slowly, the number of
  terms grows only with the logarithm of the tolerance.
- *A table of prices in spot and variance, interpolated*: one more error to bound, for a hedge whose
  second derivatives are read on these prices.
- *The sum in `quantModeling`*: a better home if a second consumer appears. It would have needed two
  pull requests and a pin.

## ADR-031 — A day whose data cannot be used does not stop an option backtest

**Status.** Accepted by the maintainer (2026-12-29; quant-modeling issue #1018). Changes `docs/contract.md`: `option_strategy` returns
`unusable_days` and `crossed_quotes`, and raises on fewer inputs.

**Context.** `run_option_strategy` stopped on the first missing forward, parity violation, day without
quotes or crossed quote, the last one even on a contract the run never looks at. On real SPX chains, 9
windows of two months out of 24 reached their end with OptionsDX and none of the three longer ones (one or
two years). Work package B18 asked for a check that *fails the day*; the code failed the run.

**Decision.** The day fails, not the run (table in B18, section 5.11).
- **Nothing is traded on data that cannot be checked**: an opening waits for the next close, and so does a
  renewal, with both its legs.
- **A held contract is still marked**, by the first available of: its mid, unless parity rejects it; the
  model at its last implied volatility, on a forward that follows the close of the index when the day has
  none; its last mark. This is Principle 3's non-tradable day: no
  quote is repaired or interpolated.
- **When parity fails on most strikes of the expiry, the forward is the suspect**, not the quote: the mark
  is the mid. The model on a wrong forward would move the equity for nothing.
- **A crossed quote that the rules choose makes the opening wait**; it does not send it to another contract.
- **It is never silent.** `unusable_days` gives each date, its reason, what was done and the figures;
  the conventions say so, and the contract asks a caller to show it.
- **It is bounded** by the limit that existed for model marks, 5 trading days by default. Beyond, the run
  stops.
- **A run that reached its end keeps its equity and journal**, to the bit.

**Consequences.** A monthly put-write that opens a day late holds a slightly different contract from that
of the calendar. The equity of a day marked without its quote is an estimate; the settlement at expiry
is not, so it corrects the marks before it.

**Set aside.**
- *List every unusable day in the error, for the user to choose a window*: a day matters only for what is
  held or chosen on it, which the run alone knows, and the good windows would stay short.
- *Keep the mid when parity fails on one strike*: the forward comes from the whole chain and the quote from
  one contract, so the quote is the likelier to be wrong. The gap is in the report.
- *Carry the last mark whenever the forward is missing too*: simpler, and it smooths a crash. On the stored
  SPX chains the equity of March 2020 was off by up to 9 % on such a day and the worst day of a put-write was -8.8 %
  instead of -11.1 %; elsewhere the gap stayed under 1.3 %. The final return is the same.
- *Sell the held contract and wait in cash for the next one*: the book would leave the market on the days
  whose data is worst, which are not drawn at random.
- *Open on another strike or expiry*: it changes the strategy.
- *A switch to stop on the first such day*: an empty `unusable_days` says the same.

## ADR-032 — Who holds the option, what to charge for the risk left, and one market for every frequency

**Status.** Proposed (2027-01-01), for the hedging page of `quant-modeling`. Changes `docs/contract.md`:
`hedging_backtest` takes `side`, `path_steps` and `loss_probability`, and returns `costs`, `margins`,
`inception_volatility` and `inception_vega`. Defaults leave every existing figure unchanged, to the bit.

**Context.** A hedging backtest gives the P&L of an option bought. A desk reads it to decide two things it
did not answer: what to charge a client for the risk that the hedge leaves, and how often to rebalance.

**Decision.**
- **The seller is the opposite position, with the same costs**: gains G and costs C give G − C to the buyer
  and −G − C to the seller. One simulation of the buyer gives both; only the costs of each path are
  recorded in addition.
- **Three margins, all read on the simulated P&L**, in currency at inception: the mean P&L at zero; a loss
  with a chosen probability; the mean of the worst outcomes at zero (expected shortfall, Artzner, Delbaen,
  Eber and Heath 1999). The first is the cost of hedging alone: in a Black-Scholes world it is checked
  against Leland (1985), to which the first and last trades are added.
  The other two are the cushion that Derman and Kamal (1999, last section) ask the seller to keep above
  the fair price for the replication error. Artzner et al. (1999) was not reread: it is not in the base.
- **The paths can be drawn on a finer grid than the rebalancing dates.** Derman and Kamal (1999) give the
  risk in 1/√N, Leland the cost in √N: the best frequency is where the margin is lowest. Comparing
  frequencies on different draws would add their noise to a difference that is small near the optimum.

**Limits.**
- The margin is that of one option hedged alone. A book nets its risks and costs, so this is an upper
  bound for a desk that has others.
- It holds in the simulated world that was chosen, and the world prices its own risks without a premium.
- The expected shortfall at 5 % of 5,000 paths rests on 250 of them: its interval says so.

**Set aside.**
- *A margin by utility indifference* (Hodges and Neuberger 1989; Davis, Panas and Zariphopoulou 1993): it
  gives the optimal band together with the price, but needs a risk aversion that nobody can state.
- *Charging λ times the standard deviation*: the same difficulty with λ, and it treats gains as losses.
- *Rebalancing bands* instead of dates (Whalley and Wilmott 1997): cheaper for a given risk, and a change
  of strategy, not of the way it is read.

## ADR-033 — A hedging run reads its prices on tables, and several hedges share one call

**Status.** Proposed (2027-01-01), for the hedging page of `quant-modeling`. Changes `docs/contract.md`:
new function `hedging_backtests`. Revises ADR-030, which had set the table aside, and ADR-011 for the
Black-Scholes formula.

**Context.** The page asks for three to five hedges, then for five frequencies: one call each, so the same
paths and the same Heston prices were computed eight times. Almost all the time was the cosine series of
ADR-030, 7 to 16 µs per observation.

**Decision.**
- **The price is read on a table.** On a date, the undiscounted put over its strike is a smooth function of
  two numbers, $\ln(F/K)$ and $v$. Each band of variance and each part of the range is a product of
  Chebyshev polynomials, 18 by 16 nodes (Gass, Glau, Mahlstedt and Mair 2018), cut in two until its last
  coefficients are below 5e-12 (1e-7 for the derivative in $v$). A piece that does not get there, and a
  price outside the pieces, go to the series. A table is built only where the run reads enough prices: the
  paths are followed once to count, then once to hedge.
- **`hedging_backtests` runs several hedges on one set of paths**, each price computed once. It can also
  estimate the minimum-variance delta on another seed with the same tables.
- **One more jump is a wider world.** The mean over the jump that the true delta needs was integrated path
  by path. Multiplying by the jump tilts its Gaussian, so the two moments are prices of the same world with
  the variance of a jump added to the log return, and they have their tables too.
- **The Black-Scholes value and Greeks are written here.** The registry of `quantModeling` builds an
  instrument, a model and an engine for each call: 1,268 ns against 68 ns. The library stays the reference:
  a test holds the two together to 1e-12.

**Measured** with `scripts/hedging_page_speed.py` on a cloud machine with 4 virtual cores (timings vary by
20 %), the engine at commit `97ba4a7` against this one. Largest change of the P&L of a path, for a spot of
100, and of a mean or a standard deviation in its own Monte-Carlo standard errors:

| Request (then five frequencies) | Before | After | P&L | Figures |
|---|---|---|---|---|
| Heston, 3 hedges, 5,000 paths (the page's default) | 9.3 s | 1.4 to 1.5 s | 7.5e-9 | 4.5e-10 |
| Heston, 5 hedges, 5,000 paths | 13.4 s | 1.3 to 1.6 s | 7.5e-9 | 4.5e-10 |
| Steep Heston, 3 hedges, 1,000 paths | 20.8 s | 3.8 to 4.5 s | 1.4e-7 | 9.5e-10 |
| Bates, 5 hedges, 1,000 paths | 5.9 s | 1.1 to 1.5 s | 1.8e-6 | 1.3e-7 |
| Merton, 5 hedges, 5,000 paths | 8.8 s | 0.6 s | 1.2e-10 | 2.3e-12 |

**What is left**, for one observation on one thread: the path, 245 to 325 ns for a date of 8 substeps; the
implied volatility, 391 ns; Black-Scholes, 68 ns; the table, 202 to 274 ns for one price and 433 to 591 ns
for three and a slope. No operation dominates any more, and each is needed by what the page shows. The
tables are a fixed cost (1.4 s of one thread by default, 9 s in the steep world) that does not grow with the
paths.

**Limits.**
- Gass et al. (read in the preprint arXiv 1505.04648v2, July 2016) prove that the interpolation converges
  exponentially in the degree on one rectangle, where the price extends analytically around it (Theorem 2.2);
  their affine case asks for a decay of the characteristic function (Corollary 3.9), and their Heston model
  satisfies the Feller condition (4.18). The cuts, the stop on the last coefficients, the bands that start at
  no variance and the worlds far from the Feller condition are not in the paper: the tests support them.
- The last coefficients estimate the error of a table and do not bound it. The tests hold a table to 1e-8
  for a strike of 100 against the series, which is what the series is held to.
- An option with almost no time value turns a price into an implied volatility with a large factor: that is
  where the 1.8e-6 comes from. Whether that volatility can be read at all is a threshold: on other draws,
  one date of one path crossed it and moved that path by 2e-5.
- A run alone and the same run in a batch may read one price on a table and on the series: equal to the
  accuracy above, not to the bit. The same call gives the same bits whatever the number of threads.
- With few paths in a steep world, the tables are most of the time.

**Set aside.**
- *The GPU*: at about one second, with the fixed cost spread over four threads, a second code path to keep
  equal to this one buys too little.
- *Single precision*: the gamma and the implied volatility are read on differences of these prices.
- *Fewer paths with antithetic or quasi-random draws*: it changes the figures, and the intervals the page
  shows rest on independent paths.

## ADR-034 — Covered calls on a stock: American options settled by delivery

**Status.** Proposed (2027-01-01), for a covered call on a stock asked for on the backtest page of
`quant-modeling`. Changes `docs/contract.md`: `option_strategy` takes the settlement `physical`, and its
journal has the events `assigned` and `assigned_early`. Nothing changes for `cash_am` and `cash_pm`. It
delivers the covered-call part of lot 5 of B18 (§5.8), whose open question was the rule of early assignment.

**Context.** Every listed option on a stock or an ETF is American and settled by delivery. The engine ran
European, cash-settled index options only, so the most common option strategy of a private investor (hold a
stock, write a call on it each month) could not be run. Two things are missing: what happens at expiry, and
whether the holder exercises before it.

**Decision.**
- **Written calls covered by the shares, nothing else.** A long option, or a written put, needs an exercise
  policy or an early-exercise premium at each mark. A written call on a held stock needs neither: the writer
  decides nothing, and the holder has a reason to exercise early only right before an ex-dividend date
  (Merton 1973).
- **At expiry**, a call in the money at the close is assigned: the shares leave at the strike. The next call
  is written at the same close, as for the index, which buys the shares back. In cash, this is exactly the
  cash settlement on the close, which a test checks.
- **Before an ex-date**, on the last close before it, the call is assigned when the dividend is worth more
  than what the holder gives up: D > P + K (1 - DF), with P the mid of the put of the same strike and DF the
  discount factor to the expiry. A put without a usable quote counts for nothing, which is the writer's worst
  case: the implied volatility of the call would only give parity back. The next call is written on the following close, so the shares do not
  collect that dividend.
- **Put-call parity becomes two bounds**, S - PV(D) - K <= C - P <= S - K DF. A quote is suspect when it is
  outside them by more than the two half-spreads.
- **S in the bounds is the spot when the options were quoted** (amended 2027-01-01), which the forward
  implied by the quotes of the expiry gives (`parity_forward` of data-ingest); without it, the close. The
  quotes are not of the moment of the close, and the spreads of an ETF are of a few cents: on a covered call on
  SPY from June 2022 to May 2024, the strike held broke the bounds at the close on 104 of 497 days, and on none
  at the options' spot. A good quote was then replaced by the model, and five monthly sales waited a day. A
  quote still has to agree with the others of its expiry, which is what parity checks on the index. The marks, the
  implied volatilities and the deltas keep the forward at the close.

**Limits.**
- The rule is the best choice of the holder. Some holders do not exercise, and the writer then keeps the
  dividend: the run is the writer's worst case on that point.
- Only the next dividend before the expiry is weighed.
- The implied volatilities and the marks of a day without a quote come from Black-76 on the forward, and ignore the
  early-exercise premium, which for a call exists only when a dividend falls before the expiry.
- A split changes the terms of a contract: the caller must not give a window that holds one.
- Shares are bought and delivered without commission or spread, as on the index.

**Set aside.**
- *Treat the option as European and settled in cash*: simpler, and it gives the writer dividends that the
  holder of an in-the-money call takes.
- *A binomial tree at each mark*: needed for puts and long calls. It belongs with the lot that opens them.
- *Random assignment in proportion to the open interest*: the Options Clearing Corporation does assign at
  random, but the share of holders who forget to exercise would be one more number to assume.
