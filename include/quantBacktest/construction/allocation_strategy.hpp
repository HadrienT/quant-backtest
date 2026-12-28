#ifndef QUANTBACKTEST_CONSTRUCTION_ALLOCATION_STRATEGY_HPP
#define QUANTBACKTEST_CONSTRUCTION_ALLOCATION_STRATEGY_HPP

#include "quantBacktest/construction/futures_roots.hpp"
#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/construction/rebalance_policy.hpp"
#include "quantBacktest/construction/residuals.hpp"
#include "quantBacktest/construction/signal_portfolio.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/engine/backtest.hpp"
#include "quantBacktest/engine/strategy.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace quantBacktest
{

    enum class AllocationMethod
    {
        EqualWeight,
        MinimumVariance,
        MaximumSharpe,
        RiskParity,
        /// The highest expected return less half the risk aversion times the
        /// variance, the expected excess returns being those of a script: the
        /// alphas of a signal (Grinold 1994), not a mean of past returns.
        MeanVariance,
        /// The same portfolio with the expected returns of Black and
        /// Litterman: those that make the market portfolio the best one, moved
        /// by the alphas (ADR-027).
        BlackLitterman,
        /// The portfolios of a signal (B13): legs chosen on a score, the
        /// rank weights of Frazzini and Pedersen, weights proportional to the
        /// score. They need the scores of a strategy script.
        LongShort,
        RankWeights,
        Proportional,
        /// Each asset holds its score, divided by the number of assets with a
        /// score: the time-series momentum of Moskowitz, Ooi and Pedersen
        /// (2012), whose score is a signed size (B12).
        TimeSeries,
        /// Pairs trading (Gatev, Goetzmann and Rouwenhorst 2006, ADR-022):
        /// it takes its parameters in `AllocationConfig::pairs`, forms its
        /// pairs on the calendar and reads their sides every day.
        PairsDistance,
        /// Residual statistical arbitrage (Avellaneda and Lee 2010, ADR-026):
        /// it takes its parameters in `AllocationConfig::residuals` and reads
        /// its sides every day, without a calendar.
        StatArbResidual,
    };

    /// What the strategy does on a day when the portfolio asked for does not
    /// exist (B13, section 4): a maximum Sharpe ratio with no positive
    /// expected excess return, a neutrality with no solution, an empty leg
    /// or selection.
    enum class OnUndefined
    {
        /// The run stops with the message.
        Fail,
        /// It keeps what it holds and trades nothing.
        Hold,
        /// It sells everything.
        Cash,
    };

    /// A rebalancing day without a portfolio, and why.
    struct UndefinedDay
    {
        Date date = 0;
        std::string message;
    };

    /// What a strategy script gives a signal portfolio on one day.
    struct SignalDay
    {
        /// One per asset, NaN for an asset that is not a candidate. For
        /// mean_variance and black_litterman: its annualised alpha.
        std::vector<Real> score;
        /// For black_litterman: the market value of each asset, NaN where it
        /// is not known (such an asset is not held).
        std::vector<Real> market;
        /// For long_short: +1 in the long leg, -1 in the short leg, else 0.
        std::vector<std::int8_t> side;
        /// For a beta-neutral portfolio: the beta of each asset, NaN where it
        /// is not known (such an asset is not held).
        std::vector<Real> beta;
        /// For a sector-neutral portfolio: the group of each asset on the day
        /// (negative: none). Read by the strategy in its `Neutrality`.
        std::vector<std::int64_t> sectors;
    };

    /// The neutralities of a portfolio (B13, section 3). A signal portfolio
    /// is made neutral by the nearest portfolio with its legs and gross
    /// exposure; a minimum-variance portfolio takes a beta of zero as one
    /// more equality of its problem (ADR-015).
    struct Neutrality
    {
        bool dollar = false;
        bool beta = false;
        /// One group per column of the data (negative: none): the net weight of
        /// each group is zero. Empty: no sector neutrality. Over futures
        /// products it is read through `MarketView::table_row`: a product
        /// takes the group of its active contract.
        std::vector<std::int64_t> sectors;
        /// `sectors` has one row per date of the market. The row of the
        /// decision day is read.
        bool sectors_by_date = false;

        bool any() const noexcept { return dollar || beta || !sectors.empty(); }
    };

    /// The least and the most the assets of one sector weigh together, in an
    /// optimised portfolio: constraints of the optimisation (ADR-027).
    struct SectorLimits
    {
        /// As in `Neutrality`: one group per column of the data, or one row
        /// per date; an asset without a group (negative) is in no limit.
        std::vector<std::int64_t> sectors;
        bool sectors_by_date = false;
        std::optional<Real> minimum;
        std::optional<Real> maximum;
    };

    enum class CovarianceEstimator
    {
        Sample,
        LedoitWolf,
    };

    /// Which of the assets that can be held a strategy may hold on a day: the
    /// masks and scores of a strategy script (B11). It reads the market
    /// through the view of the decision day only, and holds no state: one
    /// selection can be shared by runs on several threads.
    class AssetSelection
    {
      public:
        virtual ~AssetSelection() = default;

        /// False while the selection would read before the first day of the
        /// data (its warm-up): the strategy does not decide that day.
        virtual bool ready(const MarketView &market) const = 0;

        /// `flags` arrive set for the assets that can be held on the day (in
        /// the universe, quoted over the estimation window); the selection
        /// clears those the strategy may not hold.
        virtual void select(const MarketView &market, std::span<std::uint8_t> flags) const = 0;

        /// What it selects, in English.
        virtual std::string describe() const = 0;

        /// For a signal portfolio or a beta neutrality: the score, the legs
        /// among the assets whose `flags` are set, and the betas on the day.
        /// The default gives none and throws.
        virtual void signal(const MarketView &market, std::span<const std::uint8_t> flags, SignalDay &day) const;
    };

    /// The buy/hold spread of Novy-Marx and Velikov ("A Taxonomy of
    /// Anomalies and Their Trading Costs", Review of Financial Studies 29(1),
    /// 2016, section 5.1): an asset enters a leg of `long_short` when it ranks
    /// in the `buy` fraction of the score at that leg's end, and leaves it only
    /// when it no longer ranks in the `hold` fraction.
    struct BuyHoldBand
    {
        Real buy = 0.0;
        Real hold = 0.0;
    };

    struct AllocationConfig
    {
        AllocationMethod method = AllocationMethod::EqualWeight;
        CovarianceEstimator covariance = CovarianceEstimator::LedoitWolf;
        /// Number of daily returns the estimates use, ending on the decision
        /// day. It also defines which assets can be held: those quoted on
        /// every day of the window and members of the universe that day.
        Index lookback = 252;
        /// False: the window slides and keeps `lookback` returns. True: it
        /// grows from the first day of the data, `lookback` being the history
        /// required before the first decision. Both are walk-forward: a
        /// decision only reads what precedes it.
        bool expanding = false;
        /// When and how the portfolio is rebalanced: a calendar, triggers, or
        /// both (ADR-018). By default every 21 trading days from the first
        /// date of the data.
        RebalancePolicy rebalancing = every_n_days(21);
        /// Bounds of each weight, held inside the optimisation. Not available
        /// with risk parity. A negative minimum lets the optimiser sell short:
        /// the run must then allow it (`BacktestConfig::allow_short`).
        Real min_weight = 0.0;
        Real max_weight = 1.0;
        /// Used to annualise the in-sample Sharpe ratio that is recorded.
        Real periods_per_year = 252.0;
        /// Absent: every asset that can be held. Present: the method is
        /// applied to the assets it selects on each estimation.
        std::shared_ptr<const AssetSelection> selection;
        /// For long_short: how the assets of a leg are weighted, whether it
        /// has a short leg, and whether its long leg is chosen among the
        /// highest scores.
        LegWeighting leg_weighting = LegWeighting::Equal;
        bool short_leg = false;
        bool long_at_top = true;
        Neutrality neutral;
        /// For mean_variance and black_litterman.
        Real risk_aversion = 0.0;
        /// For black_litterman: the confidence in the alphas, in (0, 1].
        Real confidence = 0.0;
        /// For an optimised portfolio: limits on the weight of each sector.
        std::optional<SectorLimits> sector_limits;
        /// For an optimised portfolio: the most one estimation may trade, one
        /// way (half the sum of the absolute changes of weight, from what is
        /// held at the decision close). A constraint of the optimisation, the
        /// sale of what can no longer be held included; it does not apply
        /// when nothing is held (ADR-027).
        std::optional<Real> max_turnover;
        /// The largest sum of absolute weights: a portfolio above it is
        /// scaled down to it.
        std::optional<Real> max_gross;
        /// For a signal portfolio: each leg scaled to this beta, with the
        /// betas of the script (Frazzini and Pedersen 2014, equation 17).
        /// The run then borrows.
        std::optional<Real> leg_beta;
        /// The portfolio held is the mean of the last `cohorts` portfolios
        /// formed on the calendar, each kept that many rebalancings: the
        /// overlapping portfolios of Jegadeesh and Titman (1993), whose
        /// holding period K is `cohorts` months with a monthly calendar.
        /// Until K have been formed, the mean of those formed. An asset of an
        /// earlier portfolio that can no longer be held is sold, its weight
        /// going to cash.
        Index cohorts = 1;
        /// For long_short with its legs chosen by the strategy script: an
        /// asset held on a side at the decision close stays in that leg while
        /// it ranks in the hold fraction (B16). The legs the script chooses are
        /// the buy fraction.
        std::optional<BuyHoldBand> band;

        OnUndefined on_undefined = OnUndefined::Fail;

        /// For the equal-weight comparison: on a day on which no asset can be
        /// held, or on which the positions to size are too few for the
        /// risk-contribution cap, it holds nothing. False: such a day is an
        /// `Error`, whatever `on_undefined` says.
        bool idle_without_portfolio = false;

        /// For pairs_distance, and only for it: the lookback, the bounds and
        /// the other fields above are then not read, those that would act on
        /// the weights being refused.
        std::optional<PairsConfig> pairs;

        /// The same for stat_arb_residual.
        std::optional<ResidualConfig> residuals;

        /// Not empty: the data are too short for a decision, unless a day
        /// without a portfolio sells everything (`OnUndefined::Cash`) before a
        /// scaling by the realized volatility has its window. A run or a
        /// decision at a date that ends without any decision then throws an
        /// `Error` with this text. Set by `script::plan`.
        std::string no_decision_error;

        /// True when the portfolio may hold short positions.
        bool sells_short() const noexcept;
        /// True when the portfolio may hold more than its capital: levered
        /// legs, or time-series sizes, without a gross limit of 100 %.
        bool borrows() const noexcept;
    };

    /// What was decided on one rebalancing day.
    struct AllocationRecord
    {
        Date date = 0;
        /// One weight per asset of the market; zero for assets that could not
        /// be held that day. NaN for an asset left untouched: by a partial
        /// rebalancing (a trigger that did not estimate again), or by the
        /// minimum trade.
        std::vector<Real> weights;
        Index eligible = 0;
        /// Annualised Sharpe ratio of these weights **on the window they were
        /// estimated from**. For an optimised portfolio it is a maximum taken
        /// over the data that measure it: its only use is to be compared with
        /// what is realised afterwards (finding 12).
        Real in_sample_sharpe = 0.0;
        /// Shrinkage intensity of the covariance used (0 for the sample one).
        /// Both are NaN for a rebalancing that did not estimate again.
        Real shrinkage = 0.0;
        /// Why: the first entry is the cause (calendar, first portfolio or
        /// the trigger that fired), then every rule that fired or bound.
        std::vector<RebalanceReason> reasons;
    };

    /// A strategy that, on each rebalancing day of its calendar, re-estimates
    /// its inputs on the trailing window and targets the weights of the
    /// chosen method, then checks its triggers on every other day against
    /// what is held (ADR-018). Every estimation considers every asset again:
    /// one left out the first time can come back (finding 9).
    ///
    /// It reads the market through the view of the decision day only. A
    /// problem without a solution (a cap too low for the number of assets
    /// that can be held, a covariance that is not positive definite, no asset
    /// at all) stops the run with an `Error`.
    class AllocationStrategy final : public Strategy
    {
      public:
        explicit AllocationStrategy(const AllocationConfig &config);

        void decide(const MarketView &market, const BookView &book, Decision &decision) override;

        const std::vector<AllocationRecord> &history() const noexcept { return history_; }
        /// To call after a run: throws `AllocationConfig::no_decision_error`,
        /// when there is one and the run has decided nothing.
        void require_decision() const;

        /// The rebalancing days without a portfolio, when the strategy holds
        /// or goes to cash on them; with `fail` the run stops on the first.
        const std::vector<UndefinedDay> &undefined_days() const noexcept { return undefined_; }

        /// Weights held after the close of the last day the strategy was
        /// asked to decide, valued at the last known prices; NaN for a
        /// position that cannot be valued.
        const std::vector<Real> &held() const noexcept { return held_; }

        /// For pairs_distance: every pair formed so far and what it did, in the
        /// order of the formations, then from the closest.
        const std::vector<PairRecord> &pairs() const noexcept { return pairs_; }

        /// For pairs_distance: the pairs that can trade after the last day the
        /// strategy was asked to decide.
        std::vector<LivePair> live_pairs() const;

        /// For stat_arb_residual: every position opened so far, in the order
        /// of the openings, then of the stocks.
        const std::vector<ResidualRecord> &residuals() const noexcept { return residuals_; }

        /// For stat_arb_residual: the stocks with a model that is kept or with
        /// an open position, after the last day the strategy was asked to
        /// decide.
        std::vector<LiveResidual> live_residuals() const;

        /// The method and its parameters, in English.
        std::string describe() const;

      private:
        /// The pairs formed on one day, with their first entry in `pairs_`.
        struct LiveSet
        {
            PairSet set;
            Index first;
        };

        void decidePairs(const MarketView &market, const BookView &book, Decision &decision);
        void decideResiduals(const MarketView &market, const BookView &book, Decision &decision);
        void resend(const MarketView &market, const BookView &book, std::vector<std::uint8_t> &sent, std::vector<RebalanceReason> &reasons) const;
        void estimate(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons);
        void estimateOrThrow(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons);
        void sellEverything(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons);
        void checkTriggers(const MarketView &market, Decision &decision, std::vector<RebalanceReason> &reasons);
        template <class Rebalance>
        void orIdle(const MarketView &market, Decision &decision, const std::vector<RebalanceReason> &reasons, Rebalance &&rebalance);
        void idle(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons);
        std::vector<Real> optimised(const MarketView &market, MatrixView covariance, std::span<const Real> meanExcess, const SignalDay &day,
                                    std::span<const Index> eligible) const;
        std::vector<Real> signalWeights(const SignalDay &day, std::span<const Index> eligible) const;
        void widenLegs(SignalDay &day, std::span<const Index> eligible) const;
        std::vector<Real> constrained(std::vector<Real> w, const SignalDay &day, std::span<const Index> eligible) const;
        void sizeFull(std::span<Real> weights, std::span<const Real> covariance, std::span<const Index> assets, std::vector<RebalanceReason> &reasons);
        /// Whether a target weight trades the asset: a full exit does, a change
        /// below the minimum trade does not.
        bool moves(Index asset, Real weight) const;
        bool emit(const MarketView &market, Decision &decision, std::vector<Real> weights, bool partial, std::vector<RebalanceReason> reasons, Real sharpe,
                  Real shrinkage, Index eligible);
        std::vector<Real> covarianceOf(const MarketView &market, std::span<const Index> assets) const;
        void advanceShadow(const MarketView &market);

        AllocationConfig config_;
        std::vector<AllocationRecord> history_;
        std::vector<UndefinedDay> undefined_;
        std::vector<Real> held_;
        /// The side of each position at the decision close: +1 long, -1
        /// short, 0 none; what the buy/hold band reads.
        std::vector<std::int8_t> heldSide_;
        /// Weights of the last estimation, before the caps.
        std::vector<Real> base_;
        /// What the triggers compare the book with: the last full target,
        /// updated by the risk triggers.
        std::vector<Real> target_;
        /// Volatility of each asset when its weight was last sized.
        std::vector<Real> sigma_;
        Index last_ = 0;
        /// For a scaling by the realized volatility: the unscaled portfolio,
        /// its weights drifting since its last full target, and its daily
        /// returns since the first one (the last `window` are read).
        std::vector<Real> shadow_;
        std::vector<Real> shadowReturns_;
        Index shadowDay_ = 0;
        /// The last portfolios formed, oldest first, one weight per asset.
        std::vector<std::vector<Real>> cohorts_;
        /// The live sets of pairs, oldest first: a cache of `fold_pairs`.
        std::vector<LiveSet> sets_;
        std::vector<PairRecord> pairs_;
        /// The sides of the residuals: a cache of `fold_residuals`.
        std::optional<ResidualBook> residualBook_;
        std::vector<ResidualRecord> residuals_;
        /// For each asset, its open position in `residuals_`; `npos` for none.
        std::vector<Index> openResidual_;
    };

    /// Throws when the allocation needs what the run does not allow: short
    /// positions, or a gross exposure above 100 % without borrowing.
    void check_against(const AllocationConfig &allocation, const BacktestConfig &backtest);

    /// The decision of an allocation on the last day of `market`, taken by
    /// replaying the strategy from the first day of the data: the same code,
    /// the same state, the same numbers as the backtest on that day (the
    /// calendar and the triggers depend on the path). `market` must not hold
    /// any day after the decision day.
    struct DecisionAt
    {
        Date as_of = 0;
        bool rebalances = false;
        /// What was decided, when it rebalances.
        std::optional<AllocationRecord> record;
        /// Weights held after the close of the decision day, in the replay.
        std::vector<Real> held;
        std::string description;
        BacktestResult run;
        /// As in `ComparedRuns`.
        std::vector<StrategyColumn> columns;
        /// The days without a portfolio up to the decision day.
        std::vector<UndefinedDay> undefined_days;
        /// For pairs_distance: the pairs alive on the decision day.
        std::vector<LivePair> pairs;
        /// For stat_arb_residual: the stocks with a model or a position.
        std::vector<LiveResidual> residuals;
    };

    DecisionAt decide_at(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest, const RunControl &control = {},
                         const FuturesBook *futures = nullptr);

    /// Runs one allocation strategy, through a `FuturesAdapter` when `roots`
    /// is given.
    BacktestResult run_strategy(const MarketData &market, Strategy &strategy, const RootMarket *roots, const BacktestConfig &backtest,
                                const RunControl &control = {});

    /// Throws unless the market and the futures book go together: a market
    /// with futures needs a book, a market without needs none.
    void check_futures(const MarketData &market, const FuturesBook *futures);

    /// A strategy and the comparison points it is always shown with (finding
    /// 13; companion, section 6.3), on the same assets, the same dates and
    /// the same costs:
    ///
    /// - the equal-weight portfolio, rebalanced on the same days, over every
    ///   asset that can be held (the selection of a script left out), and in
    ///   cash on a day when none can, or when its positions are too few for
    ///   the risk-contribution cap; for
    ///   pairs_distance, over the assets eligible for formation, from the
    ///   first formation date on; for stat_arb_residual, which has no
    ///   calendar, over the stocks quoted over the window, as their hedge is,
    ///   on the first day of each month;
    /// - buy and hold of the strategy's first weights; not for pairs_distance
    ///   and stat_arb_residual, whose first decision is the first position to
    ///   open (ADR-022, choice 9).
    ///
    /// - the strategy itself without costs, when it has costs.
    ///
    /// The total-return benchmark is a series the caller already has.
    struct ComparedRuns
    {
        BacktestResult strategy;
        std::vector<AllocationRecord> allocations;
        BacktestResult equal_weight;
        /// Absent when it would compare nothing: `buy_and_hold_omitted` then
        /// says why.
        std::optional<BacktestResult> buy_and_hold;
        std::string buy_and_hold_omitted;
        /// What the equal-weight portfolio is, when it does not follow the
        /// calendar of the strategy; else empty.
        std::string equal_weight_rule;
        /// The strategy again with no transaction cost at all: gross and net
        /// side by side (section 5.2). Absent when the run had no cost.
        std::optional<BacktestResult> gross;
        std::string description;
        /// The rebalancing days on which the strategy had no portfolio and
        /// followed its rule (hold or cash).
        std::vector<UndefinedDay> undefined_days;
        /// What the columns of the allocation weights are, with futures:
        /// the equities, then the products. Empty without futures, where
        /// they are the assets of the market.
        std::vector<StrategyColumn> columns;
        /// For pairs_distance: every pair formed, and what it did.
        std::vector<PairRecord> pairs;
        /// For stat_arb_residual: every position.
        std::vector<ResidualRecord> residuals;
    };

    /// With futures in the market, `futures` says how the products map to
    /// their contracts: the allocation then decides over products, and the
    /// contracts are held and rolled by a `FuturesAdapter` (ADR-019).
    ComparedRuns run_with_comparisons(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest,
                                      const RunControl &control = {}, const FuturesBook *futures = nullptr);

} // namespace quantBacktest

#endif
