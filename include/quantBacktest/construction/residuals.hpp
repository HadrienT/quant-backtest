#ifndef QUANTBACKTEST_CONSTRUCTION_RESIDUALS_HPP
#define QUANTBACKTEST_CONSTRUCTION_RESIDUALS_HPP

#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/construction/rebalance_policy.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/data/market_data.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Residual statistical arbitrage: Avellaneda and Lee (2010), "Statistical
// arbitrage in the US equities market", Quantitative Finance 10(7), 761-782.
// The sections, equations and pages below are those of the authors' copy of
// June 16, 2009. The version written here is the one of the sector ETFs
// (sections 2.3 and 4): each stock has one factor, the ETF of its sector, which is
// also its hedge. The rules, and where they depart from the paper, are in
// ADR-026 (blueprint/decisions.md).
//
// The side of a stock is a fold over the past data (ADR-022, point 1): a
// function of the rows from the first one to the day, never of the book or of
// the fills.

namespace quantBacktest
{

    struct ResidualConfig
    {
        /// Daily returns the regressions read: 60 in the paper (section 3,
        /// p. 17; section 5, p. 21).
        Index window = 0;
        /// The model of a stock is kept when its residual reverts in fewer
        /// trading days than this: 1 / kappa < 30 days in the paper, which
        /// writes kappa > 252 / 30 (section 4, p. 18; appendix, p. 45).
        Real reversion = 0.0;
        /// Equation 16, p. 18-19. A long opens under minus `open_long` and
        /// closes above minus `close_long`; a short opens above `open_short`
        /// and closes under `close_short`. 1.25, 1.25, 0.50 and 0.75.
        Real open_long = 0.0;
        Real open_short = 0.0;
        Real close_long = 0.0;
        Real close_short = 0.0;
        /// The equilibrium means are taken around their mean over the stocks
        /// whose model is kept that day ("centered means", appendix, p. 46).
        bool centered = false;
        /// The stock leg of a position, as a fraction of the value: 2 / 100 in
        /// the paper, for a leverage of 2 + 2 over 100 longs and 100 shorts
        /// (section 5).
        Real size = 0.0;
        /// The sector of each stock (negative: none), one per column of the
        /// data or, `sectors_by_date`, a row of them per date.
        std::vector<std::int64_t> sectors;
        bool sectors_by_date = false;
        /// The sector each hedging asset stands for, negative for an asset
        /// that is no hedge, in the codes of `sectors`. An asset with a sector
        /// here is never traded for its own residual.
        std::vector<std::int64_t> hedges;
        bool hedges_by_date = false;
    };

    /// Throws an `Error` that says what is wrong.
    void validate(const ResidualConfig &config, const RebalancePolicy &policy);

    /// The method, the paper, every parameter under its name in a strategy
    /// script, and every rule, in English, for the conventions of a run.
    std::string describe(const ResidualConfig &config);

    /// What the paper does not say, printed in the read-back and in the
    /// conventions.
    inline constexpr const char *kResidualBrokenRule =
        "a position closed by an event (its stock or its hedge delisted or out of the universe, a short leg that can no longer be borrowed, a change of "
        "sector) may open again from the next day on (the paper does not say)";
    inline constexpr const char *kResidualGapRule =
        "a missing close is never filled in: that day nothing changes, and from the next quote on the stock has no model until its window is full again, "
        "which closes its position (the paper does not say)";
    inline constexpr const char *kResidualResentRule =
        "an order that is not filled in full is sent again at the next close with a quote, but not one cut because the asset cannot be borrowed (the "
        "position closes) nor one rounded to whole shares";

    /// The residual of a stock as an Ornstein-Uhlenbeck process (appendix,
    /// p. 44-45), on the last day of its window.
    struct ResidualModel
    {
        /// Of the regression of the returns of the stock on those of the
        /// hedge, with a constant.
        Real beta = 0.0;
        /// The equilibrium mean m = a / (1 - b) of the cumulated residual,
        /// which is itself zero on the last day.
        Real mean = 0.0;
        /// sqrt(Var(zeta) / (1 - b^2)).
        Real sigma = 0.0;
        /// 1 / kappa in trading days: -1 / log(b).
        Real reversion = 0.0;
    };

    /// Fits the model on the returns of a window. Nothing when there is none:
    /// a hedge that does not move, a residual that is zero up to rounding, or
    /// a cumulated residual that does not revert (b outside (0, 1)). At least
    /// 5 returns, without a missing one.
    std::optional<ResidualModel> fit_residual(std::span<const Real> stock, std::span<const Real> hedge);

    /// What the s-score says (equation 16). `long_allowed` and `short_allowed`:
    /// the short leg of that side can be borrowed today.
    LatchSignal residual_signal(Real score, const ResidualConfig &config, bool long_allowed, bool short_allowed) noexcept;

    /// The hedge of each asset on the last day of `market`; `npos` for an
    /// asset that is a hedge itself, has no sector, or whose sector has no
    /// hedge. Throws when two assets stand for one sector.
    std::vector<Index> residual_hedges(const MarketView &market, const ResidualConfig &config);

    /// A stock after the close of the last day read.
    struct ResidualState
    {
        /// +1: long the stock, short `beta` of the hedge. -1: the other way.
        int side = 0;
        /// Those of the position when there is one, both fixed when it opened;
        /// else those of today.
        Index hedge = npos;
        Real beta = std::numeric_limits<Real>::quiet_NaN();
        /// Whether the stock has a model today, reverting fast enough, and
        /// its s-score and speed; NaN without one.
        bool modelled = false;
        Real score = std::numeric_limits<Real>::quiet_NaN();
        Real reversion = std::numeric_limits<Real>::quiet_NaN();
    };

    /// A stock that changed side, and why: `PairOpened`, `PairClosed`,
    /// `PairBroken` or `ModelRejected`. A reversal is a closing then an
    /// opening.
    struct ResidualChange
    {
        Index stock = 0;
        Index hedge = 0;
        RebalanceCause cause = RebalanceCause::PairOpened;
        /// The side opened, or the side closed.
        int side = 0;
        /// The s-score; for `ModelRejected`, the days of reversion, NaN when
        /// the stock has no model at all.
        Real observed = std::numeric_limits<Real>::quiet_NaN();
        Real limit = std::numeric_limits<Real>::quiet_NaN();
    };

    /// The sides of every stock, day after day. Given the view of each day
    /// from the first one, in order: it reads nothing else.
    class ResidualBook
    {
      public:
        explicit ResidualBook(const ResidualConfig &config);

        /// The close of the next day. The changes of side are appended to
        /// `changes`, in the order of the stocks.
        void advance(const MarketView &market, std::vector<ResidualChange> &changes);

        const std::vector<ResidualState> &stocks() const noexcept { return stocks_; }
        /// How many stocks have a model that is kept, today.
        Index modelled() const noexcept { return modelled_; }

        /// The weight of every asset, at the initial size of the open
        /// positions: +-size for a stock, minus the sum of side x beta x size
        /// for a hedge.
        std::vector<Real> weights() const;

      private:
        void readReturns(const MarketView &market);
        void fitModels(const MarketView &market, const std::vector<Index> &hedges);

        ResidualConfig config_;
        Index days_ = 0;
        Index modelled_ = 0;
        std::vector<ResidualState> stocks_;
        /// The returns of the last `window` days, one row per asset, each
        /// return being written twice so that a window is contiguous.
        std::vector<Real> returns_;
        /// The beta of today of each stock with a model, kept or not.
        std::vector<Real> today_;
        /// How many returns in a row each asset has, up to today.
        std::vector<Index> run_;
    };

    /// The sides after the close of day `day`, computed again from the data
    /// alone: the definition of the state (ADR-022, point 1). The strategy
    /// keeps its book from one day to the next, a cache of this function.
    ResidualBook fold_residuals(const MarketData &market, const EventIndex &events, const ResidualConfig &config, Index day);

    /// The stocks that could have a model on the last day of `market`: in the
    /// universe and quoted over the whole window, as is their hedge.
    std::vector<Index> residual_eligible(const MarketView &market, const ResidualConfig &config);

    /// One position of a run.
    struct ResidualRecord
    {
        Index stock = 0;
        Index hedge = 0;
        int side = 0;
        Real beta = 0.0;
        /// The s-score that opened it.
        Real score = 0.0;
        Date opened = 0;
        /// Absent while it is open.
        std::optional<Date> closed;
        RebalanceCause cause = RebalanceCause::PairClosed;
    };

    /// A stock on the day of a decision: one with a model that is kept, or
    /// with an open position.
    struct LiveResidual
    {
        Index stock = 0;
        ResidualState state;
        std::optional<Date> opened;
    };

} // namespace quantBacktest

#endif
