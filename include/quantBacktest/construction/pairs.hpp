#ifndef QUANTBACKTEST_CONSTRUCTION_PAIRS_HPP
#define QUANTBACKTEST_CONSTRUCTION_PAIRS_HPP

#include "quantBacktest/construction/rebalance_policy.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/data/market_data.hpp"

#include <limits>
#include <optional>
#include <string>
#include <vector>

// Pairs trading: Gatev, Goetzmann and Rouwenhorst (2006), "Pairs Trading:
// Performance of a Relative-Value Arbitrage Rule", Review of Financial Studies
// 19(3), 797-827. The sections and pages below are those of the version of
// February 2006 (Yale ICF working paper 08-03). The rules, and where they
// depart from the paper, are in ADR-022 (blueprint/decisions.md).
//
// A pair holds a position opened at one threshold until another is reached.
// Its side is a fold over the past data: a function of the rows from the start
// of its formation period to the day, never of the book or of the fills.

namespace quantBacktest
{

    /// What one day says to a latch: the side it opens (+1, -1, or 0 for
    /// none), and which sides it closes.
    struct LatchSignal
    {
        int opens = 0;
        bool closes_long = false;
        bool closes_short = false;
    };

    /// The side after one day, from the side before it (ADR-022, point 1): the
    /// side that opens that day; else none, if the side before closes that
    /// day; else the side before.
    int latch_step(int side, const LatchSignal &signal) noexcept;

    /// What the difference `d` of the two normalised prices says (section 2.2,
    /// p. 11-12: a position opens "when prices diverge by more than two
    /// historical standard deviations" and is unwound "at the next crossing of
    /// the prices"). Side +1 is long the first asset and short the second; a
    /// side opens only if the asset it sells short can be borrowed. Prices that
    /// meet exactly have crossed: a difference under 1e-12, what rounding can
    /// leave of zero, closes both sides.
    LatchSignal pair_signal(Real d, Real sigma, Real open_at, bool first_borrowable, bool second_borrowable) noexcept;

    /// The total return index of an asset, 1 on a base day on which it was
    /// quoted. A missing close is never filled in: the next quoted close takes
    /// the whole return since the last quoted one, with the splits and the
    /// dividends of the gap, as the holder of a share gets it (ADR-022,
    /// point 2):
    ///
    ///     (Q_t P_t + sum of Q_k D_k) / P_s
    ///
    /// where s is the last quoted day, k runs over the days after s up to t,
    /// and Q_k is the product of the split ratios from s to k.
    class TotalReturnIndex
    {
      public:
        explicit TotalReturnIndex(Real base_close) noexcept
            : last_(base_close) {}

        /// `s` is the day after the last one given, or after the base.
        void advance(const MarketView &market, Index s, Index asset);

        /// The index on the last quoted day.
        Real level() const noexcept { return level_; }
        /// Whether the last day given has a close.
        bool quoted() const noexcept { return quoted_; }

      private:
        Real last_;
        Real level_ = 1.0;
        /// Shares held for one share of the last quoted day, and the
        /// dividends received since, in currency per such share.
        Real shares_ = 1.0;
        Real received_ = 0.0;
        bool quoted_ = true;
    };

    /// A period that ends on a day, in trading days or in calendar months.
    struct Period
    {
        Index count = 0;
        bool months = false;
    };

    /// The day the period that ends on `day` starts from, its base: the last
    /// date on or before `day` minus the period. `npos` before the first date.
    Index period_base(std::span<const Date> dates, Index day, const Period &period);

    /// "12 months", "252 trading days".
    std::string describe(const Period &period);

    /// Where the normalised prices compared while trading start from. The
    /// paper does not say (section 2.1, p. 10).
    enum class PairNormalization
    {
        /// From the base of the formation period, as those that matched the
        /// pair.
        Formation,
        /// From the formation day: both are 1 there.
        Trading,
    };

    struct PairsConfig
    {
        /// 12 months in the paper (section 2, p. 10).
        Period formation;
        /// How many rebalancings a set of pairs is traded, and so how many
        /// sets are alive at once: 6, with a monthly calendar, in the paper
        /// (section 2, p. 10; section 2.3, p. 13-14).
        Index trading = 0;
        /// Pairs in each set: 5 or 20 in the paper (section 2.2, p. 11).
        Index pairs = 0;
        /// Opens beyond that many standard deviations of the formation
        /// period: 2 in the paper (section 2.2, p. 11-12).
        Real open_at = 0.0;
        PairNormalization normalized = PairNormalization::Formation;
    };

    /// Throws an `Error` that says what is wrong. The calendar must give the
    /// formation days whatever the first date of the data.
    void validate(const PairsConfig &config, const RebalancePolicy &policy);

    /// The method, the paper, every parameter under its name in a strategy
    /// script, and every rule, in English, for the conventions of a run.
    std::string describe(const PairsConfig &config);

    /// The two rules on which the paper is silent, printed in the read-back
    /// and in the conventions (ADR-022, choices 5 and 6).
    inline constexpr const char *kPairBrokenRule =
        "a pair closed by an event (a leg delisted, out of the universe, or a short leg that can no longer be borrowed) does not open again before its "
        "set ends (the paper does not say)";
    inline constexpr const char *kPairReversalRule =
        "a difference that jumps from beyond one threshold to beyond the other in one day reverses the position that day (the paper does not say)";
    /// What the strategy does with an order the engine did not fill.
    inline constexpr const char *kPairResentRule =
        "an order that is not filled in full is sent again at the next close with a quote, but not one cut because the asset cannot be borrowed (the "
        "pair closes) nor one rounded to whole shares";

    /// Two assets matched on their normalised prices, the first before the
    /// second in the order of the assets.
    struct FormedPair
    {
        Index first = 0;
        Index second = 0;
        /// Sum of the squared differences of the two normalised prices over
        /// the formation period.
        Real distance = 0.0;
        /// Sample standard deviation (n - 1) of that difference over the n
        /// days after the base, whose own difference is zero by construction.
        Real sigma = 0.0;
    };

    /// True when pairs are formed on the last day of `market`: a rebalancing
    /// day of the calendar whose formation period starts in the data. The
    /// earlier ones are the warm-up.
    bool forms_pairs(const MarketView &market, const PairsConfig &config, const CalendarSchedule &calendar);

    /// The assets that can be matched on the last day of `market`: in the
    /// universe that day, and quoted on every day of the formation period, its
    /// base included ("we screen out all stocks [...] that have one or more
    /// days with no trade", section 2.1, p. 10). The period must start in the
    /// data.
    std::vector<Index> formation_eligible(const MarketView &market, const PairsConfig &config);

    /// The closest pairs on the last day of `market`, the closest first, at
    /// most `config.pairs` of them (section 2.1, p. 10): each eligible asset is
    /// matched with the one at the smallest distance, and two assets matched
    /// with each other are one pair. Equalities go to the first assets. A pair
    /// whose standard deviation is under 1e-12, the same series twice up to
    /// rounding, is skipped.
    std::vector<FormedPair> form_pairs(const MarketView &market, const PairsConfig &config, std::span<const Index> eligible);

    /// A pair of a live set, after the close of the last day read.
    struct PairState
    {
        FormedPair pair;
        TotalReturnIndex first;
        TotalReturnIndex second;
        /// +1: long the first asset, short the second. -1: the other way.
        int side = 0;
        /// Closed by an event: out until its set ends.
        bool broken = false;
        /// The difference of the two normalised prices over `sigma`; NaN on a
        /// day without both closes, and for a broken pair.
        Real spread = std::numeric_limits<Real>::quiet_NaN();
    };

    /// A pair that changed side, and why: `PairOpened`, `PairClosed`,
    /// `PairEnded` or `PairBroken`. A reversal is a closing then an opening.
    struct PairChange
    {
        /// Its position in the set.
        Index pair = 0;
        RebalanceCause cause = RebalanceCause::PairOpened;
        /// The side opened, or the side closed.
        int side = 0;
        Real spread = std::numeric_limits<Real>::quiet_NaN();
    };

    /// The pairs formed on one day, and their sides day after day. Formed with
    /// the view of the formation day, then given the view of each day after it,
    /// in order: it reads nothing else.
    class PairSet
    {
      public:
        /// Forms the pairs on the last day of `market`; every side is 0.
        /// Throws `Undefined` when there are fewer than `config.pairs`.
        PairSet(const MarketView &market, const PairsConfig &config);

        /// The close of the next day. The changes of side are appended to
        /// `changes`, in the order of the pairs. The set ends on the
        /// `trading`-th rebalancing day after its formation.
        void advance(const MarketView &market, const CalendarSchedule &calendar, std::vector<PairChange> &changes);

        /// Closes every pair now.
        void end(std::vector<PairChange> &changes);

        bool ended() const noexcept { return ended_; }
        Index formed() const noexcept { return formed_; }
        /// How many assets could be matched on the formation day.
        Index eligible() const noexcept { return eligible_; }
        const std::vector<PairState> &pairs() const noexcept { return pairs_; }

      private:
        PairsConfig config_;
        Index formed_;
        Index day_;
        Index eligible_ = 0;
        Index rebalancings_ = 0;
        bool ended_ = false;
        std::vector<PairState> pairs_;
    };

    /// The set formed on day `formed`, after the close of day `day`, computed
    /// again from the data alone: the definition of the state of a pair
    /// (ADR-022, point 1). The strategy keeps its sets from one day to the
    /// next, a cache of this function. A formation later than `formed` is not
    /// looked at: with `OnUndefined::Cash`, one that fails ends every set.
    PairSet fold_pairs(const MarketData &market, const EventIndex &events, const PairsConfig &config, const CalendarSchedule &calendar, Index formed,
                       Index day);

    /// One position of a pair, from the day its opening was decided to the
    /// day its end was, and the cause of that end.
    struct PairOpening
    {
        int side = 0;
        Date opened = 0;
        /// Absent while it is open.
        std::optional<Date> closed;
        RebalanceCause cause = RebalanceCause::PairClosed;
    };

    /// What a run did with one pair.
    struct PairRecord
    {
        Date formed = 0;
        FormedPair pair;
        std::vector<PairOpening> openings;
    };

    /// A pair that can trade on the day of a decision: in a live set, not
    /// broken.
    struct LivePair
    {
        Date formed = 0;
        FormedPair pair;
        int side = 0;
        /// When the position it holds was decided.
        std::optional<Date> opened;
        Real spread = std::numeric_limits<Real>::quiet_NaN();
    };

} // namespace quantBacktest

#endif
