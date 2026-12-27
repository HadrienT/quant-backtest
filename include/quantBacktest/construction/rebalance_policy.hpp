#ifndef QUANTBACKTEST_CONSTRUCTION_REBALANCE_POLICY_HPP
#define QUANTBACKTEST_CONSTRUCTION_REBALANCE_POLICY_HPP

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/data/market_data.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace quantBacktest
{

    /// When a portfolio is rebalanced on the calendar (ADR-018). Every rule is
    /// anchored on dates, never on the position of a row in the data: two runs
    /// whose data start on different days rebalance on the same dates.
    enum class CalendarRule
    {
        /// No calendar: the portfolio is built once at the end of the warm-up,
        /// then changed only by the triggers.
        None,
        /// Every `every` trading days of the data, counted from `anchor`.
        EveryNDays,
        /// The first trading day of each ISO week, month or quarter present in
        /// the data, decided at its close.
        FirstDayOfWeek,
        FirstDayOfMonth,
        FirstDayOfQuarter,
    };

    struct CalendarSchedule
    {
        CalendarRule rule = CalendarRule::None;
        Index every = 0;
        /// For `EveryNDays`: a date of the data, the first rebalancing day.
        /// The days of the data before it are never rebalancing days. Absent,
        /// the first date of the data: two runs on data that start on
        /// different days then rebalance on different dates, which is why a
        /// decision taken day by day (`decide_at`) declares it.
        std::optional<Date> anchor;
    };

    /// How the ex-ante volatility and covariance of the assets are estimated
    /// by the risk triggers, from the daily total returns that end on the
    /// decision day.
    enum class VolatilityEstimator
    {
        /// Sample covariance (or Ledoit-Wolf, as the allocation declares) of
        /// the last `window` returns.
        Window,
        /// Exponentially weighted, zero mean, decay `decay`, over the last
        /// `window` returns, the weights normalised to sum to one: the
        /// RiskMetrics estimator (J.P. Morgan and Reuters, RiskMetrics
        /// Technical Document, 1996, which sets the decay to 0.94 for daily
        /// data; as described by Gregory, The xVA Challenge, 2020, 9.3.4).
        Ewma,
    };

    struct VolatilityModel
    {
        VolatilityEstimator estimator = VolatilityEstimator::Window;
        Index window = 0;
        Real decay = 0.0;
    };

    /// What a drift trigger does once it fires.
    enum class DriftAction
    {
        /// Back to the target of the last rebalancing, every asset.
        ToTarget,
        /// The assets outside their band are brought back to the nearest edge
        /// of the band; the others are left as they are. It trades the least
        /// that puts every weight back in its band: the no-transaction region
        /// of Davis, Panas and Zariphopoulou, as analysed by Whalley and
        /// Wilmott, Mathematical Finance 7(3), 1997, section 3.3.
        ToBandEdge,
        /// A new estimation with the allocation method, as on a calendar day.
        Reestimate,
    };

    /// A tolerance band around the target weight of each asset. It fires when
    /// the weight held is further from its target than `absolute` (in weight,
    /// 0.05 for five points) or than `relative` times the target (0.25 for a
    /// quarter of it). An absent bound is NaN; at least one is given.
    struct DriftBand
    {
        Real absolute = std::numeric_limits<Real>::quiet_NaN();
        Real relative = std::numeric_limits<Real>::quiet_NaN();
        DriftAction action = DriftAction::ToTarget;
    };

    /// Where the weight taken away from an asset by a cap goes.
    enum class CapAction
    {
        /// To the other assets, in proportion to their weights, within their
        /// upper bound; what no asset can take stays in cash.
        Redistribute,
        /// To cash: the portfolio takes less risk.
        ToCash,
    };

    /// Caps the weight of an asset whose ex-ante volatility sigma is above
    /// `maximum` (annualised): its weight is multiplied by maximum / sigma, so
    /// that the position carries the risk it would carry at the cap. This is
    /// the inverse-volatility sizing of Moskowitz, Ooi and Pedersen, "Time
    /// Series Momentum", Journal of Financial Economics 104(2), 2012, section
    /// 4.1, applied as a limit.
    ///
    /// As a trigger, it fires on a held asset whose volatility is above
    /// maximum (1 + band) and has risen by more than `band` since the weight
    /// was last sized; the position is then sized again for the new
    /// volatility. The band keeps a volatility that hovers around the cap
    /// from trading every day.
    struct VolatilityCap
    {
        Real maximum = std::numeric_limits<Real>::quiet_NaN();
        Real band = std::numeric_limits<Real>::quiet_NaN();
        CapAction action = CapAction::Redistribute;
    };

    /// Caps the share of the portfolio variance carried by one asset,
    /// w_i (Sigma w)_i / (w' Sigma w), at `maximum` (Maillard, Roncalli and
    /// Teiletche, Journal of Portfolio Management 36(4), 2010, section 2).
    /// Long portfolios only, where the shares are between zero and one. As a
    /// trigger, it fires when a share held is above maximum (1 + band).
    struct RiskContributionCap
    {
        Real maximum = std::numeric_limits<Real>::quiet_NaN();
        Real band = std::numeric_limits<Real>::quiet_NaN();
        CapAction action = CapAction::Redistribute;
    };

    /// Scales the risky weights so that the ex-ante volatility of the
    /// portfolio is `target` (annualised), and fires when the volatility of
    /// what is held leaves [target (1 - band), target (1 + band)]; below the
    /// band, only if the gross limit lets the portfolio scale up by more than
    /// 1 / (1 - band). The scale
    /// is limited so that the sum of the absolute weights stays at or below
    /// `max_gross`; above one the run must allow borrowing. Harvey, Hoyle,
    /// Korgaonkar, Rattray, Sargaison and Van Hemert, "The Impact of
    /// Volatility Targeting", Journal of Portfolio Management 45(1), 2018;
    /// Moreira and Muir, "Volatility-Managed Portfolios", Journal of Finance
    /// 72(4), 2017.
    struct VolatilityTarget
    {
        Real target = std::numeric_limits<Real>::quiet_NaN();
        Real band = std::numeric_limits<Real>::quiet_NaN();
        Real max_gross = 1.0;
    };

    /// Scales each full target by the **realized** volatility of the
    /// portfolio itself (B12), where `VolatilityTarget` uses the ex-ante one
    /// of the weights of the day. The portfolio is the factor of the papers:
    /// its unscaled weights, set at each full target and drifting with the
    /// returns until the next one, without costs, whose daily return is
    /// measured on the last `window` days. The exposure is
    /// (target / volatility)^power, within `max_gross`:
    ///
    /// - power 2, the variance taken around its mean: Moreira and Muir,
    ///   "Volatility-Managed Portfolios", Journal of Finance 72(4), 2017,
    ///   whose constant c is chosen on the whole sample; here c is target²,
    ///   so that the exposure is one when the volatility is the target;
    /// - power 1, around zero: Barroso and Santa-Clara, "Momentum Has Its
    ///   Moments", Journal of Financial Economics 116(1), 2015 (126 days and
    ///   12 % a year in the paper).
    ///
    /// Nothing is held until the unscaled portfolio has `window` returns: the
    /// first target sets it, the first one after `window` days is traded.
    struct RealizedScaling
    {
        Real target = std::numeric_limits<Real>::quiet_NaN();
        Index window = 0;
        int power = 1;
        bool demean = false;
        Real max_gross = std::numeric_limits<Real>::quiet_NaN();
    };

    /// When and how a portfolio is rebalanced (ADR-018). The calendar always
    /// fires; the triggers are checked after the close of every other day,
    /// on what was known that day, unless the last rebalancing is less than
    /// `cooldown` days old.
    ///
    /// A full target (calendar, first portfolio, drift with `ToTarget` or
    /// `Reestimate`) goes through every cap, in this order: volatility cap,
    /// risk-contribution cap, volatility target. A partial rebalancing acts on
    /// what is held: the drift moves the assets out of their band to its
    /// edge, a volatility trigger sizes again the assets that fired, a
    /// volatility target that fired scales the portfolio; the
    /// risk-contribution cap, a hard limit, is then enforced on the result.
    /// Last, the change of each weight is compared with `min_trade`: a smaller
    /// change is not traded, except a full exit. Only the net difference
    /// between the new weights and what is held is ever traded.
    struct RebalancePolicy
    {
        CalendarSchedule calendar;
        std::optional<DriftBand> drift;
        std::optional<VolatilityCap> volatility_cap;
        std::optional<RiskContributionCap> risk_contribution_cap;
        std::optional<VolatilityTarget> volatility_target;
        /// Not with a volatility target: both set the exposure.
        std::optional<RealizedScaling> realized_scaling;
        /// Required by the three risk rules above.
        std::optional<VolatilityModel> volatility;
        Index cooldown = 0;
        Real min_trade = 0.0;

        bool has_risk_rules() const noexcept { return volatility_cap || risk_contribution_cap || volatility_target; }
        bool has_triggers() const noexcept { return drift || has_risk_rules(); }
    };

    /// A calendar of `every` trading days from the first date of the data,
    /// and no trigger.
    inline RebalancePolicy every_n_days(Index every)
    {
        RebalancePolicy policy;
        policy.calendar.rule = CalendarRule::EveryNDays;
        policy.calendar.every = every;
        return policy;
    }

    enum class RebalanceCause
    {
        /// The first portfolio of a run without calendar.
        Initial,
        Calendar,
        Drift,
        Volatility,
        RiskContribution,
        PortfolioVolatility,
        /// No portfolio exists on the day, and the strategy goes to cash
        /// (B13, section 4).
        Undefined,
        /// The pairs of `pairs_distance` (ADR-022): one opened, crossed, was
        /// still open at the end of its set, or was closed by an event.
        PairOpened,
        PairClosed,
        PairEnded,
        PairBroken,
        /// A position of `stat_arb_residual` (ADR-026) whose residual no
        /// longer reverts fast enough, or has no model any more. The other
        /// changes of its positions take the causes of the pairs, a stock and
        /// its hedge being one.
        ModelRejected,
        /// The hedge of the residuals set again, when it is every day: the
        /// weight held and the weight asked for.
        HedgeAdjusted,
        /// The target of an asset whose last order was not filled in full,
        /// sent again.
        Resent,
    };

    /// Why a rebalancing happened: the rule, the asset (`npos` for the
    /// portfolio or the calendar), what was observed and the limit it crossed.
    /// For a pair, `asset` and `other` are its two assets, and the observation
    /// is the difference of their normalised prices, in standard deviations. For
    /// a residual, they are the stock and its hedge, and the observation is the
    /// s-score, or the days of reversion for `ModelRejected`.
    struct RebalanceReason
    {
        RebalanceCause cause = RebalanceCause::Calendar;
        Index asset = npos;
        Real observed = std::numeric_limits<Real>::quiet_NaN();
        Real limit = std::numeric_limits<Real>::quiet_NaN();
        Index other = npos;
    };

    const char *cause_name(RebalanceCause cause) noexcept;

    /// Throws an `Error` that says what is wrong with the policy.
    void validate(const RebalancePolicy &policy, Index lookback);

    /// The policy in English, for the conventions of a run.
    std::string describe(const RebalancePolicy &policy);

    /// True when `day` is a rebalancing day of the calendar. Reads only the
    /// dates up to `day`.
    bool calendar_fires(const CalendarSchedule &calendar, std::span<const Date> dates, Index day);

    /// The last date on or before the same day of the month, `months` earlier
    /// than `day`: how a duration in months is counted back, here and in the
    /// strategy scripts. `npos` when that is before the first date.
    Index months_before(std::span<const Date> dates, Index day, Index months);

    /// Ex-ante covariance of the daily total returns of `assets`, over the
    /// returns that end on `day`, as the model declares; `ledoit_wolf` is the
    /// estimator of the allocation, used by the window estimator. Row-major,
    /// assets x assets, not annualised. Throws if an asset is not quoted on
    /// every day of the window.
    std::vector<Real> ex_ante_covariance(const MarketView &market, std::span<const Index> assets, const VolatilityModel &model, bool ledoit_wolf);

    /// Volatility of each asset (annualised) from a covariance matrix of
    /// `assets` x `assets` daily returns.
    std::vector<Real> volatilities(std::span<const Real> covariance, Index assets, Real periods_per_year);

    /// Takes `freed` (a weight, positive) away from nobody and gives it to the
    /// receivers, in proportion to their weights, without any of them going
    /// above `upper`; what cannot be placed is returned (it stays in cash).
    /// Receivers are the positive weights whose `receives` flag is set.
    Real redistribute(std::span<Real> weights, Real freed, std::span<const std::uint8_t> receives, Real upper);

    /// Fewer than 1 / maximum positions: no portfolio of them respects the
    /// risk-contribution cap.
    class TooFewPositions : public Error
    {
      public:
        explicit TooFewPositions(const std::string &message)
            : Error(message) {}
    };

    /// Brings every share of the variance above `maximum` back to it, the
    /// weight taken away going where `action` says, to the assets whose
    /// `receives` flag is set (all of them when it is empty); long weights
    /// only. The causes are appended to `reasons` (asset indices taken from
    /// `assets`). Throws `TooFewPositions` with fewer than 1 / maximum
    /// positive weights (the shares sum to one, whatever goes to cash). With a
    /// cap of 1 / n, to 0.1 %, it gives equal risk contributions at once, as
    /// large as the action allows. Throws an `Error` when it does not
    /// converge.
    void cap_risk_contributions(std::span<Real> weights, std::span<const Real> covariance, Real maximum, CapAction action, Real upper,
                                std::span<const std::uint8_t> receives, std::span<const Index> assets, std::vector<RebalanceReason> *reasons);

    /// The annualised volatility of daily returns: the square root of
    /// `periods_per_year` times the mean of their squared deviations, from
    /// their mean or from zero.
    Real realized_volatility(std::span<const Real> returns, bool demean, Real periods_per_year);

    /// Scales the weights by (target / volatility)^power, the sum of their
    /// absolute values staying at or below the gross limit (a volatility of
    /// zero scales to that limit). Appends a reason each time, with the
    /// volatility measured: whether the scale is one is not a cause.
    void scale_to_realized(std::span<Real> weights, Real volatility, const RealizedScaling &scaling, std::vector<RebalanceReason> *reasons);

    /// Scales the weights so that the portfolio volatility is the target,
    /// within the gross limit. Appends a reason each time the volatility is
    /// measured (above zero), with that volatility: whether the scale is one
    /// is not a cause.
    void scale_to_volatility(std::span<Real> weights, std::span<const Real> covariance, const VolatilityTarget &target, Real periods_per_year,
                             std::vector<RebalanceReason> *reasons);

} // namespace quantBacktest

#endif
