#include "quantBacktest/construction/rebalance_policy.hpp"

#include "quantBacktest/construction/covariance.hpp"
#include "quantBacktest/construction/optimizer.hpp"
#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

namespace quantBacktest
{

    namespace
    {

        std::chrono::year_month_day civil(Date date)
        {
            return std::chrono::year_month_day{std::chrono::sys_days{std::chrono::days{date}}};
        }

        // Monday-based week number: 1970-01-01 was a Thursday, so the Monday
        // of its week is day -3.
        long weekOf(Date date)
        {
            const long shifted = static_cast<long>(date) + 3;
            return shifted >= 0 ? shifted / 7 : -((-shifted + 6) / 7);
        }

        long monthOf(Date date)
        {
            const auto ymd = civil(date);
            return static_cast<long>(static_cast<int>(ymd.year())) * 12 + static_cast<long>(static_cast<unsigned>(ymd.month())) - 1;
        }

        long quarterOf(Date date)
        {
            return monthOf(date) / 3;
        }

        std::string percent(Real x)
        {
            char text[32];
            std::snprintf(text, sizeof(text), "%g %%", 100.0 * x);
            return text;
        }

        bool positiveFinite(Real x)
        {
            return std::isfinite(x) && x > 0.0;
        }

        bool nonNegativeFinite(Real x)
        {
            return std::isfinite(x) && x >= 0.0;
        }

        Real portfolioVariance(std::span<const Real> weights, std::span<const Real> covariance)
        {
            return portfolio_variance({covariance.data(), weights.size(), weights.size()}, weights);
        }

    } // namespace

    const char *cause_name(RebalanceCause cause) noexcept
    {
        switch (cause)
        {
            case RebalanceCause::Initial:
                return "initial";
            case RebalanceCause::Calendar:
                return "calendar";
            case RebalanceCause::Drift:
                return "drift";
            case RebalanceCause::Volatility:
                return "volatility";
            case RebalanceCause::RiskContribution:
                return "risk_contribution";
            case RebalanceCause::PortfolioVolatility:
                return "portfolio_volatility";
            case RebalanceCause::Undefined:
                return "undefined";
            case RebalanceCause::PairOpened:
                return "pair_opened";
            case RebalanceCause::PairClosed:
                return "pair_closed";
            case RebalanceCause::PairEnded:
                return "pair_ended";
            case RebalanceCause::PairBroken:
                return "pair_broken";
            case RebalanceCause::ModelRejected:
                return "model_rejected";
            case RebalanceCause::HedgeAdjusted:
                return "hedge_adjusted";
            case RebalanceCause::Resent:
                return "resent";
        }
        return "";
    }

    void validate(const RebalancePolicy &policy, Index lookback)
    {
        const CalendarSchedule &calendar = policy.calendar;
        if (calendar.rule == CalendarRule::EveryNDays && calendar.every == 0)
        {
            throw Error("the rebalancing period must be at least 1 day");
        }
        if (policy.drift)
        {
            const DriftBand &d = *policy.drift;
            const bool absolute = !is_missing(d.absolute);
            const bool relative = !is_missing(d.relative);
            if (!absolute && !relative)
            {
                throw Error("a drift band needs an absolute or a relative width");
            }
            if ((absolute && !positiveFinite(d.absolute)) || (relative && !positiveFinite(d.relative)))
            {
                throw Error("the widths of a drift band must be positive");
            }
        }
        if (policy.volatility_cap)
        {
            if (!positiveFinite(policy.volatility_cap->maximum) || !nonNegativeFinite(policy.volatility_cap->band))
            {
                throw Error("a volatility cap needs a positive maximum and a band of zero or more");
            }
        }
        if (policy.risk_contribution_cap)
        {
            const RiskContributionCap &c = *policy.risk_contribution_cap;
            if (!positiveFinite(c.maximum) || c.maximum > 1.0 || !nonNegativeFinite(c.band))
            {
                throw Error("a risk-contribution cap needs a maximum share in (0, 1] and a band of zero or more");
            }
        }
        if (policy.volatility_target)
        {
            const VolatilityTarget &v = *policy.volatility_target;
            if (!positiveFinite(v.target) || !nonNegativeFinite(v.band) || v.band >= 1.0 || !positiveFinite(v.max_gross))
            {
                throw Error("a volatility target needs a positive target, a band in [0, 1) and a positive gross limit");
            }
        }
        if (policy.realized_scaling)
        {
            const RealizedScaling &r = *policy.realized_scaling;
            if (!positiveFinite(r.target) || r.window < 2 || (r.power != 1 && r.power != 2) || !positiveFinite(r.max_gross))
            {
                throw Error("a scaling by the realized volatility needs a positive target, a window of at least 2 returns, a power of 1 or 2 and a "
                            "positive gross limit");
            }
            if (policy.volatility_target)
            {
                throw Error("a portfolio is scaled by its ex-ante volatility or by its realized volatility, not both");
            }
            if (calendar.rule == CalendarRule::None)
            {
                throw Error("a scaling by the realized volatility needs a rebalancing calendar: the unscaled portfolio is measured between its "
                            "rebalancings");
            }
        }
        if (policy.has_risk_rules())
        {
            if (!policy.volatility)
            {
                throw Error("the volatility cap, the risk-contribution cap and the volatility target need a volatility estimator");
            }
            const VolatilityModel &model = *policy.volatility;
            if (model.window < 2 || model.window > lookback)
            {
                throw Error("the window of the volatility estimator must hold at least 2 returns and no more than the estimation window (" +
                            std::to_string(lookback) + ")");
            }
            if (model.estimator == VolatilityEstimator::Ewma && !(model.decay > 0.0 && model.decay < 1.0))
            {
                throw Error("the decay of an exponentially weighted estimator must be strictly between 0 and 1");
            }
        }
        if (!nonNegativeFinite(policy.min_trade) || policy.min_trade >= 1.0)
        {
            throw Error("the minimum trade must be a weight in [0, 1)");
        }
        if (calendar.rule == CalendarRule::None && !policy.has_triggers())
        {
            throw Error("a portfolio without a rebalancing calendar needs at least one trigger, or it is never rebalanced");
        }
    }

    std::string describe(const RebalancePolicy &policy)
    {
        std::string text;
        const CalendarSchedule &c = policy.calendar;
        switch (c.rule)
        {
            case CalendarRule::None:
                text = "built once after the warm-up, then rebalanced only by its triggers";
                break;
            case CalendarRule::EveryNDays:
                text = "rebalanced every " + std::to_string(c.every) + " trading days counted from " +
                       (c.anchor ? format_date(*c.anchor) : std::string("the first date of the data"));
                break;
            case CalendarRule::FirstDayOfWeek:
                text = "rebalanced on the first trading day of each week";
                break;
            case CalendarRule::FirstDayOfMonth:
                text = "rebalanced on the first day of each month";
                break;
            case CalendarRule::FirstDayOfQuarter:
                text = "rebalanced on the first trading day of each quarter";
                break;
        }
        if (policy.drift)
        {
            const DriftBand &d = *policy.drift;
            text += "; also when a weight drifts from its target by more than ";
            if (!is_missing(d.absolute))
            {
                text += percent(d.absolute) + " of the portfolio";
            }
            if (!is_missing(d.absolute) && !is_missing(d.relative))
            {
                text += " or ";
            }
            if (!is_missing(d.relative))
            {
                text += percent(d.relative) + " of the target";
            }
            text += d.action == DriftAction::ToTarget     ? ", then back to the target"
                    : d.action == DriftAction::ToBandEdge ? ", then back to the edge of the band (Whalley and Wilmott 1997)"
                                                          : ", then estimated again";
        }
        const auto where = [](CapAction action)
        { return action == CapAction::Redistribute ? "the excess going to the other assets in proportion" : "the excess going to cash"; };
        if (policy.volatility_cap)
        {
            text += "; an asset more volatile than " + percent(policy.volatility_cap->maximum) +
                    " a year is scaled down by the cap over its volatility (Moskowitz, Ooi and Pedersen 2012), " + where(policy.volatility_cap->action) +
                    ", band " + percent(policy.volatility_cap->band);
        }
        if (policy.risk_contribution_cap)
        {
            text += "; no asset carries more than " + percent(policy.risk_contribution_cap->maximum) +
                    " of the portfolio variance (Maillard, Roncalli and Teiletche 2010), " + where(policy.risk_contribution_cap->action) + ", band " +
                    percent(policy.risk_contribution_cap->band);
        }
        if (policy.volatility_target)
        {
            const VolatilityTarget &v = *policy.volatility_target;
            text += "; scaled to an ex-ante volatility of " + percent(v.target) + " a year (Harvey et al. 2018), rebalanced outside ±" + percent(v.band) +
                    " of it, gross exposure at most " + percent(v.max_gross);
        }
        if (policy.realized_scaling)
        {
            const RealizedScaling &r = *policy.realized_scaling;
            text += r.power == 2 ? "; scaled by the square of " + percent(r.target) +
                                       " over the realized volatility of its own unscaled daily returns, around their mean, over the last " +
                                       std::to_string(r.window) + " days (Moreira and Muir 2017)"
                                 : "; scaled by " + percent(r.target) + " over the realized volatility of its own unscaled daily returns, around zero, over the last " +
                                       std::to_string(r.window) + " days (Barroso and Santa-Clara 2015)";
            text += ", gross exposure at most " + percent(r.max_gross) + "; nothing is held before the unscaled portfolio has " + std::to_string(r.window) +
                    " daily returns";
        }
        if (policy.volatility)
        {
            const VolatilityModel &m = *policy.volatility;
            char decay[32];
            std::snprintf(decay, sizeof(decay), "%g", m.decay);
            text += m.estimator == VolatilityEstimator::Ewma
                        ? "; risk estimated with an exponentially weighted covariance, decay " + std::string(decay) + ", over " + std::to_string(m.window) +
                              " daily returns (RiskMetrics 1996)"
                        : "; risk estimated over the last " + std::to_string(m.window) + " daily returns";
        }
        if (policy.cooldown > 0)
        {
            text += "; triggers ignored for " + std::to_string(policy.cooldown) + " trading days after a rebalancing";
        }
        if (policy.min_trade > 0.0)
        {
            text += "; a weight that would change by less than " + percent(policy.min_trade) + " is not traded, unless the position is closed";
        }
        return text;
    }

    bool calendar_fires(const CalendarSchedule &calendar, std::span<const Date> dates, Index day)
    {
        const Date today = dates[day];
        switch (calendar.rule)
        {
            case CalendarRule::None:
                return false;
            case CalendarRule::EveryNDays:
            {
                const Date anchor = calendar.anchor.value_or(dates.front());
                if (anchor < dates.front())
                {
                    throw Error("the rebalancing anchor " + format_date(anchor) + " is before the first date of the data (" + format_date(dates.front()) +
                                "): the trading days in between are unknown");
                }
                if (today < anchor)
                {
                    return false;
                }
                const auto first = dates.begin();
                const auto found = std::lower_bound(first, first + static_cast<std::ptrdiff_t>(day) + 1, anchor);
                if (*found != anchor)
                {
                    throw Error("the rebalancing anchor " + format_date(anchor) + " is not a date of the data");
                }
                const Index elapsed = day - static_cast<Index>(found - first);
                return elapsed % calendar.every == 0;
            }
            case CalendarRule::FirstDayOfWeek:
                return day > 0 && weekOf(today) != weekOf(dates[day - 1]);
            case CalendarRule::FirstDayOfMonth:
                return day > 0 && monthOf(today) != monthOf(dates[day - 1]);
            case CalendarRule::FirstDayOfQuarter:
                return day > 0 && quarterOf(today) != quarterOf(dates[day - 1]);
        }
        return false;
    }

    Index months_before(std::span<const Date> dates, Index day, Index months)
    {
        using namespace std::chrono;
        const year_month_day ymd = civil(dates[day]);
        if (static_cast<std::int64_t>(months) >= 12 * static_cast<std::int64_t>(static_cast<int>(ymd.year())))
        {
            // Before year 1: std::chrono would wrap a year out of its range.
            return npos;
        }
        const year_month target = year_month{ymd.year(), ymd.month()} - std::chrono::months{static_cast<std::int64_t>(months)};
        const year_month_day_last last{target.year(), month_day_last{target.month()}};
        const std::chrono::day d = std::min(ymd.day(), last.day());
        const Date limit = static_cast<Date>(sys_days{target.year() / target.month() / d}.time_since_epoch().count());
        const std::span<const Date> known = dates.first(day + 1);
        const auto it = std::upper_bound(known.begin(), known.end(), limit);
        return it == known.begin() ? npos : static_cast<Index>(it - known.begin()) - 1;
    }

    std::vector<Real> ex_ante_covariance(const MarketView &market, std::span<const Index> assets, const VolatilityModel &model, bool ledoit_wolf)
    {
        const Index t = market.day();
        const Index n = model.window;
        const Index m = assets.size();
        if (t < n)
        {
            throw Error("the volatility window needs " + std::to_string(n) + " returns before " + format_date(market.date(t)));
        }
        std::vector<Real> returns(n * m);
        for (Index k = 0; k < n; ++k)
        {
            const Index s = t - n + 1 + k;
            for (Index j = 0; j < m; ++j)
            {
                const Index i = assets[j];
                const Real before = market.close(s - 1, i);
                const Real after = market.close(s, i);
                if (is_missing(before) || is_missing(after))
                {
                    throw Error("asset " + std::to_string(i) + " is not quoted on every day of the " + std::to_string(n) +
                                "-day volatility window that ends on " + format_date(market.date(t)) + ": its risk cannot be estimated");
                }
                returns[k * m + j] = market.split_ratio(s, i) * (after + market.dividend(s, i)) / before - 1.0;
            }
        }
        if (model.estimator == VolatilityEstimator::Window)
        {
            const MatrixView view{returns.data(), n, m};
            return (ledoit_wolf ? ledoit_wolf_covariance(view) : sample_covariance(view)).matrix;
        }
        // RiskMetrics: zero mean, weights decay^(age), normalised.
        std::vector<Real> covariance(m * m, 0.0);
        Real total = 0.0;
        Real weight = 1.0;
        for (Index age = 0; age < n; ++age)
        {
            const Index k = n - 1 - age;
            for (Index a = 0; a < m; ++a)
            {
                for (Index b = 0; b <= a; ++b)
                {
                    covariance[a * m + b] += weight * returns[k * m + a] * returns[k * m + b];
                }
            }
            total += weight;
            weight *= model.decay;
        }
        for (Index a = 0; a < m; ++a)
        {
            for (Index b = 0; b <= a; ++b)
            {
                covariance[a * m + b] /= total;
                covariance[b * m + a] = covariance[a * m + b];
            }
        }
        return covariance;
    }

    std::vector<Real> volatilities(std::span<const Real> covariance, Index assets, Real periods_per_year)
    {
        std::vector<Real> out(assets);
        for (Index i = 0; i < assets; ++i)
        {
            out[i] = std::sqrt(covariance[i * assets + i] * periods_per_year);
        }
        return out;
    }

    Real redistribute(std::span<Real> weights, Real freed, std::span<const std::uint8_t> receives, Real upper)
    {
        // Water-filling: share in proportion to the weights, clip at the
        // bound, share the rest among those still below it.
        std::vector<std::uint8_t> open(weights.size());
        for (Index i = 0; i < weights.size(); ++i)
        {
            open[i] = receives[i] != 0 && weights[i] > 0.0 && weights[i] < upper;
        }
        while (freed > 0.0)
        {
            Real base = 0.0;
            for (Index i = 0; i < weights.size(); ++i)
            {
                base += open[i] ? weights[i] : 0.0;
            }
            if (base <= 0.0)
            {
                break;
            }
            Real placed = 0.0;
            bool clipped = false;
            for (Index i = 0; i < weights.size(); ++i)
            {
                if (!open[i])
                {
                    continue;
                }
                const Real share = freed * weights[i] / base;
                const Real room = upper - weights[i];
                if (share >= room)
                {
                    weights[i] = upper;
                    placed += room;
                    open[i] = 0;
                    clipped = true;
                }
                else
                {
                    weights[i] += share;
                    placed += share;
                }
            }
            freed -= placed;
            if (!clipped)
            {
                break;
            }
        }
        return std::max(freed, Real{0.0});
    }

    // The largest portfolio of equal risk contributions over the positive
    // weights, each at most its limit and their sum at most that of the
    // weights. Empty when there is none.
    static std::vector<Real> equal_risk_within(std::span<const Real> weights, std::span<const Real> covariance, std::span<const Real> limits)
    {
        const Index m = weights.size();
        std::vector<Index> held;
        Real scale = 0.0;
        for (Index i = 0; i < m; ++i)
        {
            if (weights[i] > 0.0)
            {
                held.push_back(i);
                scale += weights[i];
            }
        }
        const Index n = held.size();
        if (n == 0)
        {
            return {};
        }
        std::vector<Real> block(n * n);
        for (Index a = 0; a < n; ++a)
        {
            for (Index b = 0; b < n; ++b)
            {
                block[a * n + b] = covariance[held[a] * m + held[b]];
            }
        }
        std::vector<Real> equal;
        try
        {
            equal = risk_parity({block.data(), n, n});
        }
        catch (const Error &)
        {
            return {};
        }
        for (Index a = 0; a < n; ++a)
        {
            scale = std::min(scale, limits[held[a]] / equal[a]);
        }
        std::vector<Real> out(m, 0.0);
        for (Index a = 0; a < n; ++a)
        {
            out[held[a]] = scale * equal[a];
        }
        return out;
    }

    void cap_risk_contributions(std::span<Real> weights, std::span<const Real> covariance, Real maximum, CapAction action, Real upper,
                                std::span<const std::uint8_t> allowed, std::span<const Index> assets, std::vector<RebalanceReason> *reasons)
    {
        const Index m = weights.size();
        Index positive = 0;
        for (const Real w : weights)
        {
            if (w < 0.0)
            {
                throw Error("a risk-contribution cap applies to long portfolios only");
            }
            positive += w > 0.0;
        }
        if (positive == 0)
        {
            return;
        }
        // The shares sum to one whatever goes to cash: with n positions, one
        // of them carries at least 1 / n.
        if (static_cast<Real>(positive) * maximum < 1.0 - 1e-12)
        {
            throw TooFewPositions("no portfolio of " + std::to_string(positive) + " positions can keep every share of the variance under " + percent(maximum) +
                                  ": the shares sum to one");
        }
        const MatrixView sigma{covariance.data(), m, m};
        std::vector<std::uint8_t> receives(m, 1);
        if (!allowed.empty())
        {
            std::copy(allowed.begin(), allowed.end(), receives.begin());
        }
        const Real tolerance = 1e-10;
        const Index before = reasons != nullptr ? reasons->size() : 0;
        if (static_cast<Real>(positive) * maximum <= 1.0 + 1e-3)
        {
            // Every share must be 1 / n, give or take: equal risk
            // contributions are the only portfolio, up to its size, and the
            // cuts below would crawl to it (issue #120). The largest size: no
            // weight above where it started, or above its bound when it may
            // receive weight, and no more invested than before. Weights that
            // are only rounding are left to the cuts.
            const std::vector<Real> shares = risk_contributions(sigma, weights);
            if (*std::max_element(shares.begin(), shares.end()) <= maximum + tolerance)
            {
                return;
            }
            const bool rounding = std::any_of(weights.begin(), weights.end(), [](Real w)
                                              { return w > 0.0 && w < 1e-12; });
            std::vector<Real> limits(weights.begin(), weights.end());
            for (Index i = 0; i < m; ++i)
            {
                if (action == CapAction::Redistribute && receives[i] != 0 && weights[i] > 0.0)
                {
                    limits[i] = std::max(weights[i], upper);
                }
            }
            const std::vector<Real> equal = rounding ? std::vector<Real>{} : equal_risk_within(weights, covariance, limits);
            if (!equal.empty())
            {
                for (Index i = 0; reasons != nullptr && i < m; ++i)
                {
                    if (shares[i] > maximum + tolerance)
                    {
                        reasons->push_back({RebalanceCause::RiskContribution, assets[i], shares[i], maximum});
                    }
                }
                std::copy(equal.begin(), equal.end(), weights.begin());
                return;
            }
        }
        for (Index pass = 0; pass < 200 * m; ++pass)
        {
            const std::vector<Real> shares = risk_contributions(sigma, weights);
            const Index worst = static_cast<Index>(std::max_element(shares.begin(), shares.end()) - shares.begin());
            if (shares[worst] <= maximum + tolerance)
            {
                return;
            }
            if (reasons != nullptr)
            {
                reasons->push_back({RebalanceCause::RiskContribution, assets[worst], shares[worst], maximum});
            }
            receives[worst] = 0;
            // The share of `worst` is zero at a zero weight and above the cap
            // at its weight: a weight in between has the share of the cap.
            const std::vector<Real> start(weights.begin(), weights.end());
            const auto shareAt = [&](Real x, std::vector<Real> &trial)
            {
                trial = start;
                trial[worst] = x;
                if (action == CapAction::Redistribute)
                {
                    redistribute(trial, start[worst] - x, receives, upper);
                }
                return risk_contributions(sigma, trial)[worst];
            };
            Real lo = 0.0;
            Real hi = start[worst];
            std::vector<Real> trial;
            for (int k = 0; k < 200 && hi - lo > 1e-15; ++k)
            {
                const Real mid = 0.5 * (lo + hi);
                (shareAt(mid, trial) > maximum ? hi : lo) = mid;
            }
            shareAt(lo, trial);
            std::copy(trial.begin(), trial.end(), weights.begin());
        }
        // The cuts converge, but too slowly (issue #120): from the weights
        // reached, go towards equal risk contributions, all below them, only
        // as far as the cap asks.
        const std::vector<Real> reached(weights.begin(), weights.end());
        const std::vector<Real> equal = equal_risk_within(reached, covariance, reached);
        if (equal.empty() || static_cast<Real>(std::count_if(equal.begin(), equal.end(), [](Real w)
                                                             { return w > 0.0; })) *
                                     maximum <
                                 1.0 - 1e-12)
        {
            throw Error("the risk-contribution cap of " + percent(maximum) + " could not be met");
        }
        Real lo = 0.0;
        Real hi = 1.0;
        std::vector<Real> best = equal;
        for (int k = 0; k < 60; ++k)
        {
            const Real mid = 0.5 * (lo + hi);
            std::vector<Real> trial(m);
            for (Index i = 0; i < m; ++i)
            {
                trial[i] = reached[i] + mid * (equal[i] - reached[i]);
            }
            const std::vector<Real> shares = risk_contributions(sigma, trial);
            if (*std::max_element(shares.begin(), shares.end()) <= maximum + tolerance)
            {
                hi = mid;
                best = std::move(trial);
            }
            else
            {
                lo = mid;
            }
        }
        std::copy(best.begin(), best.end(), weights.begin());
        if (reasons != nullptr)
        {
            // One reason per asset, the first: not one per pass.
            std::vector<std::uint8_t> seen(m, 0);
            const auto repeated = [&](const RebalanceReason &r)
            {
                const auto j = static_cast<Index>(std::find(assets.begin(), assets.end(), r.asset) - assets.begin());
                return std::exchange(seen[j], std::uint8_t{1}) != 0;
            };
            std::vector<RebalanceReason> kept(reasons->begin(), reasons->begin() + static_cast<std::ptrdiff_t>(before));
            for (Index r = before; r < reasons->size(); ++r)
            {
                if (!repeated((*reasons)[r]))
                {
                    kept.push_back((*reasons)[r]);
                }
            }
            *reasons = std::move(kept);
        }
    }

    Real realized_volatility(std::span<const Real> returns, bool demean, Real periods_per_year)
    {
        if (returns.empty())
        {
            return std::numeric_limits<Real>::quiet_NaN();
        }
        const auto n = static_cast<Real>(returns.size());
        Real mean = 0.0;
        if (demean)
        {
            for (const Real r : returns)
            {
                mean += r / n;
            }
        }
        Real squares = 0.0;
        for (const Real r : returns)
        {
            squares += (r - mean) * (r - mean);
        }
        return std::sqrt(squares / n * periods_per_year);
    }

    void scale_to_realized(std::span<Real> weights, Real volatility, const RealizedScaling &scaling, std::vector<RebalanceReason> *reasons)
    {
        Real gross = 0.0;
        for (const Real w : weights)
        {
            gross += std::abs(w);
        }
        if (!(gross > 0.0))
        {
            return;
        }
        const Real limit = scaling.max_gross / gross;
        const Real ratio = scaling.target / volatility;
        const Real scale = volatility > 0.0 ? std::min(scaling.power == 2 ? ratio * ratio : ratio, limit) : limit;
        for (Real &w : weights)
        {
            w *= scale;
        }
        if (reasons != nullptr)
        {
            reasons->push_back({RebalanceCause::PortfolioVolatility, npos, volatility, scaling.target});
        }
    }

    void scale_to_volatility(std::span<Real> weights, std::span<const Real> covariance, const VolatilityTarget &target, Real periods_per_year,
                             std::vector<RebalanceReason> *reasons)
    {
        const Real volatility = std::sqrt(portfolioVariance(weights, covariance) * periods_per_year);
        if (!(volatility > 0.0))
        {
            return;
        }
        Real gross = 0.0;
        for (const Real w : weights)
        {
            gross += std::abs(w);
        }
        // The reason is appended whenever the volatility is measured: when the
        // gross limit binds, the scale is one or one ulp away from it
        // depending on the order of a sum, which must not decide what the
        // record says.
        const Real scale = std::min(target.target / volatility, target.max_gross / gross);
        for (Real &w : weights)
        {
            w *= scale;
        }
        if (reasons != nullptr)
        {
            reasons->push_back({RebalanceCause::PortfolioVolatility, npos, volatility, target.target});
        }
    }

} // namespace quantBacktest
