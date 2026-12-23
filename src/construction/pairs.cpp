#include "quantBacktest/construction/pairs.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <tuple>

namespace quantBacktest
{

    namespace
    {

        // What rounding can leave between two indices that are equal (derived
        // here). An index is around one and is rounded twice a day, a division
        // and a product, so the difference of two is within
        // 2 x 2 x 378 x 2^-53 = 1.7e-13 after the 18 months of a pair of the
        // paper. Two prices in cents that do not meet are further apart: at
        // least 1e-4 / (P Q) without a dividend, P and Q being the prices the
        // indices start from.
        constexpr Real kRounding = 1e-12;

        TotalReturnIndex indexSince(const MarketView &market, Index base, Index asset)
        {
            TotalReturnIndex index(market.close(base, asset));
            for (Index s = base + 1; s <= market.day(); ++s)
            {
                index.advance(market, s, asset);
            }
            return index;
        }

        Index formationBase(const MarketView &market, const PairsConfig &config)
        {
            const Index base = period_base(market.dates(), market.day(), config.formation);
            if (base == npos)
            {
                throw Error("the formation period of " + describe(config.formation) + " that ends on " + format_date(market.date(market.day())) +
                            " starts before the first date of the data");
            }
            if (market.day() - base < 2)
            {
                throw Error("the formation period that ends on " + format_date(market.date(market.day())) +
                            " holds fewer than 2 daily returns: the standard deviation of the pairs needs more");
            }
            return base;
        }

        Real sampleDeviation(std::span<const Real> x)
        {
            Real mean = 0.0;
            for (const Real v : x)
            {
                mean += v;
            }
            mean /= static_cast<Real>(x.size());
            Real squares = 0.0;
            for (const Real v : x)
            {
                squares += (v - mean) * (v - mean);
            }
            return std::sqrt(squares / static_cast<Real>(x.size() - 1));
        }

    } // namespace

    int latch_step(int side, const LatchSignal &signal) noexcept
    {
        if (signal.opens != 0)
        {
            return signal.opens;
        }
        const bool closes = (side > 0 && signal.closes_long) || (side < 0 && signal.closes_short);
        return closes ? 0 : side;
    }

    LatchSignal pair_signal(Real d, Real sigma, Real open_at, bool first_borrowable, bool second_borrowable) noexcept
    {
        LatchSignal signal;
        const Real threshold = open_at * sigma;
        if (d < -threshold && second_borrowable)
        {
            signal.opens = 1;
        }
        else if (d > threshold && first_borrowable)
        {
            signal.opens = -1;
        }
        signal.closes_long = d > -kRounding;
        signal.closes_short = d < kRounding;
        return signal;
    }

    void TotalReturnIndex::advance(const MarketView &market, Index s, Index asset)
    {
        shares_ *= market.split_ratio(s, asset);
        received_ += shares_ * market.dividend(s, asset);
        const Real close = market.close(s, asset);
        quoted_ = !is_missing(close);
        if (quoted_)
        {
            level_ *= (shares_ * close + received_) / last_;
            last_ = close;
            shares_ = 1.0;
            received_ = 0.0;
        }
    }

    Index period_base(std::span<const Date> dates, Index day, const Period &period)
    {
        if (period.months)
        {
            return months_before(dates, day, period.count);
        }
        return day < period.count ? npos : day - period.count;
    }

    std::string describe(const Period &period)
    {
        return std::to_string(period.count) + (period.months ? " month" : " trading day") + (period.count == 1 ? "" : "s");
    }

    void validate(const PairsConfig &config, const RebalancePolicy &policy)
    {
        if (config.formation.count < (config.formation.months ? 1u : 2u))
        {
            throw Error("the formation period of the pairs must be at least 1 month or 2 trading days");
        }
        if (config.trading < 1 || config.pairs < 1)
        {
            throw Error("the pairs need at least one pair in each set, traded for at least one rebalancing");
        }
        if (!(std::isfinite(config.open_at) && config.open_at > 0.0))
        {
            throw Error("the pairs open beyond a positive number of standard deviations");
        }
        if (policy.calendar.rule == CalendarRule::None)
        {
            throw Error("the pairs are formed on a calendar: they need a rebalancing calendar");
        }
        if (policy.calendar.rule == CalendarRule::EveryNDays && !policy.calendar.anchor)
        {
            throw Error("the formation days of the pairs must not depend on the first date of the data: a calendar of every n days needs its anchor");
        }
        if (policy.has_triggers() || policy.realized_scaling || policy.cooldown != 0 || policy.min_trade != 0.0)
        {
            throw Error("a portfolio of pairs takes no trigger, no volatility scaling, no cooldown and no minimum trade: they could block the closing "
                        "of a pair");
        }
    }

    std::string describe(const PairsConfig &config)
    {
        char threshold[32];
        std::snprintf(threshold, sizeof(threshold), "%g", config.open_at);
        const std::string pairs = std::to_string(config.pairs);
        const std::string trading = std::to_string(config.trading);
        std::string text = "pairs trading (Gatev, Goetzmann and Rouwenhorst 2006): on each rebalancing day, the " + pairs +
                           " closest pairs (pairs=" + pairs + "), by the sum of the squared differences of their total return indices over the last " +
                           describe(config.formation) + " (formation), among the assets in the universe that day and quoted on every day of the period";
        text += "; a pair opens when its indices differ by more than " + std::string(threshold) + " standard deviations (open_at=" + threshold +
                ") of their difference over the formation period, long the lower and short the higher, if the short leg can be borrowed that day, and "
                "closes when they cross";
        text += "; the sides are read after every close, whatever orders wait, and a day when one of the two has no quote changes nothing";
        text += config.normalized == PairNormalization::Formation
                    ? "; the indices compared while trading start at the start of the formation period (normalized=formation)"
                    : "; the indices compared while trading start on the formation day (normalized=trading)";
        text += "; a set of pairs ends on rebalancing number " + trading + " after its formation (trading=" + trading +
                "), a pair still open being closed that day, not on the last day of the period as in the paper (end=next_rebalancing)";
        text += "; a leg opens at 1/(" + pairs + " x " + trading + ") of the value of the portfolio that day, from the first set on (first=fixed_share)";
        text += "; a pair whose leg leaves the universe is closed (outside=close)";
        text += "; when a pair changes side, all the open legs of its two assets go back to that size (shared=reset)";
        text += std::string("; ") + kPairBrokenRule + "; " + kPairReversalRule;
        text += std::string("; ") + kPairResentRule;
        return text;
    }

    bool forms_pairs(const MarketView &market, const PairsConfig &config, const CalendarSchedule &calendar)
    {
        return calendar_fires(calendar, market.dates(), market.day()) && period_base(market.dates(), market.day(), config.formation) != npos;
    }

    std::vector<Index> formation_eligible(const MarketView &market, const PairsConfig &config)
    {
        const Index t = market.day();
        const Index base = formationBase(market, config);
        std::vector<Index> eligible;
        for (Index i = 0; i < market.assets(); ++i)
        {
            bool kept = market.in_universe(t, i);
            for (Index s = base; kept && s <= t; ++s)
            {
                kept = !is_missing(market.close(s, i));
            }
            if (kept)
            {
                eligible.push_back(i);
            }
        }
        return eligible;
    }

    std::vector<FormedPair> form_pairs(const MarketView &market, const PairsConfig &config, std::span<const Index> eligible)
    {
        const Index base = formationBase(market, config);
        const Index days = market.day() - base;
        const Index n = eligible.size();
        // One row per asset: its index on each day after the base.
        std::vector<Real> levels(n * days);
        for (Index j = 0; j < n; ++j)
        {
            TotalReturnIndex index(market.close(base, eligible[j]));
            for (Index k = 0; k < days; ++k)
            {
                index.advance(market, base + 1 + k, eligible[j]);
                levels[j * days + k] = index.level();
            }
        }
        // The nearest partner of each asset. Those of an asset are met in the
        // order of the assets, so that the first one keeps an equality.
        std::vector<Real> nearest(n, std::numeric_limits<Real>::infinity());
        std::vector<Index> partner(n, npos);
        for (Index a = 0; a < n; ++a)
        {
            for (Index b = a + 1; b < n; ++b)
            {
                Real distance = 0.0;
                for (Index k = 0; k < days; ++k)
                {
                    const Real d = levels[a * days + k] - levels[b * days + k];
                    distance += d * d;
                }
                for (const auto &[x, y] : {std::pair{a, b}, std::pair{b, a}})
                {
                    if (distance < nearest[x])
                    {
                        nearest[x] = distance;
                        partner[x] = y;
                    }
                }
            }
        }
        std::vector<std::tuple<Real, Index, Index>> matches;
        for (Index a = 0; a < n; ++a)
        {
            if (partner[a] != npos)
            {
                matches.emplace_back(nearest[a], std::min(a, partner[a]), std::max(a, partner[a]));
            }
        }
        std::sort(matches.begin(), matches.end());
        matches.erase(std::unique(matches.begin(), matches.end()), matches.end());

        std::vector<FormedPair> pairs;
        std::vector<Real> difference(days);
        for (const auto &[distance, a, b] : matches)
        {
            if (pairs.size() == config.pairs)
            {
                break;
            }
            for (Index k = 0; k < days; ++k)
            {
                difference[k] = levels[a * days + k] - levels[b * days + k];
            }
            const Real sigma = sampleDeviation(difference);
            if (sigma >= kRounding)
            {
                pairs.push_back({eligible[a], eligible[b], distance, sigma});
            }
        }
        return pairs;
    }

    PairSet::PairSet(const MarketView &market, const PairsConfig &config)
        : config_(config), formed_(market.day()), day_(market.day())
    {
        const std::vector<Index> eligible = formation_eligible(market, config);
        eligible_ = eligible.size();
        const std::vector<FormedPair> formed = form_pairs(market, config, eligible);
        if (formed.size() < config.pairs)
        {
            throw Undefined("only " + std::to_string(formed.size()) + " of the " + std::to_string(config.pairs) + " pairs asked can be formed on " +
                            format_date(market.date(formed_)) + ": " + std::to_string(eligible_) +
                            " assets are in the universe that day and quoted on every day of the formation period");
        }
        const Index base = config.normalized == PairNormalization::Formation ? formationBase(market, config) : formed_;
        for (const FormedPair &pair : formed)
        {
            PairState state{pair, indexSince(market, base, pair.first), indexSince(market, base, pair.second)};
            state.spread = (state.first.level() - state.second.level()) / pair.sigma;
            pairs_.push_back(state);
        }
    }

    void PairSet::advance(const MarketView &market, const CalendarSchedule &calendar, std::vector<PairChange> &changes)
    {
        const Index t = market.day();
        if (t != day_ + 1 || ended_)
        {
            throw std::logic_error("a set of pairs reads every day once, until it ends");
        }
        day_ = t;
        if (calendar_fires(calendar, market.dates(), t) && ++rebalancings_ == config_.trading)
        {
            end(changes);
            return;
        }
        for (Index k = 0; k < pairs_.size(); ++k)
        {
            PairState &state = pairs_[k];
            const Index a = state.pair.first;
            const Index b = state.pair.second;
            state.spread = std::numeric_limits<Real>::quiet_NaN();
            if (state.broken)
            {
                continue;
            }
            state.first.advance(market, t, a);
            state.second.advance(market, t, b);
            const int before = state.side;
            const bool gone = market.delisted(t, a) || market.delisted(t, b) || !market.in_universe(t, a) || !market.in_universe(t, b);
            const bool recalled = before != 0 && !market.can_be_borrowed(t, before > 0 ? b : a);
            if (gone || recalled)
            {
                state.side = 0;
                state.broken = true;
                if (before != 0)
                {
                    changes.push_back({k, RebalanceCause::PairBroken, before});
                }
                continue;
            }
            if (!state.first.quoted() || !state.second.quoted())
            {
                continue;
            }
            const Real d = state.first.level() - state.second.level();
            state.spread = d / state.pair.sigma;
            state.side = latch_step(before, pair_signal(d, state.pair.sigma, config_.open_at, market.can_be_borrowed(t, a), market.can_be_borrowed(t, b)));
            if (state.side == before)
            {
                continue;
            }
            if (before != 0)
            {
                changes.push_back({k, RebalanceCause::PairClosed, before, state.spread});
            }
            if (state.side != 0)
            {
                changes.push_back({k, RebalanceCause::PairOpened, state.side, state.spread});
            }
        }
    }

    void PairSet::end(std::vector<PairChange> &changes)
    {
        ended_ = true;
        for (Index k = 0; k < pairs_.size(); ++k)
        {
            if (pairs_[k].side != 0)
            {
                changes.push_back({k, RebalanceCause::PairEnded, pairs_[k].side});
            }
            pairs_[k].side = 0;
            pairs_[k].spread = std::numeric_limits<Real>::quiet_NaN();
        }
    }

    PairSet fold_pairs(const MarketData &market, const EventIndex &events, const PairsConfig &config, const CalendarSchedule &calendar, Index formed,
                       Index day)
    {
        PairSet set(MarketView(market, events, formed), config);
        std::vector<PairChange> changes;
        for (Index s = formed + 1; s <= day && !set.ended(); ++s)
        {
            set.advance(MarketView(market, events, s), calendar, changes);
        }
        return set;
    }

} // namespace quantBacktest
