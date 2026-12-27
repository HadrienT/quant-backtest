#include "quantBacktest/construction/residuals.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        // What rounding can leave of a residual that is zero: a stock that is
        // its hedge, up to a scale. Returns are far below one, and a window
        // sums a few hundred of them.
        constexpr Real kRounding = 1e-12;

        std::string number(Real x)
        {
            char text[32];
            std::snprintf(text, sizeof(text), "%g", x);
            return text;
        }

        // Least squares of y on x and a constant. False when x does not move.
        struct Line
        {
            Real slope = 0.0;
            Real constant = 0.0;
        };

        std::optional<Line> regress(std::span<const Real> x, std::span<const Real> y)
        {
            const Real n = static_cast<Real>(x.size());
            Real meanX = 0.0;
            Real meanY = 0.0;
            for (Index k = 0; k < x.size(); ++k)
            {
                meanX += x[k];
                meanY += y[k];
            }
            meanX /= n;
            meanY /= n;
            Real xx = 0.0;
            Real xy = 0.0;
            for (Index k = 0; k < x.size(); ++k)
            {
                xx += (x[k] - meanX) * (x[k] - meanX);
                xy += (x[k] - meanX) * (y[k] - meanY);
            }
            if (!(std::sqrt(xx / n) > kRounding))
            {
                return std::nullopt;
            }
            const Real slope = xy / xx;
            return Line{slope, meanY - slope * meanX};
        }

        // The total return of the day, NaN without the two closes.
        Real dayReturn(const MarketView &market, Index s, Index asset)
        {
            const Real before = market.close(s - 1, asset);
            const Real after = market.close(s, asset);
            if (is_missing(before) || is_missing(after))
            {
                return kNaN;
            }
            return market.split_ratio(s, asset) * (after + market.dividend(s, asset)) / before - 1.0;
        }

        bool present(const MarketView &market, Index asset)
        {
            const Index t = market.day();
            return market.in_universe(t, asset) && !market.delisted(t, asset);
        }

    } // namespace

    std::optional<ResidualModel> fit_residual(std::span<const Real> stock, std::span<const Real> hedge)
    {
        const Index n = stock.size();
        if (n < 5 || hedge.size() != n)
        {
            throw std::logic_error("a residual is fitted on at least 5 returns of a stock and of its hedge");
        }
        const std::optional<Line> factor = regress(hedge, stock);
        if (!factor)
        {
            return std::nullopt;
        }
        // The cumulated residual X_1, ..., X_n; X_n is zero by construction
        // (appendix, p. 44).
        std::vector<Real> x(n);
        Real sum = 0.0;
        for (Index k = 0; k < n; ++k)
        {
            sum += stock[k] - factor->constant - factor->slope * hedge[k];
            x[k] = sum;
        }
        // X_{k+1} = a + b X_k + zeta_{k+1} (appendix, p. 45).
        const std::span<const Real> before(x.data(), n - 1);
        const std::span<const Real> after(x.data() + 1, n - 1);
        const std::optional<Line> step = regress(before, after);
        if (!step || !(step->slope > 0.0 && step->slope < 1.0))
        {
            return std::nullopt;
        }
        Real squares = 0.0;
        for (Index k = 0; k + 1 < n; ++k)
        {
            const Real zeta = after[k] - step->constant - step->slope * before[k];
            squares += zeta * zeta;
        }
        // The residuals of a regression with a constant have a mean of zero.
        const Real variance = squares / static_cast<Real>(n - 2);
        const Real b = step->slope;
        ResidualModel model;
        model.beta = factor->slope;
        model.mean = step->constant / (1.0 - b);
        model.sigma = std::sqrt(variance / (1.0 - b * b));
        model.reversion = -1.0 / std::log(b);
        if (!(model.sigma > kRounding))
        {
            return std::nullopt;
        }
        return model;
    }

    LatchSignal residual_signal(Real score, const ResidualConfig &config, bool long_allowed, bool short_allowed) noexcept
    {
        LatchSignal signal;
        if (score < -config.open_long && long_allowed)
        {
            signal.opens = 1;
        }
        else if (score > config.open_short && short_allowed)
        {
            signal.opens = -1;
        }
        signal.closes_long = score > -config.close_long;
        signal.closes_short = score < config.close_short;
        return signal;
    }

    void validate(const ResidualConfig &config, const RebalancePolicy &policy)
    {
        if (config.window < 5)
        {
            throw Error("the residuals need a window of at least 5 daily returns");
        }
        const auto positive = [](Real x)
        { return std::isfinite(x) && x > 0.0; };
        if (!positive(config.reversion))
        {
            throw Error("the slowest reversion of the residuals must be a positive number of days");
        }
        if (!positive(config.open_long) || !positive(config.open_short))
        {
            throw Error("a residual position opens beyond a positive s-score");
        }
        if (!(config.close_long >= 0.0 && config.close_long < config.open_long) || !(config.close_short >= 0.0 && config.close_short < config.open_short))
        {
            throw Error("a residual position closes nearer to zero than it opens, at zero or on the side it opened");
        }
        if (!positive(config.size) || config.size > 1.0)
        {
            throw Error("the size of a residual position is a fraction of the value, above 0 and at most 1");
        }
        if (config.sectors.empty() || config.hedges.empty())
        {
            throw Error("the residuals need the sector of each stock and the sector each hedge stands for");
        }
        if (policy.calendar.rule != CalendarRule::None)
        {
            throw Error("the residuals are estimated and read every day: they take no rebalancing calendar");
        }
        if (policy.has_triggers() || policy.realized_scaling || policy.cooldown != 0 || policy.min_trade != 0.0)
        {
            throw Error("a portfolio of residuals takes no trigger, no volatility scaling, no cooldown and no minimum trade: they could block the "
                        "closing of a position");
        }
    }

    std::string describe(const ResidualConfig &config)
    {
        const std::string window = std::to_string(config.window);
        std::string text = "residual statistical arbitrage (Avellaneda and Lee 2010, with one hedge per sector): after every close, the daily total returns "
                           "of each stock over the last " +
                           window + " trading days (window=" + window +
                           ") are regressed, with a constant, on those of the hedge of its sector, among the stocks in the universe and quoted on every day of "
                           "the window, as their hedge is";
        text += "; the cumulated residual is fitted as an Ornstein-Uhlenbeck process, and the model is kept if it reverts in fewer than " +
                number(config.reversion) + " trading days (reversion=" + number(config.reversion) + ")";
        text += "; the s-score is the distance of the residual from its mean in equilibrium standard deviations";
        text += config.centered ? ", the means being taken around their mean over the stocks whose model is kept that day (mean=centered)"
                                : ", each stock with its own mean (mean=own)";
        text += "; a stock is bought under -" + number(config.open_long) + " (open_long) and sold above -" + number(config.close_long) +
                " (close_long), sold short above " + number(config.open_short) + " (open_short) and bought back under " + number(config.close_short) +
                " (close_short), if the short leg can be borrowed that day";
        text += "; a position whose model is no longer kept is closed";
        text += "; the stock leg opens at " + number(100.0 * config.size) + " % of the value of the portfolio that day (size), against beta times that of its hedge";
        text += "; the beta is that of the day the position opened, where the paper hedges every day, and when a position opens or closes, the hedge goes back "
                "to the initial sizes of all its open positions (hedge=opening)";
        text += std::string("; ") + kResidualBrokenRule;
        text += std::string("; ") + kResidualGapRule;
        text += "; an s-score that jumps from beyond one threshold to beyond the other in one day reverses the position that day";
        text += std::string("; ") + kResidualResentRule;
        text += "; the number of open positions is not bounded, nor is the gross exposure";
        return text;
    }

    std::vector<Index> residual_hedges(const MarketView &market, const ResidualConfig &config)
    {
        const Index t = market.day();
        const std::vector<std::int64_t> sectors = market.table_row<std::int64_t>(config.sectors, t, -1, config.sectors_by_date);
        const std::vector<std::int64_t> stands = market.table_row<std::int64_t>(config.hedges, t, -1, config.hedges_by_date);
        std::map<std::int64_t, Index> hedge;
        for (Index i = 0; i < market.assets(); ++i)
        {
            // A hedge that is gone leaves its place to the one that follows it.
            if (stands[i] >= 0 && present(market, i) && !hedge.emplace(stands[i], i).second)
            {
                throw Error("two assets of the universe (columns " + std::to_string(hedge[stands[i]]) + " and " + std::to_string(i) +
                            ") are the hedge of sector " + std::to_string(stands[i]) + " on " + format_date(market.date(t)) + ": a sector has one hedge");
            }
        }
        std::vector<Index> out(market.assets(), npos);
        for (Index i = 0; i < market.assets(); ++i)
        {
            if (stands[i] < 0 && sectors[i] >= 0)
            {
                const auto found = hedge.find(sectors[i]);
                out[i] = found == hedge.end() ? npos : found->second;
            }
        }
        return out;
    }

    ResidualBook::ResidualBook(const ResidualConfig &config)
        : config_(config) {}

    void ResidualBook::readReturns(const MarketView &market)
    {
        const Index t = market.day();
        const Index w = config_.window;
        for (Index i = 0; i < market.assets(); ++i)
        {
            const Real r = t == 0 ? kNaN : dayReturn(market, t, i);
            returns_[2 * w * i + t % w] = r;
            returns_[2 * w * i + t % w + w] = r;
            run_[i] = is_missing(r) ? 0 : run_[i] + 1;
        }
    }

    // The model and the s-score of each stock today. A stock without a
    // position also takes the hedge and the beta of today.
    void ResidualBook::fitModels(const MarketView &market, const std::vector<Index> &hedges)
    {
        const Index t = market.day();
        const Index w = config_.window;
        std::vector<std::optional<ResidualModel>> models(market.assets());
        const auto window = [&](Index i)
        { return std::span<const Real>(returns_.data() + 2 * w * i + (t + 1) % w, w); };
        Real total = 0.0;
        modelled_ = 0;
        for (Index i = 0; i < market.assets(); ++i)
        {
            const Index h = hedges[i];
            if (h == npos || !present(market, i) || run_[i] < w || run_[h] < w)
            {
                continue;
            }
            models[i] = fit_residual(window(i), window(h));
            if (models[i] && models[i]->reversion < config_.reversion)
            {
                total += models[i]->mean;
                ++modelled_;
            }
        }
        const Real centre = config_.centered && modelled_ > 0 ? total / static_cast<Real>(modelled_) : 0.0;
        for (Index i = 0; i < market.assets(); ++i)
        {
            ResidualState &state = stocks_[i];
            const std::optional<ResidualModel> &model = models[i];
            state.modelled = model && model->reversion < config_.reversion;
            state.reversion = model ? model->reversion : kNaN;
            // The cumulated residual of the last day is zero (appendix, p. 45).
            state.score = state.modelled ? -(model->mean - centre) / model->sigma : kNaN;
            if (state.side == 0)
            {
                state.hedge = hedges[i];
                state.beta = model ? model->beta : kNaN;
            }
        }
        // A reversal takes the beta of today: kept aside until the sides are
        // read.
        for (Index i = 0; i < market.assets(); ++i)
        {
            today_[i] = models[i] ? models[i]->beta : kNaN;
        }
    }

    void ResidualBook::advance(const MarketView &market, std::vector<ResidualChange> &changes)
    {
        const Index t = market.day();
        if (t != days_)
        {
            throw std::logic_error("the residuals read every day once, from the first one");
        }
        ++days_;
        if (t == 0)
        {
            stocks_.assign(market.assets(), {});
            returns_.assign(2 * config_.window * market.assets(), kNaN);
            run_.assign(market.assets(), 0);
            today_.assign(market.assets(), kNaN);
        }
        readReturns(market);
        const std::vector<Index> hedges = residual_hedges(market, config_);
        fitModels(market, hedges);
        for (Index i = 0; i < market.assets(); ++i)
        {
            ResidualState &state = stocks_[i];
            const int before = state.side;
            const Index held = state.hedge;
            const auto close = [&](RebalanceCause cause, Real observed, Real limit)
            {
                changes.push_back({i, held, cause, before, observed, limit});
                state.side = 0;
                state.hedge = hedges[i];
                state.beta = today_[i];
            };
            // The leg sold short on a side: the stock, or its hedge; both
            // when the beta is negative and the side short.
            const auto lent = [&](int side, Index hedge, Real beta)
            { return (side > 0 || market.can_be_borrowed(t, i)) && (static_cast<Real>(side) * beta <= 0.0 || market.can_be_borrowed(t, hedge)); };
            if (before != 0)
            {
                if (!present(market, i) || !present(market, held) || hedges[i] != held || !lent(before, held, state.beta))
                {
                    close(RebalanceCause::PairBroken, kNaN, kNaN);
                    continue;
                }
                if (is_missing(market.close(t, i)) || is_missing(market.close(t, held)))
                {
                    continue;
                }
                if (!state.modelled)
                {
                    close(RebalanceCause::ModelRejected, state.reversion, config_.reversion);
                    continue;
                }
            }
            else if (!state.modelled)
            {
                continue;
            }
            const LatchSignal signal = residual_signal(state.score, config_, lent(1, hedges[i], today_[i]), lent(-1, hedges[i], today_[i]));
            const int after = latch_step(before, signal);
            if (after == before)
            {
                continue;
            }
            if (before != 0)
            {
                close(RebalanceCause::PairClosed, state.score, before > 0 ? -config_.close_long : config_.close_short);
            }
            if (after != 0)
            {
                state.side = after;
                changes.push_back({i, state.hedge, RebalanceCause::PairOpened, after, state.score, after > 0 ? -config_.open_long : config_.open_short});
            }
        }
    }

    std::vector<Real> ResidualBook::weights() const
    {
        std::vector<Real> out(stocks_.size(), 0.0);
        for (Index i = 0; i < stocks_.size(); ++i)
        {
            const ResidualState &state = stocks_[i];
            if (state.side != 0)
            {
                const Real leg = static_cast<Real>(state.side) * config_.size;
                out[i] += leg;
                out[state.hedge] -= leg * state.beta;
            }
        }
        return out;
    }

    ResidualBook fold_residuals(const MarketData &market, const EventIndex &events, const ResidualConfig &config, Index day)
    {
        ResidualBook book(config);
        std::vector<ResidualChange> changes;
        for (Index s = 0; s <= day; ++s)
        {
            book.advance(MarketView(market, events, s), changes);
        }
        return book;
    }

    std::vector<Index> residual_eligible(const MarketView &market, const ResidualConfig &config)
    {
        const Index t = market.day();
        std::vector<Index> out;
        if (t < config.window)
        {
            return out;
        }
        const auto quoted = [&](Index i)
        {
            for (Index s = t - config.window; s <= t; ++s)
            {
                if (is_missing(market.close(s, i)))
                {
                    return false;
                }
            }
            return true;
        };
        const std::vector<Index> hedges = residual_hedges(market, config);
        for (Index i = 0; i < market.assets(); ++i)
        {
            if (hedges[i] != npos && present(market, i) && quoted(i) && quoted(hedges[i]))
            {
                out.push_back(i);
            }
        }
        return out;
    }

} // namespace quantBacktest
