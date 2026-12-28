#include "quantBacktest/construction/residuals.hpp"

#include "quantBacktest/core/error.hpp"

#include <Eigen/Dense>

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

        using Matrix = Eigen::MatrixXd;
        using Vector = Eigen::VectorXd;

        // The process of a residual return, without its beta.
        std::optional<ResidualModel> fitProcess(std::span<const Real> residual)
        {
            const Index n = residual.size();
            // The cumulated residual X_1, ..., X_n; X_n is zero by construction
            // (appendix, p. 44).
            std::vector<Real> x(n);
            Real sum = 0.0;
            for (Index k = 0; k < n; ++k)
            {
                sum += residual[k];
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
            model.mean = step->constant / (1.0 - b);
            model.sigma = std::sqrt(variance / (1.0 - b * b));
            model.reversion = -1.0 / std::log(b);
            if (!(model.sigma > kRounding))
            {
                return std::nullopt;
            }
            return model;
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
        std::vector<Real> residual(n);
        for (Index k = 0; k < n; ++k)
        {
            residual[k] = stock[k] - factor->constant - factor->slope * hedge[k];
        }
        std::optional<ResidualModel> model = fitProcess(residual);
        if (model)
        {
            model->beta = factor->slope;
        }
        return model;
    }

    std::optional<Eigenportfolios> eigenportfolios(std::span<const std::span<const Real>> returns, Index components)
    {
        const Index assets = returns.size();
        const Index days = assets > 0 ? returns[0].size() : 0;
        if (components == 0 || days < 2)
        {
            throw std::logic_error("principal components need at least one component and two returns");
        }
        // Y, the standardised returns (p. 6), one column per asset that moves.
        std::vector<Index> moving;
        std::vector<Real> sigma(assets, 0.0);
        Matrix y(static_cast<Eigen::Index>(days), static_cast<Eigen::Index>(assets));
        for (Index i = 0; i < assets; ++i)
        {
            const Eigen::Map<const Vector> r(returns[i].data(), static_cast<Eigen::Index>(days));
            const auto column = static_cast<Eigen::Index>(moving.size());
            y.col(column) = r.array() - r.mean();
            sigma[i] = std::sqrt(y.col(column).squaredNorm() / static_cast<Real>(days - 1));
            if (sigma[i] > kRounding)
            {
                y.col(column) /= sigma[i];
                moving.push_back(i);
            }
        }
        const auto n = static_cast<Eigen::Index>(moving.size());
        const auto m = static_cast<Eigen::Index>(components);
        if (m > n || components > days - 1)
        {
            return std::nullopt;
        }
        // The eigenvectors of rho = Y'Y / (M - 1), or, when there are fewer
        // days than assets, those of Y Y' / (M - 1): the two matrices have the
        // same positive eigenvalues, and v = Y'u / sqrt((M - 1) lambda).
        const bool byDay = static_cast<Eigen::Index>(days) < n;
        const Eigen::Index size = byDay ? static_cast<Eigen::Index>(days) : n;
        Matrix product = Matrix::Zero(size, size);
        const auto moves = y.leftCols(n);
        const Real scale = 1.0 / static_cast<Real>(days - 1);
        if (byDay)
        {
            product.selfadjointView<Eigen::Lower>().rankUpdate(moves, scale);
        }
        else
        {
            product.selfadjointView<Eigen::Lower>().rankUpdate(moves.transpose(), scale);
        }
        const Eigen::SelfAdjointEigenSolver<Matrix> solver(product);
        if (solver.info() != Eigen::Success)
        {
            return std::nullopt;
        }
        Eigenportfolios out;
        out.weights.assign(components * assets, 0.0);
        for (Eigen::Index k = 0; k < m; ++k)
        {
            const Real value = solver.eigenvalues()(size - 1 - k);
            // The eigenvalues sum to n: one that is zero is so up to that.
            if (!(value > 1e-10 * static_cast<Real>(n)))
            {
                return std::nullopt;
            }
            Vector v = solver.eigenvectors().col(size - 1 - k);
            if (byDay)
            {
                v = (moves.transpose() * v * std::sqrt(scale / value)).eval();
            }
            out.eigenvalues.push_back(value);
            for (Eigen::Index j = 0; j < n; ++j)
            {
                const Index asset = moving[static_cast<Index>(j)];
                out.weights[static_cast<Index>(k) * assets + asset] = v(j) / sigma[asset];
            }
        }
        return out;
    }

    std::vector<std::optional<ResidualModel>> fit_component_residuals(std::span<const std::span<const Real>> returns, std::span<const Real> hedge,
                                                                      Index components)
    {
        const Index assets = returns.size();
        const Index window = hedge.size();
        std::vector<std::optional<ResidualModel>> models(assets);
        if (assets == 0)
        {
            return models;
        }
        if (window < components + 4 || returns[0].size() < window)
        {
            throw std::logic_error("a residual is fitted on at least 4 returns more than it has components");
        }
        const std::optional<Eigenportfolios> portfolios = eigenportfolios(returns, components);
        if (!portfolios)
        {
            return models;
        }
        const auto rows = static_cast<Eigen::Index>(window);
        Matrix r(rows, static_cast<Eigen::Index>(assets));
        for (Index i = 0; i < assets; ++i)
        {
            r.col(static_cast<Eigen::Index>(i)) = Eigen::Map<const Vector>(returns[i].data() + (returns[i].size() - window), rows);
        }
        // The regression on a constant and on F_j = sum_i Q_ij R_i (p. 10),
        // the same for every stock: the residual is what is left of the
        // returns out of the space of these columns.
        const Eigen::Map<const Matrix> weights(portfolios->weights.data(), static_cast<Eigen::Index>(assets), static_cast<Eigen::Index>(components));
        Matrix x(rows, static_cast<Eigen::Index>(components + 1));
        x.col(0).setOnes();
        x.rightCols(static_cast<Eigen::Index>(components)) = r * weights;
        for (Eigen::Index k = 0; k < x.cols(); ++k)
        {
            const Real norm = x.col(k).norm();
            if (!(norm > 0.0))
            {
                return models;
            }
            x.col(k) /= norm;
        }
        Eigen::ColPivHouseholderQR<Matrix> qr(x);
        qr.setThreshold(1e-10);
        if (qr.rank() < x.cols())
        {
            return models;
        }
        const Matrix q = qr.householderQ() * Matrix::Identity(rows, x.cols());
        const Matrix residuals = r - q * (q.transpose() * r);
        for (Index i = 0; i < assets; ++i)
        {
            const std::optional<Line> line = regress(hedge, returns[i].last(window));
            if (!line)
            {
                return std::vector<std::optional<ResidualModel>>(assets);
            }
            models[i] = fitProcess({residuals.col(static_cast<Eigen::Index>(i)).data(), window});
            if (models[i])
            {
                models[i]->beta = line->slope;
            }
        }
        return models;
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
        if (config.hedges.empty() || config.sectors.empty() != (config.components > 0))
        {
            throw Error("the residuals need either the sector of each stock and the sector each hedge stands for, or principal components and one hedge");
        }
        if (config.components > 0)
        {
            if (config.window < config.components + 4)
            {
                throw Error("the regression on " + std::to_string(config.components) + " components needs a window of at least " +
                            std::to_string(config.components + 4) + " daily returns");
            }
            if (config.estimation < config.window)
            {
                throw Error("the correlation matrix reads at least the daily returns of the regression");
            }
        }
        else if (config.estimation != 0)
        {
            throw Error("only the principal components have a correlation matrix");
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
        std::string text;
        if (config.components > 0)
        {
            const std::string estimation = std::to_string(config.estimation);
            const std::string components = std::to_string(config.components);
            text = "residual statistical arbitrage (Avellaneda and Lee 2010, with principal components and one hedge): after every close, the correlation "
                   "matrix of the daily total returns over the last " +
                   estimation + " trading days (correlation=" + estimation + ") of the stocks in the universe and quoted on every one of them gives its " +
                   components + " first eigenportfolios (components=" + components + "); the returns of each stock over the last " + window +
                   " trading days (window=" + window + ") are regressed, with a constant, on those of these portfolios";
        }
        else
        {
            text = "residual statistical arbitrage (Avellaneda and Lee 2010, with one hedge per sector): after every close, the daily total returns "
                   "of each stock over the last " +
                   window + " trading days (window=" + window +
                   ") are regressed, with a constant, on those of the hedge of its sector, among the stocks in the universe and quoted on every day of "
                   "the window, as their hedge is";
        }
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
        text += config.components > 0 ? "; the beta is that of the stock on the hedge alone, over the same window (the paper does not say which)" : "";
        if (config.daily_hedge)
        {
            text += "; after every close, the hedge is set to minus the sum of the beta of the day times the value held in each stock of its open positions "
                    "(hedge=daily)";
        }
        else
        {
            text += "; the beta is that of the day the position opened, where the paper hedges every day, and when a position opens or closes, the hedge goes "
                    "back to the initial sizes of all its open positions (hedge=opening)";
        }
        text += std::string("; ") + (config.components > 0 ? kComponentsBrokenRule : kResidualBrokenRule);
        text += std::string("; ") + (config.components > 0 ? kComponentsGapRule : kResidualGapRule);
        text += "; an s-score that jumps from beyond one threshold to beyond the other in one day reverses the position that day";
        text += std::string("; ") + kResidualResentRule;
        text += "; the number of open positions is not bounded, nor is the gross exposure";
        return text;
    }

    std::vector<Index> residual_hedges(const MarketView &market, const ResidualConfig &config)
    {
        const Index t = market.day();
        const std::vector<std::int64_t> sectors = config.components > 0
                                                      ? std::vector<std::int64_t>(market.assets(), 0)
                                                      : market.table_row<std::int64_t>(config.sectors, t, -1, config.sectors_by_date);
        std::vector<std::int64_t> stands = market.table_row<std::int64_t>(config.hedges, t, -1, config.hedges_by_date);
        if (config.components > 0)
        {
            // One hedge for every stock, whatever its code.
            for (std::int64_t &code : stands)
            {
                code = code >= 0 ? 0 : -1;
            }
        }
        std::map<std::int64_t, Index> hedge;
        for (Index i = 0; i < market.assets(); ++i)
        {
            // A hedge that is gone leaves its place to the one that follows it.
            if (stands[i] >= 0 && present(market, i) && !hedge.emplace(stands[i], i).second)
            {
                if (config.components > 0)
                {
                    throw Error("two assets of the universe (columns " + std::to_string(hedge[0]) + " and " + std::to_string(i) + ") are hedges on " +
                                format_date(market.date(t)) + ": with principal components, one asset hedges every stock");
                }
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
        const Index w = config_.history();
        for (Index i = 0; i < market.assets(); ++i)
        {
            const Real r = t == 0 ? kNaN : dayReturn(market, t, i);
            returns_[2 * w * i + t % w] = r;
            returns_[2 * w * i + t % w + w] = r;
            run_[i] = is_missing(r) ? 0 : run_[i] + 1;
        }
    }

    std::span<const Real> ResidualBook::lastReturns(Index t, Index asset, Index days) const
    {
        const Index w = config_.history();
        return {returns_.data() + 2 * w * asset + (t + 1) % w + (w - days), days};
    }

    std::vector<std::optional<ResidualModel>> ResidualBook::modelsOnHedges(const MarketView &market, const std::vector<Index> &hedges) const
    {
        const Index t = market.day();
        const Index w = config_.window;
        std::vector<std::optional<ResidualModel>> models(market.assets());
        for (Index i = 0; i < market.assets(); ++i)
        {
            const Index h = hedges[i];
            if (h != npos && present(market, i) && run_[i] >= w && run_[h] >= w)
            {
                models[i] = fit_residual(lastReturns(t, i, w), lastReturns(t, h, w));
            }
        }
        return models;
    }

    std::vector<std::optional<ResidualModel>> ResidualBook::modelsOnComponents(const MarketView &market, const std::vector<Index> &hedges) const
    {
        const Index t = market.day();
        std::vector<std::optional<ResidualModel>> models(market.assets());
        std::vector<Index> stocks;
        std::vector<std::span<const Real>> returns;
        for (Index i = 0; i < market.assets(); ++i)
        {
            if (hedges[i] != npos && present(market, i) && run_[i] >= config_.estimation && run_[hedges[i]] >= config_.window)
            {
                stocks.push_back(i);
                returns.push_back(lastReturns(t, i, config_.estimation));
            }
        }
        if (stocks.empty())
        {
            return models;
        }
        const std::vector<std::optional<ResidualModel>> fitted =
            fit_component_residuals(returns, lastReturns(t, hedges[stocks.front()], config_.window), config_.components);
        for (Index k = 0; k < stocks.size(); ++k)
        {
            models[stocks[k]] = fitted[k];
        }
        return models;
    }

    // The model and the s-score of each stock today. A stock without a
    // position also takes the hedge and the beta of today.
    void ResidualBook::fitModels(const MarketView &market, const std::vector<Index> &hedges)
    {
        const std::vector<std::optional<ResidualModel>> models =
            config_.components > 0 ? modelsOnComponents(market, hedges) : modelsOnHedges(market, hedges);
        Real total = 0.0;
        modelled_ = 0;
        for (const std::optional<ResidualModel> &model : models)
        {
            if (model && model->reversion < config_.reversion)
            {
                total += model->mean;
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
            else if (config_.daily_hedge && model)
            {
                state.beta = model->beta;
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
            returns_.assign(2 * config_.history() * market.assets(), kNaN);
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

    std::vector<Real> ResidualBook::weights(std::span<const Real> held) const
    {
        std::vector<Real> out(stocks_.size(), 0.0);
        for (Index i = 0; i < stocks_.size(); ++i)
        {
            const ResidualState &state = stocks_[i];
            if (state.side != 0)
            {
                const Real leg = static_cast<Real>(state.side) * config_.size;
                out[i] += leg;
                const bool holds = config_.daily_hedge && static_cast<Real>(state.side) * held[i] > 0.0;
                out[state.hedge] -= (holds ? held[i] : leg) * state.beta;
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
        if (t < config.history())
        {
            return out;
        }
        const auto quoted = [&](Index i, Index days)
        {
            for (Index s = t - days; s <= t; ++s)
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
            if (hedges[i] != npos && present(market, i) && quoted(i, config.history()) && quoted(hedges[i], config.window))
            {
                out.push_back(i);
            }
        }
        return out;
    }

} // namespace quantBacktest
