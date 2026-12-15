#include "quantBacktest/construction/allocation_strategy.hpp"

#include "quantBacktest/construction/covariance.hpp"
#include "quantBacktest/construction/optimizer.hpp"
#include "quantBacktest/costs/cost_model.hpp"

#include <cmath>
#include <memory>
#include <cstdio>
#include <limits>

namespace quantBacktest
{

    namespace
    {

        const char *methodName(AllocationMethod method)
        {
            switch (method)
            {
                case AllocationMethod::EqualWeight:
                    return "equal weight";
                case AllocationMethod::MinimumVariance:
                    return "minimum variance";
                case AllocationMethod::MaximumSharpe:
                    return "maximum Sharpe ratio";
                case AllocationMethod::RiskParity:
                    return "risk parity (equal risk contribution)";
            }
            return "";
        }

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        // Forwards the first decision of a strategy, then nothing: buy and
        // hold of its first weights.
        class FirstDecisionOnly final : public Strategy
        {
          public:
            explicit FirstDecisionOnly(Strategy &inner)
                : inner_(inner) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                if (!done_)
                {
                    inner_.decide(market, book, decision);
                    done_ = decision.kind != DecisionKind::None;
                }
            }

          private:
            Strategy &inner_;
            bool done_ = false;
        };

    } // namespace

    void check_against(const AllocationConfig &allocation, const BacktestConfig &backtest)
    {
        const std::optional<VolatilityTarget> &target = allocation.rebalancing.volatility_target;
        if (target && target->max_gross > 1.0 && !backtest.allow_borrowing)
        {
            throw Error("a volatility target with a gross exposure above 100 % borrows: the run must allow borrowing");
        }
        const std::optional<RealizedScaling> &realized = allocation.rebalancing.realized_scaling;
        if (realized && realized->max_gross > 1.0 && !backtest.allow_borrowing)
        {
            throw Error("a scaling by the realized volatility with a gross exposure above 100 % borrows: the run must allow borrowing");
        }
    }

    namespace
    {

        RunControl share(const RunControl &control, double from, double width)
        {
            RunControl part;
            part.cancel = control.cancel;
            if (control.progress)
            {
                part.progress = [&control, from, width](double fraction)
                { control.progress(from + width * fraction); };
            }
            return part;
        }

    } // namespace

    AllocationStrategy::AllocationStrategy(const AllocationConfig &config)
        : config_(config)
    {
        if (config.lookback < 2)
        {
            throw Error("the estimation window must hold at least 2 returns");
        }
        if (!(config.min_weight >= -1.0) || !(config.max_weight <= 2.0) || !(config.min_weight <= config.max_weight))
        {
            throw Error("the bounds of a weight must satisfy -1 <= minimum <= maximum <= 2; a negative minimum is a short position, which the run must allow");
        }
        if (config.method == AllocationMethod::RiskParity && (config.min_weight != 0.0 || config.max_weight != 1.0))
        {
            throw Error("risk parity takes no bounds: a bounded portfolio does not have equal risk contributions");
        }
        if (!(config.periods_per_year > 0.0))
        {
            throw Error("the number of periods per year must be positive");
        }
        const RebalancePolicy &policy = config.rebalancing;
        validate(policy, config.lookback);
        const bool redistributes = (policy.volatility_cap && policy.volatility_cap->action == CapAction::Redistribute) ||
                                   (policy.risk_contribution_cap && policy.risk_contribution_cap->action == CapAction::Redistribute);
        if (config.min_weight < 0.0 && (redistributes || policy.risk_contribution_cap))
        {
            throw Error("the risk-contribution cap and the redistribution of a capped weight apply to long portfolios only: the minimum weight must be zero or more");
        }
    }

    std::string AllocationStrategy::describe() const
    {
        char bounds[96];
        std::snprintf(bounds, sizeof(bounds), "each weight between %g %% and %g %%", 100.0 * config_.min_weight, 100.0 * config_.max_weight);
        std::string text = methodName(config_.method);
        if (config_.method != AllocationMethod::EqualWeight)
        {
            text += config_.covariance == CovarianceEstimator::LedoitWolf ? ", Ledoit-Wolf (2004) covariance" : ", sample covariance";
        }
        if (config_.method == AllocationMethod::MaximumSharpe)
        {
            text += ", expected excess returns equal to their mean over the window";
        }
        text += config_.expanding
                    ? ", estimated on every daily return up to the decision day (at least " + std::to_string(config_.lookback) + ")"
                    : ", estimated on the " + std::to_string(config_.lookback) + " daily returns that end on the decision day";
        if (config_.method != AllocationMethod::RiskParity)
        {
            text += std::string(", ") + bounds;
        }
        text += ", " + quantBacktest::describe(config_.rebalancing);
        text += "; held: the assets quoted on every day of the window and in the universe on the decision day";
        if (config_.selection)
        {
            text += ", " + config_.selection->describe();
        }
        return text;
    }

    void AllocationStrategy::decide(const MarketView &market, const BookView &book, Decision &decision)
    {
        const Index t = market.day();
        const Index assets = market.assets();
        held_.assign(assets, 0.0);
        for (Index i = 0; i < assets; ++i)
        {
            if (book.shares[i] != 0.0)
            {
                held_[i] = book.value > 0.0 && !is_missing(book.prices[i]) ? book.exposure(i) / book.value : kNaN;
            }
        }
        advanceShadow(market);
        if (t < config_.lookback || (config_.selection && !config_.selection->ready(market)))
        {
            return;
        }
        const RebalancePolicy &policy = config_.rebalancing;
        if (calendar_fires(policy.calendar, market.dates(), t))
        {
            estimate(market, decision, {{RebalanceCause::Calendar}});
            return;
        }
        if (target_.empty())
        {
            if (policy.calendar.rule == CalendarRule::None)
            {
                estimate(market, decision, {{RebalanceCause::Initial}});
            }
            return;
        }
        // The triggers compare the book with the target: not while a decision
        // waits for its execution, nor during the cooldown.
        if (!policy.has_triggers() || book.pending > 0 || t - last_ <= policy.cooldown)
        {
            return;
        }
        checkTriggers(market, decision);
    }

    // The return of the unscaled portfolio over day t, from the close before:
    // each weight times the total return of its asset, the rest at the cash
    // rate; an asset without both closes adds nothing that day. The weights
    // then drift with the returns, as those of a portfolio left alone.
    void AllocationStrategy::advanceShadow(const MarketView &market)
    {
        const Index t = market.day();
        if (shadow_.empty() || t <= shadowDay_)
        {
            return;
        }
        shadowDay_ = t;
        Real invested = 0.0;
        Real r = 0.0;
        std::vector<Real> growth(shadow_.size(), 1.0);
        for (Index i = 0; i < shadow_.size(); ++i)
        {
            if (shadow_[i] == 0.0)
            {
                continue;
            }
            invested += shadow_[i];
            const Real before = market.close(t - 1, i);
            const Real now = market.close(t, i);
            if (!is_missing(before) && !is_missing(now))
            {
                growth[i] = market.split_ratio(t, i) * (now + market.dividend(t, i)) / before;
                r += shadow_[i] * (growth[i] - 1.0);
            }
        }
        r += (1.0 - invested) * market.cash_rate(t);
        shadowReturns_.push_back(r);
        for (Index i = 0; i < shadow_.size(); ++i)
        {
            shadow_[i] *= growth[i] / (1.0 + r);
        }
    }

    std::vector<Real> AllocationStrategy::covarianceOf(const MarketView &market, std::span<const Index> assets) const
    {
        return ex_ante_covariance(market, assets, *config_.rebalancing.volatility, config_.covariance == CovarianceEstimator::LedoitWolf);
    }

    void AllocationStrategy::estimate(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons)
    {
        const Index t = market.day();
        const Index assets = market.assets();
        const Index window = config_.expanding ? t : config_.lookback;

        // Assets that can be held: in the universe today, quoted on every day
        // of the window.
        std::vector<Index> eligible;
        for (Index i = 0; i < assets; ++i)
        {
            bool quoted = market.in_universe(t, i);
            for (Index s = t - window; quoted && s <= t; ++s)
            {
                quoted = !is_missing(market.close(s, i));
            }
            if (quoted)
            {
                eligible.push_back(i);
            }
        }
        if (config_.selection && !eligible.empty())
        {
            std::vector<std::uint8_t> flags(assets, 0);
            for (const Index i : eligible)
            {
                flags[i] = 1;
            }
            config_.selection->select(market, flags);
            std::vector<Index> selected;
            for (const Index i : eligible)
            {
                if (flags[i] != 0)
                {
                    selected.push_back(i);
                }
            }
            if (selected.empty())
            {
                throw Error("no asset is selected on " + format_date(market.date(t)) + ": of the " + std::to_string(eligible.size()) +
                            " assets that can be held, none passes the selection of the strategy");
            }
            eligible = std::move(selected);
        }
        const Index n = eligible.size();
        if (n == 0)
        {
            throw Error("no asset can be held on " + format_date(market.date(t)) + ": none is quoted over the whole estimation window");
        }

        // Total returns of the window, from raw closes and corporate actions.
        std::vector<Real> returns(window * n);
        std::vector<Real> excess(window * n);
        for (Index k = 0; k < window; ++k)
        {
            const Index s = t - window + 1 + k;
            const Real rate = market.cash_rate(s);
            for (Index j = 0; j < n; ++j)
            {
                const Index i = eligible[j];
                const Real r = market.split_ratio(s, i) * (market.close(s, i) + market.dividend(s, i)) / market.close(s - 1, i) - 1.0;
                returns[k * n + j] = r;
                excess[k * n + j] = r - rate;
            }
        }
        const MatrixView returnsView{returns.data(), window, n};
        const std::vector<Real> lower(n, config_.min_weight);
        const std::vector<Real> upper(n, config_.max_weight);

        std::vector<Real> weights;
        Real shrinkage = 0.0;
        if (config_.method == AllocationMethod::EqualWeight)
        {
            weights = equal_weights(n);
            if (weights.front() > config_.max_weight + 1e-12 || weights.front() < config_.min_weight - 1e-12)
            {
                throw Error("infeasible on " + format_date(market.date(t)) + ": equal weights over " + std::to_string(n) + " assets are outside the bounds");
            }
        }
        else
        {
            const Covariance covariance = config_.covariance == CovarianceEstimator::LedoitWolf ? ledoit_wolf_covariance(returnsView)
                                                                                                : sample_covariance(returnsView);
            shrinkage = covariance.shrinkage;
            try
            {
                switch (config_.method)
                {
                    case AllocationMethod::MinimumVariance:
                        weights = minimum_variance(covariance.view(), lower, upper);
                        break;
                    case AllocationMethod::MaximumSharpe:
                        weights = maximum_sharpe(covariance.view(), mean_returns({excess.data(), window, n}), lower, upper);
                        break;
                    default:
                        weights = risk_parity(covariance.view());
                        break;
                }
            }
            catch (const Error &error)
            {
                throw Error(std::string(error.what()) + " (" + std::to_string(n) + " assets on " + format_date(market.date(t)) + ")");
            }
        }

        base_.assign(assets, 0.0);
        for (Index j = 0; j < n; ++j)
        {
            base_[eligible[j]] = weights[j];
        }
        if (config_.rebalancing.has_risk_rules())
        {
            const std::vector<Real> covariance = covarianceOf(market, eligible);
            sizeFull(weights, covariance, eligible, reasons);
        }
        if (config_.rebalancing.realized_scaling)
        {
            // The volatility of the unscaled portfolio over the window that
            // ends today; then this target, unscaled, becomes that portfolio.
            const RealizedScaling &scaling = *config_.rebalancing.realized_scaling;
            const bool measured = shadowReturns_.size() >= scaling.window;
            const Real volatility =
                measured ? realized_volatility(std::span<const Real>(shadowReturns_).last(scaling.window), scaling.demean, config_.periods_per_year) : kNaN;
            shadow_.assign(assets, 0.0);
            for (Index j = 0; j < n; ++j)
            {
                shadow_[eligible[j]] = weights[j];
            }
            shadowDay_ = t;
            if (!measured)
            {
                return;
            }
            scale_to_realized(weights, volatility, scaling, &reasons);
        }

        // Sharpe ratio of the weights targeted, on the window itself.
        Real mean = 0.0;
        std::vector<Real> portfolio(window, 0.0);
        for (Index k = 0; k < window; ++k)
        {
            for (Index j = 0; j < n; ++j)
            {
                portfolio[k] += weights[j] * excess[k * n + j];
            }
            mean += portfolio[k] / static_cast<Real>(window);
        }
        Real squares = 0.0;
        for (const Real x : portfolio)
        {
            squares += (x - mean) * (x - mean);
        }
        const Real deviation = std::sqrt(squares / static_cast<Real>(window - 1));
        const Real sharpe = deviation > 0.0 ? mean / deviation * std::sqrt(config_.periods_per_year) : kNaN;

        std::vector<Real> target(assets, 0.0);
        for (Index j = 0; j < n; ++j)
        {
            target[eligible[j]] = weights[j];
        }
        target_ = target;
        emit(market, decision, std::move(target), false, std::move(reasons), sharpe, shrinkage, n);
    }

    void AllocationStrategy::sizeFull(std::span<Real> weights, std::span<const Real> covariance, std::span<const Index> assets,
                                      std::vector<RebalanceReason> &reasons)
    {
        const RebalancePolicy &policy = config_.rebalancing;
        const Index n = assets.size();
        const Real ppy = config_.periods_per_year;
        std::vector<std::uint8_t> receives(n, 1);
        if (sigma_.empty())
        {
            sigma_.assign(held_.size(), kNaN);
        }
        if (policy.volatility_cap)
        {
            const VolatilityCap &cap = *policy.volatility_cap;
            const std::vector<Real> sigma = volatilities(covariance, n, ppy);
            Real freed = 0.0;
            for (Index j = 0; j < n; ++j)
            {
                sigma_[assets[j]] = sigma[j];
                if (sigma[j] > cap.maximum && weights[j] != 0.0)
                {
                    const Real scale = cap.maximum / sigma[j];
                    freed += weights[j] * (1.0 - scale);
                    weights[j] *= scale;
                    receives[j] = 0;
                    reasons.push_back({RebalanceCause::Volatility, assets[j], sigma[j], cap.maximum});
                }
            }
            if (cap.action == CapAction::Redistribute && freed > 0.0)
            {
                redistribute(weights, freed, receives, config_.max_weight);
            }
        }
        if (policy.risk_contribution_cap)
        {
            const RiskContributionCap &cap = *policy.risk_contribution_cap;
            cap_risk_contributions(weights, covariance, cap.maximum, cap.action, config_.max_weight, receives, assets, &reasons);
        }
        if (policy.volatility_target)
        {
            scale_to_volatility(weights, covariance, *policy.volatility_target, ppy, &reasons);
        }
    }

    void AllocationStrategy::checkTriggers(const MarketView &market, Decision &decision)
    {
        const RebalancePolicy &policy = config_.rebalancing;
        const Index t = market.day();
        const Index assets = market.assets();
        const Real ppy = config_.periods_per_year;
        std::vector<RebalanceReason> reasons;

        // Drift of each weight held from its target.
        std::vector<Real> width(assets, kNaN);
        std::vector<Index> drifting;
        if (policy.drift)
        {
            const DriftBand &band = *policy.drift;
            for (Index i = 0; i < assets; ++i)
            {
                if (is_missing(held_[i]))
                {
                    continue;
                }
                Real w = std::numeric_limits<Real>::infinity();
                if (!is_missing(band.absolute))
                {
                    w = band.absolute;
                }
                if (!is_missing(band.relative))
                {
                    w = std::min(w, band.relative * std::abs(target_[i]));
                }
                width[i] = w;
                const Real gap = std::abs(held_[i] - target_[i]);
                if (gap > w + 1e-12)
                {
                    drifting.push_back(i);
                    reasons.push_back({RebalanceCause::Drift, i, gap, w});
                }
            }
        }

        // Risk of what is held, on the assets whose risk can be measured.
        std::vector<Index> measured;
        std::vector<Real> covariance;
        std::vector<Real> sigma;
        std::vector<Index> volatile_;
        bool contributionFired = false;
        bool targetFired = false;
        if (policy.has_risk_rules())
        {
            const Index window = policy.volatility->window;
            for (Index i = 0; i < assets; ++i)
            {
                bool quoted = !is_missing(held_[i]) && held_[i] != 0.0;
                for (Index s = t - window; quoted && s <= t; ++s)
                {
                    quoted = !is_missing(market.close(s, i));
                }
                if (quoted)
                {
                    measured.push_back(i);
                }
            }
            if (!measured.empty())
            {
                const Index m = measured.size();
                covariance = covarianceOf(market, measured);
                sigma = volatilities(covariance, m, ppy);
                std::vector<Real> w(m);
                for (Index j = 0; j < m; ++j)
                {
                    w[j] = held_[measured[j]];
                }
                if (policy.volatility_cap)
                {
                    const VolatilityCap &cap = *policy.volatility_cap;
                    for (Index j = 0; j < m; ++j)
                    {
                        const Real before = sigma_[measured[j]];
                        if (sigma[j] > cap.maximum * (1.0 + cap.band) && (is_missing(before) || sigma[j] > before * (1.0 + cap.band)))
                        {
                            volatile_.push_back(j);
                            reasons.push_back({RebalanceCause::Volatility, measured[j], sigma[j], cap.maximum});
                        }
                    }
                }
                if (policy.risk_contribution_cap)
                {
                    const RiskContributionCap &cap = *policy.risk_contribution_cap;
                    const std::vector<Real> shares = risk_contributions({covariance.data(), m, m}, w);
                    for (Index j = 0; j < m; ++j)
                    {
                        if (shares[j] > cap.maximum * (1.0 + cap.band))
                        {
                            contributionFired = true;
                            reasons.push_back({RebalanceCause::RiskContribution, measured[j], shares[j], cap.maximum});
                        }
                    }
                }
                if (policy.volatility_target)
                {
                    const VolatilityTarget &target = *policy.volatility_target;
                    const Real volatility = std::sqrt(portfolio_variance({covariance.data(), m, m}, w) * ppy);
                    Real gross = 0.0;
                    for (const Real x : w)
                    {
                        gross += std::abs(x);
                    }
                    // Below the band, it fires only if the gross limit leaves
                    // room to scale up: a portfolio already at its limit would
                    // otherwise fire every day.
                    const Real room = std::min(target.target / volatility, target.max_gross / gross);
                    if (volatility > target.target * (1.0 + target.band) ||
                        (volatility < target.target * (1.0 - target.band) && room > 1.0 / (1.0 - target.band)))
                    {
                        targetFired = true;
                        reasons.push_back({RebalanceCause::PortfolioVolatility, npos, volatility, target.target});
                    }
                }
            }
        }
        if (reasons.empty())
        {
            return;
        }

        if (!drifting.empty() && policy.drift->action == DriftAction::Reestimate)
        {
            estimate(market, decision, std::move(reasons));
            return;
        }
        if (!drifting.empty() && policy.drift->action == DriftAction::ToTarget)
        {
            // The target of the last estimation, sized for today's risk.
            std::vector<Real> proposal(assets, kNaN);
            std::vector<Index> sized;
            for (Index i = 0; i < assets; ++i)
            {
                if (base_[i] == 0.0)
                {
                    proposal[i] = 0.0;
                    continue;
                }
                bool quoted = true;
                const Index window = policy.has_risk_rules() ? policy.volatility->window : 0;
                for (Index s = t - window; quoted && s <= t; ++s)
                {
                    quoted = !is_missing(market.close(s, i));
                }
                if (quoted)
                {
                    sized.push_back(i);
                }
            }
            std::vector<Real> w(sized.size());
            for (Index j = 0; j < sized.size(); ++j)
            {
                w[j] = base_[sized[j]];
            }
            if (policy.has_risk_rules() && !sized.empty())
            {
                sizeFull(w, covarianceOf(market, sized), sized, reasons);
            }
            for (Index j = 0; j < sized.size(); ++j)
            {
                proposal[sized[j]] = w[j];
            }
            for (Index i = 0; i < assets; ++i)
            {
                if (!is_missing(proposal[i]))
                {
                    target_[i] = proposal[i];
                }
            }
            emit(market, decision, std::move(proposal), false, std::move(reasons), kNaN, kNaN, sized.size());
            return;
        }

        // A partial rebalancing, from what is held.
        std::vector<Real> proposal = held_;
        for (const Index i : drifting)
        {
            proposal[i] = target_[i] + std::copysign(width[i], held_[i] - target_[i]);
        }
        const bool risk = !volatile_.empty() || contributionFired || targetFired;
        if (!measured.empty())
        {
            const Index m = measured.size();
            std::vector<Real> w(m);
            for (Index j = 0; j < m; ++j)
            {
                w[j] = proposal[measured[j]];
            }
            std::vector<std::uint8_t> receives(m, 1);
            if (!volatile_.empty())
            {
                const VolatilityCap &cap = *policy.volatility_cap;
                Real freed = 0.0;
                for (const Index j : volatile_)
                {
                    const Real before = sigma_[measured[j]];
                    const Real was = is_missing(before) ? 1.0 : std::min(1.0, cap.maximum / before);
                    const Real now = std::min(1.0, cap.maximum / sigma[j]);
                    const Real resized = w[j] * now / was;
                    freed += w[j] - resized;
                    w[j] = resized;
                    receives[j] = 0;
                    sigma_[measured[j]] = sigma[j];
                }
                if (cap.action == CapAction::Redistribute && freed > 0.0)
                {
                    redistribute(w, freed, receives, config_.max_weight);
                }
            }
            if (policy.risk_contribution_cap)
            {
                const RiskContributionCap &cap = *policy.risk_contribution_cap;
                cap_risk_contributions(w, covariance, cap.maximum, cap.action, config_.max_weight, receives, measured, nullptr);
            }
            if (targetFired)
            {
                scale_to_volatility(w, covariance, *policy.volatility_target, ppy, nullptr);
            }
            for (Index j = 0; j < m; ++j)
            {
                proposal[measured[j]] = w[j];
            }
        }
        if (risk)
        {
            for (Index i = 0; i < assets; ++i)
            {
                if (!is_missing(proposal[i]) && proposal[i] != held_[i])
                {
                    target_[i] = proposal[i];
                }
            }
        }
        emit(market, decision, std::move(proposal), true, std::move(reasons), kNaN, kNaN, measured.size());
    }

    bool AllocationStrategy::emit(const MarketView &market, Decision &decision, std::vector<Real> weights, bool partial,
                                  std::vector<RebalanceReason> reasons, Real sharpe, Real shrinkage, Index eligible)
    {
        const Real minimum = config_.rebalancing.min_trade;
        bool trades = false;
        for (Index i = 0; i < weights.size(); ++i)
        {
            if (is_missing(weights[i]))
            {
                continue;
            }
            const Real now = held_[i];
            // Partial: an asset no rule moved is not traded at all.
            if (partial && weights[i] == now)
            {
                weights[i] = kNaN;
                continue;
            }
            const bool exit = weights[i] == 0.0 && now != 0.0;
            if (minimum > 0.0 && !is_missing(now) && !exit && std::abs(weights[i] - now) < minimum)
            {
                weights[i] = kNaN;
                continue;
            }
            trades = true;
        }
        if (!trades)
        {
            return false;
        }
        AllocationRecord record;
        record.date = market.date(market.day());
        record.weights = std::move(weights);
        record.eligible = eligible;
        record.in_sample_sharpe = sharpe;
        record.shrinkage = shrinkage;
        record.reasons = std::move(reasons);
        decision.kind = DecisionKind::TargetWeights;
        decision.values = record.weights;
        history_.push_back(std::move(record));
        last_ = market.day();
        return true;
    }

    void check_futures(const MarketData &market, const FuturesBook *futures)
    {
        const bool has = market.has_futures();
        if (has && futures == nullptr)
        {
            throw Error("the market holds futures: an allocation decides over products, so it needs the futures book that maps them to contracts");
        }
        if (!has && futures != nullptr)
        {
            throw Error("a futures book was given but the market holds no future");
        }
    }

    BacktestResult run_strategy(const MarketData &market, Strategy &strategy, const RootMarket *roots, const BacktestConfig &backtest,
                                const RunControl &control)
    {
        if (roots == nullptr)
        {
            return run_backtest(market, strategy, backtest, control);
        }
        FuturesAdapter adapter(strategy, *roots);
        return run_backtest(market, adapter, backtest, control);
    }

    ComparedRuns run_with_comparisons(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest,
                                      const RunControl &control, const FuturesBook *futures)
    {
        check_against(allocation, backtest);
        check_futures(market, futures);
        const std::unique_ptr<RootMarket> roots = futures != nullptr ? std::make_unique<RootMarket>(market, *futures) : nullptr;
        ComparedRuns out;
        if (roots)
        {
            out.columns = roots->columns();
        }
        const double runs = backtest.costs != nullptr ? 4.0 : 3.0;
        AllocationStrategy strategy(allocation);
        out.description = strategy.describe();
        out.strategy = run_strategy(market, strategy, roots.get(), backtest, share(control, 0.0, 1.0 / runs));
        out.allocations = strategy.history();

        // The data were controlled by the first run.
        BacktestConfig again = backtest;
        again.data_already_checked = true;

        AllocationConfig equal = allocation;
        equal.method = AllocationMethod::EqualWeight;
        equal.min_weight = 0.0;
        equal.max_weight = 1.0;
        equal.selection.reset();
        AllocationStrategy equalWeight(equal);
        out.equal_weight = run_strategy(market, equalWeight, roots.get(), again, share(control, 1.0 / runs, 1.0 / runs));

        AllocationStrategy first(allocation);
        FirstDecisionOnly hold(first);
        out.buy_and_hold = run_strategy(market, hold, roots.get(), again, share(control, 2.0 / runs, 1.0 / runs));

        if (backtest.costs != nullptr)
        {
            // A cost of zero, declared: the engine does not execute at the
            // signal's own close without a cost model.
            const ProportionalCost free(0.0);
            again.costs = &free;
            AllocationStrategy gross(allocation);
            out.gross = run_strategy(market, gross, roots.get(), again, share(control, 3.0 / runs, 1.0 / runs));
        }
        control.report(1.0);
        return out;
    }

    DecisionAt decide_at(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest, const RunControl &control,
                         const FuturesBook *futures)
    {
        if (market.dates.empty())
        {
            throw Error("no data: there is no day to decide on");
        }
        check_against(allocation, backtest);
        check_futures(market, futures);
        const std::unique_ptr<RootMarket> roots = futures != nullptr ? std::make_unique<RootMarket>(market, *futures) : nullptr;
        DecisionAt out;
        if (roots)
        {
            out.columns = roots->columns();
        }
        AllocationStrategy strategy(allocation);
        out.description = strategy.describe();
        out.run = run_strategy(market, strategy, roots.get(), backtest, control);
        out.as_of = market.dates.back();
        out.held = strategy.held();
        const std::vector<AllocationRecord> &history = strategy.history();
        if (!history.empty() && history.back().date == out.as_of)
        {
            out.rebalances = true;
            out.record = history.back();
        }
        return out;
    }

} // namespace quantBacktest
