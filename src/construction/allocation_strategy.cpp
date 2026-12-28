#include "quantBacktest/construction/allocation_strategy.hpp"

#include "quantBacktest/construction/black_litterman.hpp"
#include "quantBacktest/construction/covariance.hpp"
#include "quantBacktest/construction/optimizer.hpp"
#include "quantBacktest/costs/cost_model.hpp"

#include <algorithm>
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
                case AllocationMethod::MeanVariance:
                    return "mean-variance portfolio of the alphas of a signal";
                case AllocationMethod::BlackLitterman:
                    return "Black-Litterman portfolio (1992)";
                case AllocationMethod::LongShort:
                    return "legs chosen on a score (Jegadeesh and Titman 1993)";
                case AllocationMethod::RankWeights:
                    return "rank weights of the score (Frazzini and Pedersen 2014, section 3.2)";
                case AllocationMethod::Proportional:
                    return "weights proportional to the score";
                case AllocationMethod::TimeSeries:
                    return "each asset sized by its own signal, over the number of assets (Moskowitz, Ooi and Pedersen 2012, section 4.1)";
                case AllocationMethod::PairsDistance:
                    return "pairs trading (Gatev, Goetzmann and Rouwenhorst 2006)";
                case AllocationMethod::StatArbResidual:
                    return "residual statistical arbitrage (Avellaneda and Lee 2010)";
            }
            return "";
        }

        bool isSignal(AllocationMethod method)
        {
            return method == AllocationMethod::LongShort || method == AllocationMethod::RankWeights || method == AllocationMethod::Proportional ||
                   method == AllocationMethod::TimeSeries;
        }

        // The portfolio reads the alphas of a script.
        bool usesAlpha(AllocationMethod method)
        {
            return method == AllocationMethod::MeanVariance || method == AllocationMethod::BlackLitterman;
        }

        // A quadratic program, which can hold constraints.
        bool isOptimised(AllocationMethod method)
        {
            return method == AllocationMethod::MinimumVariance || method == AllocationMethod::MaximumSharpe || usesAlpha(method);
        }

        const char *weightingName(LegWeighting weighting)
        {
            switch (weighting)
            {
                case LegWeighting::Equal:
                    return "equal weights in each leg";
                case LegWeighting::Rank:
                    return "weights in each leg in proportion to the distance of the rank from the mean rank";
                case LegWeighting::Proportional:
                    return "weights in each leg in proportion to the distance of the score from the mean score";
            }
            return "";
        }

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        // Throws the same kind of error, with where it happened.
        [[noreturn]] void rethrow(const Error &error, const std::string &where)
        {
            if (dynamic_cast<const Undefined *>(&error) != nullptr)
            {
                throw Undefined(std::string(error.what()) + where);
            }
            throw Error(std::string(error.what()) + where);
        }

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

        // The comparison of a portfolio of pairs: the assets that could be
        // matched on each formation day, in equal weights until the next one.
        // Nothing is held before the first formation, nor after one that finds
        // no asset.
        class EqualWeightOfEligible final : public Strategy
        {
          public:
            EqualWeightOfEligible(const PairsConfig &pairs, const CalendarSchedule &calendar)
                : pairs_(pairs), calendar_(calendar) {}

            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                if (!forms_pairs(market, pairs_, calendar_))
                {
                    return;
                }
                const std::vector<Index> eligible = formation_eligible(market, pairs_);
                decision.kind = DecisionKind::TargetWeights;
                decision.values.assign(market.assets(), 0.0);
                for (const Index i : eligible)
                {
                    decision.values[i] = 1.0 / static_cast<Real>(eligible.size());
                }
            }

          private:
            PairsConfig pairs_;
            CalendarSchedule calendar_;
        };

        // The comparison of a portfolio of residuals, which has no calendar:
        // the stocks that can have a model, in equal weights, on the first day
        // of each month from the first full window on.
        class EqualWeightOfResiduals final : public Strategy
        {
          public:
            explicit EqualWeightOfResiduals(const ResidualConfig &residuals)
                : residuals_(residuals) {}

            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                if (market.day() < residuals_.history() || !calendar_fires({CalendarRule::FirstDayOfMonth, 0, std::nullopt}, market.dates(), market.day()))
                {
                    return;
                }
                const std::vector<Index> eligible = residual_eligible(market, residuals_);
                decision.kind = DecisionKind::TargetWeights;
                decision.values.assign(market.assets(), 0.0);
                for (const Index i : eligible)
                {
                    decision.values[i] = 1.0 / static_cast<Real>(eligible.size());
                }
            }

          private:
            ResidualConfig residuals_;
        };

    } // namespace

    void AssetSelection::signal(const MarketView &, std::span<const std::uint8_t>, SignalDay &) const
    {
        throw Error("this selection gives no score: a signal portfolio or a beta neutrality needs a strategy script");
    }

    bool AllocationConfig::sells_short() const noexcept
    {
        return min_weight < 0.0 || method == AllocationMethod::RankWeights || method == AllocationMethod::Proportional ||
               method == AllocationMethod::TimeSeries || method == AllocationMethod::PairsDistance || method == AllocationMethod::StatArbResidual ||
               (method == AllocationMethod::LongShort && short_leg);
    }

    bool AllocationConfig::borrows() const noexcept
    {
        return (leg_beta || method == AllocationMethod::TimeSeries) && !(max_gross && *max_gross <= 1.0);
    }

    void check_against(const AllocationConfig &allocation, const BacktestConfig &backtest)
    {
        // A negative minimum weight is refused by the engine at the first
        // short order, as in B4.
        const bool legs = isSignal(allocation.method) || allocation.method == AllocationMethod::PairsDistance ||
                          allocation.method == AllocationMethod::StatArbResidual;
        if (legs && allocation.sells_short() && !backtest.allow_short)
        {
            throw Error("a portfolio with a short leg sells short: the run must allow short selling");
        }
        if (allocation.borrows() && !backtest.allow_borrowing)
        {
            throw Error(allocation.leg_beta ? "legs levered to a beta borrow: the run must allow borrowing"
                                            : "a time-series portfolio sized on volatility can hold more than its capital: the run must allow borrowing, or "
                                              "cap its gross exposure at 100 %");
        }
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
        if (isSignal(config.method) && !config.selection)
        {
            throw Error("a signal portfolio needs the scores of a strategy script");
        }
        if (isSignal(config.method) && config.min_weight != 0.0)
        {
            throw Error("a signal portfolio takes no minimum weight: its legs give the signs");
        }
        if (usesAlpha(config.method))
        {
            if (!config.selection)
            {
                throw Error("expected returns from a signal need the alphas of a strategy script");
            }
            if (!(config.risk_aversion > 0.0) || !std::isfinite(config.risk_aversion))
            {
                throw Error("the risk aversion must be positive");
            }
            if (config.method == AllocationMethod::BlackLitterman && !(config.confidence > 0.0 && config.confidence <= 1.0))
            {
                throw Error("the confidence in the views must be above 0 % and at most 100 %");
            }
        }
        if ((config.sector_limits || config.max_turnover) && !isOptimised(config.method))
        {
            throw Error(std::string("a limit on the sectors or on the turnover is a constraint of an optimisation: a ") + methodName(config.method) +
                        " portfolio has none");
        }
        if (config.sector_limits)
        {
            const SectorLimits &limits = *config.sector_limits;
            if (!limits.minimum && !limits.maximum)
            {
                throw Error("a limit on the sectors needs a minimum or a maximum");
            }
            if ((limits.minimum && !std::isfinite(*limits.minimum)) || (limits.maximum && !std::isfinite(*limits.maximum)) ||
                (limits.minimum && limits.maximum && *limits.minimum > *limits.maximum))
            {
                throw Error("the limits on the weight of a sector must be finite, the minimum at most the maximum");
            }
            const RebalancePolicy &p = config.rebalancing;
            if (config.cohorts != 1 || (p.volatility_cap && p.volatility_cap->action == CapAction::Redistribute) ||
                (p.risk_contribution_cap && p.risk_contribution_cap->action == CapAction::Redistribute))
            {
                throw Error("a limit on the sectors does not go with overlapping portfolios or with a cap that redistributes weight: they would move weight "
                            "between the sectors after the optimisation");
            }
        }
        if (config.max_turnover)
        {
            if (!(*config.max_turnover > 0.0) || !std::isfinite(*config.max_turnover))
            {
                throw Error("the largest turnover of a rebalancing must be positive");
            }
            const RebalancePolicy &p = config.rebalancing;
            if (p.has_risk_rules() || p.realized_scaling || config.max_gross || config.cohorts != 1 || (p.drift && p.drift->action != DriftAction::Reestimate))
            {
                throw Error("a limit on the turnover does not go with a volatility rule, a risk-contribution cap, a gross limit, overlapping portfolios or a "
                            "drift band that trades back to the target: they would trade more, after the optimisation");
            }
        }
        if (config.max_gross && !(*config.max_gross > 0.0))
        {
            throw Error("the largest gross exposure must be positive");
        }
        if (config.method == AllocationMethod::TimeSeries && (config.neutral.any() || config.max_weight != 1.0))
        {
            throw Error("a time-series portfolio sizes each asset on its own signal: it takes no neutrality and no maximum weight");
        }
        if (config.leg_beta)
        {
            if (!(*config.leg_beta > 0.0) || !isSignal(config.method) || config.method == AllocationMethod::TimeSeries)
            {
                throw Error("the legs are levered to a positive beta, and only those of a cross-sectional signal portfolio");
            }
            if (config.neutral.any())
            {
                throw Error("legs levered to the same beta make the portfolio beta neutral: it takes no other neutrality");
            }
        }
        if (config.cohorts < 1)
        {
            throw Error("the number of overlapping portfolios must be at least one");
        }
        if (config.band)
        {
            if (config.method != AllocationMethod::LongShort || !config.selection)
            {
                throw Error("a buy/hold band applies to the legs of a long-short portfolio chosen by a strategy script");
            }
            if (!(config.band->buy > 0.0 && config.band->buy <= config.band->hold && config.band->hold <= 1.0))
            {
                throw Error("a buy/hold band needs 0 < buy <= hold <= 1");
            }
        }
        if (config.cohorts > 1)
        {
            if (config.rebalancing.calendar.rule == CalendarRule::None)
            {
                throw Error("overlapping portfolios are formed on a calendar: it needs a rebalancing calendar");
            }
            if (config.rebalancing.drift && config.rebalancing.drift->action == DriftAction::Reestimate)
            {
                throw Error("overlapping portfolios are formed on the calendar only: a drift band cannot form a new one (action reestimate)");
            }
        }
        const Neutrality &neutral = config.neutral;
        if (neutral.any())
        {
            if (config.method == AllocationMethod::MinimumVariance || config.method == AllocationMethod::MeanVariance)
            {
                if (neutral.dollar || !neutral.sectors.empty())
                {
                    throw Error("an optimised portfolio invests 100 %: it cannot be dollar or sector neutral, only beta neutral");
                }
            }
            else if (!isSignal(config.method))
            {
                throw Error(std::string("a ") + methodName(config.method) + " portfolio cannot be made neutral: only a signal portfolio, a minimum-variance or a mean-variance one");
            }
            else if (config.method == AllocationMethod::LongShort && !config.short_leg)
            {
                throw Error("a long leg alone cannot be neutral at its gross exposure: add a short leg");
            }
            if (neutral.beta && !config.selection)
            {
                throw Error("a beta neutrality needs the betas of a strategy script");
            }
        }
        const RebalancePolicy &policy = config.rebalancing;
        // The residuals have neither calendar nor trigger, which no other method
        // may do without; what they refuse is checked below.
        if (!config.residuals)
        {
            validate(policy, config.lookback);
        }
        if (config.pairs.has_value() != (config.method == AllocationMethod::PairsDistance))
        {
            throw Error("pairs trading needs its own parameters, and no other method takes them");
        }
        if (config.residuals.has_value() != (config.method == AllocationMethod::StatArbResidual))
        {
            throw Error("residual statistical arbitrage needs its own parameters, and no other method takes them");
        }
        if (config.pairs || config.residuals)
        {
            if (config.selection || neutral.any() || config.max_gross || config.leg_beta || config.cohorts != 1 || config.band || config.min_weight != 0.0 ||
                config.max_weight != 1.0)
            {
                throw Error(std::string("a portfolio of ") + (config.pairs ? "pairs" : "residuals") +
                            " takes no selection, no neutrality, no bound on its weights or its gross exposure, no overlapping portfolio and no buy/hold "
                            "band: they could block the closing of a " +
                            (config.pairs ? "pair" : "position"));
            }
            if (config.pairs)
            {
                validate(*config.pairs, policy);
            }
            else
            {
                validate(*config.residuals, policy);
            }
        }
        const bool redistributes = (policy.volatility_cap && policy.volatility_cap->action == CapAction::Redistribute) ||
                                   (policy.risk_contribution_cap && policy.risk_contribution_cap->action == CapAction::Redistribute);
        if (config.sells_short() && (redistributes || policy.risk_contribution_cap))
        {
            throw Error("the risk-contribution cap and the redistribution of a capped weight apply to long portfolios only: the minimum weight must be zero or more");
        }
    }

    std::string AllocationStrategy::describe() const
    {
        if (config_.pairs)
        {
            std::string text = quantBacktest::describe(*config_.pairs) + "; " + quantBacktest::describe(config_.rebalancing);
            switch (config_.on_undefined)
            {
                case OnUndefined::Fail:
                    return text + "; on a day when fewer pairs can be formed, the run stops";
                case OnUndefined::Hold:
                    return text + "; on a day when fewer pairs can be formed, the set of that day is empty and the others go on";
                case OnUndefined::Cash:
                    return text + "; on a day when fewer pairs can be formed, every set ends and everything is sold";
            }
        }
        if (config_.residuals)
        {
            return quantBacktest::describe(*config_.residuals);
        }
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
        if (usesAlpha(config_.method))
        {
            char aversion[160];
            if (config_.method == AllocationMethod::BlackLitterman)
            {
                std::snprintf(aversion, sizeof(aversion),
                              ", expected excess returns of the market portfolio at a risk aversion of %g, moved by the alphas with a confidence of %g %%",
                              config_.risk_aversion, 100.0 * config_.confidence);
            }
            else
            {
                std::snprintf(aversion, sizeof(aversion), ", expected excess returns equal to the alphas, risk aversion of %g", config_.risk_aversion);
            }
            text += aversion;
        }
        text += config_.expanding
                    ? ", estimated on every daily return up to the decision day (at least " + std::to_string(config_.lookback) + ")"
                    : ", estimated on the " + std::to_string(config_.lookback) + " daily returns that end on the decision day";
        if (config_.method == AllocationMethod::LongShort)
        {
            text += std::string(", ") + (config_.short_leg ? "long and short legs" : "a long leg") + ", " + weightingName(config_.leg_weighting);
        }
        if (isSignal(config_.method) && config_.method != AllocationMethod::TimeSeries)
        {
            char cap[64];
            std::snprintf(cap, sizeof(cap), ", each weight at most %g %%", 100.0 * config_.max_weight);
            text += cap;
        }
        else if (config_.method != AllocationMethod::RiskParity)
        {
            text += std::string(", ") + bounds;
        }
        if (config_.neutral.any())
        {
            std::string what;
            const auto append = [&](const char *name)
            { what += (what.empty() ? "" : ", ") + std::string(name); };
            if (config_.neutral.dollar)
            {
                append("dollar");
            }
            if (config_.neutral.beta)
            {
                append("beta");
            }
            if (!config_.neutral.sectors.empty())
            {
                append("sector");
            }
            text += isSignal(config_.method) ? ", made " + what + " neutral by the nearest portfolio with the same legs and gross exposure"
                                             : ", " + what + " neutral as a constraint of the optimisation";
        }
        if (config_.sector_limits)
        {
            const SectorLimits &limits = *config_.sector_limits;
            char sector[128];
            if (limits.minimum && limits.maximum)
            {
                std::snprintf(sector, sizeof(sector), ", each sector between %g %% and %g %%", 100.0 * *limits.minimum, 100.0 * *limits.maximum);
            }
            else
            {
                std::snprintf(sector, sizeof(sector), ", each sector at %s %g %%", limits.maximum ? "most" : "least",
                              100.0 * (limits.maximum ? *limits.maximum : *limits.minimum));
            }
            text += sector;
        }
        if (config_.max_turnover)
        {
            char turnover[160];
            std::snprintf(turnover, sizeof(turnover), ", a one-way turnover of at most %g %% per rebalancing once something is held, as a constraint of the "
                                                      "optimisation",
                          100.0 * *config_.max_turnover);
            text += turnover;
        }
        if (config_.leg_beta)
        {
            char legs[96];
            std::snprintf(legs, sizeof(legs), ", each leg levered to a beta of %g (Frazzini and Pedersen 2014, equation 17)", *config_.leg_beta);
            text += legs;
        }
        if (config_.max_gross)
        {
            char cap[64];
            std::snprintf(cap, sizeof(cap), ", gross exposure at most %g %%", 100.0 * *config_.max_gross);
            text += cap;
        }
        if (config_.band)
        {
            char band[192];
            std::snprintf(band, sizeof(band),
                          ", a buy/hold band: an asset enters a leg in the %g %% of the score at its end and stays while it is in the %g %% "
                          "(Novy-Marx and Velikov 2016)",
                          100.0 * config_.band->buy, 100.0 * config_.band->hold);
            text += band;
        }
        if (config_.cohorts > 1)
        {
            text += ", the mean of the last " + std::to_string(config_.cohorts) +
                    " portfolios formed on the calendar (overlapping holding periods, Jegadeesh and Titman 1993)";
        }
        text += ", " + quantBacktest::describe(config_.rebalancing);
        text += "; held: the assets quoted on every day of the window and in the universe on the decision day";
        switch (config_.on_undefined)
        {
            case OnUndefined::Fail:
                text += "; on a day without a portfolio, the run stops";
                break;
            case OnUndefined::Hold:
                text += "; on a day without a portfolio, it keeps what it holds and trades nothing";
                break;
            case OnUndefined::Cash:
                text += "; on a day without a portfolio, it sells everything";
                break;
        }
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
        heldSide_.assign(assets, 0);
        for (Index i = 0; i < assets; ++i)
        {
            if (book.shares[i] != 0.0)
            {
                heldSide_[i] = book.shares[i] > 0.0 ? 1 : -1;
                held_[i] = book.value > 0.0 && !is_missing(book.prices[i]) ? book.exposure(i) / book.value : kNaN;
            }
        }
        if (config_.pairs)
        {
            decidePairs(market, book, decision);
            return;
        }
        if (config_.residuals)
        {
            decideResiduals(market, book, decision);
            return;
        }
        advanceShadow(market);
        if (t < config_.lookback || (config_.selection && !config_.selection->ready(market)))
        {
            return;
        }
        const RebalancePolicy &policy = config_.rebalancing;
        if (calendar_fires(policy.calendar, market.dates(), t))
        {
            orIdle(market, decision, {{RebalanceCause::Calendar}}, [&]
                   { estimate(market, decision, {{RebalanceCause::Calendar}}); });
            return;
        }
        if (target_.empty())
        {
            if (policy.calendar.rule == CalendarRule::None)
            {
                orIdle(market, decision, {{RebalanceCause::Initial}}, [&]
                       { estimate(market, decision, {{RebalanceCause::Initial}}); });
            }
            return;
        }
        // The triggers compare the book with the target: not while a decision
        // waits for its execution, nor during the cooldown.
        if (!policy.has_triggers() || book.pending > 0 || t - last_ <= policy.cooldown)
        {
            return;
        }
        std::vector<RebalanceReason> reasons;
        orIdle(market, decision, reasons, [&]
               { checkTriggers(market, decision, reasons); });
    }

    // The equal-weight comparison under the risk-contribution cap of the
    // strategy: with too few positions no portfolio respects it, and the
    // comparison holds nothing, as on a day without an asset (issue #111).
    template <class Rebalance>
    void AllocationStrategy::orIdle(const MarketView &market, Decision &decision, const std::vector<RebalanceReason> &reasons, Rebalance &&rebalance)
    {
        if (!config_.idle_without_portfolio)
        {
            rebalance();
            return;
        }
        try
        {
            rebalance();
        }
        catch (const TooFewPositions &)
        {
            idle(market, decision, reasons);
        }
    }

    void AllocationStrategy::idle(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons)
    {
        // The unscaled portfolio holds nothing either, even when its scaling
        // has decided nothing yet.
        if (!shadow_.empty())
        {
            shadow_.assign(market.assets(), 0.0);
            shadowDay_ = market.day();
        }
        // A sale that was not filled is asked again.
        const bool holds = std::any_of(held_.begin(), held_.end(), [](Real w)
                                       { return w != 0.0; });
        if (holds || !target_.empty())
        {
            sellEverything(market, decision, std::move(reasons));
            // Without a calendar, the next day with a portfolio builds it
            // again, as the first one.
            target_.clear();
        }
    }

    // ADR-022. The sides are read after every close, whatever orders wait: the
    // side of today is compared with that of yesterday, never with the book.
    void AllocationStrategy::decidePairs(const MarketView &market, const BookView &book, Decision &decision)
    {
        if (market.shows_products())
        {
            throw Error("pairs trading does not run over futures products: a difference of two rolled indices is not a pair of prices");
        }
        const PairsConfig &config = *config_.pairs;
        const Index t = market.day();
        const Index assets = market.assets();
        std::vector<RebalanceReason> reasons;
        // The assets sent today: those of the pairs that changed side.
        std::vector<std::uint8_t> sent(assets, 0);

        std::optional<PairSet> formed;
        bool cash = false;
        if (forms_pairs(market, config, config_.rebalancing.calendar))
        {
            try
            {
                formed.emplace(market, config);
            }
            catch (const Undefined &error)
            {
                if (config_.on_undefined == OnUndefined::Fail)
                {
                    throw;
                }
                undefined_.push_back({market.date(t), error.what()});
                cash = config_.on_undefined == OnUndefined::Cash;
            }
        }
        if (cash)
        {
            reasons.push_back({RebalanceCause::Undefined});
            sent.assign(assets, 1);
        }

        std::vector<PairChange> changes;
        for (LiveSet &live : sets_)
        {
            changes.clear();
            if (cash)
            {
                live.set.end(changes);
            }
            else
            {
                live.set.advance(market, config_.rebalancing.calendar, changes);
            }
            for (const PairChange &change : changes)
            {
                const FormedPair &pair = live.set.pairs()[change.pair].pair;
                std::vector<PairOpening> &openings = pairs_[live.first + change.pair].openings;
                Real limit = kNaN;
                if (change.cause == RebalanceCause::PairOpened)
                {
                    openings.push_back({change.side, market.date(t), std::nullopt, RebalanceCause::PairClosed});
                    limit = -static_cast<Real>(change.side) * config.open_at;
                }
                else
                {
                    openings.back().closed = market.date(t);
                    openings.back().cause = change.cause;
                    limit = change.cause == RebalanceCause::PairClosed ? 0.0 : kNaN;
                }
                reasons.push_back({change.cause, pair.first, change.spread, limit, pair.second});
                sent[pair.first] = 1;
                sent[pair.second] = 1;
            }
        }
        std::erase_if(sets_, [](const LiveSet &live)
                      { return live.set.ended(); });
        const Index eligible = formed ? formed->eligible() : 0;
        if (formed)
        {
            const Index first = pairs_.size();
            for (const PairState &state : formed->pairs())
            {
                pairs_.push_back({market.date(t), state.pair, {}});
            }
            sets_.push_back({std::move(*formed), first});
        }

        resend(market, book, sent, reasons);

        // Each asset sent gets one target: its open legs over all the pairs,
        // at their initial size, long minus short.
        std::vector<int> legs(assets, 0);
        for (const LiveSet &live : sets_)
        {
            for (const PairState &state : live.set.pairs())
            {
                legs[state.pair.first] += state.side;
                legs[state.pair.second] -= state.side;
            }
        }
        std::vector<Real> weights(assets, kNaN);
        for (Index i = 0; i < assets; ++i)
        {
            if (sent[i] != 0)
            {
                weights[i] = static_cast<Real>(legs[i]) / (static_cast<Real>(config.pairs) * static_cast<Real>(config.trading));
            }
        }
        emit(market, decision, std::move(weights), false, std::move(reasons), kNaN, kNaN, eligible);
    }

    // The engine drops what it cannot fill. No other rule would send it again:
    // a closing that was dropped would leave a position for ever.
    void AllocationStrategy::resend(const MarketView &market, const BookView &book, std::vector<std::uint8_t> &sent,
                                    std::vector<RebalanceReason> &reasons) const
    {
        for (const Index i : book.unfilled)
        {
            if (sent[i] == 0 && !is_missing(market.close(market.day(), i)))
            {
                sent[i] = 1;
                reasons.push_back({RebalanceCause::Resent, i});
            }
        }
    }

    // ADR-026. As for the pairs, the sides are read after every close, whatever
    // orders wait.
    void AllocationStrategy::decideResiduals(const MarketView &market, const BookView &book, Decision &decision)
    {
        if (market.shows_products())
        {
            throw Error("residual statistical arbitrage does not run over futures products: it needs stocks and the hedge of their sector");
        }
        const Index assets = market.assets();
        const Date today = market.date(market.day());
        if (!residualBook_)
        {
            residualBook_.emplace(*config_.residuals);
            openResidual_.assign(assets, npos);
        }
        std::vector<ResidualChange> changes;
        residualBook_->advance(market, changes);

        std::vector<RebalanceReason> reasons;
        // The assets sent today: the stocks that changed side and their hedges.
        std::vector<std::uint8_t> sent(assets, 0);
        for (const ResidualChange &change : changes)
        {
            Index &open = openResidual_[change.stock];
            if (change.cause == RebalanceCause::PairOpened)
            {
                open = residuals_.size();
                residuals_.push_back({change.stock, change.hedge, change.side, residualBook_->stocks()[change.stock].beta, change.observed, today, std::nullopt,
                                      RebalanceCause::PairClosed});
            }
            else
            {
                residuals_[open].closed = today;
                residuals_[open].cause = change.cause;
                open = npos;
            }
            reasons.push_back({change.cause, change.stock, change.observed, change.limit, change.hedge});
            sent[change.stock] = 1;
            sent[change.hedge] = 1;
        }
        const std::vector<ResidualState> &stocks = residualBook_->stocks();
        std::vector<Real> weights = residualBook_->weights(held_);
        if (config_.residuals->daily_hedge)
        {
            // Every hedge of an open position, on a day with a quote.
            std::vector<std::uint8_t> hedges(assets, 0);
            for (const ResidualState &state : stocks)
            {
                if (state.side != 0)
                {
                    hedges[state.hedge] = 1;
                }
            }
            for (Index i = 0; i < assets; ++i)
            {
                if (hedges[i] != 0 && sent[i] == 0 && !is_missing(market.close(market.day(), i)) && weights[i] != held_[i])
                {
                    sent[i] = 1;
                    reasons.push_back({RebalanceCause::HedgeAdjusted, i, held_[i], weights[i]});
                }
            }
        }
        resend(market, book, sent, reasons);

        for (Index i = 0; i < assets; ++i)
        {
            weights[i] = sent[i] != 0 ? weights[i] : kNaN;
        }
        emit(market, decision, std::move(weights), false, std::move(reasons), kNaN, kNaN, residualBook_->modelled());
    }

    std::vector<LiveResidual> AllocationStrategy::live_residuals() const
    {
        std::vector<LiveResidual> out;
        if (!residualBook_)
        {
            return out;
        }
        const std::vector<ResidualState> &stocks = residualBook_->stocks();
        for (Index i = 0; i < stocks.size(); ++i)
        {
            if (stocks[i].side != 0)
            {
                out.push_back({i, stocks[i], residuals_[openResidual_[i]].opened});
            }
            else if (stocks[i].modelled)
            {
                out.push_back({i, stocks[i], std::nullopt});
            }
        }
        return out;
    }

    std::vector<LivePair> AllocationStrategy::live_pairs() const
    {
        std::vector<LivePair> out;
        for (const LiveSet &live : sets_)
        {
            const std::vector<PairState> &states = live.set.pairs();
            for (Index k = 0; k < states.size(); ++k)
            {
                if (states[k].broken)
                {
                    continue;
                }
                const PairRecord &record = pairs_[live.first + k];
                LivePair pair{record.formed, record.pair, states[k].side, std::nullopt, states[k].spread};
                if (pair.side != 0)
                {
                    pair.opened = record.openings.back().opened;
                }
                out.push_back(pair);
            }
        }
        return out;
    }

    void AllocationStrategy::require_decision() const
    {
        if (history_.empty() && !config_.no_decision_error.empty())
        {
            throw Error(config_.no_decision_error);
        }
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

    // A day without a portfolio: the rule of the strategy (B13, section 4).
    void AllocationStrategy::estimate(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons)
    {
        if (config_.on_undefined == OnUndefined::Fail)
        {
            estimateOrThrow(market, decision, std::move(reasons));
            return;
        }
        try
        {
            estimateOrThrow(market, decision, reasons);
        }
        catch (const Undefined &error)
        {
            const Index t = market.day();
            undefined_.push_back({market.date(t), error.what()});
            if (config_.on_undefined == OnUndefined::Hold)
            {
                return;
            }
            sellEverything(market, decision, std::move(reasons));
        }
    }

    void AllocationStrategy::sellEverything(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons)
    {
        const Index assets = market.assets();
        target_.assign(assets, 0.0);
        base_.assign(assets, 0.0);
        cohorts_.clear();
        if (config_.rebalancing.realized_scaling)
        {
            shadow_.assign(assets, 0.0);
            shadowDay_ = market.day();
        }
        reasons.push_back({RebalanceCause::Undefined});
        emit(market, decision, std::vector<Real>(assets, 0.0), false, std::move(reasons), kNaN, kNaN, 0);
    }

    void AllocationStrategy::estimateOrThrow(const MarketView &market, Decision &decision, std::vector<RebalanceReason> reasons)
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
                throw Undefined("no asset is selected on " + format_date(market.date(t)) + ": of the " + std::to_string(eligible.size()) +
                                " assets that can be held, none passes the selection of the strategy");
            }
            eligible = std::move(selected);
        }
        // The scores, legs and betas of a script, on the assets that remain.
        SignalDay day;
        const Neutrality &neutral = config_.neutral;
        if (!neutral.sectors.empty())
        {
            // The classification of the decision day: a later row is never
            // read (issue #69).
            day.sectors = market.table_row<std::int64_t>(neutral.sectors, t, -1, neutral.sectors_by_date);
        }
        if (isSignal(config_.method) || usesAlpha(config_.method) || config_.neutral.beta)
        {
            std::vector<std::uint8_t> flags(assets, 0);
            for (const Index i : eligible)
            {
                flags[i] = 1;
            }
            config_.selection->signal(market, flags, day);
            if (config_.band)
            {
                widenLegs(day, eligible);
            }
            if (config_.neutral.beta)
            {
                // An asset whose beta is not known is not held.
                std::erase_if(eligible, [&](Index i)
                              { return std::isnan(day.beta[i]); });
            }
            if (usesAlpha(config_.method))
            {
                // An asset without an alpha is not held; around the market
                // portfolio it is one without a view, and an asset whose
                // market value is not known is not held.
                const bool market_ = config_.method == AllocationMethod::BlackLitterman;
                std::erase_if(eligible, [&](Index i)
                              { return market_ ? !(day.market[i] > 0.0) : std::isnan(day.score[i]); });
                if (eligible.empty())
                {
                    throw Undefined(std::string("no asset that can be held has ") + (market_ ? "a market value" : "an alpha") + " on " +
                                    format_date(market.date(t)));
                }
            }
        }
        const Index n = eligible.size();
        if (n == 0 && config_.idle_without_portfolio)
        {
            idle(market, decision, std::move(reasons));
            return;
        }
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

        std::vector<Real> weights;
        Real shrinkage = 0.0;
        if (isSignal(config_.method))
        {
            try
            {
                weights = signalWeights(day, eligible);
            }
            catch (const Error &error)
            {
                rethrow(error, " (" + std::to_string(n) + " assets on " + format_date(market.date(t)) + ")");
            }
        }
        else if (config_.method == AllocationMethod::EqualWeight)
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
                weights = config_.method == AllocationMethod::RiskParity
                              ? risk_parity(covariance.view())
                              : optimised(market, covariance.view(), mean_returns({excess.data(), window, n}), day, eligible);
            }
            catch (const Error &error)
            {
                rethrow(error, " (" + std::to_string(n) + " assets on " + format_date(market.date(t)) + ")");
            }
        }
        if (config_.max_gross)
        {
            Real gross = 0.0;
            for (const Real w : weights)
            {
                gross += std::abs(w);
            }
            if (gross > *config_.max_gross)
            {
                const Real scale = *config_.max_gross / gross;
                for (Real &w : weights)
                {
                    w *= scale;
                }
            }
        }

        if (config_.cohorts > 1)
        {
            // The portfolio formed today joins the last ones; the one held is
            // their mean, over the assets that can be held today.
            std::vector<Real> formed(assets, 0.0);
            for (Index j = 0; j < n; ++j)
            {
                formed[eligible[j]] = weights[j];
            }
            cohorts_.push_back(std::move(formed));
            if (cohorts_.size() > config_.cohorts)
            {
                cohorts_.erase(cohorts_.begin());
            }
            const auto count = static_cast<Real>(cohorts_.size());
            for (Index j = 0; j < n; ++j)
            {
                Real sum = 0.0;
                for (const std::vector<Real> &c : cohorts_)
                {
                    sum += c[eligible[j]];
                }
                weights[j] = sum / count;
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

    // The optimised portfolios, every constraint inside the problem.
    std::vector<Real> AllocationStrategy::optimised(const MarketView &market, MatrixView covariance, std::span<const Real> meanExcess, const SignalDay &day,
                                                    std::span<const Index> eligible) const
    {
        const Index t = market.day();
        const Index n = eligible.size();
        const std::vector<Real> lower(n, config_.min_weight);
        const std::vector<Real> upper(n, config_.max_weight);
        PortfolioConstraints constraints;
        constraints.lower = lower;
        constraints.upper = upper;

        std::vector<Real> beta;
        const std::vector<Real> zero(1, 0.0);
        if (config_.neutral.beta)
        {
            for (const Index i : eligible)
            {
                beta.push_back(day.beta[i]);
            }
            constraints.exposures = {beta.data(), 1, n};
            constraints.values = zero;
        }

        std::vector<Real> rows;
        std::vector<Real> atMost;
        if (config_.sector_limits)
        {
            const SectorLimits &limits = *config_.sector_limits;
            // The classification of the decision day.
            const std::vector<std::int64_t> sectors = market.table_row<std::int64_t>(limits.sectors, t, -1, limits.sectors_by_date);
            std::vector<std::int64_t> groups;
            for (const Index i : eligible)
            {
                if (sectors[i] >= 0)
                {
                    groups.push_back(sectors[i]);
                }
            }
            std::sort(groups.begin(), groups.end());
            groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
            const auto limit = [&](std::int64_t group, Real sign, Real value)
            {
                for (const Index i : eligible)
                {
                    rows.push_back(sectors[i] == group ? sign : 0.0);
                }
                atMost.push_back(sign * value);
            };
            for (const std::int64_t g : groups)
            {
                if (limits.maximum)
                {
                    limit(g, 1.0, *limits.maximum);
                }
                if (limits.minimum)
                {
                    limit(g, -1.0, *limits.minimum);
                }
            }
            if (!atMost.empty())
            {
                constraints.limits = {rows.data(), atMost.size(), n};
                constraints.at_most = atMost;
            }
        }

        std::vector<Real> from;
        if (config_.max_turnover && std::any_of(held_.begin(), held_.end(), [](Real w)
                                                { return w != 0.0; }))
        {
            // What can no longer be held is sold, and counts.
            Real sold = 0.0;
            for (const Real w : held_)
            {
                sold += std::abs(w);
            }
            for (const Index i : eligible)
            {
                from.push_back(held_[i]);
                sold -= std::abs(held_[i]);
            }
            if (std::isnan(sold))
            {
                throw Undefined("the turnover cannot be limited: a position held has no price");
            }
            const Real rest = 2.0 * *config_.max_turnover - std::max(sold, 0.0);
            if (rest < 0.0)
            {
                throw Undefined("the assets held that must be sold are more than the largest turnover allows");
            }
            constraints.trades = TradeLimit{from, rest};
        }

        switch (config_.method)
        {
            case AllocationMethod::MaximumSharpe:
                return maximum_sharpe(covariance, meanExcess, constraints);
            case AllocationMethod::MeanVariance:
            {
                // Annualised alphas on a daily covariance: the utility a'w -
                // (lambda / 2) w' (periods x Sigma) w, divided by lambda x
                // periods.
                std::vector<Real> linear(n);
                for (Index j = 0; j < n; ++j)
                {
                    linear[j] = day.score[eligible[j]] / (config_.risk_aversion * config_.periods_per_year);
                }
                return mean_variance(covariance, linear, constraints);
            }
            case AllocationMethod::BlackLitterman:
            {
                std::vector<Real> weight(n);
                std::vector<Real> alpha(n);
                Real total = 0.0;
                for (Index j = 0; j < n; ++j)
                {
                    weight[j] = day.market[eligible[j]];
                    alpha[j] = day.score[eligible[j]] / config_.periods_per_year;
                    total += weight[j];
                }
                for (Real &w : weight)
                {
                    w /= total;
                }
                std::vector<Real> linear = black_litterman(covariance, weight, alpha, config_.risk_aversion, config_.confidence);
                for (Real &x : linear)
                {
                    x /= config_.risk_aversion;
                }
                return mean_variance(covariance, linear, constraints);
            }
            default:
                if (config_.neutral.beta && constraints.limits.empty() && !constraints.trades)
                {
                    return minimum_variance(covariance, lower, upper, constraints.exposures, constraints.values);
                }
                return mean_variance(covariance, {}, constraints);
        }
    }

    std::vector<Real> AllocationStrategy::signalWeights(const SignalDay &day, std::span<const Index> eligible) const
    {
        const Index n = eligible.size();
        std::vector<Real> score(n);
        std::vector<std::int8_t> side(n, 0);
        for (Index j = 0; j < n; ++j)
        {
            score[j] = day.score[eligible[j]];
            if (!day.side.empty())
            {
                side[j] = day.side[eligible[j]];
            }
        }
        std::vector<Real> w;
        switch (config_.method)
        {
            case AllocationMethod::LongShort:
                w = leg_weights(score, side, config_.leg_weighting, config_.long_at_top);
                break;
            case AllocationMethod::RankWeights:
                w = rank_weights(score);
                break;
            case AllocationMethod::TimeSeries:
                w = time_series_weights(score);
                break;
            default:
                w = proportional_weights(score);
                break;
        }
        if (config_.method == AllocationMethod::TimeSeries)
        {
            return w;
        }
        w = constrained(std::move(w), day, eligible);
        if (config_.leg_beta)
        {
            if (day.beta.empty())
            {
                throw Error("legs levered to a beta need the betas of a strategy script");
            }
            std::vector<Real> beta(n);
            for (Index j = 0; j < n; ++j)
            {
                beta[j] = day.beta[eligible[j]];
            }
            w = lever_legs(w, beta, *config_.leg_beta);
        }
        return w;
    }

    // The buy/hold band (Novy-Marx and Velikov 2016, section 5.1): the legs
    // the script chose are the buy ranges; an asset held on a side at the
    // decision close joins that leg while it ranks in the hold fraction of
    // the candidates, counted from that leg's end of the score as the legs
    // are (rounded to the nearest count, at least one, ties in the order of
    // the assets).
    void AllocationStrategy::widenLegs(SignalDay &day, std::span<const Index> eligible) const
    {
        std::vector<Index> candidates;
        for (const Index i : eligible)
        {
            if (!std::isnan(day.score[i]))
            {
                candidates.push_back(i);
            }
        }
        if (candidates.empty() || day.side.empty())
        {
            return;
        }
        const auto rounded = static_cast<Index>(std::llround(config_.band->hold * static_cast<Real>(candidates.size())));
        const Index keep = std::clamp<Index>(rounded, 1, candidates.size());
        const auto widen = [&](bool top, std::int8_t side)
        {
            std::vector<Index> order = candidates;
            std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                             { return top ? day.score[a] > day.score[b] : day.score[a] < day.score[b]; });
            for (Index k = 0; k < keep; ++k)
            {
                const Index i = order[k];
                if (day.side[i] == 0 && i < heldSide_.size() && heldSide_[i] == side)
                {
                    day.side[i] = side;
                }
            }
        };
        widen(config_.long_at_top, 1);
        if (config_.short_leg)
        {
            widen(!config_.long_at_top, -1);
        }
    }

    std::vector<Real> AllocationStrategy::constrained(std::vector<Real> w, const SignalDay &day, std::span<const Index> eligible) const
    {
        const Index n = eligible.size();
        // The neutralities, and the largest weight, by the nearest portfolio
        // with the same legs and gross exposure (B13, section 3).
        const Neutrality &neutral = config_.neutral;
        bool longLeg = false;
        bool shortLeg = false;
        bool capped = false;
        for (const Real x : w)
        {
            longLeg = longLeg || x > 0.0;
            shortLeg = shortLeg || x < 0.0;
            capped = capped || std::abs(x) > config_.max_weight;
        }
        if (!neutral.any() && !capped)
        {
            return w;
        }
        std::vector<Real> rows;
        Index count = 0;
        const auto row = [&](auto &&value)
        {
            for (Index j = 0; j < n; ++j)
            {
                rows.push_back(value(j));
            }
            ++count;
        };
        // Without a neutrality, capping keeps two legs balanced.
        if (neutral.dollar || (!neutral.any() && longLeg && shortLeg))
        {
            row([](Index)
                { return 1.0; });
        }
        if (neutral.beta)
        {
            for (Index j = 0; j < n; ++j)
            {
                if (w[j] != 0.0 && std::isnan(day.beta[eligible[j]]))
                {
                    throw Error("the beta of an asset of a leg is not known");
                }
            }
            row([&](Index j)
                { return w[j] != 0.0 ? day.beta[eligible[j]] : 0.0; });
        }
        if (!neutral.sectors.empty())
        {
            std::vector<std::int64_t> groups;
            for (Index j = 0; j < n; ++j)
            {
                const std::int64_t g = day.sectors[eligible[j]];
                if (g >= 0 && w[j] != 0.0 && std::find(groups.begin(), groups.end(), g) == groups.end())
                {
                    groups.push_back(g);
                }
            }
            std::sort(groups.begin(), groups.end());
            for (const std::int64_t g : groups)
            {
                row([&](Index j)
                    { return day.sectors[eligible[j]] == g ? 1.0 : 0.0; });
            }
        }
        return neutralize(w, count == 0 ? MatrixView{} : MatrixView{rows.data(), count, n}, config_.max_weight);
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

    // An asset that left the universe since the last estimation cannot be
    // bought, nor kept at a part of its weight. A rule that would trade it
    // sells it, its weight going to cash until the next estimation; an asset
    // that no rule moves, or moves by less than the minimum trade, stays as it
    // is (issue #110, ADR-018).
    void AllocationStrategy::checkTriggers(const MarketView &market, Decision &decision, std::vector<RebalanceReason> &reasons)
    {
        const RebalancePolicy &policy = config_.rebalancing;
        const Index t = market.day();
        const Index assets = market.assets();
        const Real ppy = config_.periods_per_year;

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
            // The others are sized again without an asset that is sold: at
            // most one more pass per asset.
            const std::vector<RebalanceReason> causes = reasons;
            for (bool settled = false; !settled;)
            {
                reasons = causes;
                std::vector<Real> w(sized.size());
                for (Index j = 0; j < sized.size(); ++j)
                {
                    w[j] = base_[sized[j]];
                }
                if (policy.has_risk_rules() && !sized.empty())
                {
                    sizeFull(w, covarianceOf(market, sized), sized, reasons);
                }
                settled = true;
                for (Index j = 0; j < sized.size(); ++j)
                {
                    const Index i = sized[j];
                    proposal[i] = w[j];
                    if (!market.in_universe(t, i) && moves(i, w[j]))
                    {
                        proposal[i] = 0.0;
                        base_[i] = 0.0;
                        settled = false;
                    }
                }
                std::erase_if(sized, [&](Index i)
                              { return base_[i] == 0.0; });
            }
            for (Index i = 0; i < assets; ++i)
            {
                if (!is_missing(proposal[i]))
                {
                    target_[i] = proposal[i];
                }
                if (proposal[i] != 0.0 && !market.in_universe(t, i))
                {
                    proposal[i] = kNaN;
                }
            }
            emit(market, decision, std::move(proposal), false, std::move(reasons), kNaN, kNaN, sized.size());
            return;
        }

        // A partial rebalancing, from what is held. An asset outside the
        // universe that a rule moves is sold, and the others are sized again
        // without it: at most one more pass per asset.
        const bool risk = !volatile_.empty() || contributionFired || targetFired;
        std::vector<std::uint8_t> sold(assets, 0);
        std::vector<Real> proposal;
        for (bool settled = false; !settled;)
        {
            proposal = held_;
            for (const Index i : drifting)
            {
                proposal[i] = target_[i] + std::copysign(width[i], held_[i] - target_[i]);
            }
            for (Index i = 0; i < assets; ++i)
            {
                if (sold[i] != 0)
                {
                    proposal[i] = 0.0;
                }
            }
            if (!measured.empty())
            {
                const Index m = measured.size();
                std::vector<Real> w(m);
                std::vector<std::uint8_t> receives(m, 1);
                for (Index j = 0; j < m; ++j)
                {
                    w[j] = proposal[measured[j]];
                    receives[j] = market.in_universe(t, measured[j]) ? 1 : 0;
                }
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
            settled = true;
            for (Index i = 0; i < assets; ++i)
            {
                if (sold[i] == 0 && !is_missing(proposal[i]) && !market.in_universe(t, i) && moves(i, proposal[i]))
                {
                    sold[i] = 1;
                    settled = false;
                }
            }
        }
        for (const Index j : volatile_)
        {
            sigma_[measured[j]] = sigma[j];
        }
        for (Index i = 0; i < assets; ++i)
        {
            if (sold[i] != 0)
            {
                target_[i] = 0.0;
                base_[i] = 0.0;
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

    bool AllocationStrategy::moves(Index asset, Real weight) const
    {
        const Real minimum = config_.rebalancing.min_trade;
        const Real now = held_[asset];
        if (weight == now)
        {
            return false;
        }
        const bool exit = weight == 0.0 && now != 0.0;
        return exit || is_missing(now) || !(minimum > 0.0) || std::abs(weight - now) >= minimum;
    }

    bool AllocationStrategy::emit(const MarketView &market, Decision &decision, std::vector<Real> weights, bool partial,
                                  std::vector<RebalanceReason> reasons, Real sharpe, Real shrinkage, Index eligible)
    {
        bool trades = false;
        for (Index i = 0; i < weights.size(); ++i)
        {
            if (is_missing(weights[i]))
            {
                continue;
            }
            // Partial: an asset no rule moved is not traded at all.
            if (!moves(i, weights[i]) && (partial || config_.rebalancing.min_trade > 0.0))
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
        const bool pairs = allocation.pairs.has_value();
        const bool residuals = allocation.residuals.has_value();
        const double runs = (backtest.costs != nullptr ? 4.0 : 3.0) - (pairs || residuals ? 1.0 : 0.0);
        double done = 1.0;
        AllocationStrategy strategy(allocation);
        out.description = strategy.describe();
        out.strategy = run_strategy(market, strategy, roots.get(), backtest, share(control, 0.0, 1.0 / runs));
        strategy.require_decision();
        out.allocations = strategy.history();
        out.undefined_days = strategy.undefined_days();
        out.pairs = strategy.pairs();
        out.residuals = strategy.residuals();

        // The data were controlled by the first run.
        BacktestConfig again = backtest;
        again.data_already_checked = true;

        if (pairs)
        {
            EqualWeightOfEligible equalWeight(*allocation.pairs, allocation.rebalancing.calendar);
            out.equal_weight = run_strategy(market, equalWeight, nullptr, again, share(control, done++ / runs, 1.0 / runs));
            out.buy_and_hold_omitted = "not given: the first decision of a portfolio of pairs is the first pair to open, two legs of a small part of the "
                                       "capital, and holding it would compare nothing";
        }
        else if (residuals)
        {
            EqualWeightOfResiduals equalWeight(*allocation.residuals);
            out.equal_weight = run_strategy(market, equalWeight, nullptr, again, share(control, done++ / runs, 1.0 / runs));
            out.equal_weight_rule = std::string(allocation.residuals->components > 0
                                                    ? "the stocks in the universe and quoted on every day of the window of the correlation matrix"
                                                    : "the stocks in the universe and quoted on every day of the window, as the hedge of their sector is") +
                                    ", in equal weights, rebalanced on the first trading day of each month: the strategy has no calendar to follow";
            out.buy_and_hold_omitted = "not given: the first decision of a portfolio of residuals is the first position to open, a small part of the capital "
                                       "against its hedge, and holding it would compare nothing";
        }
        else
        {
            AllocationConfig equal = allocation;
            equal.method = AllocationMethod::EqualWeight;
            equal.min_weight = 0.0;
            equal.max_weight = 1.0;
            equal.selection.reset();
            equal.short_leg = false;
            equal.neutral = Neutrality{};
            equal.max_gross.reset();
            equal.sector_limits.reset();
            equal.max_turnover.reset();
            equal.leg_beta.reset();
            equal.cohorts = 1;
            equal.band.reset();
            // It starts as soon as its window is full, before a strategy whose
            // signal looks further back: a day without an asset, or with too
            // few positions for the risk-contribution cap, is then no reason
            // to refuse the run (issues #103 and #111).
            equal.idle_without_portfolio = true;
            AllocationStrategy equalWeight(equal);
            out.equal_weight = run_strategy(market, equalWeight, roots.get(), again, share(control, done++ / runs, 1.0 / runs));

            AllocationStrategy first(allocation);
            FirstDecisionOnly hold(first);
            out.buy_and_hold = run_strategy(market, hold, roots.get(), again, share(control, done++ / runs, 1.0 / runs));
        }

        if (backtest.costs != nullptr)
        {
            // A cost of zero, declared: the engine does not execute at the
            // signal's own close without a cost model.
            const ProportionalCost free(0.0);
            again.costs = &free;
            AllocationStrategy gross(allocation);
            out.gross = run_strategy(market, gross, roots.get(), again, share(control, done / runs, 1.0 / runs));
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
        strategy.require_decision();
        out.as_of = market.dates.back();
        out.held = strategy.held();
        out.undefined_days = strategy.undefined_days();
        out.pairs = strategy.live_pairs();
        out.residuals = strategy.live_residuals();
        const std::vector<AllocationRecord> &history = strategy.history();
        if (!history.empty() && history.back().date == out.as_of)
        {
            out.rebalances = true;
            out.record = history.back();
        }
        return out;
    }

} // namespace quantBacktest
