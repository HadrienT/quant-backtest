#include "quantBacktest/construction/capacity.hpp"

#include "quantBacktest/attribution/factor_regression.hpp"
#include "quantBacktest/construction/futures_roots.hpp"
#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/inference/sharpe_inference.hpp"
#include "quantBacktest/metrics/performance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        std::string number(Real x)
        {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%.6g", x);
            return buffer;
        }

        void checkConfig(const CapacityConfig &config)
        {
            if (!(config.periods_per_year > 0.0) || !(config.confidence > 0.0 && config.confidence < 1.0))
            {
                throw Error("the number of periods per year must be positive and the confidence level strictly between 0 and 1");
            }
            if (!(config.tolerance > 0.0) || config.max_bisection_runs == 0)
            {
                throw Error("the bisection needs a positive tolerance and at least one run");
            }
        }

        // Mean of x with the Newey and West (1987) variance: the Bartlett
        // weights 1 - j / (lags + 1) on the autocovariances up to `lags`
        // ("A Simple, Positive Semi-Definite, Heteroskedasticity and
        // Autocorrelation Consistent Covariance Matrix", Econometrica 55(3)).
        Estimate hacMean(std::span<const Real> x, Index lags, Real scale, Real confidence)
        {
            const Index n = x.size();
            const Real m = mean(x);
            Real variance = 0.0;
            for (Index t = 0; t < n; ++t)
            {
                variance += (x[t] - m) * (x[t] - m);
            }
            for (Index j = 1; j <= lags; ++j)
            {
                Real gamma = 0.0;
                for (Index t = j; t < n; ++t)
                {
                    gamma += (x[t] - m) * (x[t - j] - m);
                }
                variance += 2.0 * (1.0 - static_cast<Real>(j) / static_cast<Real>(lags + 1)) * gamma;
            }
            variance /= static_cast<Real>(n);
            const Real z = normal_quantile(0.5 + 0.5 * confidence);
            Estimate out;
            out.value = m * scale;
            out.standard_error = std::sqrt(std::max(variance, 0.0) / static_cast<Real>(n)) * scale;
            out.lower = out.value - z * out.standard_error;
            out.upper = out.value + z * out.standard_error;
            out.confidence = confidence;
            out.method = "Newey-West (1987) standard error of the mean, Bartlett weights over " + std::to_string(lags) + " lags, normal interval";
            out.convention = "annualised return: mean daily net return minus the cash rate of the day, times " + number(scale);
            out.unit = "annualised return";
            return out;
        }

        // Runs an allocation, the same way for every point: the market is
        // checked once by the caller, the futures adapter built once.
        class Runner
        {
          public:
            Runner(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest, const RunControl &control,
                   const FuturesBook *futures)
                : market_(market), allocation_(allocation), backtest_(backtest)
            {
                check_futures(market, futures);
                if (futures != nullptr)
                {
                    roots_ = std::make_unique<RootMarket>(market, *futures);
                }
                const QualityReport quality = backtest.data_already_checked ? check_market_structure(market) : check_market_data(market, backtest.quality);
                if (!quality.usable())
                {
                    throw Error("the data cannot be used:\n" + quality.error_summary());
                }
                backtest_.data_already_checked = true;
                check_against(allocation, backtest_);
                // The tasks may run on other threads: they get the
                // cancellation, never the progress callback.
                inner_.cancel = control.cancel;
                description_ = AllocationStrategy(allocation).describe();
            }

            BacktestResult run(const BacktestConfig &each) const
            {
                AllocationStrategy strategy(allocation_);
                BacktestResult result = run_strategy(market_, strategy, roots_.get(), each, inner_);
                strategy.require_decision();
                return result;
            }

            const BacktestConfig &backtest() const noexcept { return backtest_; }
            const std::string &description() const noexcept { return description_; }

          private:
            const MarketData &market_;
            const AllocationConfig &allocation_;
            BacktestConfig backtest_;
            std::unique_ptr<RootMarket> roots_;
            RunControl inner_;
            std::string description_;
        };

        enum class Crossing
        {
            Once,
            AlwaysPositive,
            NeverPositive,
            Several,
        };

        // Where a function of the capital, read on the grid, goes from
        // positive to not positive: the index k of the bracket [k, k + 1].
        Crossing crossing(const std::vector<Real> &f, Index &k)
        {
            Index changes = 0;
            for (Index j = 0; j + 1 < f.size(); ++j)
            {
                if ((f[j] > 0.0) != (f[j + 1] > 0.0))
                {
                    ++changes;
                    k = j;
                }
            }
            if (changes == 0)
            {
                return f.front() > 0.0 ? Crossing::AlwaysPositive : Crossing::NeverPositive;
            }
            return changes == 1 && f.front() > 0.0 ? Crossing::Once : Crossing::Several;
        }

        std::string range(std::span<const Real> capitals)
        {
            return "from " + number(capitals.front()) + " to " + number(capitals.back());
        }

        // Why the break-even capital is left out, for the function `what`
        // (the excess return, or one bound of its interval).
        std::string omission(Crossing c, const std::string &what, std::span<const Real> capitals)
        {
            const bool estimate = what == "the net excess return";
            switch (c)
            {
                case Crossing::AlwaysPositive:
                    return estimate ? "the net excess return is positive at every capital of the grid, " + range(capitals) +
                                          ": the break-even capital is above the grid"
                                    : what + " is still positive at the largest capital of the grid, " + number(capitals.back()) +
                                          ": the interval of the break-even capital is not bounded above on the grid";
                case Crossing::NeverPositive:
                    return estimate ? "the net excess return is not positive at any capital of the grid, " + range(capitals) +
                                          ": the break-even capital, if any, is below the grid"
                                    : what + " is not positive even at the smallest capital of the grid, " + number(capitals.front()) +
                                          ": the interval of the break-even capital is not bounded below on the grid";
                default:
                    return what + " changes sign more than once on the grid, " + range(capitals) + ": it is not monotone in capital there";
            }
        }

    } // namespace

    CostPoint cost_point(Real at, const BacktestResult &run, std::span<const Real> cash_rate, Index start_index, std::span<const Date> dates,
                         const CapacityInputs &inputs, const CapacityConfig &config)
    {
        checkConfig(config);
        const Index days = run.value.size();
        if (days < 3)
        {
            throw Error("a cost point needs a run of at least 3 days");
        }
        if (!cash_rate.empty() && cash_rate.size() < start_index + days)
        {
            throw Error("the rate series does not cover the days of the run");
        }
        CostPoint out;
        out.at = at;
        out.final_value = run.value.back();

        std::vector<Real> excess = simple_returns(run.value);
        for (Index t = 0; t < excess.size(); ++t)
        {
            excess[t] -= cash_rate.empty() ? 0.0 : cash_rate[start_index + t + 1];
        }
        out.sharpe = sharpe_estimate(excess, config.periods_per_year, config.confidence);
        const Index lags = config.newey_west_lags == npos ? newey_west_lag_rule(excess.size()) : config.newey_west_lags;
        if (lags >= excess.size())
        {
            throw Error("the number of Newey-West lags must be below the number of returns");
        }
        out.excess_return = hacMean(excess, lags, config.periods_per_year, config.confidence);

        Real turnover = 0.0;
        Real costs = 0.0;
        for (Index t = 0; t < days; ++t)
        {
            turnover += run.turnover[t];
            costs += run.costs[t] / run.value[t];
        }
        const Real n = static_cast<Real>(days);
        out.annualized_turnover = turnover / n * config.periods_per_year;
        out.annual_cost_bps = costs / n * config.periods_per_year * 1e4;

        // The impact each order paid, over the value of its day: the same
        // terms as the costs above.
        Real impact = 0.0;
        for (const OrderRecord &order : run.journal)
        {
            if (order.status != OrderStatus::Filled && order.status != OrderStatus::PartiallyFilled && order.status != OrderStatus::ReducedForMargin &&
                order.status != OrderStatus::Liquidated)
            {
                continue;
            }
            if (order.quantity == 0.0)
            {
                continue;
            }
            if (inputs.impact != nullptr)
            {
                const auto inRun = std::lower_bound(run.dates.begin(), run.dates.end(), order.execution_date);
                const auto inMarket = std::lower_bound(dates.begin(), dates.end(), order.execution_date);
                if (inRun != run.dates.end() && *inRun == order.execution_date && inMarket != dates.end() && *inMarket == order.execution_date)
                {
                    const Real multiplier = run.multipliers.empty() ? 1.0 : run.multipliers[order.asset];
                    const Real paid = inputs.impact->of(static_cast<Index>(inMarket - dates.begin()), order.asset,
                                                        std::abs(order.quantity) * order.price * multiplier);
                    if (std::isfinite(paid))
                    {
                        impact += paid / run.value[static_cast<Index>(inRun - run.dates.begin())];
                    }
                }
            }
        }
        out.annual_impact_bps = impact / n * config.periods_per_year * 1e4;
        for (const OrderRecord &order : run.journal)
        {
            if (order.status != OrderStatus::Filled && order.status != OrderStatus::Expired)
            {
                ++out.not_filled[order.status];
            }
        }
        if (!inputs.dollar_volume.empty())
        {
            out.participation = participation(run, inputs.dollar_volume, dates);
        }
        return out;
    }

    CapacityCurve capacity_curve(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest,
                                 std::span<const Real> capitals, const CapacityInputs &inputs, const CapacityConfig &config, Index threads,
                                 const RunControl &control, const FuturesBook *futures)
    {
        checkConfig(config);
        if (capitals.size() < 2)
        {
            throw Error("the capacity curve needs at least two capitals");
        }
        for (Index k = 0; k < capitals.size(); ++k)
        {
            if (!(std::isfinite(capitals[k]) && capitals[k] > 0.0) || (k > 0 && !(capitals[k] > capitals[k - 1])))
            {
                throw Error("the capitals must be positive and strictly increasing");
            }
        }
        const Runner runner(market, allocation, backtest, control, futures);
        const auto at = [&](Real capital)
        {
            BacktestConfig each = runner.backtest();
            each.initial_capital = capital;
            try
            {
                return cost_point(capital, runner.run(each), market.cash_rate, each.start_index, market.dates, inputs, config);
            }
            catch (const Cancelled &)
            {
                throw;
            }
            catch (const Error &error)
            {
                throw Error("the run at a capital of " + number(capital) + ": " + error.what());
            }
        };

        CapacityCurve out;
        out.description = runner.description();
        out.points.resize(capitals.size());
        parallel_for(capitals.size(), threads, control, [&](Index k)
                     { out.points[k] = at(capitals[k]); });

        // The excess return and the two bounds of its interval, on the grid.
        using Read = Real (*)(const CostPoint &);
        const Read reads[3] = {[](const CostPoint &p)
                               { return p.excess_return.value; },
                               [](const CostPoint &p)
                               { return p.excess_return.lower; },
                               [](const CostPoint &p)
                               { return p.excess_return.upper; }};
        const std::string names[3] = {"the net excess return", "the lower bound of the net excess return", "the upper bound of the net excess return"};
        Index brackets[3] = {0, 0, 0};
        for (Index f = 0; f < 3; ++f)
        {
            std::vector<Real> values(capitals.size());
            for (Index k = 0; k < capitals.size(); ++k)
            {
                values[k] = reads[f](out.points[k]);
            }
            const Crossing c = crossing(values, brackets[f]);
            if (c != Crossing::Once)
            {
                out.break_even_omitted = omission(c, names[f], capitals);
                break;
            }
        }

        if (out.break_even_omitted.empty())
        {
            // Three bisections on the log of the capital, one per function.
            Real roots[3] = {0.0, 0.0, 0.0};
            Index runs[3] = {0, 0, 0};
            parallel_for(3, threads, control, [&](Index f)
                         {
                             Real low = capitals[brackets[f]];
                             Real high = capitals[brackets[f] + 1];
                             while (high / low - 1.0 > config.tolerance && runs[f] < config.max_bisection_runs)
                             {
                                 const Real middle = std::sqrt(low * high);
                                 ++runs[f];
                                 (reads[f](at(middle)) > 0.0 ? low : high) = middle;
                             }
                             roots[f] = std::sqrt(low * high); });
            out.bisection_runs = runs[0] + runs[1] + runs[2];
            Estimate e;
            e.value = roots[0];
            e.lower = roots[1];
            e.upper = roots[2];
            e.standard_error = kNaN;
            e.confidence = config.confidence;
            e.method = "test inversion: the capitals at which the bounds of the interval of the net excess return cross zero, each found by bisection on the "
                       "log of the capital to " +
                       number(config.tolerance) + " relative (at most " + std::to_string(config.max_bisection_runs) + " runs)";
            e.convention = "currency: the initial capital at which the annualised net excess return over cash is zero (Frazzini, Israel and Moskowitz 2018)";
            e.unit = "currency";
            out.break_even_capital = e;
        }
        out.convention = "one run per capital, same data, costs and rules; the cost of an order grows faster than its size with square-root impact, so the "
                         "net result falls with capital. Excess returns are net of costs, over the cash rate of each day";
        return out;
    }

    CostSensitivity cost_sensitivity(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest,
                                     std::span<const Real> proportional_costs, const CapacityInputs &inputs, const CapacityConfig &config,
                                     Index threads, const RunControl &control, const FuturesBook *futures)
    {
        checkConfig(config);
        if (proportional_costs.empty())
        {
            throw Error("the cost sensitivity needs at least one proportional cost");
        }
        for (const Real c : proportional_costs)
        {
            if (!(std::isfinite(c) && c >= 0.0))
            {
                throw Error("a proportional cost must be a non-negative fraction of the amount traded");
            }
        }
        const Runner runner(market, allocation, backtest, control, futures);
        CostSensitivity out;
        out.description = runner.description();
        out.points.resize(proportional_costs.size());
        parallel_for(proportional_costs.size(), threads, control, [&](Index k)
                     {
                         const ProportionalCost proportional(proportional_costs[k]);
                         std::vector<const CostModel *> models{&proportional};
                         if (runner.backtest().costs != nullptr)
                         {
                             models.push_back(runner.backtest().costs);
                         }
                         const CostStack stack(models);
                         BacktestConfig each = runner.backtest();
                         if (proportional_costs[k] > 0.0 || each.costs != nullptr)
                         {
                             each.costs = &stack;
                         }
                         out.points[k] = cost_point(proportional_costs[k], runner.run(each), market.cash_rate, each.start_index, market.dates, inputs, config); });
        out.convention = "one run per proportional cost (a fraction of the amount traded), added to the other costs of the run; same data, capital and rules. "
                         "Excess returns are net of costs, over the cash rate of each day";
        return out;
    }

} // namespace quantBacktest
