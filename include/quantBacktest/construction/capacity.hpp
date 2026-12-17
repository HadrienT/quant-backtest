#ifndef QUANTBACKTEST_CONSTRUCTION_CAPACITY_HPP
#define QUANTBACKTEST_CONSTRUCTION_CAPACITY_HPP

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/costs/impact.hpp"
#include "quantBacktest/engine/backtest.hpp"

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace quantBacktest
{

    // Costs and capacity (work package B16, blueprint/wp/B16-costs-capacity.md):
    // the same strategy run again at several capitals, or at several assumed
    // costs, to show how its net result degrades.

    struct CapacityConfig
    {
        /// 252 for daily returns.
        Real periods_per_year = 252.0;
        /// Level of every interval.
        Real confidence = 0.95;
        /// Lags of the Newey-West variance of the mean excess return; npos
        /// for the rule of `newey_west_lag_rule` on the number of returns.
        Index newey_west_lags = npos;
        /// The bisection of the break-even capital stops when its bracket is
        /// narrower than this, relative to the capital, or after
        /// `max_bisection_runs` runs.
        Real tolerance = 1e-3;
        Index max_bisection_runs = 30;
    };

    /// What one run says about the cost of trading the strategy.
    struct CostPoint
    {
        /// The capital, or the proportional cost, the run was made with.
        Real at = 0.0;
        /// Annualised Sharpe ratio of the net daily excess returns over cash,
        /// with the interval of Lo (2002) and Mertens (2002).
        Estimate sharpe;
        /// Mean daily net excess return over cash, times the periods per
        /// year, with a Newey-West (1987) interval.
        Estimate excess_return;
        /// Costs paid over the value, per year, in basis points; and the part
        /// of them that is square-root impact (zero without impact).
        Real annual_cost_bps = 0.0;
        Real annual_impact_bps = 0.0;
        /// Mean daily one-way turnover times the periods per year.
        Real annualized_turnover = 0.0;
        /// Share of the daily traded amount taken by the executions; absent
        /// without a table of traded amounts.
        std::optional<Participation> participation;
        /// Orders not executed as asked (rejected, scaled down, liquidated),
        /// counted by status. A status absent from the map did not occur.
        std::map<OrderStatus, Index> not_filled;
        Real final_value = 0.0;
    };

    struct CapacityCurve
    {
        /// One point per capital of the grid, in its order.
        std::vector<CostPoint> points;
        /// The capital at which the net excess return is zero, with the set
        /// of capitals at which a zero excess return is not rejected; absent
        /// when the grid does not bracket it, and `break_even_omitted` says
        /// why.
        std::optional<Estimate> break_even_capital;
        std::string break_even_omitted;
        /// Runs made by the bisections, on top of the grid.
        Index bisection_runs = 0;
        /// What the strategy is, and how the figures are defined.
        std::string description;
        std::string convention;
    };

    /// The impact and the traded amounts the curve reads: `impact` is the
    /// square-root model inside the costs of `backtest` (null without one),
    /// `dollar_volume` the trailing traded amounts (empty without volumes).
    struct CapacityInputs
    {
        const SquareRootImpactCost *impact = nullptr;
        MatrixView dollar_volume;
    };

    /// Runs the allocation at each capital (strictly increasing, at least two,
    /// all positive), `backtest.initial_capital` being replaced and nothing
    /// else, on `threads` threads: the result does not depend on their number.
    /// Then finds the break-even capital: the first pair of capitals of the
    /// grid where the net excess return changes sign, bisected on the log of
    /// the capital; the bounds of its interval are where the bounds of the
    /// interval of the excess return cross zero (test inversion). A grid that
    /// does not bracket a single root leaves it out, never extrapolates.
    ///
    /// The break-even capital is the "break-even capacity" of Frazzini,
    /// Israel and Moskowitz ("Trading Costs", 2018, conclusion): the fund size
    /// at which trading costs erode the whole expected return. It is not the
    /// capacity of Novy-Marx and Velikov (2016, section 6), which counts the
    /// capital of many traders.
    CapacityCurve capacity_curve(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest,
                                 std::span<const Real> capitals, const CapacityInputs &inputs, const CapacityConfig &config, Index threads = 1,
                                 const RunControl &control = {}, const FuturesBook *futures = nullptr);

    struct CostSensitivity
    {
        /// One point per proportional cost, in its order.
        std::vector<CostPoint> points;
        std::string description;
        std::string convention;
    };

    /// Section 5.2 of the companion: the net Sharpe ratio as a function of the
    /// assumed cost, "a curve, not a point". Runs the allocation once per
    /// proportional cost (a fraction of the amount traded, non-negative),
    /// added to the costs of `backtest` (which may have none).
    CostSensitivity cost_sensitivity(const MarketData &market, const AllocationConfig &allocation, const BacktestConfig &backtest,
                                     std::span<const Real> proportional_costs, const CapacityInputs &inputs, const CapacityConfig &config,
                                     Index threads = 1, const RunControl &control = {}, const FuturesBook *futures = nullptr);

    /// The point of one run: `cash_rate` is the series given to the engine,
    /// one rate per date of the market, `start_index` the first day of the
    /// book. Exposed for the tests.
    CostPoint cost_point(Real at, const BacktestResult &run, std::span<const Real> cash_rate, Index start_index, std::span<const Date> dates,
                         const CapacityInputs &inputs, const CapacityConfig &config);

} // namespace quantBacktest

#endif
