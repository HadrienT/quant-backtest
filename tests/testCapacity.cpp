#include <gtest/gtest.h>

#include "quantBacktest/construction/capacity.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/costs/impact.hpp"
#include "quantBacktest/metrics/cost_report.hpp"

#include "support/synthetic_market.hpp"

#include <cmath>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        // A market where equal weights earn a clear excess return, with the
        // impact tables of its volumes.
        struct Fixture
        {
            testing::SyntheticMarket m;
            MarketData data;
            std::vector<Real> volatility;
            std::vector<Real> volume;
            std::unique_ptr<SquareRootImpactCost> impact;
            AllocationConfig allocation;
            BacktestConfig backtest;

            Fixture(Real coefficient, Real drift = 0.002, std::uint64_t seed = 11, AllocationMethod method = AllocationMethod::EqualWeight, Index every = 5)
                : m(testing::makeMarket(400, 6, seed, {true, 0.03, drift}))
            {
                data = m.data();
                volatility = trailing_volatility(data, 21, 10);
                volume = trailing_dollar_volume(data, 21, 10);
                impact = std::make_unique<SquareRootImpactCost>(MatrixView{volatility.data(), m.days, m.assets}, MatrixView{volume.data(), m.days, m.assets},
                                                                coefficient);
                allocation.method = method;
                allocation.lookback = 20;
                allocation.rebalancing.calendar.every = every;
                backtest.initial_capital = 1e6;
                backtest.start_index = 30;
                backtest.costs = impact.get();
            }

            CapacityInputs inputs() const { return {impact.get(), {volume.data(), m.days, m.assets}}; }
        };

        // A minimum-variance portfolio rebalanced every day on 20 days of
        // returns: its weights move a lot, so its costs reach its excess
        // return before the purchase of the first portfolio costs too much.
        Fixture busy(Real drift = 0.002)
        {
            Fixture f(1.0, drift, 11, AllocationMethod::MinimumVariance, 1);
            f.allocation.covariance = CovarianceEstimator::Sample;
            return f;
        }

        std::vector<Real> logGrid(Real from, Real to, Index points)
        {
            std::vector<Real> out(points);
            for (Index k = 0; k < points; ++k)
            {
                out[k] = from * std::pow(to / from, static_cast<Real>(k) / static_cast<Real>(points - 1));
            }
            return out;
        }

    } // namespace

    // Section 6 of the B16 specification: with square-root impact the cost
    // grows faster than the capital, so the net result falls with it.
    TEST(CapacityCurve, DecreasesWithCapital)
    {
        for (const std::uint64_t seed : {11u, 12u, 13u})
        {
            const Fixture f(1.0, 0.002, seed);
            const std::vector<Real> capitals = logGrid(1e5, 1e11, 7);
            const CapacityCurve curve = capacity_curve(f.data, f.allocation, f.backtest, capitals, f.inputs(), {});
            ASSERT_EQ(curve.points.size(), capitals.size());
            for (Index k = 1; k < capitals.size(); ++k)
            {
                const CostPoint &a = curve.points[k - 1];
                const CostPoint &b = curve.points[k];
                EXPECT_EQ(b.at, capitals[k]);
                EXPECT_LT(b.excess_return.value, a.excess_return.value) << "seed " << seed << ", capital " << b.at;
                EXPECT_LT(b.sharpe.value, a.sharpe.value) << "seed " << seed << ", capital " << b.at;
                EXPECT_GT(b.annual_impact_bps, a.annual_impact_bps);
                EXPECT_GT(b.participation->median, a.participation->median);
            }
            // Every cost of these runs is impact.
            for (const CostPoint &p : curve.points)
            {
                EXPECT_NEAR(p.annual_impact_bps, p.annual_cost_bps, 1e-9 * p.annual_cost_bps);
                EXPECT_EQ(p.excess_return.unit, "annualised return");
                EXPECT_EQ(p.sharpe.unit, "annualised Sharpe ratio");
            }
        }
    }

    // Without impact the strategy scales: the same returns at every capital,
    // bit for bit when the capitals differ by powers of two (the scaling of
    // every amount is then exact).
    TEST(CapacityCurve, IsFlatWithoutImpact)
    {
        const Fixture f(0.0);
        const std::vector<Real> capitals = {std::ldexp(1.0, 20), std::ldexp(1.0, 26), std::ldexp(1.0, 34)};
        const CapacityCurve curve = capacity_curve(f.data, f.allocation, f.backtest, capitals, f.inputs(), {});
        for (const CostPoint &p : curve.points)
        {
            EXPECT_EQ(p.excess_return.value, curve.points.front().excess_return.value);
            EXPECT_EQ(p.sharpe.value, curve.points.front().sharpe.value);
            EXPECT_EQ(p.annual_cost_bps, 0.0);
            EXPECT_EQ(p.final_value / p.at, curve.points.front().final_value / curve.points.front().at);
        }
        EXPECT_FALSE(curve.break_even_capital);
        EXPECT_NE(curve.break_even_omitted.find("positive at every capital of the grid"), std::string::npos) << curve.break_even_omitted;
    }

    // The break-even capital is the root of the net excess return, and its
    // interval the roots of the bounds of the interval of that return.
    TEST(CapacityCurve, BreakEvenCapitalIsTheRootOfTheNetExcessReturn)
    {
        const Fixture f = busy();
        const std::vector<Real> capitals = logGrid(1e5, 1e11, 7);
        // A bracket of 1 % in capital keeps the test short under the
        // sanitizers.
        CapacityConfig config;
        config.tolerance = 0.01;
        const CapacityCurve curve = capacity_curve(f.data, f.allocation, f.backtest, capitals, f.inputs(), config);
        ASSERT_TRUE(curve.break_even_capital) << curve.break_even_omitted;
        const Estimate &e = *curve.break_even_capital;
        EXPECT_LT(e.lower, e.value);
        EXPECT_LT(e.value, e.upper);
        EXPECT_EQ(e.unit, "currency");
        EXPECT_GT(curve.bisection_runs, 0u);

        const std::vector<Real> at = {e.lower, e.value, e.upper};
        const CapacityCurve check = capacity_curve(f.data, f.allocation, f.backtest, at, f.inputs(), config);
        // Within the tolerance of the bisection, against the scale of the
        // excess return at the smallest capital.
        const Real scale = curve.points.front().excess_return.value;
        EXPECT_LT(std::abs(check.points[0].excess_return.lower), 0.02 * scale);
        EXPECT_LT(std::abs(check.points[1].excess_return.value), 0.02 * scale);
        EXPECT_LT(std::abs(check.points[2].excess_return.upper), 0.02 * scale);
    }

    TEST(CapacityCurve, DoesNotDependOnTheNumberOfThreads)
    {
        const Fixture f = busy();
        const std::vector<Real> capitals = logGrid(1e5, 1e11, 4);
        CapacityConfig config;
        config.tolerance = 0.2;
        const CapacityCurve one = capacity_curve(f.data, f.allocation, f.backtest, capitals, f.inputs(), config, 1);
        const CapacityCurve four = capacity_curve(f.data, f.allocation, f.backtest, capitals, f.inputs(), config, 4);
        ASSERT_TRUE(one.break_even_capital);
        ASSERT_TRUE(four.break_even_capital);
        EXPECT_EQ(one.break_even_capital->value, four.break_even_capital->value);
        EXPECT_EQ(one.break_even_capital->lower, four.break_even_capital->lower);
        EXPECT_EQ(one.break_even_capital->upper, four.break_even_capital->upper);
        EXPECT_EQ(one.bisection_runs, four.bisection_runs);
        for (Index k = 0; k < capitals.size(); ++k)
        {
            EXPECT_EQ(one.points[k].excess_return.value, four.points[k].excess_return.value);
            EXPECT_EQ(one.points[k].final_value, four.points[k].final_value);
        }
    }

    // A grid that does not bracket the root says why and extrapolates
    // nothing.
    TEST(CapacityCurve, LeavesOutABreakEvenTheGridDoesNotBracket)
    {
        const Fixture f = busy();
        const std::vector<Real> small = {1e4, 1e5};
        const CapacityCurve below = capacity_curve(f.data, f.allocation, f.backtest, small, f.inputs(), {});
        EXPECT_FALSE(below.break_even_capital);
        EXPECT_NE(below.break_even_omitted.find("above the grid"), std::string::npos) << below.break_even_omitted;

        // A strategy whose excess return is not significant even at a small
        // capital: the interval is not bounded below.
        const Fixture weak = busy(0.0002);
        const std::vector<Real> wide = logGrid(1e5, 1e11, 4);
        const CapacityCurve unbounded = capacity_curve(weak.data, weak.allocation, weak.backtest, wide, weak.inputs(), {});
        EXPECT_FALSE(unbounded.break_even_capital);
        EXPECT_NE(unbounded.break_even_omitted.find("not bounded below"), std::string::npos) << unbounded.break_even_omitted;

        const std::vector<Real> one = {1e6};
        const std::vector<Real> decreasing = {1e7, 1e6};
        const std::vector<Real> negative = {-1.0, 1e6};
        EXPECT_THROW(capacity_curve(f.data, f.allocation, f.backtest, one, f.inputs(), {}), Error);
        EXPECT_THROW(capacity_curve(f.data, f.allocation, f.backtest, decreasing, f.inputs(), {}), Error);
        EXPECT_THROW(capacity_curve(f.data, f.allocation, f.backtest, negative, f.inputs(), {}), Error);
    }

    // Section 5.2 of the companion: the net result as a function of the
    // assumed cost. It falls about linearly with the cost, and crosses zero
    // at the break-even cost of the cost report.
    TEST(CostSensitivity, FallsWithTheCostAndCrossesZeroAtTheBreakEvenCost)
    {
        Fixture f(0.0, 0.0006);
        f.backtest.costs = nullptr;
        const std::vector<Real> costs = {0.0, 0.001, 0.002, 0.003};
        const CostSensitivity curve = cost_sensitivity(f.data, f.allocation, f.backtest, costs, {nullptr, {}}, {});
        ASSERT_EQ(curve.points.size(), costs.size());
        EXPECT_EQ(curve.points[0].annual_cost_bps, 0.0);
        for (Index k = 1; k < costs.size(); ++k)
        {
            EXPECT_LT(curve.points[k].excess_return.value, curve.points[k - 1].excess_return.value);
            EXPECT_GT(curve.points[k].annual_cost_bps, curve.points[k - 1].annual_cost_bps);
        }
        const Real first = curve.points[0].excess_return.value - curve.points[1].excess_return.value;
        const Real last = curve.points[2].excess_return.value - curve.points[3].excess_return.value;
        EXPECT_NEAR(last / first, 1.0, 0.05);

        // The break-even cost of the cost report, from the run without costs.
        AllocationStrategy strategy(f.allocation);
        const BacktestResult gross = run_backtest(f.data, strategy, f.backtest);
        const CostSummary summary = summarize_costs(gross, gross, f.m.cashRate, f.backtest.start_index, 252.0, 0.95);
        ASSERT_TRUE(summary.break_even_cost);
        const std::vector<Real> atBreakEven = {summary.break_even_cost->value};
        const CostSensitivity zero = cost_sensitivity(f.data, f.allocation, f.backtest, atBreakEven, {nullptr, {}}, {});
        EXPECT_LT(std::abs(zero.points[0].excess_return.value), 0.05 * curve.points[0].excess_return.value);

        // On top of the other costs of the run.
        Fixture withImpact(1.0);
        const std::vector<Real> none = {0.0};
        const CostSensitivity stacked = cost_sensitivity(withImpact.data, withImpact.allocation, withImpact.backtest, none, withImpact.inputs(), {});
        EXPECT_GT(stacked.points[0].annual_impact_bps, 0.0);

        const std::vector<Real> negative = {-0.001};
        EXPECT_THROW(cost_sensitivity(f.data, f.allocation, f.backtest, negative, {nullptr, {}}, {}), Error);
    }

} // namespace quantBacktest
