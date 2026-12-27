// The parts of issue #15 that need no history of option prices: worlds with
// jumps, the recalibrated local volatility, and the hedging error by moneyness
// and time left (companion, sections 11.3 and 11.5).
#include <gtest/gtest.h>

#include "hedging/world_smile.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/hedging/hedging_backtest.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        const HestonParameters kHeston{0.04, 2.0, 0.04, 0.5, -0.7};
        const JumpParameters kJumps{1.0, -0.1, 0.1};

        HedgingConfig world(WorldKind kind, const JumpParameters &jumps, HedgeKind hedge, Index rebalances, Index paths)
        {
            HedgingConfig c;
            c.world.kind = kind;
            c.world.rate = 0.02;
            c.world.dividend_yield = 0.01;
            c.world.volatility = 0.15;
            c.world.heston = kHeston;
            c.world.jumps = jumps;
            c.world.substeps = 4;
            c.option = {100.0, 0.25, true};
            c.hedge = hedge;
            c.rebalances = rebalances;
            c.paths = paths;
            c.seed = 5;
            c.threads = 4;
            return c;
        }

        Real normalCdf(Real x)
        {
            return 0.5 * std::erfc(-x / std::numbers::sqrt2);
        }

        // Merton (1976, equation 19): a Poisson mixture of Black-Scholes prices,
        // written on the forward given the number of jumps.
        Real mertonSeries(const SimulatedWorld &w, Real strike, Real t)
        {
            const JumpParameters &j = w.jumps;
            const Real m = std::expm1(j.mean + 0.5 * j.deviation * j.deviation);
            Real probability = std::exp(-j.intensity * t);
            Real total = 0.0;
            for (int n = 0; n < 60; ++n)
            {
                const Real forward = w.spot * std::exp((w.rate - w.dividend_yield - j.intensity * m) * t) * std::pow(1.0 + m, n);
                const Real root = std::sqrt(w.volatility * w.volatility * t + n * j.deviation * j.deviation);
                const Real d1 = std::log(forward / strike) / root + 0.5 * root;
                total += probability * std::exp(-w.rate * t) * (forward * normalCdf(d1) - strike * normalCdf(d1 - root));
                probability *= j.intensity * t / (n + 1);
            }
            return total;
        }

    } // namespace

    TEST(HedgingJumps, TheMertonPremiumIsThePoissonMixtureOfBlackScholesPrices)
    {
        for (const Real strike : {80.0, 100.0, 120.0})
        {
            HedgingConfig c = world(WorldKind::BlackScholes, kJumps, HedgeKind::BlackScholesImplied, 2, 4);
            c.option.strike = strike;
            EXPECT_NEAR(run_hedging_backtest(c).premium, mertonSeries(c.world, strike, c.option.maturity), 1e-8) << strike;
        }
    }

    TEST(HedgingJumps, NoJumpIsTheWorldWithoutJumps)
    {
        for (const WorldKind kind : {WorldKind::BlackScholes, WorldKind::Heston})
        {
            HedgingConfig c = world(kind, {}, HedgeKind::TrueModel, 21, 50);
            const std::vector<Real> without = run_hedging_backtest(c).pnl;
            c.world.jumps = {0.0, -0.1, 0.1};
            EXPECT_EQ(run_hedging_backtest(c).pnl, without);
            // And few jumps are few: the prices join.
            c.world.jumps.intensity = 1e-7;
            EXPECT_NEAR(run_hedging_backtest(c).premium, run_hedging_backtest(world(kind, {}, HedgeKind::TrueModel, 1, 4)).premium, 1e-6);
        }
    }

    // The option costs its fair price and the shares cost nothing on average, so
    // no hedge earns anything: the simulated jumps are those that are priced.
    TEST(HedgingJumps, NoHedgeEarnsAnythingOnAverage)
    {
        for (const WorldKind kind : {WorldKind::BlackScholes, WorldKind::Heston})
        {
            for (const HedgeKind hedge : {HedgeKind::BlackScholesImplied, HedgeKind::TrueModel})
            {
                const HedgingResult r = run_hedging_backtest(world(kind, kJumps, hedge, 13, 1500));
                EXPECT_NEAR(r.mean.value, 0.0, 4.0 * r.mean.standard_error) << r.convention;
                EXPECT_NE(r.convention.find("jumps"), std::string::npos);
            }
        }
    }

    // Section 11.1 with jumps: hedged at a fixed volatility, the mean P&L is the
    // variance gap plus the expected gain on the jumps. Without the second term
    // it would be the gap alone, which is zero here.
    TEST(HedgingJumps, TheGammaIntegralCountsTheJumps)
    {
        HedgingConfig c = world(WorldKind::BlackScholes, kJumps, HedgeKind::BlackScholesFixed, 126, 6000);
        c.hedge_volatility = c.world.volatility;
        const HedgingResult r = run_hedging_backtest(c);
        ASSERT_TRUE(r.gamma_integral.has_value());
        const Real error = std::hypot(r.mean.standard_error, r.gamma_integral->standard_error);
        EXPECT_NEAR(r.mean.value, r.gamma_integral->value, 4.0 * error);
        EXPECT_GT(r.gamma_integral->value, 10.0 * error);
    }

    // The closed forms behind the minimum-variance delta, against a quadrature
    // over the size of the jump.
    TEST(HedgingJumps, TheMomentsOfAJumpAreTheirIntegrals)
    {
        for (const WorldKind kind : {WorldKind::BlackScholes, WorldKind::Heston})
        {
            const SimulatedWorld w = world(kind, kJumps, HedgeKind::TrueModel, 1, 4).world;
            for (const bool call : {true, false})
            {
                const world_smile::JumpMoments closed = world_smile::jump_moments(w, 0.03, 100.0, 105.0, 0.2, call);
                Real price = 0.0;
                Real product = 0.0;
                Real square = 0.0;
                const int nodes = 400;
                for (int i = 0; i <= nodes; ++i)
                {
                    const Real z = -8.0 + 16.0 * i / nodes;
                    const Real weight = 16.0 / nodes * std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::numbers::pi);
                    const Real y = std::exp(kJumps.mean + kJumps.deviation * z);
                    const Real after = world_smile::prices(w, 0.03, 100.0 * y, {105.0}, 0.2, call)[0];
                    price += weight * after;
                    product += weight * after * y;
                    square += weight * (y - 1.0) * (y - 1.0);
                }
                EXPECT_NEAR(closed.price, price, 1e-7);
                EXPECT_NEAR(closed.price_times_jump, product, 1e-7);
                EXPECT_NEAR(world_smile::mean_square_jump(kJumps), square, 1e-12);
            }
        }
    }

    // Among deltas, the one that minimises the variance with the jumps in it does
    // no worse than the others, and better than the Black-Scholes one.
    TEST(HedgingJumps, TheTrueDeltaHasTheLowestVariance)
    {
        for (const WorldKind kind : {WorldKind::BlackScholes, WorldKind::Heston})
        {
            const auto deviation = [&](HedgeKind hedge)
            { return run_hedging_backtest(world(kind, kJumps, hedge, 21, 1500)).standard_deviation.value; };
            const Real truth = deviation(HedgeKind::TrueModel);
            EXPECT_LT(truth, 0.98 * deviation(HedgeKind::BlackScholesImplied));
            EXPECT_LT(truth, 1.01 * deviation(HedgeKind::SkewAdjusted));
        }
    }

    TEST(HedgingJumps, RefusesJumpsThatAreNotALaw)
    {
        for (const JumpParameters &jumps : {JumpParameters{-1.0, 0.0, 0.1}, JumpParameters{1.0, NAN, 0.1}, JumpParameters{1.0, 0.0, -0.1}, JumpParameters{INFINITY, 0.0, 0.1}})
        {
            EXPECT_THROW(run_hedging_backtest(world(WorldKind::BlackScholes, jumps, HedgeKind::TrueModel, 4, 4)), Error);
        }
    }

    // A flat smile gives back the flat volatility: the hedge is Black-Scholes's.
    TEST(HedgingLocalVol, IsTheBlackScholesHedgeInABlackScholesWorld)
    {
        const HedgingResult flat = run_hedging_backtest(world(WorldKind::BlackScholes, {}, HedgeKind::BlackScholesImplied, 21, 100));
        const HedgingResult local = run_hedging_backtest(world(WorldKind::BlackScholes, {}, HedgeKind::LocalVolatility, 21, 100));
        for (Index p = 0; p < flat.pnl.size(); ++p)
        {
            EXPECT_NEAR(local.pnl[p], flat.pnl[p], 0.01);
        }
        EXPECT_FALSE(flat.repricing_error.has_value());
        ASSERT_TRUE(local.repricing_error.has_value());
        EXPECT_LT(*local.repricing_error, 0.002);
    }

    // Calibrated on the smile, the model gives back the price of the world, for
    // the strikes and the maturities it is asked, whatever the first maturity
    // quoted: this checks Dupire's formula, its version in implied variances
    // before the first maturity, and the finite differences together.
    TEST(HedgingLocalVol, GivesBackThePricesOfTheWorld)
    {
        struct Case
        {
            WorldKind kind;
            JumpParameters jumps;
            Real shortest;
        };
        for (const Case &c : {Case{WorldKind::Heston, {}, 0.0}, Case{WorldKind::Heston, {}, 0.08}, Case{WorldKind::BlackScholes, kJumps, 0.02},
                              Case{WorldKind::Heston, kJumps, 0.02}, Case{WorldKind::Heston, kJumps, 0.5}})
        {
            const SimulatedWorld w = world(c.kind, c.jumps, HedgeKind::LocalVolatility, 1, 4).world;
            for (const Real maturity : {0.05, 0.25, 1.0})
            {
                for (const Real strike : {85.0, 100.0, 110.0})
                {
                    const Real price = world_smile::prices(w, 0.04, 100.0, {strike}, maturity, true)[0];
                    const world_smile::LocalVolValue call = world_smile::local_vol_value(w, 0.04, 100.0, {strike, maturity, true}, maturity, c.shortest);
                    const world_smile::LocalVolValue put = world_smile::local_vol_value(w, 0.04, 100.0, {strike, maturity, false}, maturity, c.shortest);
                    const std::string name = "strike " + std::to_string(strike) + ", maturity " + std::to_string(maturity) + ", from " + std::to_string(c.shortest);
                    EXPECT_NEAR(call.price, price, 0.005) << name;
                    // Put-call parity holds in the model.
                    EXPECT_NEAR(call.delta - put.delta, std::exp(-w.dividend_yield * maturity), 1e-3) << name;
                    EXPECT_NEAR(call.gamma, put.gamma, 1e-3) << name;
                }
            }
        }
    }

    // The delta is the derivative of the model's price with the surface frozen.
    // The smile of Heston slopes down (rho < 0) and the local volatility falls
    // when the spot rises: the delta is below that of Black-Scholes, by about
    // the vega times the slope of the smile, as the rule of thumb says.
    TEST(HedgingLocalVol, TheDeltaIsNearTheRuleOfThumbUnderHeston)
    {
        const SimulatedWorld w = world(WorldKind::Heston, {}, HedgeKind::LocalVolatility, 1, 4).world;
        const Real maturity = 0.25;
        const Real forward = 100.0 * std::exp((w.rate - w.dividend_yield) * maturity);
        const std::vector<Real> p = world_smile::prices(w, 0.04, 100.0, {99.0, 100.0, 101.0}, maturity, true);
        const Real price = p[1];
        // Implied volatility by bisection, and Black-Scholes values from it.
        const auto black = [&](Real strike, Real sigma)
        {
            const Real root = sigma * std::sqrt(maturity);
            const Real d1 = std::log(forward / strike) / root + 0.5 * root;
            return std::exp(-w.rate * maturity) * (forward * normalCdf(d1) - strike * normalCdf(d1 - root));
        };
        const auto implied = [&](Real strike, Real value)
        {
            Real low = 0.01;
            Real high = 1.0;
            for (int i = 0; i < 60; ++i)
            {
                const Real middle = 0.5 * (low + high);
                (black(strike, middle) < value ? low : high) = middle;
            }
            return low;
        };
        const Real sigma = implied(100.0, price);
        const Real slope = (implied(101.0, p[2]) - implied(99.0, p[0])) / 2.0;
        const Real d1 = std::log(forward / 100.0) / (sigma * std::sqrt(maturity)) + 0.5 * sigma * std::sqrt(maturity);
        const Real delta = std::exp(-w.dividend_yield * maturity) * normalCdf(d1);
        const Real vega = (black(100.0, sigma + 1e-4) - black(100.0, sigma - 1e-4)) / 2e-4;
        const Real local = world_smile::local_vol_value(w, 0.04, 100.0, {100.0, maturity, true}, maturity, 0.0).delta;
        EXPECT_LT(local, delta - 0.05);
        EXPECT_NEAR(local, delta + vega * slope, 0.01);
    }

    TEST(HedgingLocalVol, NeedsAFirstMaturityWithJumps)
    {
        HedgingConfig c = world(WorldKind::Heston, kJumps, HedgeKind::LocalVolatility, 13, 20);
        EXPECT_THROW(run_hedging_backtest(c), Error);
        c.shortest_quoted_maturity = 0.02;
        const HedgingResult r = run_hedging_backtest(c);
        EXPECT_LT(*r.repricing_error, 0.02);
        EXPECT_GE(*r.largest_repricing_error, *r.repricing_error);
        // The result does not depend on the threads.
        c.threads = 1;
        EXPECT_EQ(run_hedging_backtest(c).pnl, r.pnl);
        c.hedge = HedgeKind::BlackScholesImplied;
        EXPECT_THROW(run_hedging_backtest(c), Error) << "a first maturity that nothing reads";
    }

    // Two options in the hedge, at the Greeks of the local volatility.
    TEST(HedgingLocalVol, SetsTheQuantitiesOfHedgingOptions)
    {
        HedgingConfig c = world(WorldKind::Heston, {}, HedgeKind::LocalVolatility, 13, 40);
        const Real alone = run_hedging_backtest(c).standard_deviation.value;
        c.hedging_options = {{100.0, 0.5, true}};
        c.neutralize = NeutralGreeks::Vega;
        c.max_option_position = 5.0;
        const HedgingResult r = run_hedging_backtest(c);
        EXPECT_LT(r.option_hedge->largest_net_vega, 1e-9);
        EXPECT_LT(r.standard_deviation.value, 0.7 * alone);
    }

    namespace
    {

        HedgingBucketsConfig buckets(const HedgingConfig &base, std::vector<HedgedOption> options)
        {
            HedgingBucketsConfig c;
            c.base = base;
            c.options = std::move(options);
            c.dates_per_year = 252.0;
            c.moneyness_edges = {0.0, 10.0};
            c.maturity_edges = {0.0, 10.0};
            return c;
        }

    } // namespace

    // One option and one bucket that holds everything: the errors are those of
    // the run, which add up to its P&L when the rate is zero.
    TEST(HedgingBuckets, TheErrorsAddUpToThePnl)
    {
        HedgingConfig c = world(WorldKind::Heston, kJumps, HedgeKind::BlackScholesImplied, 63, 300);
        c.world.rate = 0.0;
        c.cost_rate = 0.0;
        const HedgingResult run = run_hedging_backtest(c);
        const HedgingBuckets table = run_hedging_buckets(buckets(c, {c.option}));
        ASSERT_EQ(table.buckets.size(), 1U);
        const HedgingBucket &all = table.buckets[0];
        EXPECT_EQ(all.observations, 63U * 300U);
        EXPECT_EQ(all.paths, 300U);
        EXPECT_EQ(table.outside, 0U);
        EXPECT_EQ(table.uncalibrated_steps, run.uncalibrated_steps);
        EXPECT_NEAR(63.0 * all.mean.value, run.mean.value, 1e-10);
        // Clustered by path, the error of the mean is that of the mean P&L.
        EXPECT_NEAR(63.0 * all.mean.standard_error, run.mean.standard_error, 1e-10);
        EXPECT_NEAR(all.autocorrelation, run.step_error_autocorrelation, 1e-12);
    }

    // The buckets share the intervals out, each in the one of its start.
    TEST(HedgingBuckets, EveryIntervalIsCountedOnce)
    {
        const HedgingConfig c = world(WorldKind::BlackScholes, {}, HedgeKind::BlackScholesImplied, 1, 200);
        HedgingBucketsConfig b = buckets(c, {{95.0, 63.0 / 252.0, true}, {105.0, 126.0 / 252.0, false}});
        b.moneyness_edges = {0.9, 1.0, 1.1};
        b.maturity_edges = {0.0, 63.0 / 252.0, 126.0 / 252.0};
        const HedgingBuckets table = run_hedging_buckets(b);
        ASSERT_EQ(table.buckets.size(), 4U);
        Index inside = 0;
        for (const HedgingBucket &bucket : table.buckets)
        {
            inside += bucket.observations;
        }
        EXPECT_EQ(inside + table.outside, 200U * (63U + 126U));
        EXPECT_GT(table.outside, 0U);
        // By maturity first. The first 63 intervals of the long option start with
        // more than 63 left; the next one starts on the edge, in the short row.
        EXPECT_LE(table.buckets[2].observations + table.buckets[3].observations, 200U * 63U);
        EXPECT_EQ(table.buckets[0].maturity_upper, 0.25);
        EXPECT_EQ(table.buckets[1].moneyness_lower, 1.0);
        // An edge of moneyness never reached: no figure, not a zero.
        b.moneyness_edges = {5.0, 6.0};
        const HedgingBucket empty = run_hedging_buckets(b).buckets[0];
        EXPECT_EQ(empty.observations, 0U);
        EXPECT_TRUE(std::isnan(empty.standard_deviation.value));
    }

    // The same option twice is no more information: the standard errors, which
    // follow the paths, do not move.
    TEST(HedgingBuckets, TheStandardErrorsFollowThePaths)
    {
        const HedgingConfig c = world(WorldKind::Heston, {}, HedgeKind::BlackScholesImplied, 1, 200);
        const HedgedOption option{100.0, 21.0 / 252.0, true};
        const HedgingBucket once = run_hedging_buckets(buckets(c, {option})).buckets[0];
        const HedgingBucket twice = run_hedging_buckets(buckets(c, {option, option})).buckets[0];
        EXPECT_EQ(twice.observations, 2U * once.observations);
        EXPECT_NEAR(twice.mean.standard_error, once.mean.standard_error, 1e-12);
        EXPECT_NEAR(twice.standard_deviation.standard_error, once.standard_deviation.standard_error, 1e-3 * once.standard_deviation.standard_error);
    }

    // They are of the right size: the figures of 60 seeds spread by as much.
    TEST(HedgingBuckets, TheStandardErrorsAreThoseOfOtherSeeds)
    {
        HedgingConfig c = world(WorldKind::Heston, {}, HedgeKind::BlackScholesImplied, 1, 100);
        std::vector<Real> means;
        std::vector<Real> deviations;
        Real meanError = 0.0;
        Real deviationError = 0.0;
        const int seeds = 60;
        for (int s = 0; s < seeds; ++s)
        {
            c.seed = 100 + static_cast<std::uint64_t>(s);
            HedgingBucketsConfig b = buckets(c, {{100.0, 42.0 / 252.0, true}, {105.0, 42.0 / 252.0, true}});
            b.maturity_edges = {5.0 / 252.0, 1.0};
            const HedgingBucket bucket = run_hedging_buckets(b).buckets[0];
            means.push_back(bucket.mean.value);
            deviations.push_back(bucket.standard_deviation.value);
            meanError += bucket.mean.standard_error / seeds;
            deviationError += bucket.standard_deviation.standard_error / seeds;
        }
        const auto spread = [](const std::vector<Real> &x)
        {
            Real average = 0.0;
            Real squares = 0.0;
            for (const Real v : x)
            {
                average += v / static_cast<Real>(x.size());
            }
            for (const Real v : x)
            {
                squares += (v - average) * (v - average);
            }
            return std::sqrt(squares / static_cast<Real>(x.size() - 1));
        };
        // A standard deviation over 60 draws is known to 9 %: three of them.
        EXPECT_NEAR(meanError / spread(means), 1.0, 0.28);
        EXPECT_NEAR(deviationError / spread(deviations), 1.0, 0.28);
    }

    // In a Black-Scholes world hedged at the true volatility, the error of a
    // bucket is the noise of the discrete hedge, whatever the moneyness.
    TEST(HedgingBuckets, OnlyTheDiscretisationNoiseIsLeftInABlackScholesWorld)
    {
        const HedgingConfig c = world(WorldKind::BlackScholes, {}, HedgeKind::BlackScholesImplied, 1, 1000);
        HedgingBucketsConfig b = buckets(c, {{95.0, 0.5, true}, {100.0, 0.5, true}, {105.0, 0.5, true}});
        b.moneyness_edges = {0.85, 0.95, 1.05, 1.15};
        b.maturity_edges = {21.0 / 252.0, 63.0 / 252.0, 126.0 / 252.0};
        for (const HedgingBucket &bucket : run_hedging_buckets(b).buckets)
        {
            EXPECT_NEAR(bucket.standard_deviation.value / bucket.discretisation_noise, 1.0, 0.05)
                << bucket.moneyness_lower << " " << bucket.maturity_upper;
            EXPECT_NEAR(bucket.autocorrelation, 0.0, 0.03);
        }
    }

    TEST(HedgingBuckets, RefusesWhatItCannotCount)
    {
        const HedgingConfig c = world(WorldKind::BlackScholes, {}, HedgeKind::BlackScholesImplied, 1, 10);
        const HedgingBucketsConfig good = buckets(c, {{100.0, 0.25, true}});
        EXPECT_NO_THROW(run_hedging_buckets(good));
        const auto refused = [&](auto &&change)
        {
            HedgingBucketsConfig bad = good;
            change(bad);
            EXPECT_THROW(run_hedging_buckets(bad), Error);
        };
        refused([](HedgingBucketsConfig &b)
                { b.options.clear(); });
        refused([](HedgingBucketsConfig &b)
                { b.options[0].maturity = 0.251; });
        refused([](HedgingBucketsConfig &b)
                { b.dates_per_year = 0.0; });
        refused([](HedgingBucketsConfig &b)
                { b.moneyness_edges = {1.0}; });
        refused([](HedgingBucketsConfig &b)
                { b.maturity_edges = {0.0, 0.2, 0.2}; });
        refused([](HedgingBucketsConfig &b)
                { b.base.hedging_options = {{100.0, 0.5, true}}; });
    }

} // namespace quantBacktest
