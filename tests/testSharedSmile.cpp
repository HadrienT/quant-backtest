// The prices that the paths of a hedging run share (src/hedging/shared_smile.hpp,
// issue #127).
//
// Properties checked:
//  - they are as accurate as those of quantModeling on the same world, to 1e-8
//    for a spot of 100, both against a series twice as wide and much longer, in
//    ordinary and in steep Heston worlds, with and without jumps, and in Merton's, for any
//    variance of a path (none, on both sides of an edge of a band, above the
//    last band), near and far from the money, down to a day from the maturity;
//  - also where |phi| comes back up, with frequent jumps of nearly one size: a
//    series stopped in the dip was wrong by 1e-2;
//  - the derivative in the variance is that of the prices;
//  - a price is the same bits whether its maturity is kept or not;
//  - read on a table, a price is that of the series to 1e-8 for a strike of 100
//    (what the series itself is allowed) and its derivative in the variance to 1e-4, inside and outside what was
//    expected, and the table does not depend on the number of threads;
//  - the prices after one more jump are those of world_smile::jump_moments();
//  - the closed form of Black and Scholes written here is that of quantModeling.

#include "../src/hedging/black_scholes.hpp"
#include "../src/hedging/shared_smile.hpp"
#include "../src/hedging/world_smile.hpp"

#include "quantBacktest/core/random.hpp"

#include "quantModeling/engines/analytic/heston_cos.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace quantBacktest
{
    namespace
    {

        SimulatedWorld heston(HestonParameters parameters)
        {
            SimulatedWorld world;
            world.kind = WorldKind::Heston;
            world.spot = 100.0;
            world.rate = 0.04;
            world.dividend_yield = 0.01;
            world.heston = parameters;
            return world;
        }

        std::vector<std::pair<std::string, SimulatedWorld>> worlds()
        {
            const HestonParameters ordinary{.v0 = 0.04, .kappa = 2.0, .theta = 0.04, .xi = 0.5, .rho = -0.7};
            // Far from the Feller condition: the series needs many terms.
            const HestonParameters steep{.v0 = 0.02, .kappa = 0.6, .theta = 0.05, .xi = 1.2, .rho = -0.85};
            SimulatedWorld bates = heston(ordinary);
            bates.jumps = {.intensity = 0.8, .mean = -0.08, .deviation = 0.12};
            // Frequent jumps of one size: |phi| dips and comes back up.
            SimulatedWorld sameJumps = heston({.v0 = 0.01, .kappa = 1.5, .theta = 0.01, .xi = 0.5, .rho = -0.5});
            sameJumps.jumps = {.intensity = 12.0, .mean = -0.1, .deviation = 0.005};
            SimulatedWorld merton = heston({});
            merton.kind = WorldKind::BlackScholes;
            merton.volatility = 0.18;
            merton.jumps = bates.jumps;
            return {{"ordinary", heston(ordinary)}, {"steep", heston(steep)}, {"bates", bates}, {"same jumps", sameJumps}, {"merton", merton}};
        }

        std::vector<Real> variances(const SimulatedWorld &world)
        {
            if (world.kind == WorldKind::BlackScholes)
            {
                return {world.volatility * world.volatility};
            }
            const Real theta = world.heston.theta;
            return {0.0, 1e-7, 1e-4, 0.3 * theta, theta, theta * (1.0 + 1e-12), 1.4999 * theta, 1.5001 * theta, 8.0 * theta, 800.0 * theta};
        }

        const std::vector<Real> kMaturities = {1.0 / 252.0, 0.05, 0.5, 2.0};

        // The same series on a range twice as wide, with five times as many terms
        // as quantModeling's at most.
        std::vector<Real> converged(const SimulatedWorld &world, Real variance, const std::vector<Real> &strikes, Real ttm, bool call)
        {
            quantModeling::HestonCOSSettings settings;
            settings.truncation_L = 28.0;
            // No early stop: it can come too soon with jumps of one size.
            settings.n_terms = 40000;
            settings.max_terms = 40000;
            return quantModeling::cos_prices([&](Real u)
                                             { return world_smile::characteristic(world, variance, u, ttm); },
                                             100.0 * std::exp((world.rate - world.dividend_yield) * ttm), strikes, std::exp(-world.rate * ttm), call, settings);
        }

        TEST(SharedSmile, IsAsAccurateAsThePricingLibrary)
        {
            for (const auto &[name, world] : worlds())
            {
                const SharedSmile smile(world, kMaturities);
                for (const Real ttm : kMaturities)
                {
                    for (const Real variance : variances(world))
                    {
                        for (const bool call : {true, false})
                        {
                            const std::vector<Real> strikes = {60.0, 95.0, 100.0, 105.0, 160.0};
                            const std::vector<Real> expected = converged(world, variance, strikes, ttm, call);
                            const std::vector<Real> library = world_smile::prices(world, variance, 100.0, strikes, ttm, call);
                            std::vector<Real> actual(strikes.size());
                            smile.prices(variance, 100.0, strikes, ttm, call, actual);
                            for (Index i = 0; i < strikes.size(); ++i)
                            {
                                EXPECT_NEAR(actual[i], expected[i], std::abs(library[i] - expected[i]) + 1e-8) << name << " ttm " << ttm << " variance " << variance << " strike " << strikes[i];
                            }
                        }
                    }
                }
            }
        }

        TEST(SharedSmile, TheSlopeIsTheDerivativeInTheVariance)
        {
            for (const auto &[name, world] : worlds())
            {
                const SharedSmile smile(world, kMaturities);
                for (const Real ttm : {0.05, 0.5, 2.0})
                {
                    const Real variance = 0.05;
                    const Real step = 2e-4;
                    const std::array<Real, 1> strike{104.0};
                    const auto price = [&](Real v)
                    { return world_smile::prices(world, v, 100.0, {strike[0]}, ttm, true)[0]; };
                    // Error of the difference: step^4 times the fifth derivative.
                    const Real difference = (8.0 * (price(variance + step) - price(variance - step)) - price(variance + 2.0 * step) + price(variance - 2.0 * step)) / (12.0 * step);
                    std::array<Real, 1> out{};
                    Real slope = 0.0;
                    smile.prices(variance, 100.0, strike, ttm, true, out, &slope);
                    EXPECT_NEAR(slope, difference, 1e-5 * std::abs(difference)) << name << " ttm " << ttm;
                }
            }
        }

        TEST(SharedSmile, APriceDoesNotDependOnWhatIsKept)
        {
            for (const auto &[name, world] : worlds())
            {
                const SharedSmile kept(world, kMaturities);
                const SharedSmile fresh(world, {});
                const std::array<Real, 3> strikes{100.0, 99.0, 101.0};
                for (const Real ttm : kMaturities)
                {
                    std::vector<Real> order = variances(world);
                    for (int pass = 0; pass < 2; ++pass)
                    {
                        for (const Real variance : order)
                        {
                            std::array<Real, 3> a{};
                            std::array<Real, 3> b{};
                            Real slopeA = 0.0;
                            Real slopeB = 0.0;
                            kept.prices(variance, 100.0, strikes, ttm, true, a, &slopeA);
                            fresh.prices(variance, 100.0, strikes, ttm, true, b, &slopeB);
                            EXPECT_EQ(a, b) << name << " ttm " << ttm << " variance " << variance;
                            EXPECT_EQ(slopeA, slopeB) << name << " ttm " << ttm << " variance " << variance;
                        }
                        std::reverse(order.begin(), order.end());
                    }
                }
            }
        }

        // Spots and variances as the paths of a run visit them, and beyond.
        std::vector<std::array<Real, 2>> visited(const SimulatedWorld &world, Index count)
        {
            std::vector<std::array<Real, 2>> out;
            Random random(3);
            for (Index i = 0; i < count; ++i)
            {
                const Real v = world.kind == WorldKind::Heston ? world.heston.theta * std::pow(random.uniform(), 3.0) * 6.0 : world.volatility * world.volatility;
                out.push_back({100.0 * std::exp(0.15 * random.normal()), i % 50 == 0 && world.kind == WorldKind::Heston ? 0.0 : v});
            }
            return out;
        }

        TEST(SharedSmile, ATableIsTheSeries)
        {
            for (const auto &[name, world] : worlds())
            {
                const SharedSmile series(world, kMaturities);
                SharedSmile one(world, kMaturities);
                SharedSmile four(world, kMaturities);
                const auto states = visited(world, 600);
                for (const Real ttm : kMaturities)
                {
                    for (Index i = 0; i < states.size(); ++i)
                    {
                        // One in five is a surprise.
                        if (i % 5 != 0)
                        {
                            one.expect(states[i][1], states[i][0], 100.0, ttm, true);
                            four.expect(states[i][1], states[i][0], 100.0, ttm, true);
                        }
                    }
                }
                one.tabulate(1);
                four.tabulate(4);
                const std::array<Real, 3> strikes{100.0, 99.0, 101.0};
                for (const Real ttm : kMaturities)
                {
                    Real worst = 0.0;
                    Real worstSlope = 0.0;
                    for (const auto &[spot, variance] : states)
                    {
                        std::array<Real, 3> a{};
                        std::array<Real, 3> b{};
                        std::array<Real, 3> c{};
                        Real slopeA = 0.0;
                        Real slopeB = 0.0;
                        Real slopeC = 0.0;
                        series.prices(variance, spot, strikes, ttm, true, a, &slopeA);
                        one.prices(variance, spot, strikes, ttm, true, b, &slopeB);
                        four.prices(variance, spot, strikes, ttm, true, c, &slopeC);
                        ASSERT_EQ(b, c) << name;
                        ASSERT_EQ(slopeB, slopeC) << name;
                        for (Index j = 0; j < 3; ++j)
                        {
                            worst = std::max(worst, std::abs(a[j] - b[j]));
                        }
                        worstSlope = std::max(worstSlope, std::abs(slopeA - slopeB));
                    }
                    EXPECT_LT(worst, 1e-8) << name << " ttm " << ttm;
                    EXPECT_LT(worstSlope, 1e-4) << name << " ttm " << ttm;
                }
            }
        }

        TEST(SharedSmile, AJumpWidensTheWorld)
        {
            for (const auto &[name, world] : worlds())
            {
                const JumpParameters &j = world.jumps;
                if (!(j.intensity > 0.0))
                {
                    continue;
                }
                const SharedSmile jumped(world, {0.25}, j.deviation * j.deviation);
                const Real first = 1.0 + world_smile::mean_jump(j);
                const Real second = first * std::exp(j.deviation * j.deviation);
                for (const Real spot : {85.0, 100.0, 120.0})
                {
                    const Real variance = world.kind == WorldKind::Heston ? 0.03 : world.volatility * world.volatility;
                    const world_smile::JumpMoments expected = world_smile::jump_moments(world, variance, spot, 100.0, 0.25, true);
                    const std::array<Real, 2> strikes{100.0 / first, 100.0 / second};
                    std::array<Real, 2> out{};
                    jumped.prices(variance, spot, strikes, 0.25, true, out);
                    EXPECT_NEAR(first * out[0], expected.price, 1e-8) << name;
                    EXPECT_NEAR(first * second * out[1], expected.price_times_jump, 1e-8) << name;
                }
            }
        }

        TEST(BlackScholesClosedForm, IsTheLibrarys)
        {
            SimulatedWorld world;
            for (const Real rate : {-0.01, 0.0, 0.05})
            {
                for (const Real yield : {0.0, 0.03})
                {
                    world.rate = rate;
                    world.dividend_yield = yield;
                    for (const bool call : {true, false})
                    {
                        for (const Real spot : {40.0, 90.0, 100.0, 101.0, 250.0})
                        {
                            for (const Real ttm : {1.0 / 504.0, 0.1, 2.0})
                            {
                                for (const Real volatility : {0.02, 0.2, 1.5})
                                {
                                    const HedgedOption option{100.0, 2.0, call};
                                    const BlackScholesValue a = black_scholes(world, option, spot, ttm, volatility);
                                    const BlackScholesValue b = library_black_scholes(world, option, spot, ttm, volatility);
                                    const auto same = [&](Real x, Real y, Real size, const char *what)
                                    { EXPECT_NEAR(x, y, 1e-12 * std::max(size, std::abs(y))) << what << " spot " << spot << " ttm " << ttm << " volatility " << volatility; };
                                    same(a.price, b.price, 100.0, "price");
                                    same(a.delta, b.delta, 1.0, "delta");
                                    same(a.gamma, b.gamma, 1.0, "gamma");
                                    same(a.vega, b.vega, 100.0, "vega");
                                    same(a.theta, b.theta, 100.0, "theta");
                                }
                            }
                        }
                    }
                }
            }
        }

    } // namespace
} // namespace quantBacktest
