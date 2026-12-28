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
//  - a price is the same bits whether its maturity is kept or not.

#include "../src/hedging/shared_smile.hpp"
#include "../src/hedging/world_smile.hpp"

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

    } // namespace
} // namespace quantBacktest
