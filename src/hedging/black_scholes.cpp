#include "black_scholes.hpp"

#include "quantModeling/pricers/registry.hpp"

#include <cmath>
#include <numbers>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        Real normalCdf(Real x)
        {
            return 0.5 * std::erfc(-x / std::numbers::sqrt2);
        }

    } // namespace

    BlackScholesValue library_black_scholes(const SimulatedWorld &world, const HedgedOption &option, Real spot, Real ttm, Real volatility)
    {
        namespace qm = quantModeling;
        const qm::VanillaBSInput in{spot, option.strike, ttm, world.rate, world.dividend_yield, volatility, option.is_call};
        const qm::PricingRequest request{qm::InstrumentKind::EquityVanillaOption, qm::ModelKind::BlackScholes,
                                         qm::EngineKind::Analytic, qm::PricingInput{in}};
        const qm::PricingResult result = qm::default_registry().price(request);
        return {result.npv, result.greeks.delta.value_or(kNaN), result.greeks.gamma.value_or(kNaN),
                result.greeks.vega.value_or(kNaN), result.greeks.theta.value_or(kNaN)};
    }

    BlackScholesValue black_scholes(const SimulatedWorld &world, const HedgedOption &option, Real spot, Real ttm, Real volatility)
    {
        const Real root = std::sqrt(ttm);
        const Real deviation = volatility * root;
        if (!(spot > 0.0 && ttm > 0.0 && deviation > 0.0 && std::isfinite(deviation)))
        {
            return library_black_scholes(world, option, spot, ttm, volatility);
        }
        const Real r = world.rate;
        const Real q = world.dividend_yield;
        const Real sign = option.is_call ? 1.0 : -1.0;
        const Real bond = option.strike * std::exp(-r * ttm);
        const Real shares = std::exp(-q * ttm);
        const Real d1 = (std::log(spot / option.strike) + (r - q) * ttm) / deviation + 0.5 * deviation;
        const Real d2 = d1 - deviation;
        const Real density = std::exp(-0.5 * d1 * d1) * std::numbers::inv_sqrtpi / std::numbers::sqrt2;
        const Real inShares = sign * shares * normalCdf(sign * d1);
        const Real inBonds = sign * bond * normalCdf(sign * d2);

        BlackScholesValue out;
        out.price = spot * inShares - inBonds;
        out.delta = inShares;
        out.gamma = shares * density / (spot * deviation);
        out.vega = spot * shares * density * root;
        out.theta = -0.5 * spot * shares * density * volatility / root - r * inBonds + q * spot * inShares;
        return out;
    }

} // namespace quantBacktest
