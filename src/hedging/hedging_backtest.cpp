#include "quantBacktest/hedging/hedging_backtest.hpp"

#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/core/random.hpp"
#include "quantBacktest/metrics/performance.hpp"

#include "black_scholes.hpp"
#include "shared_smile.hpp"
#include "world_smile.hpp"

#include "quantModeling/models/equity/sabr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <sstream>
#include <utility>

namespace quantBacktest
{

    namespace
    {

        namespace qm = quantModeling;

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        // Largest relative strike bump for the derivatives in strike; it is
        // kept small next to the width of the distribution at maturity.
        constexpr Real kStrikeBump = 0.01;
        // Below this fraction of the spot, a time value is pricer noise.
        constexpr Real kMinimumTimeValue = 1e-6;
        // Two hedging options are collinear when the determinant of their
        // gammas and vegas is below this fraction of its terms: half of the
        // digits of the quantities would be rounding (the square root of the
        // machine epsilon).
        constexpr Real kCollinear = 1.5e-8;
        // Relative difference of maturity under which a hedging option expires
        // with the hedged one, on either side: a rounding of the caller, such as
        // 0.1 * 3 for 0.3, not another date.
        constexpr Real kSameExpiry = 1e-9;
        // Steps of path kept between the count of the prices and the run, over all
        // paths: 64 MB. Beyond, the paths are drawn twice, to the same bits.
        constexpr Index kKeptSteps = 4'000'000;

        // What the market shows on one date: the price of the option, its
        // implied volatility, and, when the hedge needs them, the slope of the
        // smile and the minimum-variance delta of the true model.
        struct MarketState
        {
            Real price = kNaN;
            Real implied = kNaN;
            Real smileSlope = kNaN; // d(implied volatility) / d(strike)
            Real trueDelta = kNaN;
            // Gamma, and derivative in the volatility (Black-Scholes) or in
            // the variance (Heston), of the true model.
            Real trueGamma = kNaN;
            Real trueVega = kNaN;
            // At the implied volatility, when there is one.
            BlackScholesValue atImplied;
        };

        // What the hedges of a run, or of several on the same paths, read on the
        // market beyond the price of an option. None changes the price.
        struct Needs
        {
            bool smileSlope = false;
            bool trueModel = false;

            void add(HedgeKind hedge)
            {
                smileSlope = smileSlope || hedge == HedgeKind::SkewAdjusted;
                trueModel = trueModel || hedge == HedgeKind::TrueModel;
            }
        };

        // Whether the prices of the world are sums of a series. The others are the
        // closed form of Black and Scholes.
        bool pricedBySeries(const SimulatedWorld &world)
        {
            return world.kind == WorldKind::Heston || world.jumps.intensity > 0.0;
        }

        // The prices of the world that the paths share.
        struct WorldPrices
        {
            SharedSmile smile;
            // The prices after one more jump, for the true model in a world with
            // jumps only: the log return is widened by the noise of the jump.
            std::unique_ptr<SharedSmile> jumped;
        };

        class Market
        {
          public:
            // `prices`: those of the world, shared by the paths of the run.
            Market(const SimulatedWorld &world, const HedgedOption &option, WorldPrices &prices)
                : world_(world), option_(option), prices_(prices) {}

            // Says that observe() will be called there.
            void expect(Real spot, Real variance, Real ttm, Needs needs)
            {
                if (!pricedBySeries(world_))
                {
                    return;
                }
                prices_.smile.expect(std::max(variance, 0.0), spot, option_.strike, ttm, needs.trueModel);
                if (prices_.jumped != nullptr && needs.trueModel)
                {
                    for (const Real strike : strikesAfterJump())
                    {
                        prices_.jumped->expect(std::max(variance, 0.0), spot, strike, ttm);
                    }
                }
            }

            // Implied volatility of a price of the option at the given strike;
            // NaN when the price is, to the accuracy of the pricer, the
            // intrinsic value: no volatility can be read from it.
            Real impliedVolatility(Real price, Real spot, Real strike, Real ttm) const
            {
                const Real discount = std::exp(-world_.rate * ttm);
                const Real forward = spot * std::exp((world_.rate - world_.dividend_yield) * ttm);
                // The solver takes a call: a put goes through parity.
                const Real call = option_.is_call ? price : price + discount * (forward - strike);
                const Real timeValue = call - discount * std::max(forward - strike, 0.0);
                if (!(timeValue > kMinimumTimeValue * spot))
                {
                    return kNaN;
                }
                return qm::black76_implied_vol(call, forward, strike, ttm, discount);
            }

            // Delta of an option worth its intrinsic value: the forward it has
            // become, or nothing.
            Real intrinsicDelta(Real spot, Real ttm) const
            {
                const Real forward = spot * std::exp((world_.rate - world_.dividend_yield) * ttm);
                const Real shares = std::exp(-world_.dividend_yield * ttm);
                if (option_.is_call)
                {
                    return forward > option_.strike ? shares : 0.0;
                }
                return forward < option_.strike ? -shares : 0.0;
            }

            MarketState observe(Real spot, Real variance, Real ttm, Needs needs) const
            {
                MarketState state = read(spot, variance, ttm, needs);
                if (pricedBySeries(world_) && state.implied > 0.0)
                {
                    state.atImplied = black_scholes(world_, option_, spot, ttm, state.implied);
                }
                return state;
            }

            // The option in the local-volatility model calibrated on the date.
            world_smile::LocalVolValue localVol(Real spot, Real variance, Real ttm, Real shortest) const
            {
                return world_smile::local_vol_value(world_, std::max(variance, 0.0), spot, option_, ttm, shortest);
            }

          private:
            MarketState read(Real spot, Real variance, Real ttm, Needs needs) const
            {
                MarketState state;
                if (world_.jumps.intensity > 0.0)
                {
                    observeWithJumps(state, spot, std::max(variance, 0.0), ttm, needs);
                    return state;
                }
                if (world_.kind == WorldKind::BlackScholes)
                {
                    const BlackScholesValue value = black_scholes(world_, option_, spot, ttm, world_.volatility);
                    state.price = value.price;
                    state.implied = world_.volatility;
                    state.smileSlope = 0.0;
                    state.trueDelta = value.delta;
                    state.trueGamma = value.gamma;
                    state.trueVega = value.vega;
                    state.atImplied = value;
                    return state;
                }
                const Smile smile = readSmile(state, spot, std::max(variance, 0.0), ttm, needs);
                if (needs.trueModel)
                {
                    state.trueDelta = smile.dSpot + world_.heston.rho * world_.heston.xi / spot * smile.dVariance;
                    state.trueVega = smile.dVariance;
                }
                return state;
            }

            // Bump in strike, small next to the standard deviation of the log
            // return to maturity that the diffusion of the model expects.
            Real strikeBump(Real variance, Real ttm) const
            {
                const HestonParameters &h = world_.heston;
                const Real integrated = world_.kind == WorldKind::Heston
                                            ? h.theta * ttm + (variance - h.theta) * -std::expm1(-h.kappa * ttm) / h.kappa
                                            : variance * ttm;
                const Real width = std::sqrt(std::max(integrated, 1e-12));
                return option_.strike * std::clamp(0.1 * width, 1e-4, kStrikeBump);
            }

            // Derivatives of the price in the world's own model.
            struct Smile
            {
                Real dSpot = kNaN;
                Real dVariance = kNaN;
            };

            // The price of the option, its implied volatility, and what the hedge
            // needs of the smile next to the strike. The derivatives of the price
            // are for the hedge of the true model only.
            Smile readSmile(MarketState &state, Real spot, Real variance, Real ttm, Needs needs) const
            {
                Smile out;
                const Real k = option_.strike;
                const bool needsModel = needs.trueModel;
                const bool needsStrikes = needs.smileSlope || needsModel;
                const Real bump = strikeBump(variance, ttm);
                const std::array<Real, 3> strikes{k, k - bump, k + bump};
                std::array<Real, 3> prices{};
                const Index count = needsStrikes ? 3 : 1;
                prices_.smile.prices(variance, spot, std::span(strikes).first(count), ttm, option_.is_call, std::span(prices).first(count),
                                     needsModel ? &out.dVariance : nullptr);
                state.price = prices[0];
                state.implied = impliedVolatility(state.price, spot, k, ttm);
                if (needs.smileSlope)
                {
                    const Real below = impliedVolatility(prices[1], spot, k - bump, ttm);
                    const Real above = impliedVolatility(prices[2], spot, k + bump, ttm);
                    state.smileSlope = (above - below) / (2.0 * bump);
                }
                if (needsModel)
                {
                    // The price is homogeneous of degree one in (spot, strike):
                    // dC/dS = (C - K dC/dK) / S, without bumping the spot, and
                    // S^2 d2C/dS2 = K^2 d2C/dK2.
                    out.dSpot = (prices[0] - k * (prices[2] - prices[1]) / (2.0 * bump)) / spot;
                    state.trueGamma = k * k / (spot * spot) * (prices[2] - 2.0 * prices[0] + prices[1]) / (bump * bump);
                }
                return out;
            }

            // The same reading in a world with jumps, Merton's or Bates's.
            void observeWithJumps(MarketState &state, Real spot, Real variance, Real ttm, Needs needs) const
            {
                const Smile smile = readSmile(state, spot, variance, ttm, needs);
                if (!needs.trueModel)
                {
                    return;
                }
                const bool heston = world_.kind == WorldKind::Heston;
                // In the variance under Heston, in the volatility otherwise.
                state.trueVega = heston ? smile.dVariance : 2.0 * world_.volatility * smile.dVariance;
                const world_smile::JumpMoments jump = afterJump(spot, variance, ttm);
                const Real covariance = jump.price_times_jump - jump.price - state.price * world_smile::mean_jump(world_.jumps);
                const Real correlated = heston ? world_.heston.rho * world_.heston.xi / spot * smile.dVariance : 0.0;
                state.trueDelta = (variance * (smile.dSpot + correlated) + world_.jumps.intensity * covariance / spot) /
                                  (variance + world_.jumps.intensity * world_smile::mean_square_jump(world_.jumps));
            }

            // world_smile::jump_moments(), on the shared prices: the option after a
            // jump is two options of the widened world, one for each moment.
            std::array<Real, 2> strikesAfterJump() const
            {
                const Real first = 1.0 + world_smile::mean_jump(world_.jumps);
                const Real second = first * std::exp(world_.jumps.deviation * world_.jumps.deviation);
                return {option_.strike / first, option_.strike / second};
            }

            world_smile::JumpMoments afterJump(Real spot, Real variance, Real ttm) const
            {
                const Real first = 1.0 + world_smile::mean_jump(world_.jumps);
                const Real second = first * std::exp(world_.jumps.deviation * world_.jumps.deviation);
                const std::array<Real, 2> strikes = strikesAfterJump();
                std::array<Real, 2> out{};
                prices_.jumped->prices(variance, spot, strikes, ttm, option_.is_call, out);
                return {first * out[0], first * second * out[1]};
            }

            const SimulatedWorld &world_;
            const HedgedOption &option_;
            WorldPrices &prices_;
        };

        // One step of the world over `dt`, in `substeps` pieces. Heston:
        // Euler scheme on the log price, the variance floored at zero inside
        // the drift and the diffusion ("full truncation", Lord, Koekkoek and
        // van Dijk 2010).
        void diffuse(const SimulatedWorld &world, Random &random, Real dt, Real &spot, Real &variance)
        {
            const Real drift = world.rate - world.dividend_yield;
            if (world.kind == WorldKind::BlackScholes)
            {
                const Real sigma = world.volatility;
                spot *= std::exp((drift - 0.5 * sigma * sigma) * dt + sigma * std::sqrt(dt) * random.normal());
                return;
            }
            const HestonParameters &h = world.heston;
            const Real step = dt / static_cast<Real>(world.substeps);
            const Real root = std::sqrt(step);
            const Real orthogonal = std::sqrt(1.0 - h.rho * h.rho);
            for (Index k = 0; k < world.substeps; ++k)
            {
                const Real z1 = random.normal();
                const Real z2 = h.rho * z1 + orthogonal * random.normal();
                const Real positive = std::max(variance, 0.0);
                spot *= std::exp((drift - 0.5 * positive) * step + std::sqrt(positive) * root * z1);
                variance += h.kappa * (h.theta - positive) * step + h.xi * std::sqrt(positive) * root * z2;
            }
        }

        // One step of the world: its diffusion, then its jumps. They are
        // independent of it, so adding those of the whole step at its end is
        // exact in law on the dates of the hedge.
        void advance(const SimulatedWorld &world, Random &random, Real dt, Real &spot, Real &variance)
        {
            diffuse(world, random, dt, spot, variance);
            const JumpParameters &j = world.jumps;
            if (!(j.intensity > 0.0))
            {
                return;
            }
            Real count = 0.0;
            for (Real time = -std::log1p(-random.uniform()) / j.intensity; time <= dt; time -= std::log1p(-random.uniform()) / j.intensity)
            {
                count += 1.0;
            }
            Real move = -j.intensity * world_smile::mean_jump(j) * dt;
            if (count > 0.0)
            {
                move += count * j.mean + std::sqrt(count) * j.deviation * random.normal();
            }
            spot *= std::exp(move);
        }

        Index neutralGreeks(NeutralGreeks neutralize)
        {
            switch (neutralize)
            {
                case NeutralGreeks::None:
                    return 0;
                case NeutralGreeks::Gamma:
                case NeutralGreeks::Vega:
                    return 1;
                case NeutralGreeks::GammaVega:
                    return 2;
            }
            return 0;
        }

        const char *neutralName(NeutralGreeks neutralize)
        {
            switch (neutralize)
            {
                case NeutralGreeks::None:
                    return "the delta only";
                case NeutralGreeks::Gamma:
                    return "the gamma";
                case NeutralGreeks::Vega:
                    return "the vega";
                case NeutralGreeks::GammaVega:
                    return "the gamma and the vega";
            }
            return "";
        }

        void validate(const HedgingConfig &config)
        {
            const SimulatedWorld &w = config.world;
            const auto positive = [](Real x)
            { return std::isfinite(x) && x > 0.0; };
            if (!positive(w.spot) || !std::isfinite(w.rate) || !std::isfinite(w.dividend_yield))
            {
                throw Error("the simulated world needs a positive spot and finite rates");
            }
            if (w.kind == WorldKind::BlackScholes && !positive(w.volatility))
            {
                throw Error("the Black-Scholes world needs a positive volatility");
            }
            if (w.kind == WorldKind::Heston)
            {
                const HestonParameters &h = w.heston;
                if (!(std::isfinite(h.v0) && h.v0 >= 0.0) || !positive(h.kappa) || !positive(h.theta) || !positive(h.xi) || !(h.rho > -1.0 && h.rho < 1.0))
                {
                    throw Error("the Heston world needs v0 >= 0, kappa > 0, theta > 0, xi > 0 and a correlation strictly between -1 and 1");
                }
                if (w.substeps == 0)
                {
                    throw Error("the number of simulation steps per hedging interval must be at least 1");
                }
            }
            const JumpParameters &jumps = w.jumps;
            if (!(std::isfinite(jumps.intensity) && jumps.intensity >= 0.0) || !std::isfinite(jumps.mean) || !(std::isfinite(jumps.deviation) && jumps.deviation >= 0.0))
            {
                throw Error("the jumps of the world need an intensity and a deviation that are not negative, and a finite mean");
            }
            if (!positive(config.option.strike) || !positive(config.option.maturity))
            {
                throw Error("the option needs a positive strike and a positive maturity");
            }
            // Four paths: the kurtosis of the P&L needs four observations.
            if (config.rebalances == 0 || config.paths < 4)
            {
                throw Error("a hedging backtest needs at least 1 rebalancing and 4 paths; 'rebalances' is " + std::to_string(config.rebalances) +
                            " and 'paths' is " + std::to_string(config.paths));
            }
            if (config.hedge == HedgeKind::BlackScholesFixed && !positive(config.hedge_volatility))
            {
                throw Error("hedging at a fixed volatility needs that volatility, positive");
            }
            if (config.hedge == HedgeKind::MinimumVariance)
            {
                const std::optional<bool> &fitted = config.coefficients.is_call;
                if (!fitted)
                {
                    throw Error("the coefficients of the minimum-variance delta need the type of option they were estimated on ('is_call')");
                }
                if (*fitted != config.option.is_call)
                {
                    throw Error(std::string("the coefficients of the minimum-variance delta were estimated on ") + (*fitted ? "calls" : "puts") +
                                " and the hedged option is a " + (config.option.is_call ? "call" : "put") + ": estimate them on its own type");
                }
                const MinimumVarianceCoefficients &k = config.coefficients;
                if (!(std::isfinite(k.a) && std::isfinite(k.b) && std::isfinite(k.c)))
                {
                    throw Error("the coefficients 'a', 'b' and 'c' of the minimum-variance delta must be finite numbers");
                }
            }
            const Real shortest = config.shortest_quoted_maturity;
            if (!(std::isfinite(shortest) && shortest >= 0.0))
            {
                throw Error("the shortest quoted maturity must be a non-negative number of years");
            }
            if (config.hedge != HedgeKind::LocalVolatility && shortest != 0.0)
            {
                throw Error("the shortest quoted maturity is for the local-volatility hedge only");
            }
            if (config.hedge == HedgeKind::LocalVolatility && jumps.intensity > 0.0 && shortest == 0.0)
            {
                throw Error("a local volatility recalibrated in a world with jumps needs the shortest maturity quoted ('shortest_quoted_maturity', positive): "
                            "read down to maturity zero, the local volatility has no limit off the money, and the delta at the spot does not exist");
            }
            if (!(std::isfinite(config.cost_rate) && config.cost_rate >= 0.0))
            {
                throw Error("the cost rate must be a non-negative number");
            }
            if (!(config.confidence > 0.0 && config.confidence < 1.0))
            {
                throw Error("the confidence level must be strictly between 0 and 1");
            }

            if (config.path_steps % config.rebalances != 0)
            {
                throw Error("the paths are drawn on a multiple of the rebalancing dates; 'path_steps' is " + std::to_string(config.path_steps) +
                            " and 'rebalances' is " + std::to_string(config.rebalances));
            }
            if (!(config.loss_probability > 0.0 && config.loss_probability < 1.0))
            {
                throw Error("the loss probability of the margins must be strictly between 0 and 1");
            }

            const Index needed = neutralGreeks(config.neutralize);
            if (config.hedging_options.size() != needed)
            {
                throw Error("neutralising " + std::string(neutralName(config.neutralize)) + " takes " + std::to_string(needed) +
                            " hedging option(s), one per Greek next to the delta; " + std::to_string(config.hedging_options.size()) + " given");
            }
            if (needed == 0)
            {
                if (config.option_cost_rate != 0.0 || config.max_option_position != 0.0)
                {
                    throw Error("the cost and the largest quantity of the hedging options are given without hedging options");
                }
                return;
            }
            for (const HedgedOption &hedging : config.hedging_options)
            {
                if (!positive(hedging.strike) || !positive(hedging.maturity))
                {
                    throw Error("a hedging option needs a positive strike and a positive maturity");
                }
                if (hedging.maturity < config.option.maturity * (1.0 - kSameExpiry))
                {
                    throw Error("a hedging option must not expire before the option it hedges: it is held until then, never rolled");
                }
            }
            if (!positive(config.max_option_position))
            {
                throw Error("hedging options need 'max_option_position', the largest quantity of one of them held per option hedged, positive");
            }
            if (!(std::isfinite(config.option_cost_rate) && config.option_cost_rate >= 0.0))
            {
                throw Error("the cost rate of the hedging options must be a non-negative number");
            }
        }

        // One option on one date, as the hedger sees it.
        struct OptionView
        {
            Real price = kNaN;        // the price it is marked at, and trades at
            Real volatility = kNaN;   // the volatility of that price
            BlackScholesValue greeks; // at that volatility, for the P&L explanation
            // The Greeks of the hedger's model, which set the hedge.
            Real delta = 0.0;
            Real gamma = 0.0;
            Real vega = 0.0;
            bool calibrated = false;
            // Local volatility: the model's price minus the world's.
            Real repricing = kNaN;
        };

        // Reads one option on the market. `atHedgeVolatility`: the hedged option
        // of the fixed-volatility experiment is marked at the hedger's own
        // volatility (section 11.1). Every other option is marked, and trades,
        // at the price of the world. `lastVolatility` marks an option from whose
        // price no volatility can be read; it is NaN at inception.
        // `observed`: what the market shows of it, not read for that option.
        OptionView readOption(const HedgingConfig &config, const Market &market, const MarketState *observed, const HedgedOption &option, bool atHedgeVolatility,
                              Real spot, Real variance, Real ttm, Real lastVolatility, const char *name = "a hedging option")
        {
            const SimulatedWorld &world = config.world;
            MarketState state;
            Real volatility = config.hedge_volatility;
            if (!atHedgeVolatility)
            {
                state = *observed;
                if (!std::isfinite(state.price))
                {
                    throw Error("the pricing library returned no price for the option");
                }
                volatility = state.implied;
            }
            OptionView view;
            view.calibrated = volatility > 0.0;
            if (!view.calibrated)
            {
                if (!(lastVolatility > 0.0))
                {
                    throw Error(std::string(name) + " has no implied volatility at inception: its price is its intrinsic value");
                }
                // Marked at the last volatility that could be read.
                volatility = lastVolatility;
            }
            const BlackScholesValue value = view.calibrated && !atHedgeVolatility ? state.atImplied : black_scholes(world, option, spot, ttm, volatility);
            view.delta = view.calibrated ? value.delta : market.intrinsicDelta(spot, ttm);
            // An option worth its intrinsic value has neither gamma nor vega left.
            view.gamma = view.calibrated ? value.gamma : 0.0;
            view.vega = view.calibrated ? value.vega : 0.0;
            if (view.calibrated)
            {
                switch (config.hedge)
                {
                    case HedgeKind::SkewAdjusted:
                        view.delta += std::isfinite(state.smileSlope) ? value.vega * state.smileSlope : 0.0;
                        break;
                    case HedgeKind::MinimumVariance:
                    {
                        // Hull and White (2017, section 5) fit one set of
                        // coefficients to all strikes and maturities, but
                        // separately for puts and calls: these are those of the
                        // hedged option's type. By put-call parity, a put and
                        // the call of the same strike and maturity have the same
                        // vega and deltas that differ by e^{-q tau}, in any
                        // model, hence the same correction. So an option of the
                        // other type is corrected at the delta of its
                        // counterpart (derived here, not in the article).
                        Real delta = value.delta;
                        if (option.is_call != config.option.is_call)
                        {
                            const Real shift = std::exp(-world.dividend_yield * ttm);
                            delta += option.is_call ? -shift : shift;
                        }
                        view.delta += value.vega / (spot * std::sqrt(ttm)) *
                                      (config.coefficients.a + config.coefficients.b * delta + config.coefficients.c * delta * delta);
                        break;
                    }
                    case HedgeKind::LocalVolatility:
                    {
                        const world_smile::LocalVolValue model = market.localVol(spot, variance, ttm, config.shortest_quoted_maturity);
                        view.delta = model.delta;
                        view.gamma = model.gamma;
                        view.repricing = model.price - state.price;
                        break;
                    }
                    case HedgeKind::TrueModel:
                        view.gamma = state.trueGamma;
                        view.vega = state.trueVega;
                        break;
                    default:
                        break;
                }
            }
            // The model's own delta needs no implied volatility.
            if (config.hedge == HedgeKind::TrueModel && std::isfinite(state.trueDelta))
            {
                view.delta = state.trueDelta;
            }
            // A hedging option trades at the world's price, but the hedger
            // computes its Greeks at the hedging volatility.
            if (config.hedge == HedgeKind::BlackScholesFixed && !atHedgeVolatility)
            {
                const BlackScholesValue model = black_scholes(world, option, spot, ttm, config.hedge_volatility);
                view.delta = model.delta;
                view.gamma = model.gamma;
                view.vega = model.vega;
            }
            view.volatility = volatility;
            view.greeks = value;
            view.price = atHedgeVolatility ? value.price : state.price;
            return view;
        }

        enum class Ratios
        {
            Solved,
            Singular,
            TooLarge,
        };

        // Quantities of the hedging options to sell against one option held, so
        // that the Greeks to neutralise add up to zero: Hull, 11th edition,
        // section 19.6 (gamma, one option: minus the ratio of the gammas),
        // section 19.8 and example 19.5 (gamma and vega, two options: a system
        // of two equations). For the vega and the true model, it is equation
        // (24) of Bakshi, Cao and Chen, "Empirical Performance of Alternative
        // Option Pricing Models", Journal of Finance 52(5), 1997, and the shares
        // that go with it are equation (25).
        Ratios hedgeRatios(NeutralGreeks neutralize, const OptionView &option, const std::vector<OptionView> &hedging, Real limit, std::vector<Real> &sold)
        {
            std::vector<Real> out(hedging.size(), 0.0);
            if (neutralize == NeutralGreeks::GammaVega)
            {
                const Real first = hedging[0].gamma * hedging[1].vega;
                const Real second = hedging[1].gamma * hedging[0].vega;
                const Real determinant = first - second;
                // Relative to its terms, it depends neither on the units of the
                // Greeks nor on the size of either option's.
                if (!(std::abs(determinant) > kCollinear * (std::abs(first) + std::abs(second))))
                {
                    return Ratios::Singular;
                }
                out[0] = (option.gamma * hedging[1].vega - hedging[1].gamma * option.vega) / determinant;
                out[1] = (hedging[0].gamma * option.vega - option.gamma * hedging[0].vega) / determinant;
            }
            else
            {
                const bool gamma = neutralize == NeutralGreeks::Gamma;
                const Real greek = gamma ? hedging[0].gamma : hedging[0].vega;
                if (!(std::abs(greek) > 0.0))
                {
                    return Ratios::Singular;
                }
                out[0] = (gamma ? option.gamma : option.vega) / greek;
            }
            for (const Real quantity : out)
            {
                if (!(std::abs(quantity) <= limit))
                {
                    return Ratios::TooLarge;
                }
            }
            sold = std::move(out);
            return Ratios::Solved;
        }

        // The five terms of section 11.7, summed over the intervals of a path,
        // for one option or for several positions.
        struct Explained
        {
            Real delta = 0.0;
            Real gamma = 0.0;
            Real theta = 0.0;
            Real vega = 0.0;
            Real unexplained = 0.0;
            Real unexplainedSquares = 0.0;
            Real changeSquares = 0.0;

            // The same positions, held the other way.
            void reverse()
            {
                for (Real *term : {&delta, &gamma, &theta, &vega, &unexplained})
                {
                    *term = -*term;
                }
            }

            // One interval: the change of value, and what the Greeks of the
            // previous date say of it.
            void add(Real change, Real deltaTerm, Real gammaTerm, Real thetaTerm, Real vegaTerm)
            {
                const Real rest = change - deltaTerm - gammaTerm - thetaTerm - vegaTerm;
                delta += deltaTerm;
                gamma += gammaTerm;
                theta += thetaTerm;
                vega += vegaTerm;
                unexplained += rest;
                unexplainedSquares += rest * rest;
                changeSquares += change * change;
            }
        };

        // What one path leaves.
        struct PathResult
        {
            Real pnl = 0.0;
            Real gammaIntegral = 0.0;
            Explained option;
            Explained hedging;
            // Sums over the rebalancing intervals, for the pooled statistics.
            Real errorProducts = 0.0;
            Real errorSquares = 0.0;
            Index uncalibrated = 0;
            // Local volatility: the model's price of the option minus the world's.
            Real repricingSquares = 0.0;
            Real largestRepricing = 0.0;
            Index repriced = 0;
            Real shareCosts = 0.0;
            Real optionCosts = 0.0;
            Real costs = 0.0; // both, carried to the maturity
            Real largestQuantity = 0.0;
            Real largestNetGamma = 0.0;
            Real largestNetVega = 0.0;
            Index singular = 0;
            Index limited = 0;
            // The hedging options at inception.
            std::vector<Real> initialQuantities;
            std::vector<Real> initialPrices;
        };

        // One interval of a path, for the table by bucket.
        struct Interval
        {
            Real moneyness = 0.0; // strike over forward, at its start
            Real left = 0.0;      // years to maturity, at its start
            Real price = 0.0;
            Real noise = 0.0;
            Real error = 0.0;
        };

        // Expected gain, per year, of a position hedged at the fixed volatility
        // on the jumps of the world: lambda E[C(SY) - C - delta S (Y - 1)]. The
        // mean of a Black-Scholes price over a log-normal spot is a
        // Black-Scholes price of a higher variance.
        Real jumpGain(const SimulatedWorld &world, const HedgedOption &option, const BlackScholesValue &value, Real spot, Real ttm, Real volatility)
        {
            const JumpParameters &j = world.jumps;
            const Real mean = world_smile::mean_jump(j);
            const Real after = black_scholes(world, option, spot * (1.0 + mean), ttm, std::sqrt(volatility * volatility + j.deviation * j.deviation / ttm)).price;
            return j.intensity * (after - value.price - value.delta * spot * mean);
        }

        // Steps of the path in one interval of the hedge.
        Index drawsOf(const HedgingConfig &config)
        {
            return config.path_steps == 0 ? 1 : config.path_steps / config.rebalances;
        }

        // Years to maturity on step k of a path, dt being the step of the path:
        // runs at several frequencies on one grid give a date the same bits.
        Real timeToMaturity(const HedgedOption &option, Index k, Real dt)
        {
            return option.maturity - static_cast<Real>(k) * dt;
        }

        // The steps of the paths of a run.
        Index gridOf(const HedgingConfig &config)
        {
            return config.rebalances * drawsOf(config);
        }

        bool sameOption(const HedgedOption &a, const HedgedOption &b)
        {
            return a.strike == b.strike && a.maturity == b.maturity && a.is_call == b.is_call;
        }

        // The spot and the variance on each step of one path: a function of the
        // world, the seed, the path and the grid, never of the hedge.
        struct Path
        {
            std::vector<Real> spot, variance;

            Path(const HedgingConfig &config, std::uint64_t seed, Index path)
            {
                const SimulatedWorld &world = config.world;
                const Index grid = gridOf(config);
                const Real drawn = config.option.maturity / static_cast<Real>(grid);
                Random random(seed, path);
                Real s = world.spot;
                Real v = world.kind == WorldKind::Heston ? world.heston.v0 : world.volatility * world.volatility;
                spot.reserve(grid + 1);
                variance.reserve(grid + 1);
                spot.push_back(s);
                variance.push_back(v);
                for (Index j = 0; j < grid; ++j)
                {
                    advance(world, random, drawn, s, v);
                    spot.push_back(s);
                    variance.push_back(v);
                }
            }
        };

        // The market of one or several runs on the same paths: the same world,
        // hedged option, seed and grid. Each price is computed once.
        class SharedMarket
        {
          public:
            explicit SharedMarket(std::span<const HedgingConfig> runs)
                : config_(runs.front()), drawn_(config_.option.maturity / static_cast<Real>(gridOf(config_))), read_(gridOf(config_) + 1, 0), needs_(read_.size())
            {
                bool trueModel = false;
                for (const HedgingConfig &run : runs)
                {
                    trueModel = trueModel || run.hedge == HedgeKind::TrueModel;
                    std::vector<Index> ids{idOf(run.option)};
                    for (const HedgedOption &hedging : run.hedging_options)
                    {
                        ids.push_back(idOf(hedging));
                    }
                    // A fixed volatility marks the hedged option by itself.
                    if (run.hedge != HedgeKind::BlackScholesFixed || !run.hedging_options.empty())
                    {
                        for (Index k = 0; k <= gridOf(run); k += drawsOf(run))
                        {
                            read_[k] = 1;
                            needs_[k].add(run.hedge);
                        }
                    }
                }
                std::vector<Real> maturities;
                for (Index j = 0; j < read_.size(); ++j)
                {
                    for (Index id = 0; read_[j] != 0 && id < options_.size(); ++id)
                    {
                        maturities.push_back(left(id, j));
                    }
                }
                const JumpParameters &jumps = config_.world.jumps;
                const bool withJumps = trueModel && jumps.intensity > 0.0;
                prices_.reset(new WorldPrices{SharedSmile(config_.world, maturities),
                                              withJumps ? std::make_unique<SharedSmile>(config_.world, maturities, jumps.deviation * jumps.deviation) : nullptr});
                markets_.reserve(options_.size());
                for (const HedgedOption &option : options_)
                {
                    markets_.emplace_back(config_.world, option, *prices_);
                }
            }

            SharedMarket(const SharedMarket &) = delete;
            SharedMarket &operator=(const SharedMarket &) = delete;

            Index optionId(const HedgedOption &option) const
            {
                return static_cast<Index>(std::find_if(options_.begin(), options_.end(), [&](const HedgedOption &other)
                                                       { return sameOption(option, other); }) -
                                          options_.begin());
            }
            const Market &market(Index id) const { return markets_[id]; }
            Index options() const { return options_.size(); }
            Index steps() const { return read_.size(); }

            Needs needs(Index j) const { return needs_[j]; }

            // Years to maturity on step j of a path.
            Real left(Index id, Index j) const { return timeToMaturity(options_[id], j, drawn_); }

            // Draws every path once for each seed to count where the prices are
            // wanted, then builds the tables. It costs a few percent of the run.
            void tabulate(std::span<const std::uint64_t> seeds, const RunControl &control)
            {
                if (!pricedBySeries(config_.world) || std::find(read_.begin(), read_.end(), 1) == read_.end())
                {
                    return;
                }
                RunControl quiet;
                quiet.cancel = control.cancel;
                const bool keep = config_.paths * seeds.size() * read_.size() <= kKeptSteps;
                seeds_.assign(seeds.begin(), seeds.end());
                kept_.resize(keep ? config_.paths * seeds.size() : 0);
                parallel_for(config_.paths * seeds.size(), config_.threads, quiet, [&](Index job)
                             {
                                 Path path(config_, seeds[job / config_.paths], job % config_.paths);
                                 for (Index j = 0; j < read_.size(); ++j)
                                 {
                                     for (Index id = 0; read_[j] != 0 && id < markets_.size(); ++id)
                                     {
                                         if (left(id, j) > kSameExpiry * options_[id].maturity)
                                         {
                                             markets_[id].expect(path.spot[j], path.variance[j], left(id, j), needs_[j]);
                                         }
                                     }
                                 }
                                 if (keep)
                                 {
                                     kept_[job] = std::make_unique<const Path>(std::move(path));
                                 } });
                prices_->smile.tabulate(config_.threads, quiet);
                if (prices_->jumped != nullptr)
                {
                    prices_->jumped->tabulate(config_.threads, quiet);
                }
            }

            // The path if it was kept, null otherwise: it is then drawn again.
            const Path *kept(std::uint64_t seed, Index path) const
            {
                const auto at = std::find(seeds_.begin(), seeds_.end(), seed);
                return kept_.empty() || at == seeds_.end() ? nullptr : kept_[static_cast<Index>(at - seeds_.begin()) * config_.paths + path].get();
            }

          private:
            Index idOf(const HedgedOption &option)
            {
                const Index id = optionId(option);
                if (id == options_.size())
                {
                    options_.push_back(option);
                }
                return id;
            }

            HedgingConfig config_;
            Real drawn_;
            std::vector<HedgedOption> options_;
            std::vector<std::uint64_t> seeds_;
            std::vector<std::unique_ptr<const Path>> kept_;
            std::vector<char> read_;   // by step: whether a run reads the market there
            std::vector<Needs> needs_; // by step: of the runs that do
            std::unique_ptr<WorldPrices> prices_;
            std::vector<Market> markets_;
        };

        // What the market shows along one path, each date read once whatever the
        // number of runs. Not for several threads.
        class ObservedPath
        {
          public:
            ObservedPath(const SharedMarket &shared, const HedgingConfig &config, std::uint64_t seed, Index path)
                : shared_(shared), drawn_(shared.kept(seed, path) == nullptr ? std::make_unique<const Path>(config, seed, path) : nullptr), path_(drawn_ ? *drawn_ : *shared.kept(seed, path)), states_(shared.options() * shared.steps()), known_(states_.size(), 0) {}

            Real spot(Index j) const { return path_.spot[j]; }
            Real variance(Index j) const { return path_.variance[j]; }

            const MarketState &state(Index id, Index j)
            {
                const Index at = id * shared_.steps() + j;
                if (known_[at] == 0)
                {
                    states_[at] = shared_.market(id).observe(path_.spot[j], path_.variance[j], shared_.left(id, j), shared_.needs(j));
                    known_[at] = 1;
                }
                return states_[at];
            }

          private:
            const SharedMarket &shared_;
            std::unique_ptr<const Path> drawn_;
            const Path &path_;
            std::vector<MarketState> states_;
            std::vector<char> known_;
        };

        // `intervals`, if given, receives each interval of the path.
        PathResult followPath(const HedgingConfig &config, const SharedMarket &shared, ObservedPath &observed, std::vector<Interval> *intervals = nullptr)
        {
            const SimulatedWorld &world = config.world;
            const HedgedOption &option = config.option;
            const Index optionId = shared.optionId(option);
            const bool fixed = config.hedge == HedgeKind::BlackScholesFixed;

            const Index steps = config.rebalances;
            const Real dt = option.maturity / static_cast<Real>(steps);
            const Index draws = drawsOf(config);
            const Real growth = std::exp(world.rate * dt);
            const Real carry = std::expm1(world.dividend_yield * dt);

            Real spot = world.spot;
            Real variance = world.kind == WorldKind::Heston ? world.heston.v0 : world.volatility * world.volatility;

            // The option, the hedging options and the quantities of them sold
            // against it, and the shares sold.
            const Index hedges = config.hedging_options.size();
            std::vector<Index> hedgingIds;
            for (const HedgedOption &hedging : config.hedging_options)
            {
                hedgingIds.push_back(shared.optionId(hedging));
            }
            OptionView view;
            std::vector<OptionView> hedging(hedges);
            std::vector<Real> sold(hedges, 0.0);
            Real hedge = 0.0;

            PathResult out;
            // A hedging option that expires with the hedged one is worth its
            // payoff at the last date.
            const auto settles = [&](Index i, Index k)
            { return k == steps && config.hedging_options[i].maturity <= option.maturity * (1.0 + kSameExpiry); };
            const auto readHedging = [&](Index k)
            {
                for (Index i = 0; i < hedges; ++i)
                {
                    const HedgedOption &o = config.hedging_options[i];
                    if (settles(i, k))
                    {
                        hedging[i].price = std::max(o.is_call ? spot - o.strike : o.strike - spot, 0.0);
                        continue;
                    }
                    const Index id = hedgingIds[i];
                    hedging[i] = readOption(config, shared.market(id), &observed.state(id, k * draws), o, false, spot, variance, shared.left(id, k * draws), hedging[i].volatility);
                }
            };
            // Reads the market on date k: marks the option, and sets the
            // quantities to hold until the next date.
            const auto calibrate = [&](Index k)
            {
                view = readOption(config, shared.market(optionId), fixed ? nullptr : &observed.state(optionId, k * draws), option, fixed, spot, variance,
                                  shared.left(optionId, k * draws), view.volatility, "the option");
                out.uncalibrated += view.calibrated ? 0 : 1;
                if (std::isfinite(view.repricing))
                {
                    out.repricingSquares += view.repricing * view.repricing;
                    out.largestRepricing = std::max(out.largestRepricing, std::abs(view.repricing));
                    ++out.repriced;
                }
                hedge = view.delta;
                if (hedges == 0)
                {
                    return;
                }
                readHedging(k);
                const Ratios ratios = hedgeRatios(config.neutralize, view, hedging, config.max_option_position, sold);
                if (k == 0 && ratios == Ratios::Singular)
                {
                    throw Error(std::string("the hedging options cannot neutralise ") + neutralName(config.neutralize) +
                                " at inception: " + (hedges == 2 ? "their gammas and vegas are collinear (two options of one maturity are, at one volatility)" : "the hedging option has none"));
                }
                if (k == 0 && ratios == Ratios::TooLarge)
                {
                    throw Error(std::string("neutralising ") + neutralName(config.neutralize) + " at inception needs more than 'max_option_position' = " +
                                std::to_string(config.max_option_position) + " of a hedging option per option hedged");
                }
                Real netGamma = view.gamma;
                Real netVega = view.vega;
                for (Index i = 0; i < hedges; ++i)
                {
                    // The delta of the whole book, whether the quantities are
                    // new or kept.
                    hedge -= sold[i] * hedging[i].delta;
                    netGamma -= sold[i] * hedging[i].gamma;
                    netVega -= sold[i] * hedging[i].vega;
                    out.largestQuantity = std::max(out.largestQuantity, std::abs(sold[i]));
                }
                // On the dates when the quantities are kept as well: that is
                // where the book is not neutral.
                out.largestNetGamma = std::max(out.largestNetGamma, std::abs(netGamma));
                out.largestNetVega = std::max(out.largestNetVega, std::abs(netVega));
                out.singular += ratios == Ratios::Singular ? 1 : 0;
                out.limited += ratios == Ratios::TooLarge ? 1 : 0;
            };

            calibrate(0);
            const Real premium = view.price;
            const Real firstCost = config.cost_rate * std::abs(hedge) * spot;
            Real cash = -premium + hedge * spot - firstCost;
            out.shareCosts += firstCost;
            Real paid = firstCost; // on the current date
            // Sells `quantity` of hedging option i at the world's price, or buys
            // if it is negative.
            const auto sell = [&](Index i, Real quantity, bool costs)
            {
                const Real cost = costs ? config.option_cost_rate * std::abs(quantity) * hedging[i].price : 0.0;
                cash += quantity * hedging[i].price - cost;
                out.optionCosts += cost;
                paid += cost;
            };
            for (Index i = 0; i < hedges; ++i)
            {
                sell(i, sold[i], true);
                out.initialQuantities.push_back(-sold[i]);
                out.initialPrices.push_back(hedging[i].price);
            }
            // Option - hedge + cash: zero at inception, but for the cost of the first trades.
            Real value = view.price - hedge * spot + cash;
            for (Index i = 0; i < hedges; ++i)
            {
                value -= sold[i] * hedging[i].price;
            }
            Real previousError = 0.0;
            out.costs = paid;
            // The path is that of the buyer. The seller holds the opposite and
            // pays the same costs: with G the gains and C the costs, -G - C is
            // minus the buyer's G - C, less twice C.
            const bool seller = config.side == HedgingSide::Seller;

            std::vector<OptionView> hedgingBefore;
            std::vector<Real> soldBefore;
            for (Index k = 1; k <= steps; ++k)
            {
                const Real ttmBefore = shared.left(optionId, (k - 1) * draws);
                const Real spotBefore = spot;
                const Real varianceBefore = variance;
                const OptionView before = view;
                const Real hedgeBefore = hedge;
                hedgingBefore = hedging;
                soldBefore = sold;

                // Section 11.1, for a hedge at a fixed volatility: realised
                // variance against the hedging one, weighted by dollar gamma.
                if (fixed)
                {
                    const Real realised = world.kind == WorldKind::Heston ? std::max(varianceBefore, 0.0) : world.volatility * world.volatility;
                    out.gammaIntegral += std::exp(world.rate * (ttmBefore - dt)) * 0.5 * before.greeks.gamma * spotBefore * spotBefore *
                                         (realised - config.hedge_volatility * config.hedge_volatility) * dt;
                    if (world.jumps.intensity > 0.0)
                    {
                        out.gammaIntegral += std::exp(world.rate * (ttmBefore - dt)) * jumpGain(world, option, before.greeks, spotBefore, ttmBefore, config.hedge_volatility) * dt;
                    }
                }

                paid = 0.0;
                spot = observed.spot(k * draws);
                variance = observed.variance(k * draws);
                // Financing of the cash, and the dividends owed on the shares sold.
                cash = cash * growth - hedgeBefore * spot * carry;
                if (k < steps)
                {
                    calibrate(k);
                    const Real traded = hedge - hedgeBefore;
                    const Real cost = config.cost_rate * std::abs(traded) * spot;
                    cash += traded * spot - cost;
                    out.shareCosts += cost;
                    paid += cost;
                    for (Index i = 0; i < hedges; ++i)
                    {
                        sell(i, sold[i] - soldBefore[i], true);
                    }
                }
                else
                {
                    view.price = std::max(option.is_call ? spot - option.strike : option.strike - spot, 0.0);
                    const Real cost = config.cost_rate * std::abs(hedgeBefore) * spot;
                    cash -= cost;
                    out.shareCosts += cost;
                    paid += cost;
                    hedge = 0.0;
                    cash -= hedgeBefore * spot; // the shares sold are bought back
                    readHedging(k);
                    for (Index i = 0; i < hedges; ++i)
                    {
                        // Closed at the world's price, or settled in cash at no cost.
                        sell(i, -soldBefore[i], !settles(i, k));
                        sold[i] = 0.0;
                    }
                }

                // Section 11.7: the change of the option's value, explained by
                // the greeks of the previous date.
                const Real move = spot - spotBefore;
                out.option.add(view.price - before.price, before.greeks.delta * move, 0.5 * before.greeks.gamma * move * move, before.greeks.theta * dt,
                               k < steps ? before.greeks.vega * (view.volatility - before.volatility) : 0.0);
                // The same for the hedging options held, all positions together.
                if (hedges > 0)
                {
                    Real change = 0.0;
                    Real deltaTerm = 0.0;
                    Real gammaTerm = 0.0;
                    Real thetaTerm = 0.0;
                    Real vegaTerm = 0.0;
                    for (Index i = 0; i < hedges; ++i)
                    {
                        const Real held = -soldBefore[i];
                        const OptionView &previous = hedgingBefore[i];
                        change += held * (hedging[i].price - previous.price);
                        deltaTerm += held * previous.greeks.delta * move;
                        gammaTerm += held * 0.5 * previous.greeks.gamma * move * move;
                        thetaTerm += held * previous.greeks.theta * dt;
                        vegaTerm += held * previous.greeks.vega * (hedging[i].volatility - previous.volatility);
                    }
                    out.hedging.add(change, deltaTerm, gammaTerm, thetaTerm, vegaTerm);
                }

                // Hedging error of the interval: growth of the hedged position
                // beyond the risk-free rate.
                Real newValue = view.price - hedge * spot + cash;
                for (Index i = 0; i < hedges; ++i)
                {
                    newValue -= sold[i] * hedging[i].price;
                }
                const Real gain = newValue - value * growth;
                const Real error = seller ? -gain - 2.0 * paid : gain;
                out.costs = out.costs * growth + paid;
                out.errorSquares += error * error;
                out.errorProducts += k > 1 ? error * previousError : 0.0;
                previousError = error;
                if (intervals != nullptr)
                {
                    intervals->push_back({option.strike / (spotBefore * std::exp((world.rate - world.dividend_yield) * ttmBefore)), ttmBefore, before.price,
                                          before.greeks.gamma * spotBefore * spotBefore * before.volatility * before.volatility * dt / std::numbers::sqrt2, error});
                }
                value = newValue;
            }
            out.pnl = value;
            if (seller)
            {
                out.pnl = -value - 2.0 * out.costs;
                out.gammaIntegral = -out.gammaIntegral;
                out.hedging.reverse();
                for (Real &quantity : out.initialQuantities)
                {
                    quantity = -quantity;
                }
            }
            return out;
        }

        Estimate meanEstimate(const std::vector<Real> &values, Real confidence, const std::string &convention)
        {
            const Real n = static_cast<Real>(values.size());
            const Real z = normal_quantile(0.5 + 0.5 * confidence);
            Estimate out;
            out.value = mean(values);
            out.standard_error = standard_deviation(values) / std::sqrt(n);
            out.lower = out.value - z * out.standard_error;
            out.upper = out.value + z * out.standard_error;
            out.confidence = confidence;
            out.method = "mean over the simulated paths, Monte-Carlo standard error, normal interval";
            out.convention = convention;
            return out;
        }

        // The means over the paths of the five terms of section 11.7.
        PnlExplanation explain(const std::vector<PathResult> &paths, Explained PathResult::*part, const HedgingConfig &config, const std::string &change)
        {
            const Index count = paths.size();
            std::vector<Real> delta(count);
            std::vector<Real> gamma(count);
            std::vector<Real> theta(count);
            std::vector<Real> vega(count);
            std::vector<Real> unexplained(count);
            Real unexplainedSquares = 0.0;
            Real changeSquares = 0.0;
            for (Index p = 0; p < count; ++p)
            {
                const Explained &terms = paths[p].*part;
                delta[p] = terms.delta;
                gamma[p] = terms.gamma;
                theta[p] = terms.theta;
                vega[p] = terms.vega;
                unexplained[p] = terms.unexplained;
                unexplainedSquares += terms.unexplainedSquares;
                changeSquares += terms.changeSquares;
            }
            const std::string explained = ", summed over the life of the option, in currency";
            PnlExplanation out;
            out.delta = meanEstimate(delta, config.confidence, "delta x change of the spot" + explained);
            out.gamma = meanEstimate(gamma, config.confidence, "(1/2) gamma x squared change of the spot" + explained);
            out.theta = meanEstimate(theta, config.confidence, "theta x time elapsed" + explained);
            out.vega = meanEstimate(vega, config.confidence, "vega x change of the marking volatility" + explained);
            out.unexplained = meanEstimate(unexplained, config.confidence, change + " not explained by the four terms" + explained);
            const Real intervals = static_cast<Real>(count) * static_cast<Real>(config.rebalances);
            out.unexplained_step_deviation = std::sqrt(unexplainedSquares / intervals);
            out.option_step_deviation = std::sqrt(changeSquares / intervals);
            return out;
        }

        Real quantile(const std::vector<Real> &sorted, Real p)
        {
            const Real position = p * static_cast<Real>(sorted.size() - 1);
            const Index below = static_cast<Index>(std::floor(position));
            const Index above = std::min(below + 1, sorted.size() - 1);
            return sorted[below] + (position - static_cast<Real>(below)) * (sorted[above] - sorted[below]);
        }

        // The margins on the sorted P&L at maturity. `discount`: to inception.
        HedgingMargins marginsOf(const std::vector<Real> &sorted, const Estimate &mean, Real discount, Real tail, Real confidence, bool seller)
        {
            const Real n = static_cast<Real>(sorted.size());
            const Real z = normal_quantile(0.5 + 0.5 * confidence);
            const std::string what = std::string("in currency at inception, for one option, to ") + (seller ? "add to the price of an option sold" : "take off the price of an option bought") +
                                     " and hedged, placed at the risk-free rate";
            std::ostringstream level;
            level << 100.0 * tail << " %";

            HedgingMargins out;
            out.break_even = mean;
            out.break_even.value = -discount * mean.value;
            out.break_even.standard_error = discount * mean.standard_error;
            out.break_even.lower = -discount * mean.upper;
            out.break_even.upper = -discount * mean.lower;
            out.break_even.convention = "margin that brings the mean P&L to zero, " + what;

            // Ranks of the order statistics that bracket the quantile: the
            // number of paths below it is binomial, normal for many paths
            // (David and Nagaraja, "Order Statistics", 3rd ed., 2003, section 7.1).
            const Real spread = z * std::sqrt(n * tail * (1.0 - tail));
            const auto at = [&](Real rank)
            { return sorted[static_cast<Index>(std::clamp(rank, 1.0, n)) - 1]; };
            Estimate &quantileMargin = out.loss_probability;
            const Real threshold = quantile(sorted, tail);
            quantileMargin.value = -discount * threshold;
            quantileMargin.lower = -discount * at(std::ceil(n * tail + spread) + 1.0);
            quantileMargin.upper = -discount * at(std::floor(n * tail - spread));
            quantileMargin.standard_error = (quantileMargin.upper - quantileMargin.lower) / (2.0 * z);
            quantileMargin.confidence = confidence;
            quantileMargin.method = "quantile of the simulated P&L, interval of the order statistics";
            quantileMargin.convention = "margin that leaves a loss on " + level.str() + " of the paths, " + what;

            const Index worst = std::max<Index>(1, static_cast<Index>(std::ceil(n * tail)));
            const std::vector<Real> losses(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(worst));
            const Real average = quantBacktest::mean(losses);
            const Real deviation = worst > 1 ? standard_deviation(losses) : 0.0;
            // Variance of a tail mean whose threshold is estimated too: Manistre
            // and Hancock, "Variance of the CTE Estimator", North American
            // Actuarial Journal 9(2), 2005.
            const Real error = std::sqrt((deviation * deviation + (1.0 - tail) * (threshold - average) * (threshold - average)) / static_cast<Real>(worst));
            Estimate &shortfall = out.expected_shortfall;
            shortfall.value = -discount * average;
            shortfall.standard_error = discount * error;
            shortfall.lower = shortfall.value - z * shortfall.standard_error;
            shortfall.upper = shortfall.value + z * shortfall.standard_error;
            shortfall.confidence = confidence;
            shortfall.method = "mean of the worst simulated P&L, asymptotic standard error, normal interval";
            shortfall.convention = "margin that brings the mean of the worst " + level.str() + " of the paths to zero, " + what;
            return out;
        }

        const char *hedgeName(HedgeKind hedge)
        {
            switch (hedge)
            {
                case HedgeKind::BlackScholesFixed:
                    return "Black-Scholes delta at a fixed volatility, the option bought and marked at that volatility";
                case HedgeKind::BlackScholesImplied:
                    return "Black-Scholes delta at the implied volatility of each date";
                case HedgeKind::SkewAdjusted:
                    return "Black-Scholes delta plus vega times the slope of the smile in strike (local-volatility rule of thumb)";
                case HedgeKind::LocalVolatility:
                    return "delta of Dupire's local volatility, recalibrated on each date on the whole smile of the world and frozen for the derivative in the spot";
                case HedgeKind::MinimumVariance:
                    return "minimum-variance delta of Hull and White (2017) with the given coefficients";
                case HedgeKind::TrueModel:
                    return "minimum-variance delta of the model the world follows";
            }
            return "";
        }

        std::string worldName(const SimulatedWorld &world)
        {
            const std::string diffusion = world.kind == WorldKind::Heston ? "Heston" : "Black-Scholes";
            return diffusion + " world" + (world.jumps.intensity > 0.0 ? " with log-normal jumps, priced without a premium" : "");
        }

        // Runs fn, turning an error of the pricing library into ours.
        template <typename Function>
        auto guarded(Function &&fn)
        {
            try
            {
                return fn();
            }
            catch (const Error &)
            {
                throw;
            }
            catch (const qm::PricingError &error)
            {
                throw Error(std::string("the pricing library refused the inputs: ") + error.what());
            }
        }

        // The figures of one run, from its paths.
        HedgingResult resultOf(const HedgingConfig &config, const SharedMarket &shared, const std::vector<PathResult> &paths)
        {
            HedgingResult out;
            out.pnl.resize(config.paths);
            std::vector<Real> integral(config.paths);
            std::vector<Real> costs(config.paths);
            Real errorProducts = 0.0;
            Real errorSquares = 0.0;
            for (Index p = 0; p < config.paths; ++p)
            {
                const PathResult &path = paths[p];
                out.pnl[p] = path.pnl;
                integral[p] = path.gammaIntegral;
                costs[p] = path.costs;
                errorProducts += path.errorProducts;
                errorSquares += path.errorSquares;
                out.uncalibrated_steps += path.uncalibrated;
            }

            // Inception: the premium and the noise floor.
            const SimulatedWorld &world = config.world;
            const Index id = shared.optionId(config.option);
            const Real variance0 = world.kind == WorldKind::Heston ? world.heston.v0 : world.volatility * world.volatility;
            const Real volatility0 = config.hedge == HedgeKind::BlackScholesFixed
                                         ? config.hedge_volatility
                                         : guarded([&]
                                                   { return shared.market(id).observe(world.spot, variance0, config.option.maturity, Needs{}).implied; });
            const BlackScholesValue inception = guarded([&]
                                                        { return black_scholes(world, config.option, world.spot, config.option.maturity, volatility0); });
            out.premium = config.hedge == HedgeKind::BlackScholesFixed
                              ? inception.price
                              : guarded([&]
                                        { return shared.market(id).observe(world.spot, variance0, config.option.maturity, Needs{}).price; });
            out.discretisation_noise = std::sqrt(std::numbers::pi / 4.0) * inception.vega * volatility0 / std::sqrt(static_cast<Real>(config.rebalances));

            out.inception_volatility = volatility0;
            out.inception_vega = inception.vega;

            const bool withOptions = !config.hedging_options.empty();
            const bool seller = config.side == HedgingSide::Seller;
            const std::string unit = std::string("in currency, at maturity, for one option ") + (seller ? "sold" : "bought") + " and delta-hedged" +
                                     (withOptions ? std::string(", ") + neutralName(config.neutralize) + " neutralised with options" : "");
            out.mean = meanEstimate(out.pnl, config.confidence, "mean of the P&L " + unit);
            out.costs = meanEstimate(costs, config.confidence, "costs of all the trades, carried to maturity at the risk-free rate, " + unit);

            const Real n = static_cast<Real>(config.paths);
            const Real deviation = standard_deviation(out.pnl);
            out.skewness = skewness(out.pnl);
            out.kurtosis = kurtosis(out.pnl);
            const Real z = normal_quantile(0.5 + 0.5 * config.confidence);
            out.standard_deviation.value = deviation;
            // Asymptotic standard error of a standard deviation: s sqrt((kurtosis - 1) / (4 n)).
            out.standard_deviation.standard_error = std::isfinite(out.kurtosis) ? deviation * std::sqrt(std::max(out.kurtosis - 1.0, 0.0) / (4.0 * n)) : 0.0;
            out.standard_deviation.lower = deviation - z * out.standard_deviation.standard_error;
            out.standard_deviation.upper = deviation + z * out.standard_deviation.standard_error;
            out.standard_deviation.confidence = config.confidence;
            out.standard_deviation.method = "standard deviation over the simulated paths, asymptotic standard error with the sample kurtosis, normal interval";
            out.standard_deviation.convention = "standard deviation of the P&L " + unit;

            std::vector<Real> sorted = out.pnl;
            std::sort(sorted.begin(), sorted.end());
            out.quantile_01 = quantile(sorted, 0.01);
            out.quantile_05 = quantile(sorted, 0.05);
            out.quantile_95 = quantile(sorted, 0.95);
            out.quantile_99 = quantile(sorted, 0.99);
            out.margins = marginsOf(sorted, out.mean, std::exp(-world.rate * config.option.maturity), config.loss_probability, config.confidence, seller);
            out.step_error_autocorrelation = errorSquares > 0.0 ? errorProducts / errorSquares : 0.0;

            if (config.hedge == HedgeKind::BlackScholesFixed)
            {
                out.gamma_integral = meanEstimate(integral, config.confidence,
                                                  std::string(seller ? "minus the " : "") + "mean of the sum of e^{r(T-t)} (1/2) gamma S^2 (realised variance - hedging variance) dt " +
                                                      (world.jumps.intensity > 0.0 ? "plus the expected gain on the jumps, " : "") + unit);
            }
            if (config.hedge == HedgeKind::LocalVolatility)
            {
                Real squares = 0.0;
                Real largest = 0.0;
                Index repriced = 0;
                for (const PathResult &path : paths)
                {
                    squares += path.repricingSquares;
                    largest = std::max(largest, path.largestRepricing);
                    repriced += path.repriced;
                }
                out.repricing_error = std::sqrt(squares / static_cast<Real>(repriced));
                out.largest_repricing_error = largest;
            }

            out.explanation = explain(paths, &PathResult::option, config, "change of the option's value");
            if (withOptions)
            {
                OptionHedge hedge;
                // The state at inception is the same on every path.
                hedge.initial_quantities = paths.front().initialQuantities;
                hedge.initial_prices = paths.front().initialPrices;
                std::vector<Real> shareCosts(config.paths);
                std::vector<Real> optionCosts(config.paths);
                for (Index p = 0; p < config.paths; ++p)
                {
                    const PathResult &path = paths[p];
                    hedge.largest_quantity = std::max(hedge.largest_quantity, path.largestQuantity);
                    hedge.largest_net_gamma = std::max(hedge.largest_net_gamma, path.largestNetGamma);
                    hedge.largest_net_vega = std::max(hedge.largest_net_vega, path.largestNetVega);
                    hedge.singular_steps += path.singular;
                    hedge.limited_steps += path.limited;
                    shareCosts[p] = path.shareCosts;
                    optionCosts[p] = path.optionCosts;
                }
                hedge.kept_fraction = static_cast<Real>(hedge.singular_steps + hedge.limited_steps) / (n * static_cast<Real>(config.rebalances));
                hedge.largest_net_gamma = config.neutralize == NeutralGreeks::Vega ? kNaN : hedge.largest_net_gamma;
                hedge.largest_net_vega = config.neutralize == NeutralGreeks::Gamma ? kNaN : hedge.largest_net_vega;
                const std::string paid = ", summed over the life of the option at the dates they are paid, in currency";
                hedge.share_costs = meanEstimate(shareCosts, config.confidence, "costs of the trades in the underlying" + paid);
                hedge.option_costs = meanEstimate(optionCosts, config.confidence, "costs of the trades in the hedging options" + paid);
                hedge.explanation = explain(paths, &PathResult::hedging, config, "change of value of the hedging options held");
                hedge.step_error_deviation = std::sqrt(errorSquares / (n * static_cast<Real>(config.rebalances)));
                out.option_hedge = std::move(hedge);
            }

            out.convention = "simulated " + worldName(world) + "; hedge: " + hedgeName(config.hedge) +
                             "; " + std::to_string(config.rebalances) + " equally spaced rebalancings; the option is priced by the quantModeling library";
            if (withOptions)
            {
                std::ostringstream text;
                text << "; at each rebalancing where it can be, " << neutralName(config.neutralize) << " of the book is brought to zero with";
                for (const HedgedOption &hedging : config.hedging_options)
                {
                    text << (&hedging == &config.hedging_options.front() ? " the " : " and the ") << (hedging.is_call ? "call" : "put") << " of strike " << hedging.strike
                         << " and maturity " << hedging.maturity << " years";
                }
                text << ", at the Greeks of the hedge above, then the delta with the underlying; when that takes more than " << config.max_option_position
                     << " of a hedging option per option hedged, or has no solution, the quantities of the day before are kept, " << neutralName(config.neutralize)
                     << " is left open and only the delta is brought to zero (kept_fraction of the dates); the hedging options trade at the price of the simulated world, at a cost of "
                     << config.option_cost_rate << " of that price, and are held to the maturity of the hedged option";
                out.convention += text.str();
            }
            return out;
        }

        // The estimation of the minimum-variance delta by `observed`, whose hedge
        // is BlackScholesImplied.
        MinimumVarianceCoefficients fitOn(const HedgingConfig &observed, const SharedMarket &shared, const RunControl &control)
        {
            // Normal equations of the regression, one accumulator per path.
            struct Sums
            {
                Real xx[3][3] = {};
                Real xy[3] = {};
            };
            std::vector<Sums> sums(observed.paths);
            const HedgedOption &option = observed.option;
            const Index id = shared.optionId(option);
            const Index draws = drawsOf(observed);
            guarded([&]
                    {
                    parallel_for(observed.paths, observed.threads, control, [&](Index path)
                                 {
                        ObservedPath market(shared, observed, observed.seed, path);
                        // The last interval ends on the payoff, where the smile
                        // has collapsed: it is left out.
                        for (Index k = 0; k + 1 < observed.rebalances; ++k)
                        {
                            const Real ttm = shared.left(id, k * draws);
                            const MarketState before = market.state(id, k * draws);
                            const MarketState after = market.state(id, (k + 1) * draws);
                            if (!(before.implied > 0.0) || !std::isfinite(after.price))
                            {
                                continue;
                            }
                            const BlackScholesValue &value = before.atImplied;
                            const Real spotBefore = market.spot(k * draws);
                            const Real move = market.spot((k + 1) * draws) - spotBefore;
                            const Real scale = value.vega / (spotBefore * std::sqrt(ttm)) * move;
                            const Real x[3] = {scale, scale * value.delta, scale * value.delta * value.delta};
                            const Real y = (after.price - before.price) - value.delta * move;
                            for (int i = 0; i < 3; ++i)
                            {
                                sums[path].xy[i] += x[i] * y;
                                for (int j = 0; j < 3; ++j)
                                {
                                    sums[path].xx[i][j] += x[i] * x[j];
                                }
                            }
                        } });
                    return 0; });

            Real a[3][4] = {};
            for (const Sums &s : sums)
            {
                for (int i = 0; i < 3; ++i)
                {
                    a[i][3] += s.xy[i];
                    for (int j = 0; j < 3; ++j)
                    {
                        a[i][j] += s.xx[i][j];
                    }
                }
            }
            // Gauss elimination with partial pivoting on the 3 x 3 system.
            for (int col = 0; col < 3; ++col)
            {
                int pivot = col;
                for (int row = col + 1; row < 3; ++row)
                {
                    pivot = std::abs(a[row][col]) > std::abs(a[pivot][col]) ? row : pivot;
                }
                std::swap(a[col], a[pivot]);
                if (!(std::abs(a[col][col]) > 0.0))
                {
                    throw Error("the minimum-variance delta cannot be estimated: the simulated deltas do not vary enough");
                }
                for (int row = col + 1; row < 3; ++row)
                {
                    const Real factor = a[row][col] / a[col][col];
                    for (int j = col; j < 4; ++j)
                    {
                        a[row][j] -= factor * a[col][j];
                    }
                }
            }
            Real solution[3] = {};
            for (int row = 2; row >= 0; --row)
            {
                Real value = a[row][3];
                for (int j = row + 1; j < 3; ++j)
                {
                    value -= a[row][j] * solution[j];
                }
                solution[row] = value / a[row][row];
            }
            if (!std::isfinite(solution[0]) || !std::isfinite(solution[1]) || !std::isfinite(solution[2]))
            {
                throw Error("the minimum-variance delta cannot be estimated: the regression has no finite solution");
            }
            return {solution[0], solution[1], solution[2], option.is_call};
        }

        // The run that reads what the estimation needs.
        HedgingConfig observedBy(const HedgingConfig &config)
        {
            HedgingConfig observed = config;
            observed.hedge = HedgeKind::BlackScholesImplied;
            observed.cost_rate = 0.0;
            observed.confidence = 0.95;
            observed.hedging_options.clear();
            observed.neutralize = NeutralGreeks::None;
            observed.max_option_position = 0.0;
            observed.option_cost_rate = 0.0;
            observed.shortest_quoted_maturity = 0.0;
            validate(observed);
            return observed;
        }

        // The part of the progress of a call that one of its stages reports.
        RunControl stageOf(const RunControl &control, double from, double to)
        {
            RunControl out;
            out.cancel = control.cancel;
            if (control.progress)
            {
                out.progress = [&control, from, to](double fraction)
                { control.report(from + fraction * (to - from)); };
            }
            return out;
        }

    } // namespace

    HedgingResult run_hedging_backtest(const HedgingConfig &config, const RunControl &control)
    {
        return std::move(run_hedging_batch({.runs = {config}, .fit = std::nullopt}, control).results.front());
    }

    HedgingBatchResult run_hedging_batch(const HedgingBatch &batch, const RunControl &control)
    {
        if (batch.runs.empty())
        {
            throw Error("a batch of hedging backtests needs at least one run");
        }
        std::vector<HedgingConfig> runs = batch.runs;
        const HedgingConfig &first = runs.front();
        const auto sameJumps = [](const JumpParameters &a, const JumpParameters &b)
        { return a.intensity == b.intensity && a.mean == b.mean && a.deviation == b.deviation; };
        const auto sameWorld = [&](const SimulatedWorld &a, const SimulatedWorld &b)
        {
            const HestonParameters &h = a.heston;
            const HestonParameters &g = b.heston;
            return a.kind == b.kind && a.spot == b.spot && a.rate == b.rate && a.dividend_yield == b.dividend_yield && a.volatility == b.volatility &&
                   h.v0 == g.v0 && h.kappa == g.kappa && h.theta == g.theta && h.xi == g.xi && h.rho == g.rho && a.substeps == b.substeps && sameJumps(a.jumps, b.jumps);
        };
        for (HedgingConfig &run : runs)
        {
            if (batch.fit && run.hedge == HedgeKind::MinimumVariance)
            {
                // Estimated below: here, for validate() only.
                run.coefficients = {0.0, 0.0, 0.0, run.option.is_call};
            }
            validate(run);
            if (!sameWorld(run.world, first.world) || !sameOption(run.option, first.option) || run.seed != first.seed || run.paths != first.paths ||
                run.threads != first.threads || gridOf(run) != gridOf(first))
            {
                throw Error("the runs of a batch share the world, the hedged option, the seed, the paths, the threads and the dates the paths are drawn on "
                            "('path_steps', or 'rebalances' without it)");
            }
        }

        std::vector<HedgingConfig> read = runs;
        std::vector<std::uint64_t> seeds{first.seed};
        if (batch.fit)
        {
            HedgingConfig fit = observedBy(first);
            fit.seed = batch.fit->seed;
            fit.path_steps = gridOf(first);
            fit.rebalances = batch.fit->rebalances;
            validate(fit);
            if (fit.seed == first.seed)
            {
                throw Error("the minimum-variance delta must be estimated on another seed than the one it is measured on");
            }
            read.push_back(fit);
            seeds.push_back(fit.seed);
        }
        return guarded([&]
                       {
                           SharedMarket shared(read);
                           shared.tabulate(seeds, control);
                           HedgingBatchResult out;
                           const double fitted = batch.fit ? 1.0 / static_cast<double>(1 + runs.size()) : 0.0;
                           if (batch.fit)
                           {
                               out.coefficients = fitOn(read.back(), shared, stageOf(control, 0.0, fitted));
                               for (HedgingConfig &run : runs)
                               {
                                   if (run.hedge == HedgeKind::MinimumVariance)
                                   {
                                       run.coefficients = *out.coefficients;
                                   }
                               }
                           }
                           std::vector<std::vector<PathResult>> paths(runs.size(), std::vector<PathResult>(first.paths));
                           parallel_for(first.paths, first.threads, stageOf(control, fitted, 1.0), [&](Index path)
                                        {
                                            ObservedPath observed(shared, first, first.seed, path);
                                            for (Index i = 0; i < runs.size(); ++i)
                                            {
                                                paths[i][path] = followPath(runs[i], shared, observed);
                                            } });
                           for (Index i = 0; i < runs.size(); ++i)
                           {
                               out.results.push_back(resultOf(runs[i], shared, paths[i]));
                           }
                           return out; });
    }

    HedgingBuckets run_hedging_buckets(const HedgingBucketsConfig &config, const RunControl &control)
    {
        const HedgingConfig &base = config.base;
        if (config.options.empty())
        {
            throw Error("the table by bucket needs at least one option");
        }
        if (!base.hedging_options.empty() || base.neutralize != NeutralGreeks::None)
        {
            throw Error("the table by bucket hedges with the underlying only: it takes no hedging options");
        }
        if (base.path_steps != 0)
        {
            throw Error("the table by bucket draws its paths on the rebalancing dates: it takes no 'path_steps'");
        }
        if (!(std::isfinite(config.dates_per_year) && config.dates_per_year > 0.0))
        {
            throw Error("'dates_per_year' must be a positive number");
        }
        const auto checkEdges = [](const std::vector<Real> &edges, const char *name)
        {
            bool good = edges.size() >= 2 && edges.front() >= 0.0;
            for (Index i = 0; i < edges.size(); ++i)
            {
                good = good && std::isfinite(edges[i]) && (i == 0 || edges[i] > edges[i - 1]);
            }
            if (!good)
            {
                throw Error(std::string("'") + name + "' needs at least two edges, not negative, finite and strictly increasing");
            }
        };
        checkEdges(config.moneyness_edges, "moneyness_edges");
        checkEdges(config.maturity_edges, "maturity_edges");

        std::vector<HedgingConfig> runs;
        for (const HedgedOption &option : config.options)
        {
            HedgingConfig run = base;
            run.option = option;
            const Real intervals = option.maturity * config.dates_per_year;
            const Real whole = std::round(intervals);
            if (!(whole >= 1.0 && std::abs(intervals - whole) <= 1e-6 * whole))
            {
                throw Error("an option of maturity " + std::to_string(option.maturity) + " does not live a whole number of intervals at " +
                            std::to_string(config.dates_per_year) + " dates per year");
            }
            run.rebalances = static_cast<Index>(whole);
            validate(run);
            runs.push_back(std::move(run));
        }

        std::vector<std::unique_ptr<SharedMarket>> markets;
        guarded([&]
                {
                    for (const HedgingConfig &run : runs)
                    {
                        markets.push_back(std::make_unique<SharedMarket>(std::span(&run, 1)));
                        markets.back()->tabulate(std::span(&run.seed, 1), control);
                    }
                    return 0; });

        std::vector<std::vector<Interval>> lives(runs.size() * base.paths);
        std::vector<Index> uncalibrated(lives.size());
        guarded([&]
                {
                    parallel_for(lives.size(), base.threads, control, [&](Index job)
                                 {
                                     const HedgingConfig &run = runs[job / base.paths];
                                     const SharedMarket &market = *markets[job / base.paths];
                                     ObservedPath observed(market, run, run.seed, job % base.paths);
                                     uncalibrated[job] = followPath(run, market, observed, &lives[job]).uncalibrated; });
                    return 0; });

        const Index columns = config.moneyness_edges.size() - 1;
        const Index rows = config.maturity_edges.size() - 1;
        struct Errors
        {
            std::vector<Real> values;
            std::vector<Index> path;
            Real products = 0.0;
            Real noiseSquares = 0.0;
            Real prices = 0.0;
        };
        std::vector<Errors> cells(rows * columns);
        const Index none = cells.size();
        const auto cellOf = [&](const Interval &interval)
        {
            const std::vector<Real> &m = config.moneyness_edges;
            const std::vector<Real> &t = config.maturity_edges;
            // The time left is a difference of dates: an edge is met to rounding.
            const Real left = interval.left * (1.0 - kSameExpiry);
            const auto column = std::upper_bound(m.begin(), m.end(), interval.moneyness);
            const auto row = std::lower_bound(t.begin(), t.end(), left);
            if (column == m.begin() || column == m.end() || row == t.begin() || row == t.end())
            {
                return none;
            }
            return static_cast<Index>(row - t.begin() - 1) * columns + static_cast<Index>(column - m.begin() - 1);
        };

        HedgingBuckets out;
        // Path by path, so that the errors of one path follow each other.
        for (Index p = 0; p < base.paths; ++p)
        {
            for (Index o = 0; o < runs.size(); ++o)
            {
                const Index job = o * base.paths + p;
                out.uncalibrated_steps += uncalibrated[job];
                Index previous = none;
                Real previousError = 0.0;
                for (const Interval &interval : lives[job])
                {
                    const Index cell = cellOf(interval);
                    if (cell == none)
                    {
                        ++out.outside;
                    }
                    else
                    {
                        Errors &e = cells[cell];
                        e.values.push_back(interval.error);
                        e.path.push_back(p);
                        e.products += previous == cell ? interval.error * previousError : 0.0;
                        e.noiseSquares += interval.noise * interval.noise;
                        e.prices += interval.price;
                    }
                    previous = cell;
                    previousError = interval.error;
                }
            }
        }

        const Real z = normal_quantile(0.5 + 0.5 * base.confidence);
        const auto estimate = [&](Real value, Real error, const char *what)
        {
            Estimate e;
            e.value = value;
            e.standard_error = error;
            e.lower = value - z * error;
            e.upper = value + z * error;
            e.confidence = base.confidence;
            e.method = std::string(what) + " over the intervals of the bucket, standard error clustered by path, normal interval";
            e.convention = std::string("hedging error of one interval, in currency, for one option ") + (base.side == HedgingSide::Seller ? "sold" : "bought") +
                           " and delta-hedged, in excess of the risk-free rate";
            return e;
        };
        for (Index cell = 0; cell < cells.size(); ++cell)
        {
            Errors &e = cells[cell];
            HedgingBucket bucket;
            const Index row = cell / columns;
            const Index column = cell % columns;
            bucket.moneyness_lower = config.moneyness_edges[column];
            bucket.moneyness_upper = config.moneyness_edges[column + 1];
            bucket.maturity_lower = config.maturity_edges[row];
            bucket.maturity_upper = config.maturity_edges[row + 1];
            bucket.observations = e.values.size();
            for (Index i = 0; i < e.path.size(); ++i)
            {
                bucket.paths += i == 0 || e.path[i] != e.path[i - 1] ? 1 : 0;
            }
            if (bucket.paths < 4)
            {
                bucket.mean = estimate(kNaN, kNaN, "mean");
                bucket.standard_deviation = estimate(kNaN, kNaN, "standard deviation");
                bucket.skewness = bucket.kurtosis = bucket.autocorrelation = kNaN;
                bucket.quantile_01 = bucket.quantile_05 = bucket.quantile_95 = bucket.quantile_99 = kNaN;
                bucket.discretisation_noise = bucket.mean_price = kNaN;
                out.buckets.push_back(std::move(bucket));
                continue;
            }
            const Real n = static_cast<Real>(e.values.size());
            const Real average = mean(e.values);
            const Real deviation = standard_deviation(e.values);
            // Sums over each path of what one error adds to the mean, and to the
            // variance (linearised).
            Real meanSquares = 0.0;
            Real varianceSquares = 0.0;
            Real errorSquares = 0.0;
            Real pathMean = 0.0;
            Real pathVariance = 0.0;
            for (Index i = 0; i < e.values.size(); ++i)
            {
                const Real centred = e.values[i] - average;
                errorSquares += e.values[i] * e.values[i];
                pathMean += centred;
                pathVariance += centred * centred - deviation * deviation;
                if (i + 1 == e.values.size() || e.path[i + 1] != e.path[i])
                {
                    meanSquares += pathMean * pathMean;
                    varianceSquares += pathVariance * pathVariance;
                    pathMean = 0.0;
                    pathVariance = 0.0;
                }
            }
            const Real clusters = static_cast<Real>(bucket.paths);
            const Real correction = clusters / (clusters - 1.0);
            bucket.mean = estimate(average, std::sqrt(correction * meanSquares) / n, "mean");
            bucket.standard_deviation = estimate(deviation, deviation > 0.0 ? std::sqrt(correction * varianceSquares) / (2.0 * deviation * n) : 0.0, "standard deviation");
            bucket.skewness = skewness(e.values);
            bucket.kurtosis = kurtosis(e.values);
            bucket.autocorrelation = errorSquares > 0.0 ? e.products / errorSquares : 0.0;
            bucket.discretisation_noise = std::sqrt(e.noiseSquares / n);
            bucket.mean_price = e.prices / n;
            std::sort(e.values.begin(), e.values.end());
            bucket.quantile_01 = quantile(e.values, 0.01);
            bucket.quantile_05 = quantile(e.values, 0.05);
            bucket.quantile_95 = quantile(e.values, 0.95);
            bucket.quantile_99 = quantile(e.values, 0.99);
            out.buckets.push_back(std::move(bucket));
        }
        std::ostringstream text;
        text << "simulated " << worldName(base.world) << "; hedge: " << hedgeName(base.hedge) << "; " << runs.size() << " option(s) on the same " << base.paths
             << " paths, rebalanced " << config.dates_per_year
             << " times a year; each interval is counted in the bucket of its start, by strike over forward (lower edge included) and by years left (upper edge included)";
        out.convention = text.str();
        return out;
    }

    MinimumVarianceCoefficients fit_minimum_variance_delta(const HedgingConfig &config, const RunControl &control)
    {
        const HedgingConfig observed = observedBy(config);
        return guarded([&]
                       {
                           SharedMarket shared(std::span(&observed, 1));
                           const std::uint64_t seed = observed.seed;
                           shared.tabulate(std::span(&seed, 1), control);
                           return fitOn(observed, shared, control); });
    }

} // namespace quantBacktest
