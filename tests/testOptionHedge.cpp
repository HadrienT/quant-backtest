// Hedging gamma and vega with options, in the simulated world: companion,
// section 11.3, step 3, and issue #15.
//
// The Monte-Carlo runs have a fixed seed. A tolerance is either a number of
// standard errors, or a measured error, and its comment says which.
#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/random.hpp"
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

        HedgingConfig blackScholesWorld(Index rebalances, Index paths)
        {
            HedgingConfig c;
            c.world.kind = WorldKind::BlackScholes;
            c.world.spot = 100.0;
            c.world.rate = 0.02;
            c.world.volatility = 0.2;
            c.option = {100.0, 0.25, true};
            c.hedge = HedgeKind::BlackScholesImplied;
            c.rebalances = rebalances;
            c.paths = paths;
            c.seed = 7;
            c.threads = 8;
            return c;
        }

        // The Heston world of testHedging.cpp, whose figures section 11.5 of the
        // companion quotes.
        HedgingConfig hestonWorld(HedgeKind hedge, Index rebalances, Index paths)
        {
            HedgingConfig c;
            c.world.kind = WorldKind::Heston;
            c.world.spot = 100.0;
            c.world.rate = 0.01;
            c.world.heston = {0.04, 2.0, 0.04, 0.5, -0.7};
            c.world.substeps = 4;
            c.option = {100.0, 0.25, true};
            c.hedge = hedge;
            c.rebalances = rebalances;
            c.paths = paths;
            c.seed = 11;
            c.threads = 8;
            return c;
        }

        HedgingConfig with(HedgingConfig c, NeutralGreeks neutralize, std::vector<HedgedOption> options, Real limit = 1e6)
        {
            c.neutralize = neutralize;
            c.hedging_options = std::move(options);
            c.max_option_position = limit;
            return c;
        }

        // Least-squares slope of log(y) against log(x).
        Real logSlope(const std::vector<Index> &x, const std::vector<Real> &y)
        {
            const Real n = static_cast<Real>(x.size());
            Real meanX = 0.0;
            Real meanY = 0.0;
            for (Index k = 0; k < x.size(); ++k)
            {
                meanX += std::log(static_cast<Real>(x[k])) / n;
                meanY += std::log(y[k]) / n;
            }
            Real numerator = 0.0;
            Real denominator = 0.0;
            for (Index k = 0; k < x.size(); ++k)
            {
                const Real dx = std::log(static_cast<Real>(x[k])) - meanX;
                numerator += dx * (std::log(y[k]) - meanY);
                denominator += dx * dx;
            }
            return numerator / denominator;
        }

        struct Greeks
        {
            Real price = 0.0;
            Real delta = 0.0;
            Real gamma = 0.0;
            Real vega = 0.0;
        };

        // Black and Scholes (1973) with a continuous dividend yield q (Hull, 11th
        // edition, chapters 17 and 19), written here and not taken from the
        // library.
        Greeks closedForm(const HedgedOption &o, Real spot, Real rate, Real q, Real ttm, Real volatility)
        {
            const auto cdf = [](Real x)
            { return 0.5 * std::erfc(-x / std::numbers::sqrt2); };
            const Real root = volatility * std::sqrt(ttm);
            const Real d1 = (std::log(spot / o.strike) + (rate - q + 0.5 * volatility * volatility) * ttm) / root;
            const Real density = std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::numbers::pi);
            const Real carry = std::exp(-q * ttm);
            const Real discount = std::exp(-rate * ttm);
            const Real sign = o.is_call ? 1.0 : -1.0;
            Greeks out;
            out.price = sign * (spot * carry * cdf(sign * d1) - o.strike * discount * cdf(sign * (d1 - root)));
            out.delta = sign * carry * cdf(sign * d1);
            out.gamma = carry * density / (spot * root);
            out.vega = spot * carry * density * std::sqrt(ttm);
            return out;
        }

        struct Ledger
        {
            std::vector<Real> pnl;
            // Largest Greeks of the book after a rebalancing, and number of
            // dates on which the quantities were kept.
            Real netGamma = 0.0;
            Real netVega = 0.0;
            Index kept = 0;
        };

        // The P&L of each path of a Black-Scholes world, by another accounting
        // than the engine's: no cash account, but the gain of each position over
        // each interval, less its financing, carried to the maturity, less the
        // costs. The two agree if and only if the engine's book is self-financing,
        // trades the hedging options at the price of the world, computes its
        // quantities at the hedger's volatility and pays its costs.
        Ledger ledger(const HedgingConfig &c)
        {
            const Real r = c.world.rate;
            const Real q = c.world.dividend_yield;
            const Real sigma = c.world.volatility;
            const Real hedger = c.hedge == HedgeKind::BlackScholesFixed ? c.hedge_volatility : sigma;
            const Real T = c.option.maturity;
            const Real dt = T / static_cast<Real>(c.rebalances);
            const Index n = c.hedging_options.size();
            Ledger out;
            for (Index p = 0; p < c.paths; ++p)
            {
                Random random(c.seed, p);
                Real spot = c.world.spot;
                // Value at maturity of an amount paid at date k.
                const auto carried = [&](Index k, Real amount)
                { return amount * std::exp(r * dt * static_cast<Real>(c.rebalances - k)); };
                const auto worldPrice = [&](Index i, Index k)
                {
                    const HedgedOption &o = c.hedging_options[i];
                    const Real ttm = o.maturity - static_cast<Real>(k) * dt;
                    const Real payoff = std::max(o.is_call ? spot - o.strike : o.strike - spot, 0.0);
                    return k == c.rebalances && o.maturity == T ? payoff : closedForm(o, spot, r, q, ttm, sigma).price;
                };
                Real pnl = -carried(0, closedForm(c.option, spot, r, q, T, hedger).price);
                Real shares = 0.0;
                std::vector<Real> sold(n, 0.0);
                for (Index k = 0; k < c.rebalances; ++k)
                {
                    const Real elapsed = static_cast<Real>(k) * dt;
                    const Greeks target = closedForm(c.option, spot, r, q, T - elapsed, hedger);
                    std::vector<Greeks> g;
                    std::vector<Real> price;
                    for (Index i = 0; i < n; ++i)
                    {
                        g.push_back(closedForm(c.hedging_options[i], spot, r, q, c.hedging_options[i].maturity - elapsed, hedger));
                        price.push_back(worldPrice(i, k));
                    }
                    std::vector<Real> wanted;
                    if (c.neutralize == NeutralGreeks::Gamma)
                    {
                        wanted = {target.gamma / g[0].gamma};
                    }
                    else if (c.neutralize == NeutralGreeks::Vega)
                    {
                        wanted = {target.vega / g[0].vega};
                    }
                    else if (c.neutralize == NeutralGreeks::GammaVega)
                    {
                        // Elimination of the first quantity.
                        const Real ratio = g[0].vega / g[0].gamma;
                        const Real second = (target.vega - ratio * target.gamma) / (g[1].vega - ratio * g[1].gamma);
                        wanted = {(target.gamma - g[1].gamma * second) / g[0].gamma, second};
                    }
                    // Beyond the limit, yesterday's quantities.
                    if (std::any_of(wanted.begin(), wanted.end(), [&](Real w)
                                    { return std::abs(w) > c.max_option_position; }))
                    {
                        wanted = sold;
                        ++out.kept;
                    }
                    Real wantedShares = target.delta;
                    Real netGamma = target.gamma;
                    Real netVega = target.vega;
                    for (Index i = 0; i < n; ++i)
                    {
                        wantedShares -= wanted[i] * g[i].delta;
                        netGamma -= wanted[i] * g[i].gamma;
                        netVega -= wanted[i] * g[i].vega;
                        pnl -= carried(k, c.option_cost_rate * std::abs(wanted[i] - sold[i]) * price[i]);
                    }
                    pnl -= carried(k, c.cost_rate * std::abs(wantedShares - shares) * spot);
                    sold = wanted;
                    shares = wantedShares;
                    out.netGamma = std::max(out.netGamma, std::abs(netGamma));
                    out.netVega = std::max(out.netVega, std::abs(netVega));

                    pnl += shares * carried(k, spot);
                    spot *= std::exp((r - q - 0.5 * sigma * sigma) * dt + sigma * std::sqrt(dt) * random.normal());
                    pnl -= shares * carried(k + 1, spot * std::exp(q * dt));
                    for (Index i = 0; i < n; ++i)
                    {
                        pnl -= sold[i] * (carried(k + 1, worldPrice(i, k + 1)) - carried(k, price[i]));
                    }
                }
                pnl += std::max(c.option.is_call ? spot - c.option.strike : c.option.strike - spot, 0.0);
                pnl -= c.cost_rate * std::abs(shares) * spot;
                for (Index i = 0; i < n; ++i)
                {
                    pnl -= c.hedging_options[i].maturity == T ? 0.0 : c.option_cost_rate * std::abs(sold[i]) * worldPrice(i, c.rebalances);
                }
                out.pnl.push_back(pnl);
            }
            return out;
        }

        Real largestGap(const std::vector<Real> &a, const std::vector<Real> &b)
        {
            Real gap = a.size() == b.size() ? 0.0 : 1e300;
            for (Index p = 0; p < std::min(a.size(), b.size()); ++p)
            {
                gap = std::max(gap, std::abs(a[p] - b[p]));
            }
            return gap;
        }

    } // namespace

    // Self-financing, prices of the world, quantities of the hedger, costs, and
    // the rule of the limit: the P&L of every path is the one of a second
    // accounting written in this file.
    TEST(OptionHedge, EveryPathMatchesAnIndependentLedger)
    {
        HedgingConfig base = blackScholesWorld(32, 60);
        base.world.dividend_yield = 0.03;
        base.cost_rate = 0.001;
        base.option.strike = 103.0;
        const HedgedOption call = {95.0, 0.5, true};
        const HedgedOption put = {105.0, 1.0, false};
        // The hedger's volatility is the world's, then another one.
        for (const HedgeKind hedge : {HedgeKind::BlackScholesImplied, HedgeKind::BlackScholesFixed})
        {
            base.hedge = hedge;
            base.hedge_volatility = hedge == HedgeKind::BlackScholesFixed ? 0.27 : 0.0;
            std::vector<HedgingConfig> cases = {base, with(base, NeutralGreeks::Gamma, {call}), with(base, NeutralGreeks::Vega, {put}),
                                                with(base, NeutralGreeks::GammaVega, {call, put}),
                                                // Expires with the hedged option, and hits the limit near expiry.
                                                with(base, NeutralGreeks::Vega, {{108.0, 0.25, true}}, 3.0),
                                                // The second option, the shorter one, is the first to hit it.
                                                with(base, NeutralGreeks::GammaVega, {put, call}, 3.0)};
            for (HedgingConfig &c : cases)
            {
                const bool options = !c.hedging_options.empty();
                c.option_cost_rate = options ? 0.01 : 0.0;
                const HedgingResult r = run_hedging_backtest(c);
                // Measured: at most 2.1e-12 on prices of the order of 10. The two
                // sides round differently, over 32 dates.
                const Ledger expected = ledger(c);
                EXPECT_LT(largestGap(r.pnl, expected.pnl), 1e-10) << r.convention;
                EXPECT_EQ(r.option_hedge.has_value(), options);
                if (options)
                {
                    EXPECT_EQ(r.option_hedge->singular_steps, 0u);
                    EXPECT_EQ(r.option_hedge->limited_steps, expected.kept);
                    EXPECT_EQ(expected.kept > 0, c.max_option_position < 10.0);
                    EXPECT_LE(r.option_hedge->largest_quantity, c.max_option_position);
                }
            }
        }
    }

    // The Greeks left in the book are those of every date, the ones when the
    // limit keeps the quantities of the day before included: a book that is not
    // neutral half of the time does not report zero.
    TEST(OptionHedge, TheGreeksLeftOpenByTheLimitAreReported)
    {
        // Limits just above the quantities at inception, 1.421 and 0.763.
        struct Case
        {
            NeutralGreeks greek;
            HedgedOption longer;
            Real limit;
        };
        const HedgingConfig base = blackScholesWorld(63, 300);
        for (const auto &[greek, longer, limit] : {Case{NeutralGreeks::Gamma, {100.0, 0.5, true}, 1.43}, Case{NeutralGreeks::Vega, {108.0, 0.5, true}, 0.8}})
        {
            const HedgingConfig c = with(base, greek, {longer}, limit);
            const OptionHedge h = *run_hedging_backtest(c).option_hedge;
            const Ledger expected = ledger(c);
            const Real left = greek == NeutralGreeks::Gamma ? h.largest_net_gamma : h.largest_net_vega;
            const Real open = greek == NeutralGreeks::Gamma ? expected.netGamma : expected.netVega;
            EXPECT_NEAR(left, open, 1e-10);
            EXPECT_GT(open, 0.1);
            EXPECT_EQ(h.limited_steps, expected.kept);
            EXPECT_DOUBLE_EQ(h.kept_fraction, static_cast<Real>(expected.kept) / (63.0 * 300.0));
            EXPECT_GT(h.kept_fraction, 0.0);
            // The same hedge without a limit that binds.
            const OptionHedge free = *run_hedging_backtest(with(base, greek, {longer})).option_hedge;
            EXPECT_LT(greek == NeutralGreeks::Gamma ? free.largest_net_gamma : free.largest_net_vega, 1e-12);
            EXPECT_EQ(free.kept_fraction, 0.0);
        }
    }

    // The correction that a hedge adds to the Black-Scholes delta (slope of the
    // smile, or minimum variance) applies to the hedging options as well. With
    // one rebalancing the P&L is linear in the shares sold, and these hedges sell
    // the same quantity w of the hedging option as the Black-Scholes one. So, on
    // each path, what the correction changes with the option in the hedge is what
    // it changes for the hedged option alone, less w times what it changes for
    // the hedging option alone (both expire on one date, hence on one spot).
    TEST(OptionHedge, TheDeltaOfTheHedgingOptionsHasTheCorrectionOfTheHedge)
    {
        const HedgedOption hedged = {100.0, 0.25, true};
        const HedgedOption hedging = {106.0, 0.25, true};
        const auto effect = [](HedgingConfig c, HedgeKind hedge)
        {
            c.hedge = hedge;
            std::vector<Real> out = run_hedging_backtest(c).pnl;
            c.hedge = HedgeKind::BlackScholesImplied;
            const std::vector<Real> plain = run_hedging_backtest(c).pnl;
            for (Index p = 0; p < out.size(); ++p)
            {
                out[p] -= plain[p];
            }
            return out;
        };
        for (const HedgeKind hedge : {HedgeKind::SkewAdjusted, HedgeKind::MinimumVariance})
        {
            HedgingConfig c = hestonWorld(hedge, 1, 40);
            c.coefficients = {-0.2, 0.1, 0.05, c.option.is_call};
            c.option = hedging;
            const std::vector<Real> ofHedging = effect(c, hedge);
            c.option = hedged;
            const std::vector<Real> ofHedged = effect(c, hedge);
            c = with(c, NeutralGreeks::Vega, {hedging});
            const Real w = -run_hedging_backtest(c).option_hedge->initial_quantities[0];
            const std::vector<Real> together = effect(c, hedge);
            Real largest = 0.0;
            for (Index p = 0; p < c.paths; ++p)
            {
                EXPECT_NEAR(together[p], ofHedged[p] - w * ofHedging[p], 1e-11);
                largest = std::max(largest, std::abs(w * ofHedging[p]));
            }
            // The effect is there to be seen.
            EXPECT_GT(largest, 0.1);
        }
    }

    // Hedging error of one interval. At fair prices the errors of the intervals
    // are uncorrelated and, at zero rate, they add up to the P&L: its mean square
    // is the number of intervals times theirs.
    TEST(OptionHedge, TheErrorOfOneIntervalAddsUpToTheError)
    {
        for (const Index n : {5, 20})
        {
            HedgingConfig c = blackScholesWorld(n, 2000);
            c.world.rate = 0.0;
            const HedgingResult r = run_hedging_backtest(with(c, NeutralGreeks::Vega, {{100.0, 0.5, true}}));
            const Real step = r.option_hedge->step_error_deviation;
            EXPECT_GT(step, 0.0);
            EXPECT_NEAR(std::sqrt(static_cast<Real>(n)) * step, r.standard_deviation.value, 4.0 * r.standard_deviation.standard_error) << n << " rebalancings";
        }
    }

    // An option hedged with itself: one sold, no share, and nothing left at any
    // date, whatever the world and the hedger's model.
    TEST(OptionHedge, AnOptionHedgesItself)
    {
        for (const WorldKind kind : {WorldKind::BlackScholes, WorldKind::Heston})
        {
            for (const HedgeKind hedge : {HedgeKind::BlackScholesImplied, HedgeKind::SkewAdjusted, HedgeKind::MinimumVariance, HedgeKind::TrueModel})
            {
                for (const NeutralGreeks greek : {NeutralGreeks::Gamma, NeutralGreeks::Vega})
                {
                    HedgingConfig c = kind == WorldKind::Heston ? hestonWorld(hedge, 21, 30) : blackScholesWorld(21, 30);
                    c.hedge = hedge;
                    c.coefficients = {-0.2, 0.1, 0.05, c.option.is_call};
                    c = with(c, greek, {c.option}, 1.5);
                    const HedgingResult r = run_hedging_backtest(c);
                    // Rounding: the quantity is a ratio of equal numbers.
                    EXPECT_LT(largestGap(r.pnl, std::vector<Real>(c.paths, 0.0)), 1e-11) << r.convention;
                    EXPECT_LT(r.option_hedge->step_error_deviation, 1e-12) << r.convention;
                    EXPECT_EQ(r.option_hedge->initial_quantities, std::vector<Real>{-1.0});
                    // The positions cancel, so do the terms of their explanation.
                    const PnlExplanation &h = r.option_hedge->explanation;
                    EXPECT_NEAR(h.delta.value, -r.explanation.delta.value, 1e-11);
                    EXPECT_NEAR(h.gamma.value, -r.explanation.gamma.value, 1e-11);
                    EXPECT_NEAR(h.theta.value, -r.explanation.theta.value, 1e-11);
                    EXPECT_NEAR(h.vega.value, -r.explanation.vega.value, 1e-11);
                    EXPECT_NEAR(h.unexplained.value, -r.explanation.unexplained.value, 1e-11);
                }
            }
        }
    }

    // A call less the put of the same strike and maturity is a forward, in any
    // model: hedged with its counterpart, an option leaves nothing, whatever the
    // delta of the hedge, provided that both options get the same correction.
    // The dividend makes the two deltas differ by e^{-q tau} and not by one.
    TEST(OptionHedge, ACallAndItsPutLeaveNothing)
    {
        for (const HedgeKind hedge : {HedgeKind::BlackScholesImplied, HedgeKind::SkewAdjusted, HedgeKind::MinimumVariance, HedgeKind::TrueModel})
        {
            for (const bool isCall : {true, false})
            {
                HedgingConfig c = hestonWorld(hedge, 63, 100);
                c.world.dividend_yield = 0.05;
                c.option.is_call = isCall;
                c.coefficients = {-0.2, 0.1, 0.05, c.option.is_call};
                const Real alone = run_hedging_backtest(c).standard_deviation.value;
                const HedgingResult r = run_hedging_backtest(with(c, NeutralGreeks::Vega, {{c.option.strike, c.option.maturity, !isCall}}, 1.5));
                // Measured: at most 7e-13 on any path.
                EXPECT_LT(largestGap(r.pnl, std::vector<Real>(c.paths, 0.0)), 1e-10) << r.convention;
                // Without the counterpart there is something to remove.
                EXPECT_GT(alone, 0.5);
            }
        }
    }

    // The same with a hedging option that outlives the hedged one: its call and
    // its put, which differ by a forward, are the same hedge once the shares have
    // removed the delta, on every path. The two deltas differ by e^{-q tau} with
    // the time left to the hedging option, not to the hedged one.
    TEST(OptionHedge, ALongerCallAndItsPutAreTheSameHedge)
    {
        for (const HedgeKind hedge : {HedgeKind::BlackScholesImplied, HedgeKind::SkewAdjusted, HedgeKind::MinimumVariance, HedgeKind::TrueModel})
        {
            for (const bool isCall : {true, false})
            {
                HedgingConfig c = hestonWorld(hedge, 63, 100);
                c.world.dividend_yield = 0.05;
                c.option.is_call = isCall;
                c.coefficients = {-0.2, 0.1, 0.05, c.option.is_call};
                const HedgingResult call = run_hedging_backtest(with(c, NeutralGreeks::Vega, {{100.0, 0.5, true}}, 2.0));
                const HedgingResult put = run_hedging_backtest(with(c, NeutralGreeks::Vega, {{100.0, 0.5, false}}, 2.0));
                EXPECT_LT(largestGap(call.pnl, put.pnl), 1e-10) << call.convention;
            }
        }
    }

    // The hedging options trade at the price of the world, not at the hedger's.
    // Bought at the hedger's volatility and sold at the world's price, the
    // option leaves the difference, at once and for certain; priced by the
    // hedger, it would leave nothing.
    TEST(OptionHedge, HedgingOptionsTradeAtThePriceOfTheWorld)
    {
        for (HedgingConfig c : {blackScholesWorld(21, 30), hestonWorld(HedgeKind::BlackScholesFixed, 21, 30)})
        {
            c.hedge = HedgeKind::BlackScholesFixed;
            c.hedge_volatility = 0.3;
            const HedgingResult r = run_hedging_backtest(with(c, NeutralGreeks::Vega, {c.option}, 1.5));
            const Real gap = (r.option_hedge->initial_prices[0] - r.premium) * std::exp(c.world.rate * c.option.maturity);
            EXPECT_LT(gap, -1.0);
            EXPECT_LT(largestGap(r.pnl, std::vector<Real>(c.paths, gap)), 1e-11);
        }
    }

    // And trading at fair prices earns nothing on average: the mean P&L of an
    // option bought at the wrong volatility is the integral of section 11.1,
    // whatever options hedge it.
    TEST(OptionHedge, HedgingOptionsDoNotChangeTheMeanPnl)
    {
        HedgingConfig c = blackScholesWorld(63, 2000);
        c.hedge = HedgeKind::BlackScholesFixed;
        c.hedge_volatility = 0.25;
        for (const NeutralGreeks greek : {NeutralGreeks::Gamma, NeutralGreeks::Vega})
        {
            const HedgingResult r = run_hedging_backtest(with(c, greek, {{105.0, 0.5, true}}));
            const Real expected = std::exp(c.world.rate * c.option.maturity) *
                                  (closedForm(c.option, 100.0, 0.02, 0.0, 0.25, 0.2).price - closedForm(c.option, 100.0, 0.02, 0.0, 0.25, 0.25).price);
            EXPECT_NEAR(r.mean.value, expected, 4.0 * r.mean.standard_error);
            EXPECT_LT(r.mean.standard_error, 0.02 * std::abs(expected));
        }
    }

    // Right after each rebalancing the book has no gamma or vega left. In a
    // Black-Scholes world the vega is S^2 sigma tau times the gamma, so the
    // quantities have a closed form: the ratio of the gammas (Hull 19.6), the
    // ratio of the vegas (19.8), and the solution of the two equations of
    // example 19.5.
    TEST(OptionHedge, TheQuantitiesNeutraliseTheBook)
    {
        const HedgingConfig c = blackScholesWorld(63, 200);
        const HedgedOption first = {95.0, 0.5, true};
        const HedgedOption second = {110.0, 1.0, true};
        const auto gamma = [&](const HedgedOption &o)
        { return closedForm(o, 100.0, 0.02, 0.0, o.maturity, 0.2).gamma; };
        const Real g = gamma(c.option);
        const Real g1 = gamma(first);
        const Real g2 = gamma(second);
        const auto check = [&](NeutralGreeks greeks, const std::vector<HedgedOption> &options, const std::vector<Real> &expected)
        {
            const OptionHedge h = *run_hedging_backtest(with(c, greeks, options)).option_hedge;
            for (Index i = 0; i < expected.size(); ++i)
            {
                EXPECT_NEAR(h.initial_quantities[i], expected[i], 1e-12);
            }
            // Rounding of a gamma of 0.2 at most, times quantities of a few
            // units, and of a vega of 20.
            if (greeks != NeutralGreeks::Vega)
            {
                EXPECT_LT(h.largest_net_gamma, 1e-14);
            }
            if (greeks != NeutralGreeks::Gamma)
            {
                EXPECT_LT(h.largest_net_vega, 1e-12);
            }
            EXPECT_EQ(std::isnan(h.largest_net_gamma), greeks == NeutralGreeks::Vega);
            EXPECT_EQ(std::isnan(h.largest_net_vega), greeks == NeutralGreeks::Gamma);
        };
        check(NeutralGreeks::Gamma, {first}, {-g / g1});
        check(NeutralGreeks::Vega, {first}, {-g * 0.25 / (g1 * 0.5)});
        // g1 w1 + g2 w2 = g and g1 w1 tau1 + g2 w2 tau2 = g tau.
        check(NeutralGreeks::GammaVega, {first, second}, {-g * (1.0 - 0.25) / (g1 * (1.0 - 0.5)), -g * (0.25 - 0.5) / (g2 * (1.0 - 0.5))});
    }

    // The Greeks of the true Heston model, against their limit when the
    // volatility of variance goes to zero: the gamma of Black-Scholes, and the
    // chain rule through the mean variance over the life of the option,
    // theta + (v - theta) (1 - e^{-kappa tau}) / (kappa tau), for the derivative
    // in the variance.
    TEST(OptionHedge, TheTrueModelGreeksHaveTheirBlackScholesLimit)
    {
        HedgingConfig c = hestonWorld(HedgeKind::TrueModel, 2, 4);
        c.world.heston = {0.04, 2.0, 0.04, 1e-3, -0.7};
        const HedgedOption hedging = {110.0, 0.75, false};
        const Greeks target = closedForm(c.option, 100.0, 0.01, 0.0, 0.25, 0.2);
        const Greeks other = closedForm(hedging, 100.0, 0.01, 0.0, 0.75, 0.2);
        const auto weight = [](Real ttm)
        { return -std::expm1(-2.0 * ttm) / (2.0 * ttm); };
        const Real gammaRatio = target.gamma / other.gamma;
        const Real vegaRatio = target.vega * weight(0.25) / (other.vega * weight(0.75));
        // The Greeks are central differences. The second one, over a strike bump
        // of a tenth of the standard deviation to maturity, has a relative error
        // of about 0.1^2 / 12 at the money, whatever the maturity. Measured on the
        // ratios: 1.5e-3 for the gamma, 5e-5 for the vega.
        EXPECT_NEAR(run_hedging_backtest(with(c, NeutralGreeks::Gamma, {hedging})).option_hedge->initial_quantities[0], -gammaRatio, 3e-3 * gammaRatio);
        EXPECT_NEAR(run_hedging_backtest(with(c, NeutralGreeks::Vega, {hedging})).option_hedge->initial_quantities[0], -vegaRatio, 5e-4 * vegaRatio);
    }

    // Without hedging options nothing moved: the figures are those of the commit
    // before they existed (b119018). On the machine that wrote them the two
    // builds agree to the bit on every output of 30 configurations; the tolerance
    // is for the logarithm and the exponential of another standard library.
    //
    // The four Heston rows that read an option price (all but the fixed
    // volatility) were rewritten when quantModeling was pinned at 5143f50: its
    // COS pricer integrates a wider range (quant-modeling#471). The premium of
    // the call of section 11.5 went from 3.9141994 to 3.9142018, and the Fourier
    // integral of Lewis, summed apart, gives 3.9142018. The six other rows did
    // not move.
    //
    // The row of the true model under Heston was rewritten once more when its
    // derivative in the variance became the exact one of the series instead of a
    // difference of 1 % of the variance (issue #127); with that difference, the
    // figures of before come back to 3e-9. The nine other rows did not move.
    TEST(OptionHedge, WithoutHedgingOptionsTheRunIsTheOneOfBefore)
    {
        struct Golden
        {
            WorldKind world;
            HedgeKind hedge;
            Real deviation;
            Real first;
            Real last;
        };
        const std::vector<Golden> golden = {
            {WorldKind::BlackScholes, HedgeKind::BlackScholesFixed, 0.43975019914359009, 0.53303992658391053, 0.32497764515086841},
            {WorldKind::BlackScholes, HedgeKind::BlackScholesImplied, 0.4310045438364779, -0.15015823002603668, -0.20349937801128234},
            {WorldKind::BlackScholes, HedgeKind::SkewAdjusted, 0.4310045438364779, -0.15015823002603668, -0.20349937801128234},
            {WorldKind::BlackScholes, HedgeKind::MinimumVariance, 0.78997233477527662, -0.81741237805853473, 0.46477011007739455},
            {WorldKind::BlackScholes, HedgeKind::TrueModel, 0.4310045438364779, -0.15015823002603668, -0.20349937801128234},
            {WorldKind::Heston, HedgeKind::BlackScholesFixed, 1.0931167517995448, 0.15468384377143707, -0.16091974173740065},
            {WorldKind::Heston, HedgeKind::BlackScholesImplied, 1.0704144271316227, -0.00094787339607194099, 0.056876584393308977},
            {WorldKind::Heston, HedgeKind::SkewAdjusted, 0.96001699033119037, -0.61690598577320088, 0.37498622849843299},
            {WorldKind::Heston, HedgeKind::MinimumVariance, 1.0190033541521271, -0.94578459779002344, 0.87897690655658611},
            {WorldKind::Heston, HedgeKind::TrueModel, 0.96492631770005244, -0.57838889970268781, 0.33726522319708535},
        };
        for (const Golden &g : golden)
        {
            HedgingConfig c = hestonWorld(g.hedge, 63, 200);
            c.world.kind = g.world;
            c.world.rate = 0.02;
            c.world.dividend_yield = 0.03;
            c.option.is_call = false;
            c.hedge_volatility = 0.17;
            c.coefficients = {-0.2, 0.1, 0.05, c.option.is_call};
            c.cost_rate = 0.001;
            c.seed = 44;
            const HedgingResult r = run_hedging_backtest(c);
            EXPECT_NEAR(r.standard_deviation.value, g.deviation, 1e-9) << r.convention;
            EXPECT_NEAR(r.pnl.front(), g.first, 1e-9) << r.convention;
            EXPECT_NEAR(r.pnl.back(), g.last, 1e-9) << r.convention;
        }
    }

    // Black-Scholes world, the hedger knows the volatility. A delta hedge leaves
    // 1 / sqrt(N) (Derman and Kamal). A delta-gamma hedge converges faster:
    // Gobet and Makhlouf, "The tracking error rate of the delta-gamma hedging
    // strategy", Mathematical Finance 22(2), 2012, bound its error on equally
    // spaced dates by N^{-1/2} for a Lipschitz payoff, and say that the rate may
    // lie anywhere from N^{-1/2} to N^{-1} (slide 17 of their talk at the 2010
    // Bachelier congress, read for this test; the article was not).
    //
    // For a call it is N^{-3/4}, derived here. The error of the interval that
    // starts at time to maturity tau is of third order: its variance is about
    // dt^3 E[(S^3 d3C/dS3)^2]. The third derivative is of order 1 / tau, on a
    // region around the strike of probability of order sqrt(tau): the
    // expectation is of order tau^{-3/2}, and the sum over tau = k dt of
    // dt^3 tau^{-3/2} is of order dt^{3/2}, carried by the last intervals. The
    // same count gives dt^2 sum tau^{-1/2} = dt for a delta hedge, its known
    // rate.
    TEST(OptionHedge, DeltaGammaConvergesFasterThanDelta)
    {
        const std::vector<Index> rebalances = {8, 16, 32, 64, 128, 256};
        std::vector<Real> delta;
        std::vector<Real> gamma;
        for (const Index n : rebalances)
        {
            const HedgingConfig c = blackScholesWorld(n, 4000);
            const HedgingResult one = run_hedging_backtest(c);
            const HedgingResult two = run_hedging_backtest(with(c, NeutralGreeks::Gamma, {{100.0, 0.5, true}}));
            delta.push_back(one.standard_deviation.value);
            gamma.push_back(two.standard_deviation.value);
            EXPECT_LT(gamma.back(), 0.5 * delta.back()) << n << " rebalancings";
            EXPECT_NEAR(two.mean.value, 0.0, 4.0 * two.mean.standard_error) << n << " rebalancings";
        }
        // Measured with this seed, which is fixed: -0.48 and -0.70. Over two
        // sets of 40 seeds the second has a mean of -0.68 and -0.69, and a
        // standard deviation of 0.02 and 0.01: at these sizes the slope is
        // flatter than its limit of -3/4, and one of the 80 seeds leaves the
        // interval below.
        EXPECT_NEAR(logSlope(rebalances, delta), -0.5, 0.1);
        EXPECT_NEAR(logSlope(rebalances, gamma), -0.75, 0.1);
    }

    // Heston world, the hedger knows the model. The variance is a second source
    // of risk that the underlying does not hedge: the error of a delta hedge
    // stops falling with the rebalancing interval. The underlying and one option
    // complete the market (Bakshi, Cao and Chen 1997, equations 24 and 25): the
    // error of the delta-vega hedge goes to zero, as 1 / sqrt(N) like any hedge
    // whose first unhedged term is of second order (the count of the test above:
    // the variance of one interval is of order dt^2).
    //
    // Measured on 1000 paths, from 8 to 512 rebalancings: 1.45, 1.19, 1.02, 0.96,
    // 0.90, 0.90, 0.89 for the delta; 0.81, 0.59, 0.40, 0.31, 0.23, 0.15, 0.11 with
    // the option, a slope of -0.48. Standard errors are 2 to 5 % of the values.
    TEST(OptionHedge, OneOptionCompletesTheHestonMarket)
    {
        const std::vector<Index> rebalances = {8, 32, 128};
        std::vector<Real> delta;
        std::vector<Real> vega;
        for (const Index n : rebalances)
        {
            const HedgingConfig c = hestonWorld(HedgeKind::TrueModel, n, 500);
            delta.push_back(run_hedging_backtest(c).standard_deviation.value);
            const HedgingResult r = run_hedging_backtest(with(c, NeutralGreeks::Vega, {{100.0, 0.5, true}}));
            vega.push_back(r.standard_deviation.value);
            EXPECT_NEAR(r.mean.value, 0.0, 4.0 * r.mean.standard_error) << n << " rebalancings";
        }
        // Four times the dates: 0.89 of the error for the delta (standard error
        // 0.04), where a hedge without a floor would leave a half.
        EXPECT_GT(delta[2], 0.75 * delta[1]);
        EXPECT_NEAR(logSlope(rebalances, vega), -0.5, 0.1);
        // Measured: 0.25.
        EXPECT_LT(vega[2], 0.35 * delta[2]);
    }

    // The five terms explain the hedging options as they explain the option. At
    // zero rate the P&L is what is left of both once the shares have removed the
    // delta terms: gamma, theta, vega and the unexplained part, less the costs.
    // With the gamma neutralised, the gamma terms cancel.
    TEST(OptionHedge, TheExplanationsOfTheOptionAndOfItsHedgeAddUpToThePnl)
    {
        HedgingConfig c = blackScholesWorld(42, 300);
        c.world.rate = 0.0;
        c.cost_rate = 0.0005;
        c = with(c, NeutralGreeks::Gamma, {{105.0, 0.5, true}});
        c.option_cost_rate = 0.01;
        const HedgingResult r = run_hedging_backtest(c);
        const PnlExplanation &o = r.explanation;
        const PnlExplanation &h = r.option_hedge->explanation;
        const Real costs = r.option_hedge->share_costs.value + r.option_hedge->option_costs.value;
        const Real left = o.gamma.value + o.theta.value + o.vega.value + o.unexplained.value + h.gamma.value + h.theta.value + h.vega.value + h.unexplained.value;
        EXPECT_NEAR(left - costs, r.mean.value, 1e-10);
        EXPECT_GT(o.gamma.value, 1.0);
        EXPECT_NEAR(o.gamma.value + h.gamma.value, 0.0, 1e-12);
    }

    // The costs of the options are paid, and grow with the number of
    // rebalancings. At zero rate they are exactly what the P&L loses.
    TEST(OptionHedge, OptionCostsArePaidAndGrowWithTheHedgingFrequency)
    {
        Real previous = 0.0;
        for (const Index n : {8, 32, 128})
        {
            HedgingConfig c = blackScholesWorld(n, 400);
            c.world.rate = 0.0;
            c = with(c, NeutralGreeks::Vega, {{105.0, 0.5, true}});
            const HedgingResult free = run_hedging_backtest(c);
            EXPECT_EQ(free.option_hedge->option_costs.value, 0.0);
            c.option_cost_rate = 0.01;
            const HedgingResult paid = run_hedging_backtest(c);
            const Real costs = paid.option_hedge->option_costs.value;
            EXPECT_NEAR(free.mean.value - paid.mean.value, costs, 1e-11);
            EXPECT_EQ(paid.option_hedge->share_costs.value, 0.0);
            EXPECT_GT(costs, 1.05 * previous) << n << " rebalancings";
            previous = costs;
        }
        // Held to its own expiry, a hedging option is settled, not sold: an
        // option hedged with itself pays the cost of its first trade only.
        HedgingConfig c = blackScholesWorld(8, 10);
        c = with(c, NeutralGreeks::Vega, {c.option});
        c.option_cost_rate = 0.01;
        const HedgingResult itself = run_hedging_backtest(c);
        EXPECT_NEAR(itself.option_hedge->option_costs.value, 0.01 * itself.premium, 1e-13);
    }

    // Near expiry, an option of the same maturity and another strike has no vega
    // left to hedge with: the quantities of the day before are kept, the dates
    // are counted, and no position passes the limit.
    TEST(OptionHedge, AHedgeThatCannotBeBuiltIsKeptAndCounted)
    {
        const HedgingConfig c = hestonWorld(HedgeKind::BlackScholesImplied, 42, 300);
        const HedgingResult r = run_hedging_backtest(with(c, NeutralGreeks::Vega, {{112.0, 0.25, true}}, 5.0));
        EXPECT_GT(r.option_hedge->singular_steps, 0u);
        EXPECT_GT(r.option_hedge->limited_steps, 0u);
        EXPECT_LE(r.option_hedge->largest_quantity, 5.0);
        EXPECT_GT(r.option_hedge->largest_quantity, 1.0);
        // On those dates the vega is left open, and the result says so.
        EXPECT_GT(r.option_hedge->largest_net_vega, 0.1);
        EXPECT_DOUBLE_EQ(r.option_hedge->kept_fraction,
                         static_cast<Real>(r.option_hedge->singular_steps + r.option_hedge->limited_steps) / (42.0 * 300.0));
        for (const Real pnl : r.pnl)
        {
            ASSERT_TRUE(std::isfinite(pnl));
        }
    }

    TEST(OptionHedge, RefusesAHedgeThatCannotWork)
    {
        const HedgingConfig c = blackScholesWorld(8, 10);
        const HedgedOption good = {105.0, 0.5, true};
        const auto message = [](const HedgingConfig &config) -> std::string
        {
            try
            {
                run_hedging_backtest(config);
            }
            catch (const Error &error)
            {
                return error.what();
            }
            return "accepted";
        };
        const auto has = [&](const HedgingConfig &config, const std::string &part)
        {
            const std::string text = message(config);
            EXPECT_NE(text.find(part), std::string::npos) << text;
        };
        EXPECT_EQ(message(with(c, NeutralGreeks::Gamma, {good})), "accepted");
        // One option per Greek.
        has(with(c, NeutralGreeks::GammaVega, {good}), "takes 2 hedging option");
        has(with(c, NeutralGreeks::Gamma, {good, good}), "takes 1 hedging option");
        has(with(c, NeutralGreeks::None, {good}), "takes 0 hedging option");
        has(with(c, NeutralGreeks::Vega, {}), "takes 1 hedging option");
        // Never rolled.
        has(with(c, NeutralGreeks::Vega, {{105.0, 0.2, true}}), "must not expire before");
        has(with(c, NeutralGreeks::Vega, {{105.0, 0.25 * (1.0 - 1e-8), true}}), "must not expire before");
        has(with(c, NeutralGreeks::Vega, {{-1.0, 0.5, true}}), "positive strike");
        has(with(c, NeutralGreeks::Vega, {good}, 0.0), "max_option_position");
        HedgingConfig cost = with(c, NeutralGreeks::Vega, {good});
        cost.option_cost_rate = -0.01;
        has(cost, "cost rate of the hedging options");
        cost = c;
        cost.option_cost_rate = 0.01;
        has(cost, "without hedging options");
        // At one volatility, the gammas and vegas of two options of one maturity
        // are proportional.
        has(with(c, NeutralGreeks::GammaVega, {{95.0, 0.5, true}, {105.0, 0.5, true}}), "collinear");
        // No gamma to speak of: it would take thousands.
        has(with(c, NeutralGreeks::Gamma, {{200.0, 0.5, true}}, 10.0), "needs more than 'max_option_position'");
        // Under Heston, an option worth its intrinsic value.
        has(with(hestonWorld(HedgeKind::TrueModel, 8, 10), NeutralGreeks::Vega, {{400.0, 0.25, true}}), "a hedging option has no implied volatility");
    }

    // 0.1 * 3 is not 0.3 for a computer: a maturity that differs by a rounding,
    // on either side, is the same date. The option is settled at its payoff and
    // pays no cost at the end.
    TEST(OptionHedge, AMaturityRoundedEitherWayIsTheSameDate)
    {
        const Real above = 0.1 * 3.0;
        const Real below = 0.3;
        ASSERT_LT(below, above);
        HedgingConfig c = blackScholesWorld(12, 40);
        c.option.maturity = above;
        const auto run = [&](Real maturity)
        {
            HedgingConfig hedge = with(c, NeutralGreeks::Vega, {{104.0, maturity, true}}, 5.0);
            hedge.option_cost_rate = 0.01;
            return run_hedging_backtest(hedge);
        };
        const HedgingResult same = run(above);
        const HedgingResult rounded = run(below);
        // The maturities differ by 6e-17, the prices by their rounding.
        EXPECT_LT(largestGap(rounded.pnl, same.pnl), 1e-10);
        EXPECT_NEAR(rounded.option_hedge->option_costs.value, same.option_hedge->option_costs.value, 1e-12);
    }

    TEST(OptionHedge, DoesNotDependOnTheNumberOfThreads)
    {
        HedgingConfig c = with(hestonWorld(HedgeKind::TrueModel, 12, 60), NeutralGreeks::GammaVega, {{95.0, 0.5, false}, {105.0, 0.5, true}}, 20.0);
        c.option_cost_rate = 0.01;
        c.threads = 1;
        const HedgingResult one = run_hedging_backtest(c);
        c.threads = 7;
        const HedgingResult seven = run_hedging_backtest(c);
        EXPECT_EQ(one.pnl, seven.pnl);
        EXPECT_EQ(one.standard_deviation.value, seven.standard_deviation.value);
        EXPECT_EQ(one.option_hedge->option_costs.value, seven.option_hedge->option_costs.value);
        EXPECT_EQ(one.option_hedge->largest_net_vega, seven.option_hedge->largest_net_vega);
        EXPECT_EQ(one.option_hedge->explanation.vega.value, seven.option_hedge->explanation.vega.value);
    }

    // The coefficients of the minimum-variance delta are those of the hedged
    // option: a configuration that also declares hedging options gives them too.
    TEST(OptionHedge, TheFittedDeltaIgnoresTheHedgingOptions)
    {
        const HedgingConfig c = hestonWorld(HedgeKind::MinimumVariance, 12, 50);
        HedgingConfig options = with(c, NeutralGreeks::Vega, {{100.0, 0.5, true}});
        options.option_cost_rate = 0.01;
        const MinimumVarianceCoefficients a = fit_minimum_variance_delta(c);
        const MinimumVarianceCoefficients b = fit_minimum_variance_delta(options);
        EXPECT_EQ(a.a, b.a);
        EXPECT_EQ(a.b, b.b);
        EXPECT_EQ(a.c, b.c);
    }

    TEST(OptionHedge, TheResultSaysWhatItIs)
    {
        HedgingConfig c = with(blackScholesWorld(8, 10), NeutralGreeks::Gamma, {{105.0, 0.5, false}}, 4.0);
        c.option_cost_rate = 0.02;
        const HedgingResult r = run_hedging_backtest(c);
        for (const char *part : {"the gamma of the book", "put of strike 105 and maturity 0.5", "price of the simulated world", "cost of 0.02", "more than 4 of a hedging option",
                                 "the quantities of the day before are kept, the gamma is left open"})
        {
            EXPECT_NE(r.convention.find(part), std::string::npos) << part << " in: " << r.convention;
        }
        EXPECT_NE(r.mean.convention.find("the gamma neutralised with options"), std::string::npos);
        const HedgingResult alone = run_hedging_backtest(blackScholesWorld(8, 10));
        EXPECT_EQ(alone.convention.find("hedging options"), std::string::npos);
        EXPECT_FALSE(alone.option_hedge.has_value());
    }

} // namespace quantBacktest
