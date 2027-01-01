// The hedging backtest in a simulated world: companion, sections 11 and 16,
// and the acceptance criteria of work package B6.
#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/hedging/hedging_backtest.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        HedgingConfig blackScholesWorld(Real realised, Real hedging, Index rebalances, Index paths)
        {
            HedgingConfig c;
            c.world.kind = WorldKind::BlackScholes;
            c.world.spot = 100.0;
            c.world.rate = 0.02;
            c.world.volatility = realised;
            c.option = {100.0, 0.25, true};
            c.hedge = HedgeKind::BlackScholesFixed;
            c.hedge_volatility = hedging;
            c.rebalances = rebalances;
            c.paths = paths;
            c.seed = 7;
            c.threads = 8;
            return c;
        }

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

    } // namespace

    // Section 16 and the acceptance criterion: in a Black-Scholes world hedged
    // at the true volatility, the standard deviation of the P&L falls as
    // 1 / sqrt(N). The slope measured in log-log is -1/2, within 0.1.
    TEST(Hedging, DiscreteHedgingErrorFallsAsOneOverSquareRootOfN)
    {
        const std::vector<Index> rebalances = {8, 16, 32, 64, 128, 256};
        std::vector<Real> logN;
        std::vector<Real> logDeviation;
        for (const Index n : rebalances)
        {
            const HedgingResult r = run_hedging_backtest(blackScholesWorld(0.2, 0.2, n, 4000));
            logN.push_back(std::log(static_cast<Real>(n)));
            logDeviation.push_back(std::log(r.standard_deviation.value));
            // The mean is zero: the option is bought at its value.
            EXPECT_NEAR(r.mean.value, 0.0, 4.0 * r.mean.standard_error) << n << " rebalancings";
            // And the level is the one of Derman and Kamal, to 15 %.
            EXPECT_NEAR(r.standard_deviation.value, r.discretisation_noise, 0.15 * r.discretisation_noise) << n << " rebalancings";
        }
        Real meanX = 0.0;
        Real meanY = 0.0;
        for (Index k = 0; k < logN.size(); ++k)
        {
            meanX += logN[k] / static_cast<Real>(logN.size());
            meanY += logDeviation[k] / static_cast<Real>(logN.size());
        }
        Real numerator = 0.0;
        Real denominator = 0.0;
        for (Index k = 0; k < logN.size(); ++k)
        {
            numerator += (logN[k] - meanX) * (logDeviation[k] - meanY);
            denominator += (logN[k] - meanX) * (logN[k] - meanX);
        }
        EXPECT_NEAR(numerator / denominator, -0.5, 0.1);
    }

    // The noise floor quoted in the companion: about 0.89 / sqrt(N) of the
    // price for an option at the money.
    TEST(Hedging, NoiseFloorIsAboutPointEightNineOverSquareRootOfNOfThePrice)
    {
        HedgingConfig c = blackScholesWorld(0.2, 0.2, 21, 10);
        c.world.rate = 0.0;
        c.option = {100.0, 1.0 / 12.0, true};
        const HedgingResult r = run_hedging_backtest(c);
        EXPECT_NEAR(r.discretisation_noise / r.premium, 0.89 / std::sqrt(21.0), 0.01);
    }

    // Section 16 and the acceptance criterion: when the option is bought and
    // hedged at an implied volatility that is not the realised one, the mean
    // P&L is the integral of section 11.1, and its sign is the one of
    // realised minus implied variance.
    TEST(Hedging, MeanPnlIsTheGammaWeightedVarianceGap)
    {
        for (const Real implied : {0.15, 0.25})
        {
            const HedgingResult r = run_hedging_backtest(blackScholesWorld(0.2, implied, 252, 4000));
            ASSERT_TRUE(r.gamma_integral.has_value());
            const Real error = std::sqrt(r.mean.standard_error * r.mean.standard_error + r.gamma_integral->standard_error * r.gamma_integral->standard_error);
            EXPECT_NEAR(r.mean.value, r.gamma_integral->value, 4.0 * error) << "implied " << implied;
            EXPECT_NEAR(r.mean.value, r.gamma_integral->value, 0.05 * std::abs(r.gamma_integral->value)) << "implied " << implied;
            // Bought cheap (implied below realised): the buyer earns.
            EXPECT_EQ(r.mean.value > 0.0, implied < 0.2);
            EXPECT_GT(std::abs(r.mean.value), 10.0 * r.mean.standard_error);
        }
        // Hedged at the realised volatility: nothing on average, and no gap.
        const HedgingResult fair = run_hedging_backtest(blackScholesWorld(0.2, 0.2, 252, 4000));
        EXPECT_NEAR(fair.mean.value, 0.0, 4.0 * fair.mean.standard_error);
        EXPECT_EQ(fair.gamma_integral->value, 0.0);
    }

    // Acceptance criterion: in a world of stochastic volatility, the hedge of
    // the true model has the lowest standard deviation.
    //
    // Measured on 4000 paths of this world (63 rebalancings): Black-Scholes
    // delta at the implied volatility 1.059, skew-adjusted 0.977, Hull-White
    // 0.979, true model 0.973, each with a standard error of 0.012. The true
    // model is the lowest; the two corrected deltas come within half a
    // percent of it, and all three are 8 % below the Black-Scholes delta. This
    // test runs fewer paths: it asks the true model to be clearly below the
    // Black-Scholes delta and no worse than the corrected deltas, to 1 %.
    TEST(Hedging, TheTrueModelHedgesBest)
    {
        const Index rebalances = 42;
        const Index paths = 1200;
        const HedgingResult implied = run_hedging_backtest(hestonWorld(HedgeKind::BlackScholesImplied, rebalances, paths));
        const HedgingResult skew = run_hedging_backtest(hestonWorld(HedgeKind::SkewAdjusted, rebalances, paths));
        const HedgingResult truth = run_hedging_backtest(hestonWorld(HedgeKind::TrueModel, rebalances, paths));

        // The Hull-White coefficients are estimated on other paths.
        HedgingConfig training = hestonWorld(HedgeKind::BlackScholesImplied, rebalances, paths);
        training.seed = 99;
        HedgingConfig fitted = hestonWorld(HedgeKind::MinimumVariance, rebalances, paths);
        fitted.coefficients = fit_minimum_variance_delta(training);
        const HedgingResult minimumVariance = run_hedging_backtest(fitted);

        // Every run uses the same paths: the comparison is paired.
        const Real best = truth.standard_deviation.value;
        EXPECT_LT(best, 0.97 * implied.standard_deviation.value);
        EXPECT_LT(best, 1.01 * skew.standard_deviation.value);
        EXPECT_LT(best, 1.01 * minimumVariance.standard_deviation.value);
        // With a negative correlation between spot and volatility, the
        // Black-Scholes delta of a call is too high (section 11.4): both
        // corrections lower it, and both hedge better.
        EXPECT_LT(skew.standard_deviation.value, 0.97 * implied.standard_deviation.value);
        EXPECT_LT(minimumVariance.standard_deviation.value, 0.97 * implied.standard_deviation.value);
        EXPECT_LT(fitted.coefficients.a + fitted.coefficients.b * 0.5 + fitted.coefficients.c * 0.25, 0.0);

        // Bought at the model price: no hedge earns anything on average.
        for (const HedgingResult *r : {&implied, &skew, &truth, &minimumVariance})
        {
            EXPECT_NEAR(r->mean.value, 0.0, 4.0 * r->mean.standard_error);
            // Near expiry and away from the strike there is no time value
            // left to read a volatility from: a small share of the dates.
            EXPECT_GT(r->uncalibrated_steps, 0u);
            EXPECT_LT(r->uncalibrated_steps, rebalances * paths / 10);
        }
    }

    // Stochastic volatility leaves a risk that no delta removes: even the
    // true model stays above the noise floor of discrete hedging.
    TEST(Hedging, StochasticVolatilityLeavesMoreThanDiscretisationNoise)
    {
        const HedgingResult truth = run_hedging_backtest(hestonWorld(HedgeKind::TrueModel, 42, 600));
        EXPECT_GT(truth.standard_deviation.value, 1.2 * truth.discretisation_noise);
    }

    // Section 11.7. With a Black-Scholes delta hedge and a zero rate, the
    // hedged P&L is the change of the option's value minus the delta term:
    // gamma, theta, vega and the unexplained part add up to it.
    TEST(Hedging, PnlExplanationAddsUp)
    {
        HedgingConfig c = hestonWorld(HedgeKind::BlackScholesImplied, 42, 500);
        c.world.rate = 0.0;
        const HedgingResult r = run_hedging_backtest(c);
        const PnlExplanation &e = r.explanation;
        EXPECT_NEAR(e.gamma.value + e.theta.value + e.vega.value + e.unexplained.value, r.mean.value, 0.005 * r.premium);
        EXPECT_GT(e.gamma.value, 0.0);
        EXPECT_LT(e.theta.value, 0.0);
        // Volatility moves: vega carries part of the P&L from path to path.
        EXPECT_GT(e.vega.standard_error, 0.0);
        // What the greeks do not explain is small next to the moves of the
        // option they explain.
        EXPECT_LT(e.unexplained_step_deviation, 0.25 * e.option_step_deviation);
    }

    // In a Black-Scholes world gamma earns what theta costs.
    TEST(Hedging, GammaPaysForThetaInABlackScholesWorld)
    {
        HedgingConfig c = blackScholesWorld(0.2, 0.2, 252, 2000);
        c.world.rate = 0.0;
        const PnlExplanation e = run_hedging_backtest(c).explanation;
        EXPECT_GT(e.gamma.value, 0.0);
        EXPECT_NEAR(e.gamma.value + e.theta.value, 0.0, 0.05 * e.gamma.value);
    }

    // In a Black-Scholes world the volatility does not move: no vega P&L, and
    // the unexplained part shrinks as the hedge gets more frequent.
    TEST(Hedging, UnexplainedShrinksWithTheRebalancingInterval)
    {
        const HedgingResult coarse = run_hedging_backtest(blackScholesWorld(0.2, 0.2, 16, 1000));
        const HedgingResult fine = run_hedging_backtest(blackScholesWorld(0.2, 0.2, 256, 1000));
        EXPECT_EQ(coarse.explanation.vega.value, 0.0);
        const Real coarseShare = coarse.explanation.unexplained_step_deviation / coarse.explanation.option_step_deviation;
        const Real fineShare = fine.explanation.unexplained_step_deviation / fine.explanation.option_step_deviation;
        EXPECT_LT(fineShare, 0.5 * coarseShare);
    }

    // Costs: hedging more often cuts the noise and raises the bill (Leland
    // 1985). The mean P&L falls with the cost rate, and falls further when
    // the hedge is more frequent.
    TEST(Hedging, TransactionCostsGrowWithTheHedgingFrequency)
    {
        const auto mean = [](Index rebalances, Real cost)
        {
            HedgingConfig c = blackScholesWorld(0.2, 0.2, rebalances, 2000);
            c.cost_rate = cost;
            return run_hedging_backtest(c).mean.value;
        };
        const Real freeCoarse = mean(16, 0.0);
        const Real paidCoarse = mean(16, 0.002);
        const Real freeFine = mean(128, 0.0);
        const Real paidFine = mean(128, 0.002);
        EXPECT_LT(paidCoarse, freeCoarse - 0.05);
        EXPECT_LT(paidFine - freeFine, 1.5 * (paidCoarse - freeCoarse));
    }

    // Determinism: same seed, same P&L on every path, whatever the threads.
    TEST(Hedging, DoesNotDependOnTheNumberOfThreads)
    {
        HedgingConfig c = hestonWorld(HedgeKind::TrueModel, 21, 100);
        c.threads = 1;
        const HedgingResult one = run_hedging_backtest(c);
        c.threads = 7;
        const HedgingResult seven = run_hedging_backtest(c);
        EXPECT_EQ(one.pnl, seven.pnl);
        EXPECT_EQ(one.standard_deviation.value, seven.standard_deviation.value);
        c.seed += 1;
        EXPECT_NE(run_hedging_backtest(c).pnl, one.pnl);

        HedgingConfig fit = hestonWorld(HedgeKind::BlackScholesImplied, 21, 100);
        fit.threads = 1;
        const MinimumVarianceCoefficients a = fit_minimum_variance_delta(fit);
        fit.threads = 5;
        const MinimumVarianceCoefficients b = fit_minimum_variance_delta(fit);
        EXPECT_EQ(a.a, b.a);
        EXPECT_EQ(a.b, b.b);
        EXPECT_EQ(a.c, b.c);
    }

    // A put is hedged like a call: by parity the two P&L differ only by the
    // forward, which the hedge replicates exactly.
    TEST(Hedging, PutAndCallLeaveTheSamePnl)
    {
        HedgingConfig call = blackScholesWorld(0.2, 0.2, 32, 300);
        HedgingConfig put = call;
        put.option.is_call = false;
        const HedgingResult a = run_hedging_backtest(call);
        const HedgingResult b = run_hedging_backtest(put);
        for (Index p = 0; p < a.pnl.size(); ++p)
        {
            ASSERT_NEAR(a.pnl[p], b.pnl[p], 1e-8);
        }
    }

    TEST(Hedging, EveryFigureHasItsUncertaintyAndTheResultSaysWhatItIs)
    {
        const HedgingResult r = run_hedging_backtest(hestonWorld(HedgeKind::BlackScholesImplied, 21, 300));
        for (const Estimate *e : {&r.mean, &r.standard_deviation, &r.explanation.delta, &r.explanation.unexplained})
        {
            EXPECT_GT(e->standard_error, 0.0);
            EXPECT_LT(e->lower, e->upper);
            EXPECT_FALSE(e->method.empty());
            EXPECT_FALSE(e->convention.empty());
        }
        EXPECT_FALSE(r.gamma_integral.has_value());
        EXPECT_LT(r.quantile_01, r.quantile_05);
        EXPECT_LT(r.quantile_95, r.quantile_99);
        EXPECT_NE(r.convention.find("Heston"), std::string::npos);
        EXPECT_NE(r.convention.find("quantModeling"), std::string::npos);
        EXPECT_GT(r.premium, 0.0);
    }

    // The kurtosis of the P&L needs four paths: fewer are refused before the
    // simulation, by a message that names the argument.
    TEST(Hedging, NeedsFourPaths)
    {
        for (const Index paths : {0, 1, 2, 3})
        {
            const HedgingConfig c = blackScholesWorld(0.2, 0.2, 16, paths);
            for (const bool fit : {false, true})
            {
                try
                {
                    fit ? static_cast<void>(fit_minimum_variance_delta(c)) : static_cast<void>(run_hedging_backtest(c));
                    ADD_FAILURE() << paths << " paths accepted";
                }
                catch (const Error &e)
                {
                    EXPECT_NE(std::string(e.what()).find("4 paths"), std::string::npos) << e.what();
                }
            }
        }
        const HedgingResult r = run_hedging_backtest(blackScholesWorld(0.2, 0.2, 16, 4));
        EXPECT_EQ(r.pnl.size(), 4u);
        EXPECT_TRUE(std::isfinite(r.kurtosis));
    }

    // Hull and White (2017, section 5) estimate the coefficients separately for
    // puts and calls: those of one type do not hedge the other.
    TEST(Hedging, CoefficientsHedgeOnlyTheTypeTheyWereEstimatedOn)
    {
        for (const bool isCall : {true, false})
        {
            HedgingConfig c = hestonWorld(HedgeKind::MinimumVariance, 12, 50);
            c.option.is_call = isCall;
            c.coefficients = fit_minimum_variance_delta(c);
            EXPECT_EQ(c.coefficients.is_call, std::optional<bool>(isCall));
            EXPECT_NO_THROW(run_hedging_backtest(c));

            HedgingConfig other = c;
            other.option.is_call = !isCall;
            EXPECT_THROW(run_hedging_backtest(other), Error);
            HedgingConfig unknown = c;
            unknown.coefficients.is_call.reset();
            EXPECT_THROW(run_hedging_backtest(unknown), Error);
            // Another hedge does not read them.
            unknown.hedge = HedgeKind::BlackScholesImplied;
            EXPECT_NO_THROW(run_hedging_backtest(unknown));
        }
    }

    TEST(Hedging, RefusesInconsistentConfigurationsAndCancels)
    {
        HedgingConfig c = blackScholesWorld(0.2, 0.2, 16, 100);
        c.hedge_volatility = 0.0;
        EXPECT_THROW(run_hedging_backtest(c), Error);
        c = blackScholesWorld(0.2, 0.2, 0, 100);
        EXPECT_THROW(run_hedging_backtest(c), Error);
        c = hestonWorld(HedgeKind::TrueModel, 16, 100);
        c.world.heston.rho = 1.0;
        EXPECT_THROW(run_hedging_backtest(c), Error);
        c = blackScholesWorld(0.2, 0.2, 16, 100);
        c.option.strike = -1.0;
        EXPECT_THROW(run_hedging_backtest(c), Error);

        c = hestonWorld(HedgeKind::BlackScholesImplied, 21, 5000);
        std::atomic<bool> cancel{false};
        RunControl control;
        control.cancel = &cancel;
        control.progress = [&](double fraction)
        { cancel = fraction > 0.05; };
        EXPECT_THROW(run_hedging_backtest(c, control), Cancelled);
    }

    // Without costs the seller's P&L is the opposite of the buyer's, path by
    // path; with costs both pay them.
    TEST(Hedging, TheSellerHoldsTheOppositeAndPaysTheSameCosts)
    {
        for (const Real rate : {0.0, 0.002})
        {
            HedgingConfig c = hestonWorld(HedgeKind::BlackScholesImplied, 12, 200);
            c.cost_rate = rate;
            c.hedging_options = {{100.0, 0.5, true}};
            c.neutralize = NeutralGreeks::Vega;
            c.max_option_position = 10.0;
            c.option_cost_rate = 5.0 * rate;
            const HedgingResult buyer = run_hedging_backtest(c);
            c.side = HedgingSide::Seller;
            const HedgingResult seller = run_hedging_backtest(c);
            EXPECT_EQ(seller.premium, buyer.premium);
            EXPECT_EQ(seller.costs.value, buyer.costs.value);
            EXPECT_EQ(seller.costs.value > 0.0, rate > 0.0);
            EXPECT_EQ(seller.option_hedge->initial_quantities[0], -buyer.option_hedge->initial_quantities[0]);
            EXPECT_EQ(seller.option_hedge->explanation.vega.value, -buyer.option_hedge->explanation.vega.value);
            EXPECT_EQ(seller.explanation.vega.value, buyer.explanation.vega.value);
            EXPECT_NEAR(seller.mean.value + buyer.mean.value, -2.0 * buyer.costs.value, 1e-10);
            if (rate == 0.0)
            {
                for (Index p = 0; p < c.paths; ++p)
                {
                    EXPECT_EQ(seller.pnl[p], -buyer.pnl[p]);
                }
                EXPECT_NEAR(seller.step_error_autocorrelation, buyer.step_error_autocorrelation, 1e-12);
            }
        }
    }

    // The costs reported are what the P&L loses to them: the hedge does not
    // depend on the cost rate.
    TEST(Hedging, CostsAreWhatTheyTakeOffThePnl)
    {
        HedgingConfig c = hestonWorld(HedgeKind::SkewAdjusted, 20, 300);
        c.world.rate = 0.05;
        const HedgingResult free = run_hedging_backtest(c);
        c.cost_rate = 0.001;
        const HedgingResult costly = run_hedging_backtest(c);
        EXPECT_EQ(free.costs.value, 0.0);
        EXPECT_NEAR(costly.costs.value, free.mean.value - costly.mean.value, 1e-10);
    }

    // A margin placed at the risk-free rate makes the P&L acceptable in the
    // sense it claims.
    TEST(Hedging, MarginsMakeThePnlAcceptable)
    {
        HedgingConfig c = hestonWorld(HedgeKind::BlackScholesImplied, 20, 2000);
        c.world.rate = 0.05;
        c.side = HedgingSide::Seller;
        c.cost_rate = 0.001;
        c.loss_probability = 0.1;
        const HedgingResult r = run_hedging_backtest(c);
        const Real growth = std::exp(c.world.rate * c.option.maturity);
        const HedgingMargins &m = r.margins;
        EXPECT_NEAR(r.mean.value + growth * m.break_even.value, 0.0, 1e-12);
        Index losses = 0;
        for (const Real pnl : r.pnl)
        {
            losses += pnl + growth * m.loss_probability.value < 0.0 ? 1 : 0;
        }
        EXPECT_NEAR(static_cast<Real>(losses), 200.0, 1.0);
        std::vector<Real> sorted = r.pnl;
        std::sort(sorted.begin(), sorted.end());
        Real worst = 0.0;
        for (Index i = 0; i < 200; ++i)
        {
            worst += sorted[i] / 200.0;
        }
        EXPECT_NEAR(worst + growth * m.expected_shortfall.value, 0.0, 1e-10);
        EXPECT_LT(m.break_even.value, m.loss_probability.value);
        EXPECT_LT(m.loss_probability.value, m.expected_shortfall.value);
        for (const Estimate &e : {m.break_even, m.loss_probability, m.expected_shortfall})
        {
            EXPECT_LT(e.lower, e.value);
            EXPECT_GT(e.upper, e.value);
        }
    }

    // The intervals of the margins cover the value of a long run as often as
    // they say: 95 %, and at least 85 of 100 (a probability of 1e-4 below it).
    TEST(Hedging, IntervalsOfTheMarginsCover)
    {
        HedgingConfig c = blackScholesWorld(0.2, 0.2, 8, 100000);
        c.side = HedgingSide::Seller;
        const HedgingMargins truth = run_hedging_backtest(c).margins;
        c.paths = 1000;
        int quantiles = 0;
        int shortfalls = 0;
        for (std::uint64_t seed = 1000; seed < 1100; ++seed)
        {
            c.seed = seed;
            const HedgingMargins m = run_hedging_backtest(c).margins;
            quantiles += m.loss_probability.lower <= truth.loss_probability.value && truth.loss_probability.value <= m.loss_probability.upper ? 1 : 0;
            shortfalls += m.expected_shortfall.lower <= truth.expected_shortfall.value && truth.expected_shortfall.value <= m.expected_shortfall.upper ? 1 : 0;
        }
        EXPECT_GE(quantiles, 85);
        EXPECT_GE(shortfalls, 85);
    }

    // Leland, "Option Pricing and Replication with Transactions Costs", Journal
    // of Finance 40(5), 1985: hedged every dt at a cost c per unit traded (his k
    // is the round trip, 2c), an option costs its price at the variance
    // sigma^2 (1 + sqrt(2 / pi) 2c / (sigma sqrt(dt))). He leaves out the first
    // and the last trade: without dividends, each costs c S delta on average,
    // seen from inception.
    TEST(Hedging, BreakEvenMarginIsTheOneOfLeland)
    {
        for (const Index n : {25, 100})
        {
            HedgingConfig c = blackScholesWorld(0.2, 0.2, n, 20000);
            c.side = HedgingSide::Seller;
            c.cost_rate = 0.0005;
            const HedgingResult r = run_hedging_backtest(c);
            const auto price = [&](Real volatility)
            {
                HedgingConfig one = blackScholesWorld(volatility, volatility, 1, 4);
                return run_hedging_backtest(one).premium;
            };
            const Real dt = c.option.maturity / static_cast<Real>(n);
            const Real variance = 0.04 * (1.0 + std::sqrt(2.0 / std::numbers::pi) * 2.0 * c.cost_rate / (0.2 * std::sqrt(dt)));
            const Real delta = normal_cdf((0.02 + 0.5 * 0.04) * c.option.maturity / (0.2 * std::sqrt(c.option.maturity)));
            const Real expected = price(std::sqrt(variance)) - price(0.2) + 2.0 * c.cost_rate * c.world.spot * delta;
            EXPECT_NEAR(r.margins.break_even.value, expected, 4.0 * r.margins.break_even.standard_error + 0.03 * expected) << n;
        }
    }

    // On one grid, runs at several frequencies see the same paths: the option
    // pays the same, and so changes value by the same amount.
    TEST(Hedging, FrequenciesShareTheirPathsOnOneGrid)
    {
        HedgingConfig c = hestonWorld(HedgeKind::BlackScholesImplied, 24, 50);
        c.world.jumps = {1.0, -0.1, 0.1};
        const auto change = [](const HedgingResult &r)
        {
            const PnlExplanation &e = r.explanation;
            return e.delta.value + e.gamma.value + e.theta.value + e.vega.value + e.unexplained.value;
        };
        const HedgingResult alone = run_hedging_backtest(c);
        c.path_steps = 24;
        const HedgingResult fine = run_hedging_backtest(c);
        EXPECT_EQ(fine.pnl, alone.pnl);
        for (const Index n : {3, 12})
        {
            c.rebalances = n;
            EXPECT_NEAR(change(run_hedging_backtest(c)), change(fine), 1e-10) << n;
        }
        c.rebalances = 7;
        EXPECT_THROW(run_hedging_backtest(c), Error);
    }

    namespace
    {

        void expectSame(const HedgingResult &a, const HedgingResult &b, Real tolerance, const std::string &what)
        {
            ASSERT_EQ(a.pnl.size(), b.pnl.size());
            for (Index p = 0; p < a.pnl.size(); ++p)
            {
                ASSERT_NEAR(a.pnl[p], b.pnl[p], tolerance) << what << " path " << p;
            }
            EXPECT_NEAR(a.premium, b.premium, tolerance) << what;
            EXPECT_NEAR(a.standard_deviation.value, b.standard_deviation.value, tolerance) << what;
            EXPECT_NEAR(a.costs.value, b.costs.value, tolerance) << what;
            EXPECT_NEAR(a.explanation.vega.value, b.explanation.vega.value, tolerance) << what;
            EXPECT_EQ(a.convention, b.convention) << what;
        }

    } // namespace

    // A batch gives each run what it gives alone: the hedges, the frequencies on
    // one grid, the hedging options, in each world.
    TEST(HedgingBatchRuns, EachRunIsTheOneItWouldBeAlone)
    {
        for (const bool jumps : {false, true})
        {
            HedgingConfig base = hestonWorld(HedgeKind::BlackScholesImplied, 20, 300);
            base.path_steps = 40;
            base.cost_rate = 1e-3;
            base.side = HedgingSide::Seller;
            if (jumps)
            {
                base.world.jumps = {.intensity = 0.8, .mean = -0.08, .deviation = 0.12};
            }
            HedgingBatch batch;
            for (const HedgeKind hedge : {HedgeKind::BlackScholesFixed, HedgeKind::BlackScholesImplied, HedgeKind::SkewAdjusted, HedgeKind::TrueModel})
            {
                HedgingConfig run = base;
                run.hedge = hedge;
                run.hedge_volatility = hedge == HedgeKind::BlackScholesFixed ? 0.2 : 0.0;
                batch.runs.push_back(run);
            }
            for (const Index rebalances : {Index{5}, Index{40}})
            {
                HedgingConfig run = base;
                run.rebalances = rebalances;
                batch.runs.push_back(run);
            }
            HedgingConfig vega = base;
            vega.hedging_options = {{105.0, 0.5, true}};
            vega.neutralize = NeutralGreeks::Vega;
            vega.max_option_position = 10.0;
            batch.runs.push_back(vega);

            const HedgingBatchResult together = run_hedging_batch(batch);
            ASSERT_EQ(together.results.size(), batch.runs.size());
            EXPECT_FALSE(together.coefficients);
            for (Index i = 0; i < batch.runs.size(); ++i)
            {
                // A P&L adds up the rounding of every date: 1e-6 of a premium of 4.
                expectSame(together.results[i], run_hedging_backtest(batch.runs[i]), 1e-6, "run " + std::to_string(i) + (jumps ? " with jumps" : ""));
            }
        }
    }

    TEST(HedgingBatchRuns, EstimatesTheMinimumVarianceDeltaOnTheSamePrices)
    {
        HedgingConfig run = hestonWorld(HedgeKind::MinimumVariance, 20, 400);
        const HedgingBatchResult together = run_hedging_batch({.runs = {run}, .fit = HedgingBatch::Fit{.seed = 99, .rebalances = 20}});
        HedgingConfig fit = run;
        fit.seed = 99;
        const MinimumVarianceCoefficients alone = fit_minimum_variance_delta(fit);
        ASSERT_TRUE(together.coefficients);
        EXPECT_NEAR(together.coefficients->a, alone.a, 1e-7);
        EXPECT_NEAR(together.coefficients->b, alone.b, 1e-7);
        EXPECT_NEAR(together.coefficients->c, alone.c, 1e-7);
        run.coefficients = alone;
        expectSame(together.results.front(), run_hedging_backtest(run), 1e-6, "minimum variance");
    }

    TEST(HedgingBatchRuns, DoesNotDependOnTheNumberOfThreads)
    {
        HedgingBatch batch{.runs = {hestonWorld(HedgeKind::SkewAdjusted, 20, 300), hestonWorld(HedgeKind::TrueModel, 20, 300)}, .fit = std::nullopt};
        for (HedgingConfig &run : batch.runs)
        {
            run.threads = 1;
        }
        const HedgingBatchResult one = run_hedging_batch(batch);
        for (HedgingConfig &run : batch.runs)
        {
            run.threads = 7;
        }
        const HedgingBatchResult seven = run_hedging_batch(batch);
        for (Index i = 0; i < 2; ++i)
        {
            EXPECT_EQ(one.results[i].pnl, seven.results[i].pnl);
        }
    }

    TEST(HedgingBatchRuns, RefusesRunsThatShareNoMarket)
    {
        const HedgingConfig run = hestonWorld(HedgeKind::BlackScholesImplied, 20, 100);
        EXPECT_THROW(run_hedging_batch({}), Error);
        const auto refused = [&](auto change)
        {
            HedgingConfig other = run;
            change(other);
            EXPECT_THROW(run_hedging_batch({.runs = {run, other}, .fit = std::nullopt}), Error);
        };
        refused([](HedgingConfig &c)
                { c.seed = 2; });
        refused([](HedgingConfig &c)
                { c.paths = 101; });
        refused([](HedgingConfig &c)
                { c.rebalances = 10; });
        refused([](HedgingConfig &c)
                { c.option.strike = 101.0; });
        refused([](HedgingConfig &c)
                { c.world.heston.xi = 0.4; });
        // In sample, the estimated delta would flatter itself.
        EXPECT_THROW(run_hedging_batch({.runs = {run}, .fit = HedgingBatch::Fit{.seed = run.seed, .rebalances = 20}}), Error);
        std::atomic<bool> stop{true};
        EXPECT_THROW(run_hedging_batch({.runs = {run}, .fit = std::nullopt}, {.progress = {}, .cancel = &stop}), Cancelled);
    }

} // namespace quantBacktest
