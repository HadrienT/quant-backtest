#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/random.hpp"
#include "quantBacktest/risk_models/bias_statistic.hpp"
#include "quantBacktest/risk_models/factor_risk.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

#if defined(__SANITIZE_ADDRESS__)
        constexpr bool kSanitized = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
        constexpr bool kSanitized = true;
#else
        constexpr bool kSanitized = false;
#endif
#else
        constexpr bool kSanitized = false;
#endif

        // The sanitizer build runs a hundred times slower and looks for memory
        // errors, not for a bias: the statistical tests run there on a sample
        // too small to conclude, and only the optimised builds hold their
        // bounds.
        constexpr Index sample(Index full, Index sanitized)
        {
            return kSanitized ? sanitized : full;
        }

        struct WorldConfig
        {
            Index assets = 120;
            Index periods = 1000;
            Index industries = 6;
            Index styles = 3;
            std::uint64_t seed = 1;
            Real specific = 0.015;
            /// Moving average of the factor returns: f[t] = e[t] + theta e[t-1].
            Real theta = 0.0;
        };

        // A market whose risk is known: r[t] = X[t-1] f[t] + u[t], with
        // Gaussian factors of covariance F and Gaussian specific returns of
        // volatility delta. Market values wander and styles revert slowly, so
        // the exposures move every period.
        struct World
        {
            WorldConfig config;
            Index factors = 0;
            std::vector<Real> returns;
            std::vector<Real> equity;
            std::vector<std::int32_t> industries;
            std::vector<Real> styles;
            /// periods x assets x factors.
            std::vector<Real> exposures;
            std::vector<Real> loadings; // F = L L', factors x factors
            std::vector<Real> delta;

            explicit World(const WorldConfig &c)
                : config(c), factors(1 + c.industries + c.styles)
            {
                const Index n = c.assets;
                const Index k = factors;
                Random random(c.seed);
                returns.assign(c.periods * n, 0.0);
                equity.resize(c.periods * n);
                industries.resize(c.periods * n);
                styles.resize(c.periods * n * c.styles);
                exposures.assign(c.periods * n * k, 0.0);
                for (Index i = 0; i < n; ++i)
                {
                    delta.push_back(c.specific * std::exp(0.35 * random.normal()));
                }
                // Row k of L: a volatility times a unit vector, half common.
                loadings.assign(k * k, 0.0);
                for (Index a = 0; a < k; ++a)
                {
                    const Real volatility = a == 0 ? 0.010 : (a <= c.industries ? 0.004 + 0.004 * random.uniform() : 0.0015 + 0.0025 * random.uniform());
                    Real norm = 0.0;
                    for (Index b = 0; b <= a; ++b)
                    {
                        loadings[a * k + b] = b == a ? 1.0 : 0.25 * random.normal();
                        norm += loadings[a * k + b] * loadings[a * k + b];
                    }
                    for (Index b = 0; b <= a; ++b)
                    {
                        loadings[a * k + b] *= volatility / std::sqrt(norm);
                    }
                }
                std::vector<Real> logEquity(n);
                for (Real &x : logEquity)
                {
                    x = random.normal();
                }
                std::vector<Real> before(k, 0.0);
                for (Index t = 0; t < c.periods; ++t)
                {
                    if (t > 0)
                    {
                        std::vector<Real> shock(k, 0.0);
                        for (Index b = 0; b < k; ++b)
                        {
                            const Real z = random.normal();
                            for (Index a = b; a < k; ++a)
                            {
                                shock[a] += loadings[a * k + b] * z;
                            }
                        }
                        for (Index i = 0; i < n; ++i)
                        {
                            Real r = delta[i] * random.normal();
                            for (Index a = 0; a < k; ++a)
                            {
                                r += exposures[((t - 1) * n + i) * k + a] * (shock[a] + c.theta * before[a]);
                            }
                            returns[t * n + i] = r;
                        }
                        before = shock;
                    }
                    for (Index i = 0; i < n; ++i)
                    {
                        logEquity[i] += t > 0 ? 0.01 * random.normal() : 0.0;
                        equity[t * n + i] = std::exp(logEquity[i]);
                        industries[t * n + i] = static_cast<std::int32_t>(i % c.industries);
                        exposures[(t * n + i) * k] = 1.0;
                        exposures[(t * n + i) * k + 1 + i % c.industries] = 1.0;
                        for (Index s = 0; s < c.styles; ++s)
                        {
                            Real &x = styles[(t * n + i) * c.styles + s];
                            x = t == 0 ? random.normal() : 0.99 * styles[((t - 1) * n + i) * c.styles + s] + std::sqrt(1.0 - 0.99 * 0.99) * random.normal();
                        }
                    }
                    for (Index s = 0; s < c.styles; ++s)
                    {
                        Real total = 0.0;
                        Real weighted = 0.0;
                        Real mean = 0.0;
                        Real square = 0.0;
                        for (Index i = 0; i < n; ++i)
                        {
                            const Real x = styles[(t * n + i) * c.styles + s];
                            total += equity[t * n + i];
                            weighted += equity[t * n + i] * x;
                            mean += x / static_cast<Real>(n);
                            square += x * x / static_cast<Real>(n);
                        }
                        for (Index i = 0; i < n; ++i)
                        {
                            exposures[(t * n + i) * k + 1 + c.industries + s] =
                                (styles[(t * n + i) * c.styles + s] - weighted / total) / std::sqrt(square - mean * mean);
                        }
                    }
                }
            }

            FactorMarket market() const
            {
                FactorMarket m;
                m.returns = {returns.data(), config.periods, config.assets};
                m.market_equity = {equity.data(), config.periods, config.assets};
                m.industries = industries;
                m.styles = styles;
                m.style_count = config.styles;
                return m;
            }

            /// The true volatility of the return that follows row t.
            Real volatility(Index t, std::span<const Real> w) const
            {
                Real variance = 0.0;
                for (Index b = 0; b < factors; ++b)
                {
                    Real loading = 0.0;
                    for (Index i = 0; i < config.assets; ++i)
                    {
                        for (Index a = b; a < factors; ++a)
                        {
                            loading += w[i] * exposures[(t * config.assets + i) * factors + a] * loadings[a * factors + b];
                        }
                    }
                    variance += loading * loading * (1.0 + config.theta * config.theta);
                }
                for (Index i = 0; i < config.assets; ++i)
                {
                    variance += w[i] * w[i] * delta[i] * delta[i];
                }
                return std::sqrt(variance);
            }
        };

        FactorRiskConfig usual()
        {
            FactorRiskConfig c;
            c.lookback = 500;
            c.volatility_half_life = 126.0;
            c.correlation_half_life = 252.0;
            c.specific_half_life = 126.0;
            c.minimum_observations = 60;
            return c;
        }

        // Equal weights; long 20 assets; long one industry, short another;
        // long 15 assets, short 15.
        std::vector<Real> given_portfolios(const World &world, Index &count)
        {
            const Index n = world.config.assets;
            count = 4;
            std::vector<Real> w(count * n, 0.0);
            for (Index i = 0; i < n; ++i)
            {
                w[i] = 1.0 / static_cast<Real>(n);
                w[n + i] = i < 20 ? 0.05 : 0.0;
                w[2 * n + i] = world.industries[i] == 0 ? 0.05 : (world.industries[i] == 1 ? -0.05 : 0.0);
                w[3 * n + i] = i < 15 ? 1.0 / 15.0 : (i < 30 ? -1.0 / 15.0 : 0.0);
            }
            return w;
        }

        // Constant, random, and the first style: 3 rows.
        std::vector<Real> test_alphas(const World &world)
        {
            const Index n = world.config.assets;
            std::vector<Real> alphas(3 * n, 1.0);
            Random random(world.config.seed, 7);
            for (Index i = 0; i < n; ++i)
            {
                alphas[n + i] = random.normal();
                alphas[2 * n + i] = world.styles[i * world.config.styles];
            }
            return alphas;
        }

        std::vector<Real> dense_covariance(const FactorRiskModel &m)
        {
            std::vector<Real> v(m.assets * m.assets, 0.0);
            for (Index i = 0; i < m.assets; ++i)
            {
                for (Index j = 0; j < m.assets; ++j)
                {
                    for (Index a = 0; a < m.factors; ++a)
                    {
                        for (Index b = 0; b < m.factors; ++b)
                        {
                            v[i * m.assets + j] += m.exposures[i * m.factors + a] * m.covariance_view()(a, b) * m.exposures[j * m.factors + b];
                        }
                    }
                }
                v[i * m.assets + i] += m.specific_volatility[i] * m.specific_volatility[i];
            }
            return v;
        }

    } // namespace

    TEST(BiasStatistic, IsTheDeviationOfTheStandardisedReturns)
    {
        // z = 1, -2, 1.5, 0: mean 0.125, squares around it 7.1875, ten times.
        std::vector<Real> returns;
        std::vector<Real> volatilities;
        for (int k = 0; k < 10; ++k)
        {
            returns.insert(returns.end(), {0.01, -0.02, 0.03, 0.0});
            volatilities.insert(volatilities.end(), {0.01, 0.01, 0.02, 0.03});
        }
        const Estimate b = bias_statistic(returns, volatilities, {});
        EXPECT_NEAR(b.value, std::sqrt(71.875 / 39.0), 1e-14);
        std::vector<Real> doubled = volatilities;
        for (Real &x : doubled)
        {
            x *= 2.0;
        }
        const Estimate half = bias_statistic(returns, doubled, {});
        EXPECT_NEAR(half.value, 0.5 * b.value, 1e-14);
        EXPECT_NEAR(half.standard_error, 0.5 * b.standard_error, 1e-14);
        EXPECT_THROW(bias_statistic(returns, std::vector<Real>(39, 1.0), {}), Error);
        EXPECT_THROW(bias_statistic(returns, std::vector<Real>(40, 0.0), {}), Error);
        EXPECT_THROW(bias_statistic(std::vector<Real>(40, 0.01), std::vector<Real>(40, 1.0), {}), Error);
        EXPECT_THROW(bias_statistic(returns, volatilities, {.newey_west_lags = 40}), Error);
        EXPECT_THROW(bias_statistic(std::span<const Real>(returns).first(29), std::span<const Real>(volatilities).first(29), {}), Error);
    }

    // Exact forecasts: the interval holds 1 about as often as it says, with
    // normal returns and with fat tails (Student, 8 degrees of freedom), where
    // the interval 1 +- sqrt(2 / T) of the reference is too narrow.
    TEST(BiasStatistic, IntervalCoversOneUnderExactForecasts)
    {
        const Index periods = 1000;
        const int draws = 1000;
        const std::vector<Real> volatilities(periods, 0.01);
        for (const bool fat : {false, true})
        {
            int covered = 0;
            int reference = 0;
            for (int draw = 0; draw < draws; ++draw)
            {
                Random random(fat ? 12 : 11, static_cast<std::uint64_t>(draw));
                std::vector<Real> returns(periods);
                for (Real &r : returns)
                {
                    Real scale = 1.0;
                    if (fat)
                    {
                        Real chi = 0.0;
                        for (int k = 0; k < 8; ++k)
                        {
                            chi += std::pow(random.normal(), 2);
                        }
                        scale = std::sqrt(6.0 / chi);
                    }
                    r = 0.01 * scale * random.normal();
                }
                const Estimate b = bias_statistic(returns, volatilities, {});
                covered += b.lower <= 1.0 && 1.0 <= b.upper ? 1 : 0;
                reference += std::abs(b.value - 1.0) <= std::sqrt(2.0 / static_cast<Real>(periods)) ? 1 : 0;
            }
            EXPECT_GE(covered, 0.92 * draws);
            EXPECT_LE(covered, 0.975 * draws);
            if (fat)
            {
                EXPECT_LT(reference, covered);
            }
        }
    }

    // Without specific returns the regression gives back the factor returns,
    // up to the industry constraint, and there is no specific risk left.
    TEST(FactorRisk, RecoversFactorsWithoutNoise)
    {
        WorldConfig c;
        c.periods = 80;
        c.specific = 1e-12;
        const World world(c);
        FactorRiskConfig config = usual();
        config.lookback = 79;
        config.volatility_half_life = config.correlation_half_life = config.specific_half_life = 1e9;
        const FactorRiskModel m = factor_risk_model(world.market(), 79, config);
        const Index n = c.assets;
        for (Index t = 1; t < c.periods; ++t)
        {
            Real constraint = 0.0;
            for (Index i = 0; i < n; ++i)
            {
                Real fitted = 0.0;
                for (Index k = 0; k < m.factors; ++k)
                {
                    fitted += world.exposures[((t - 1) * n + i) * m.factors + k] * m.factor_returns[(t - 1) * m.factors + k];
                }
                EXPECT_NEAR(fitted, world.returns[t * n + i], 1e-10);
                constraint += world.equity[(t - 1) * n + i] * m.factor_returns[(t - 1) * m.factors + 1 + i % c.industries];
            }
            EXPECT_NEAR(constraint, 0.0, 1e-10);
        }
        EXPECT_LT(*std::max_element(m.specific_volatility.begin(), m.specific_volatility.end()), 1e-11);
        for (Index i = 0; i < n * m.factors; ++i)
        {
            EXPECT_NEAR(m.exposures[i], world.exposures[79 * n * m.factors + i], 1e-9);
        }
    }

    // The acceptance test of ADR-025, in two parts. On a market whose risk is
    // known, the forecasts are first held against the true volatility, which
    // has no sampling noise, over independent markets: portfolios that hold
    // the market, industries or single assets, then optimized ones (minimum
    // variance, a random alpha, an alpha that is a style).
    TEST(FactorRisk, ForecastsTheKnownRiskOfAMarket)
    {
        const Index worlds = sample(60, 2);
        std::vector<Real> mean(7, 0.0);
        std::vector<Real> square(7, 0.0);
        for (Index s = 0; s < worlds; ++s)
        {
            WorldConfig c;
            c.seed = 100 + s;
            c.periods = 501;
            const World world(c);
            const FactorRiskModel m = factor_risk_model(world.market(), 500, usual());
            Index count = 0;
            std::vector<Real> w = given_portfolios(world, count);
            const std::vector<Real> alphas = test_alphas(world);
            for (Index a = 0; a < 3; ++a)
            {
                const std::vector<Real> built = optimized_weights(m, std::span<const Real>(alphas).subspan(a * c.assets, c.assets));
                w.insert(w.end(), built.begin(), built.end());
            }
            for (Index p = 0; p < mean.size(); ++p)
            {
                const std::span<const Real> held = std::span<const Real>(w).subspan(p * c.assets, c.assets);
                const Real ratio = std::pow(world.volatility(500, held) / portfolio_risk(m, held).volatility, 2);
                mean[p] += ratio / static_cast<Real>(worlds);
                square[p] += ratio * ratio / static_cast<Real>(worlds);
            }
        }
        if (kSanitized)
        {
            return;
        }
        for (Index p = 0; p < mean.size(); ++p)
        {
            const Real error = std::sqrt((square[p] - mean[p] * mean[p]) / static_cast<Real>(worlds - 1));
            RecordProperty("known_" + std::to_string(p), std::to_string(std::sqrt(mean[p])) + " se " + std::to_string(0.5 * error));
            // The square root of the mean ratio is the bias statistic of an
            // endless sample. An optimizer picks the errors of the model, so
            // its risk stays a few percent too low (ADR-025 gives the figures).
            EXPECT_NEAR(std::sqrt(mean[p]), 1.0, p < 4 ? 0.025 : 0.06) << "portfolio " << p;
            EXPECT_LT(0.5 * error, 0.012) << "portfolio " << p;
        }
    }

    // Then the bias statistic itself, on the returns that follow.
    TEST(FactorRisk, BiasStatisticIsOneOnAMarketOfKnownRisk)
    {
        WorldConfig c;
        c.assets = 80;
        c.industries = 4;
        c.periods = sample(1001, 431);
        const World world(c);
        Index count = 0;
        const std::vector<Real> given = given_portfolios(world, count);
        const std::vector<Real> alphas = test_alphas(world);
        FactorRiskBacktestConfig config;
        config.model = usual();
        config.model.lookback = 400;
        config.model.eigenfactor_simulations = 10;
        config.first = 400;
        config.threads = 4;
        const FactorRiskBacktest r = factor_risk_backtest(world.market(), {given, count, false}, {alphas, 3, false}, config);
        ASSERT_EQ(r.as_of.size(), c.periods - 401);
        ASSERT_EQ(r.bias.size(), 7u);
        for (Index p = 0; p < r.bias.size(); ++p)
        {
            RecordProperty("bias_" + std::to_string(p), std::to_string(r.bias[p].value) + " se " + std::to_string(r.bias[p].standard_error));
            EXPECT_EQ(r.omitted[p], 0u);
            if (kSanitized)
            {
                continue;
            }
            EXPECT_LT(r.bias[p].standard_error, 0.04);
            EXPECT_NEAR(r.bias[p].value, 1.0, 3.0 * r.bias[p].standard_error) << "portfolio " << p;
        }
    }

    // The part that departs from the reference: the portfolio that earns the
    // return of a style holds specific risk, which a covariance of estimated
    // factor returns counts a second time.
    TEST(FactorRisk, DoesNotCountTheNoiseOfTheFactorReturnsTwice)
    {
        Real corrected = 0.0;
        Real twice = 0.0;
        const Index worlds = sample(10, 1);
        for (Index s = 0; s < worlds; ++s)
        {
            WorldConfig c;
            c.assets = 60;
            c.industries = 4;
            c.styles = 1;
            c.periods = 501;
            c.seed = 300 + s;
            const World world(c);
            const Index n = c.assets;
            FactorRiskConfig config = usual();
            const FactorRiskModel m = factor_risk_model(world.market(), 500, config);
            // The weights of the style in the regression of the next period:
            // the residual of the style on the other factors, by projection.
            std::vector<Real> w(n);
            std::vector<Real> x(n);
            for (Index i = 0; i < n; ++i)
            {
                x[i] = m.exposures[i * m.factors + m.factors - 1];
            }
            for (Index j = 0; j < c.industries; ++j)
            {
                Real total = 0.0;
                Real mean = 0.0;
                for (Index i = j; i < n; i += c.industries)
                {
                    total += std::sqrt(world.equity[500 * n + i]);
                    mean += std::sqrt(world.equity[500 * n + i]) * x[i];
                }
                for (Index i = j; i < n; i += c.industries)
                {
                    w[i] = std::sqrt(world.equity[500 * n + i]) * (x[i] - mean / total);
                }
            }
            const Real unit = std::inner_product(w.begin(), w.end(), x.begin(), 0.0);
            for (Real &v : w)
            {
                v /= unit;
            }
            const PortfolioRisk risk = portfolio_risk(m, w);
            const Real truth = std::pow(world.volatility(500, w), 2);
            corrected += truth / std::pow(risk.volatility, 2) / static_cast<Real>(worlds);
            Real raw = 0.0;
            Real weights = 0.0;
            for (Index t = 0; t < 500; ++t)
            {
                const Real decay = std::exp2(-static_cast<Real>(499 - t) / config.volatility_half_life);
                raw += decay * std::pow(m.factor_returns[t * m.factors + m.factors - 1], 2);
                weights += decay;
            }
            twice += truth / (raw / weights + std::pow(risk.specific_volatility, 2)) / static_cast<Real>(worlds);
        }
        if (kSanitized)
        {
            return;
        }
        EXPECT_NEAR(corrected, 1.0, 0.08);
        EXPECT_LT(twice, 0.8);
    }

    // Short half-lives: the optimizer finds the errors of the covariance, and
    // the adjustment takes part of the bias off.
    TEST(FactorRisk, EigenfactorAdjustmentRaisesTheRiskOfOptimizedPortfolios)
    {
        Real without = 0.0;
        Real with = 0.0;
        const Index worlds = sample(20, 1);
        for (Index s = 0; s < worlds; ++s)
        {
            WorldConfig c;
            c.assets = 200;
            c.periods = 201;
            c.seed = 500 + s;
            c.specific = 0.004;
            const World world(c);
            FactorRiskConfig config = usual();
            config.lookback = 200;
            config.volatility_half_life = 40.0;
            config.correlation_half_life = 40.0;
            for (const Index simulations : {Index{0}, Index{50}})
            {
                config.eigenfactor_simulations = simulations;
                const FactorRiskModel m = factor_risk_model(world.market(), 200, config);
                const std::vector<Real> w = optimized_weights(m, std::vector<Real>(c.assets, 1.0));
                const Real ratio = std::pow(world.volatility(200, w) / portfolio_risk(m, w).volatility, 2) / static_cast<Real>(worlds);
                (simulations == 0 ? without : with) += ratio;
            }
        }
        RecordProperty("without", std::to_string(without));
        RecordProperty("with", std::to_string(with));
        if (kSanitized)
        {
            return;
        }
        EXPECT_GT(without, 1.0);
        EXPECT_LT(std::abs(with - 1.0), std::abs(without - 1.0));
    }

    // Returns that carry over from one period to the next: without lags the
    // risk of a week is under-forecast.
    TEST(FactorRisk, LagsForecastTheRiskOfALongerHorizon)
    {
        WorldConfig c;
        c.periods = sample(3000, 671);
        c.assets = 60;
        c.industries = 3;
        c.styles = 1;
        c.theta = 0.6;
        const World world(c);
        const std::vector<Real> w(c.assets, 1.0 / static_cast<Real>(c.assets));
        FactorRiskBacktestConfig config;
        config.model = usual();
        config.first = 500;
        config.horizon = 5;
        config.threads = 4;
        const Estimate naive = factor_risk_backtest(world.market(), {w, 1, false}, {}, config).bias[0];
        config.model.volatility_lags = 5;
        config.model.correlation_lags = 5;
        const Estimate lagged = factor_risk_backtest(world.market(), {w, 1, false}, {}, config).bias[0];
        if (kSanitized)
        {
            return;
        }
        EXPECT_GT(naive.lower, 1.0);
        EXPECT_NEAR(lagged.value, 1.0, 3.0 * lagged.standard_error);
    }

    TEST(FactorRisk, NothingAfterTheDateChangesTheModel)
    {
        WorldConfig c;
        c.periods = 160;
        World world(c);
        FactorRiskConfig config = usual();
        config.lookback = 100;
        config.regime_lookback = 30;
        config.regime_half_life = 10.0;
        config.eigenfactor_simulations = 5;
        const FactorRiskModel before = factor_risk_model(world.market(), 130, config);
        const Index cut = 131 * c.assets;
        Random random(9);
        for (Index k = cut; k < c.periods * c.assets; ++k)
        {
            world.returns[k] = random.normal();
            world.equity[k] = std::exp(random.normal());
            world.industries[k] = static_cast<std::int32_t>(random.uniform_index(9));
        }
        for (Index k = cut * c.styles; k < world.styles.size(); ++k)
        {
            world.styles[k] = random.normal();
        }
        const FactorRiskModel after = factor_risk_model(world.market(), 130, config);
        EXPECT_EQ(before.factor_covariance, after.factor_covariance);
        EXPECT_EQ(before.specific_volatility, after.specific_volatility);
        EXPECT_EQ(before.exposures, after.exposures);
        EXPECT_NE(before.factor_multiplier, 1.0);
    }

    TEST(FactorRisk, BacktestIsTheModelOfEachDateWhateverTheThreads)
    {
        WorldConfig c;
        c.assets = 60;
        c.industries = 3;
        c.periods = 151;
        const World world(c);
        Index count = 0;
        const std::vector<Real> w = given_portfolios(world, count);
        const std::vector<Real> alpha(c.assets, 1.0);
        FactorRiskBacktestConfig config;
        config.model = usual();
        config.model.lookback = 100;
        config.model.regime_lookback = 20;
        config.model.regime_half_life = 10.0;
        config.model.eigenfactor_simulations = 5;
        config.first = 120;
        const FactorRiskBacktest one = factor_risk_backtest(world.market(), {w, count, false}, {alpha, 1, false}, config);
        config.threads = 4;
        const FactorRiskBacktest four = factor_risk_backtest(world.market(), {w, count, false}, {alpha, 1, false}, config);
        EXPECT_EQ(one.volatility, four.volatility);
        EXPECT_EQ(one.realized, four.realized);
        const FactorRiskModel m = factor_risk_model(world.market(), 130, config.model);
        for (Index p = 0; p < count; ++p)
        {
            EXPECT_EQ(portfolio_risk(m, std::span<const Real>(w).subspan(p * c.assets, c.assets)).volatility, one.volatility[10 * one.portfolios + p]);
        }
        // The same weights given date by date.
        std::vector<Real> dated;
        for (Index p = 0; p < count; ++p)
        {
            for (Index t = 0; t < c.periods; ++t)
            {
                dated.insert(dated.end(), w.begin() + static_cast<std::ptrdiff_t>(p * c.assets), w.begin() + static_cast<std::ptrdiff_t>((p + 1) * c.assets));
            }
        }
        EXPECT_EQ(one.volatility, factor_risk_backtest(world.market(), {dated, count, true}, {alpha, 1, false}, config).volatility);
    }

    TEST(FactorRisk, ContributionsSumAndTheOptimizedPortfolioIsOptimal)
    {
        WorldConfig c;
        c.assets = 40;
        c.industries = 3;
        c.periods = 201;
        const World world(c);
        FactorRiskConfig config = usual();
        config.lookback = 200;
        const FactorRiskModel m = factor_risk_model(world.market(), 200, config);
        const std::vector<Real> v = dense_covariance(m);
        std::vector<Real> alpha(c.assets);
        Random random(3);
        for (Real &a : alpha)
        {
            a = random.normal();
        }
        const std::vector<Real> w = optimized_weights(m, alpha);
        const PortfolioRisk risk = portfolio_risk(m, w);
        // V w is proportional to alpha, and the risk is that of the full matrix.
        Real variance = 0.0;
        std::vector<Real> marginal(c.assets, 0.0);
        for (Index i = 0; i < c.assets; ++i)
        {
            for (Index j = 0; j < c.assets; ++j)
            {
                marginal[i] += v[i * c.assets + j] * w[j];
            }
            variance += w[i] * marginal[i];
        }
        for (Index i = 0; i < c.assets; ++i)
        {
            EXPECT_NEAR(marginal[i] / marginal[0], alpha[i] / alpha[0], 1e-8);
            EXPECT_NEAR(risk.asset_contributions[i], w[i] * marginal[i] / risk.volatility, 1e-14);
        }
        EXPECT_NEAR(risk.volatility, std::sqrt(variance), 1e-14);
        const Real factors = std::accumulate(risk.factor_contributions.begin(), risk.factor_contributions.end(), 0.0);
        EXPECT_NEAR(factors + risk.specific_contribution, risk.volatility, 1e-14);
        EXPECT_NEAR(std::accumulate(risk.asset_contributions.begin(), risk.asset_contributions.end(), 0.0), risk.volatility, 1e-14);
        EXPECT_NEAR(std::accumulate(w.begin(), w.end(), 0.0, [](Real s, Real x)
                                    { return s + std::abs(x); }),
                    1.0, 1e-12);
    }

    // The unit of the market values and the units of the styles say nothing.
    TEST(FactorRisk, IsInvariantToUnits)
    {
        WorldConfig c;
        c.periods = 101;
        World world(c);
        FactorRiskConfig config = usual();
        config.lookback = 100;
        const FactorRiskModel a = factor_risk_model(world.market(), 100, config);
        for (Real &x : world.equity)
        {
            x *= 1e9;
        }
        for (Real &x : world.styles)
        {
            x = 5.0 + 100.0 * x;
        }
        const FactorRiskModel b = factor_risk_model(world.market(), 100, config);
        for (Index i = 0; i < c.assets; ++i)
        {
            EXPECT_NEAR(b.specific_volatility[i] / a.specific_volatility[i], 1.0, 1e-8);
        }
        for (Index k = 0; k < a.factor_covariance.size(); ++k)
        {
            EXPECT_NEAR(a.factor_covariance[k], b.factor_covariance[k], 1e-12);
        }
    }

    // Nothing is filled in: an asset without data on the date has no risk, one
    // listed lately takes the specific risk of the others, and a holding
    // without a return leaves the forecast out, counted.
    TEST(FactorRisk, MissingDataAreDeclared)
    {
        WorldConfig c;
        c.assets = 60;
        c.industries = 3;
        c.periods = 190;
        World world(c);
        const Index n = c.assets;
        for (Index t = 0; t < 140; ++t)
        {
            world.returns[t * n + 7] = kNaN;
        }
        world.equity[150 * n + 9] = kNaN;
        world.returns[156 * n + 11] = kNaN;
        FactorRiskConfig config = usual();
        config.lookback = 100;
        const FactorRiskModel m = factor_risk_model(world.market(), 150, config);
        EXPECT_EQ(m.structural[7], 1);
        EXPECT_GT(m.specific_volatility[7], 0.5 * c.specific);
        EXPECT_LT(m.specific_volatility[7], 2.0 * c.specific);
        EXPECT_EQ(std::accumulate(m.structural.begin(), m.structural.end(), 0), 1);
        EXPECT_TRUE(std::isnan(m.specific_volatility[9]));
        std::vector<Real> w(n, 0.0);
        w[9] = 1.0;
        EXPECT_THROW(portfolio_risk(m, w), Error);
        EXPECT_EQ(optimized_weights(m, std::vector<Real>(n, 1.0))[9], 0.0);

        FactorRiskBacktestConfig backtest;
        backtest.model = config;
        backtest.first = 145;
        w[11] = 1.0;
        const FactorRiskBacktest r = factor_risk_backtest(world.market(), {w, 1, false}, {}, backtest);
        // Not covered at row 150, no return at row 156.
        EXPECT_EQ(r.omitted[0], 1u);
        EXPECT_EQ(r.unrealized[0], 1u);
        EXPECT_TRUE(std::isnan(r.volatility[5]));
        EXPECT_GT(r.volatility[10], 0.0);
        EXPECT_TRUE(std::isnan(r.realized[10]));
    }

    TEST(FactorRisk, RefusesWhatItCannotEstimate)
    {
        WorldConfig c;
        c.periods = 101;
        const World good(c);
        FactorRiskConfig config = usual();
        config.lookback = 100;
        EXPECT_NO_THROW(factor_risk_model(good.market(), 100, config));
        EXPECT_THROW(factor_risk_model(good.market(), 99, config), Error);
        EXPECT_THROW(factor_risk_model(good.market(), 101, config), Error);
        EXPECT_THROW(factor_risk_model(good.market(), 100, {}), Error);

        World empty = good; // industry 2 disappears one day
        World alone = good; // industry 2 keeps a single asset
        World same = good;  // two styles say the same thing
        World negative = good;
        for (Index i = 2; i < c.assets; i += c.industries)
        {
            empty.industries[50 * c.assets + i] = -1;
            for (Index t = 0; t < c.periods && i > 2; ++t)
            {
                alone.industries[t * c.assets + i] = -1;
            }
        }
        for (Index k = 0; k < same.styles.size(); k += c.styles)
        {
            same.styles[k + 1] = 3.0 * same.styles[k] - 1.0;
        }
        negative.equity[5] = 0.0;
        for (const World *w : {&empty, &alone, &same, &negative})
        {
            EXPECT_THROW(factor_risk_model(w->market(), 100, config), Error);
        }
    }

} // namespace quantBacktest
