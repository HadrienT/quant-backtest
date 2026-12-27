#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/covariance.hpp"
#include "quantBacktest/construction/grid.hpp"
#include "quantBacktest/construction/optimizer.hpp"
#include "quantBacktest/construction/signal_portfolio.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/random.hpp"
#include "quantBacktest/metrics/cost_report.hpp"
#include "quantBacktest/metrics/performance.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        // Returns with a one-factor structure: correlated, with unequal
        // volatilities and unequal means.
        std::vector<Real> factorReturns(Index periods, Index assets, std::uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::normal_distribution<Real> normal(0.0, 1.0);
            std::uniform_real_distribution<Real> uniform(0.0, 1.0);
            std::vector<Real> beta(assets);
            std::vector<Real> specific(assets);
            std::vector<Real> drift(assets);
            for (Index i = 0; i < assets; ++i)
            {
                beta[i] = 0.5 + uniform(rng);
                specific[i] = 0.005 + 0.02 * uniform(rng);
                drift[i] = 0.001 * (uniform(rng) - 0.3);
            }
            std::vector<Real> returns(periods * assets);
            for (Index t = 0; t < periods; ++t)
            {
                const Real market = 0.01 * normal(rng);
                for (Index i = 0; i < assets; ++i)
                {
                    returns[t * assets + i] = drift[i] + beta[i] * market + specific[i] * normal(rng);
                }
            }
            return returns;
        }

        // A random portfolio within the bounds: start on the bounds, then
        // move weight between random pairs as far as the bounds allow.
        std::vector<Real> randomAdmissible(Index assets, Real lower, Real upper, Random &random)
        {
            std::vector<Real> w(assets, lower);
            Real rest = 1.0 - lower * static_cast<Real>(assets);
            for (Index i = 0; i < assets && rest > 0.0; ++i)
            {
                const Real add = std::min(upper - lower, rest);
                w[i] += add;
                rest -= add;
            }
            for (Index k = 0; k < 20 * assets; ++k)
            {
                const Index from = random.uniform_index(assets);
                const Index to = random.uniform_index(assets);
                const Real amount = random.uniform() * std::min(w[from] - lower, upper - w[to]);
                w[from] -= amount;
                w[to] += amount;
            }
            return w;
        }

        // Solves the small system M x = y by Gaussian elimination with
        // partial pivoting (M square, row-major).
        std::vector<Real> solveSmall(std::vector<Real> m, std::vector<Real> y)
        {
            const Index k = y.size();
            for (Index c = 0; c < k; ++c)
            {
                Index pivot = c;
                for (Index r = c + 1; r < k; ++r)
                {
                    if (std::abs(m[r * k + c]) > std::abs(m[pivot * k + c]))
                    {
                        pivot = r;
                    }
                }
                for (Index j = 0; j < k; ++j)
                {
                    std::swap(m[c * k + j], m[pivot * k + j]);
                }
                std::swap(y[c], y[pivot]);
                for (Index r = c + 1; r < k; ++r)
                {
                    const Real f = m[r * k + c] / m[c * k + c];
                    for (Index j = c; j < k; ++j)
                    {
                        m[r * k + j] -= f * m[c * k + j];
                    }
                    y[r] -= f * y[c];
                }
            }
            std::vector<Real> x(k);
            for (Index r = k; r-- > 0;)
            {
                Real v = y[r];
                for (Index j = r + 1; j < k; ++j)
                {
                    v -= m[r * k + j] * x[j];
                }
                x[r] = v / m[r * k + r];
            }
            return x;
        }

        // The optimality certificate of min (1/2) w'Gw - c'w s.t. Aw = b,
        // l <= w <= u (Nocedal and Wright 2006, theorem 12.1): the equalities
        // and bounds hold; the multipliers of the equalities, fitted on the
        // weights strictly inside their bounds, leave no gradient there; and
        // a weight at a bound could only lower the objective by leaving the
        // admissible set. Returns the largest violation, relative to the
        // size of the gradient.
        Real kktViolation(const std::vector<Real> &g, const std::vector<Real> &c, const std::vector<Real> &a, const std::vector<Real> &b,
                          const std::vector<Real> &l, const std::vector<Real> &u, const std::vector<Real> &w)
        {
            const Index n = w.size();
            const Index m = b.size();
            std::vector<Real> gradient(n);
            Real scale = 1.0;
            for (Index i = 0; i < n; ++i)
            {
                Real v = -c[i];
                for (Index j = 0; j < n; ++j)
                {
                    v += g[i * n + j] * w[j];
                }
                gradient[i] = v;
                scale = std::max(scale, std::abs(v));
            }
            Real worst = 0.0;
            for (Index r = 0; r < m; ++r)
            {
                Real v = -b[r];
                for (Index i = 0; i < n; ++i)
                {
                    v += a[r * n + i] * w[i];
                }
                worst = std::max(worst, std::abs(v));
            }
            for (Index i = 0; i < n; ++i)
            {
                if (w[i] < l[i] || w[i] > u[i])
                {
                    return std::numeric_limits<Real>::infinity();
                }
            }
            std::vector<Index> free;
            for (Index i = 0; i < n; ++i)
            {
                if (w[i] > l[i] && w[i] < u[i])
                {
                    free.push_back(i);
                }
            }
            // lambda = argmin || (gradient - A' lambda)_F ||, by the normal
            // equations of the free rows.
            std::vector<Real> normal(m * m, 0.0);
            std::vector<Real> right(m, 0.0);
            for (Index r = 0; r < m; ++r)
            {
                for (const Index i : free)
                {
                    right[r] += a[r * n + i] * gradient[i];
                    for (Index s = 0; s < m; ++s)
                    {
                        normal[r * m + s] += a[r * n + i] * a[s * n + i];
                    }
                }
                normal[r * m + r] += 1e-14;
            }
            const std::vector<Real> lambda = m == 0 ? std::vector<Real>{} : solveSmall(normal, right);
            for (Index i = 0; i < n; ++i)
            {
                Real reduced = gradient[i];
                for (Index r = 0; r < m; ++r)
                {
                    reduced -= a[r * n + i] * lambda[r];
                }
                reduced /= scale;
                if (w[i] > l[i] && w[i] < u[i])
                {
                    worst = std::max(worst, std::abs(reduced));
                }
                else if (w[i] == l[i] && w[i] < u[i])
                {
                    worst = std::max(worst, -reduced);
                }
                else if (w[i] == u[i] && w[i] > l[i])
                {
                    worst = std::max(worst, reduced);
                }
            }
            return worst;
        }

        Real sum(const std::vector<Real> &w)
        {
            return std::accumulate(w.begin(), w.end(), 0.0);
        }

    } // namespace

    // ---- Covariance ----

    TEST(Covariance, SampleByHand)
    {
        const std::vector<Real> returns = {1.0, 2.0,
                                           3.0, 2.0,
                                           5.0, 8.0};
        const Covariance c = sample_covariance({returns.data(), 3, 2});
        EXPECT_DOUBLE_EQ(c.matrix[0], 4.0);
        EXPECT_DOUBLE_EQ(c.matrix[1], 6.0);
        EXPECT_DOUBLE_EQ(c.matrix[2], 6.0);
        EXPECT_DOUBLE_EQ(c.matrix[3], 12.0);
        EXPECT_EQ(c.shrinkage, 0.0);
        const std::vector<Real> mean = mean_returns({returns.data(), 3, 2});
        EXPECT_DOUBLE_EQ(mean[0], 3.0);
        EXPECT_DOUBLE_EQ(mean[1], 4.0);
        EXPECT_THROW(sample_covariance({returns.data(), 1, 2}), Error);
    }

    // With fewer periods than assets the sample covariance is singular and
    // refused by the optimiser; the shrunk one is positive definite.
    TEST(Covariance, LedoitWolfIsUsableWithFewerPeriodsThanAssets)
    {
        const Index periods = 30;
        const Index assets = 60;
        const std::vector<Real> returns = factorReturns(periods, assets, 1);
        const std::vector<Real> lower(assets, 0.0);
        const std::vector<Real> upper(assets, 1.0);
        const Covariance sample = sample_covariance({returns.data(), periods, assets});
        EXPECT_THROW(minimum_variance(sample.view(), lower, upper), Error);

        const Covariance shrunk = ledoit_wolf_covariance({returns.data(), periods, assets});
        EXPECT_GT(shrunk.shrinkage, 0.0);
        EXPECT_LE(shrunk.shrinkage, 1.0);
        const std::vector<Real> w = minimum_variance(shrunk.view(), lower, upper);
        EXPECT_NEAR(sum(w), 1.0, 1e-12);
    }

    // The shrunk estimator is, on average, closer to the true covariance than
    // the sample one, and the shrinkage vanishes as the sample grows.
    TEST(Covariance, LedoitWolfIsCloserToTheTruthAndVanishesWithData)
    {
        const Index assets = 40;
        // The true covariance, from a very long sample of the same process.
        std::mt19937_64 rng(2);
        std::normal_distribution<Real> normal(0.0, 1.0);
        std::vector<Real> beta(assets);
        std::vector<Real> specific(assets);
        for (Index i = 0; i < assets; ++i)
        {
            beta[i] = 0.5 + static_cast<Real>(i) / static_cast<Real>(assets);
            specific[i] = 0.01 + 0.0005 * static_cast<Real>(i);
        }
        std::vector<Real> truth(assets * assets);
        for (Index i = 0; i < assets; ++i)
        {
            for (Index j = 0; j < assets; ++j)
            {
                truth[i * assets + j] = beta[i] * beta[j] * 1e-4 + (i == j ? specific[i] * specific[i] : 0.0);
            }
        }
        const auto draw = [&](Index periods)
        {
            std::vector<Real> returns(periods * assets);
            for (Index t = 0; t < periods; ++t)
            {
                const Real market = 0.01 * normal(rng);
                for (Index i = 0; i < assets; ++i)
                {
                    returns[t * assets + i] = beta[i] * market + specific[i] * normal(rng);
                }
            }
            return returns;
        };
        const auto distance = [&](const Covariance &c)
        {
            Real total = 0.0;
            for (Index k = 0; k < truth.size(); ++k)
            {
                total += (c.matrix[k] - truth[k]) * (c.matrix[k] - truth[k]);
            }
            return total;
        };
        Real sampleError = 0.0;
        Real shrunkError = 0.0;
        for (int repetition = 0; repetition < 50; ++repetition)
        {
            const std::vector<Real> returns = draw(50);
            sampleError += distance(sample_covariance({returns.data(), 50, assets}));
            shrunkError += distance(ledoit_wolf_covariance({returns.data(), 50, assets}));
        }
        EXPECT_LT(shrunkError, sampleError);

        const std::vector<Real> small = draw(60);
        const std::vector<Real> large = draw(20000);
        const Real fewPeriods = ledoit_wolf_covariance({small.data(), 60, assets}).shrinkage;
        const Real manyPeriods = ledoit_wolf_covariance({large.data(), 20000, assets}).shrinkage;
        EXPECT_GT(fewPeriods, 10.0 * manyPeriods);
        EXPECT_LT(manyPeriods, 0.01);
    }

    // ---- Minimum variance ----

    TEST(MinimumVariance, MatchesTheClosedFormWithoutActiveBounds)
    {
        // Two uncorrelated assets: weights inversely proportional to variance.
        const std::vector<Real> sigma = {0.04, 0.0,
                                         0.0, 0.01};
        const std::vector<Real> w = minimum_variance({sigma.data(), 2, 2}, std::vector<Real>{0.0, 0.0}, std::vector<Real>{1.0, 1.0});
        EXPECT_NEAR(w[0], 0.2, 1e-12);
        EXPECT_NEAR(w[1], 0.8, 1e-12);
        // With a cap of 60 % the second asset stops exactly at the cap.
        const std::vector<Real> capped = minimum_variance({sigma.data(), 2, 2}, std::vector<Real>{0.0, 0.0}, std::vector<Real>{0.6, 0.6});
        EXPECT_EQ(capped[1], 0.6);
        EXPECT_NEAR(capped[0], 0.4, 1e-15);
    }

    // Acceptance criteria of work package B4: the variance is at most the one
    // of any other admissible portfolio drawn at random, and no weight is
    // outside its bounds.
    TEST(MinimumVariance, BeatsEveryRandomAdmissiblePortfolio)
    {
        Random random(3);
        for (const Index assets : {Index{5}, Index{30}, Index{120}})
        {
            const std::vector<Real> returns = factorReturns(400, assets, 10 + assets);
            const Covariance covariance = sample_covariance({returns.data(), 400, assets});
            for (const Real cap : {1.0, 3.0 / static_cast<Real>(assets), 1.2 / static_cast<Real>(assets)})
            {
                const Real floor = cap < 1.0 ? 0.2 / static_cast<Real>(assets) : 0.0;
                const std::vector<Real> lower(assets, floor);
                const std::vector<Real> upper(assets, cap);
                const std::vector<Real> w = minimum_variance(covariance.view(), lower, upper);
                EXPECT_NEAR(sum(w), 1.0, 1e-12);
                for (const Real weight : w)
                {
                    // Exactly: a weight at a bound is equal to it.
                    ASSERT_GE(weight, floor);
                    ASSERT_LE(weight, cap);
                }
                const Real variance = portfolio_variance(covariance.view(), w);
                for (int trial = 0; trial < 300; ++trial)
                {
                    const std::vector<Real> other = randomAdmissible(assets, floor, cap, random);
                    ASSERT_LE(variance, portfolio_variance(covariance.view(), other) * (1.0 + 1e-12)) << assets << " assets, cap " << cap;
                }
            }
        }
    }

    // Finding 5: a cap that the number of assets cannot fill is an explicit
    // failure, not a result taken as it comes.
    TEST(MinimumVariance, RefusesAnInfeasibleProblem)
    {
        const std::vector<Real> returns = factorReturns(100, 4, 4);
        const Covariance covariance = sample_covariance({returns.data(), 100, 4});
        const std::vector<Real> zero(4, 0.0);
        // Four assets capped at 20 %: 80 % at most.
        try
        {
            minimum_variance(covariance.view(), zero, std::vector<Real>(4, 0.2));
            FAIL() << "an infeasible problem was solved";
        }
        catch (const Error &error)
        {
            EXPECT_NE(std::string(error.what()).find("infeasible"), std::string::npos);
        }
        EXPECT_THROW(minimum_variance(covariance.view(), std::vector<Real>(4, 0.3), std::vector<Real>(4, 1.0)), Error);
        EXPECT_THROW(minimum_variance(covariance.view(), std::vector<Real>(4, 0.5), std::vector<Real>(4, 0.4)), Error);
        EXPECT_THROW(minimum_variance(covariance.view(), zero, std::vector<Real>(3, 1.0)), Error);
        // Exactly feasible: one solution, the caps themselves.
        const std::vector<Real> w = minimum_variance(covariance.view(), zero, std::vector<Real>(4, 0.25));
        for (const Real weight : w)
        {
            EXPECT_EQ(weight, 0.25);
        }
    }

    // ---- Equality constraints (B13, ADR-015) ----

    // The dual method of Goldfarb and Idnani and the primal method of
    // ADR-010 solve the budget-only problem alike.
    TEST(QuadraticProgram, AgreesWithThePrimalMethodOnTheBudget)
    {
        std::mt19937_64 rng(5);
        std::normal_distribution<Real> normal(0.0, 1.0);
        for (const Index assets : {Index{3}, Index{12}, Index{60}})
        {
            const std::vector<Real> returns = factorReturns(300, assets, 40 + assets);
            const Covariance covariance = sample_covariance({returns.data(), 300, assets});
            for (const Real cap : {1.0, 2.5 / static_cast<Real>(assets)})
            {
                for (const Real floor : {0.0, -0.1})
                {
                    std::vector<Real> c(assets);
                    for (Real &x : c)
                    {
                        x = 0.001 * normal(rng);
                    }
                    const std::vector<Real> lower(assets, floor);
                    const std::vector<Real> upper(assets, cap);
                    const std::vector<Real> ones(assets, 1.0);
                    const std::vector<Real> primal = mean_variance(covariance.view(), c, lower, upper);
                    const std::vector<Real> dual = quadratic_program(covariance.view(), c, {ones.data(), 1, assets}, std::vector<Real>{1.0}, lower, upper);
                    for (Index i = 0; i < assets; ++i)
                    {
                        EXPECT_NEAR(dual[i], primal[i], 1e-9) << assets << " assets, cap " << cap << ", floor " << floor;
                    }
                }
            }
        }
    }

    // On random problems with several equalities and bounds, the solution
    // satisfies the optimality conditions, with every bound met exactly.
    TEST(QuadraticProgram, MeetsTheOptimalityConditions)
    {
        std::mt19937_64 rng(11);
        std::normal_distribution<Real> normal(0.0, 1.0);
        std::uniform_real_distribution<Real> uniform(0.0, 1.0);
        Index solved = 0;
        for (int trial = 0; trial < 60; ++trial)
        {
            const Index n = 4 + static_cast<Index>(trial % 40);
            const Index m = 1 + static_cast<Index>(trial % 3);
            const std::vector<Real> returns = factorReturns(2 * n + 20, n, 100 + static_cast<std::uint64_t>(trial));
            const Covariance covariance = sample_covariance({returns.data(), 2 * n + 20, n});
            std::vector<Real> g(covariance.view().data(), covariance.view().data() + n * n);
            std::vector<Real> c(n);
            for (Real &x : c)
            {
                x = 0.0005 * normal(rng);
            }
            // The budget, a beta-like row and a random one; the right sides
            // of a point inside the bounds, so the problem is feasible.
            std::vector<Real> a(m * n);
            for (Index i = 0; i < n; ++i)
            {
                a[i] = 1.0;
                if (m > 1)
                {
                    a[n + i] = 0.5 + uniform(rng);
                }
                if (m > 2)
                {
                    a[2 * n + i] = normal(rng);
                }
            }
            std::vector<Real> inside(n);
            for (Real &x : inside)
            {
                x = 2.0 * (uniform(rng) - 0.4) / static_cast<Real>(n);
            }
            // Degenerate cases: the same equality twice, fixed weights.
            if (m > 1 && trial % 5 == 0)
            {
                std::copy(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n), a.begin() + static_cast<std::ptrdiff_t>(n));
            }
            std::vector<Real> b(m, 0.0);
            for (Index r = 0; r < m; ++r)
            {
                for (Index i = 0; i < n; ++i)
                {
                    b[r] += a[r * n + i] * inside[i];
                }
            }
            std::vector<Real> lower(n, -2.0 / static_cast<Real>(n));
            std::vector<Real> upper(n, 3.0 / static_cast<Real>(n));
            if (trial % 4 == 0)
            {
                for (Index i = 0; i < n; i += 7)
                {
                    lower[i] = inside[i];
                    upper[i] = inside[i];
                }
            }
            const std::vector<Real> w = quadratic_program({g.data(), n, n}, c, {a.data(), m, n}, b, lower, upper);
            ASSERT_LE(kktViolation(g, c, a, b, lower, upper, w), 1e-9) << "trial " << trial << ", " << n << " variables, " << m << " equalities";
            ++solved;
        }
        EXPECT_EQ(solved, 60);
    }

    // Without bounds, the solution of a single equality is in closed form:
    // w = G^-1 1 / (1' G^-1 1), the global minimum variance portfolio.
    TEST(QuadraticProgram, MatchesTheClosedFormWithoutBounds)
    {
        const std::vector<Real> g = {0.04, 0.006, 0.0,
                                     0.006, 0.09, 0.01,
                                     0.0, 0.01, 0.01};
        const std::vector<Real> ones(3, 1.0);
        const Real inf = std::numeric_limits<Real>::infinity();
        const std::vector<Real> w =
            quadratic_program({g.data(), 3, 3}, {}, {ones.data(), 1, 3}, std::vector<Real>{1.0}, std::vector<Real>(3, -inf), std::vector<Real>(3, inf));
        // G^-1 1 computed by hand (Cramer).
        const Real det = 0.04 * (0.09 * 0.01 - 0.01 * 0.01) - 0.006 * (0.006 * 0.01 - 0.0) + 0.0;
        const std::vector<Real> inverseRowSums = {((0.09 * 0.01 - 0.0001) - (0.006 * 0.01) + (0.006 * 0.01 - 0.0)) / det,
                                                  (-(0.006 * 0.01) + (0.04 * 0.01) - (0.04 * 0.01 - 0.0)) / det,
                                                  ((0.006 * 0.01 - 0.0) - (0.04 * 0.01 - 0.0) + (0.04 * 0.09 - 0.006 * 0.006)) / det};
        const Real total = inverseRowSums[0] + inverseRowSums[1] + inverseRowSums[2];
        for (Index i = 0; i < 3; ++i)
        {
            EXPECT_NEAR(w[i], inverseRowSums[i] / total, 1e-13);
        }
    }

    // Constraints with no common point are proven so, never solved at best.
    TEST(QuadraticProgram, ProvesInfeasibility)
    {
        const std::vector<Real> returns = factorReturns(100, 4, 7);
        const Covariance covariance = sample_covariance({returns.data(), 100, 4});
        const std::vector<Real> zero(4, 0.0);
        const std::vector<Real> one(4, 1.0);
        // Long only with positive betas: no portfolio has a beta of zero.
        const std::vector<Real> beta = {0.8, 1.1, 0.6, 1.4};
        EXPECT_THROW(minimum_variance(covariance.view(), zero, one, {beta.data(), 1, 4}, std::vector<Real>{0.0}), Undefined);
        // Two equalities that contradict each other.
        const std::vector<Real> rows = {1.0, 1.0, 0.0, 0.0,
                                        1.0, 1.0, 0.0, 0.0};
        EXPECT_THROW(quadratic_program(covariance.view(), {}, {rows.data(), 2, 4}, std::vector<Real>{0.5, 0.7}, std::vector<Real>(4, -1.0), one), Undefined);
        // The same equality twice is not a contradiction.
        const std::vector<Real> w = quadratic_program(covariance.view(), {}, {rows.data(), 2, 4}, std::vector<Real>{0.5, 0.5}, std::vector<Real>(4, -1.0), one);
        EXPECT_NEAR(w[0] + w[1], 0.5, 1e-14);
        // A bound above the other.
        EXPECT_THROW(quadratic_program(covariance.view(), {}, {}, {}, one, zero), Undefined);
    }

    // Acceptance criterion of B13: a beta-neutral portfolio has an ex-ante
    // beta of zero to solver precision, and the least variance of all such
    // portfolios within the bounds.
    TEST(MinimumVariance, ABetaNeutralPortfolioHasNoBeta)
    {
        for (const Index assets : {Index{6}, Index{40}, Index{150}})
        {
            const std::vector<Real> returns = factorReturns(500, assets, 70 + assets);
            const Covariance covariance = sample_covariance({returns.data(), 500, assets});
            // Betas to the equal-weight portfolio, from the same covariance.
            std::vector<Real> beta(assets, 0.0);
            Real market = 0.0;
            for (Index i = 0; i < assets; ++i)
            {
                for (Index j = 0; j < assets; ++j)
                {
                    beta[i] += covariance.view()(i, j) / static_cast<Real>(assets);
                }
                market += beta[i] / static_cast<Real>(assets);
            }
            for (Real &b : beta)
            {
                b /= market;
            }
            // With six assets, betas from 0.69 to 1.44 and weights within
            // 50 %, no portfolio invested at 100 % has a beta of zero: 100 %.
            const std::vector<Real> lower(assets, -1.0);
            const std::vector<Real> upper(assets, assets > 6 ? 0.5 : 1.0);
            const std::vector<Real> w = minimum_variance(covariance.view(), lower, upper, {beta.data(), 1, assets}, std::vector<Real>{0.0});
            Real exposure = 0.0;
            for (Index i = 0; i < assets; ++i)
            {
                exposure += beta[i] * w[i];
            }
            EXPECT_LE(std::abs(exposure), 1e-13) << assets;
            EXPECT_NEAR(sum(w), 1.0, 1e-13);
            std::vector<Real> a(assets, 1.0);
            a.insert(a.end(), beta.begin(), beta.end());
            const std::vector<Real> g(covariance.view().data(), covariance.view().data() + assets * assets);
            EXPECT_LE(kktViolation(g, std::vector<Real>(assets, 0.0), a, {1.0, 0.0}, lower, upper, w), 1e-9) << assets;
        }
    }

    // A neutralised signal keeps its legs, their signs and its gross
    // exposure, has no exposure left, and is the nearest such portfolio.
    TEST(Neutralize, KeepsTheLegsAndIsTheNearestNeutralPortfolio)
    {
        std::mt19937_64 rng(17);
        std::uniform_real_distribution<Real> uniform(0.0, 1.0);
        for (const Index assets : {Index{20}, Index{100}, Index{400}})
        {
            // Long the top fifth, short the bottom fifth, in equal weights.
            const Index leg = assets / 5;
            std::vector<Real> signal(assets, 0.0);
            for (Index i = 0; i < leg; ++i)
            {
                signal[i] = 1.0 / static_cast<Real>(leg);
                signal[assets - 1 - i] = -1.0 / static_cast<Real>(leg);
            }
            // Dollar, beta and two sectors.
            std::vector<Real> exposures(4 * assets);
            for (Index i = 0; i < assets; ++i)
            {
                exposures[i] = 1.0;
                exposures[assets + i] = 0.4 + 1.2 * uniform(rng);
                const bool first = i % 3 == 0;
                exposures[2 * assets + i] = first ? 1.0 : 0.0;
                exposures[3 * assets + i] = first ? 0.0 : 1.0;
            }
            const Real cap = 3.0 / static_cast<Real>(leg);
            const std::vector<Real> w = neutralize(signal, {exposures.data(), 4, assets}, cap);
            Real gross = 0.0;
            for (Index i = 0; i < assets; ++i)
            {
                gross += std::abs(w[i]);
                if (signal[i] == 0.0)
                {
                    ASSERT_EQ(w[i], 0.0);
                }
                else
                {
                    ASSERT_GE(w[i] * signal[i], 0.0);
                    ASSERT_LE(std::abs(w[i]), cap);
                }
            }
            EXPECT_NEAR(gross, 2.0, 1e-13) << assets;
            for (Index r = 0; r < 4; ++r)
            {
                Real e = 0.0;
                for (Index i = 0; i < assets; ++i)
                {
                    e += exposures[r * assets + i] * w[i];
                }
                EXPECT_LE(std::abs(e), 1e-13) << assets << ", exposure " << r;
            }
            // The certificate, on the problem written over the legs.
            std::vector<Index> held;
            for (Index i = 0; i < assets; ++i)
            {
                if (signal[i] != 0.0)
                {
                    held.push_back(i);
                }
            }
            const Index n = held.size();
            std::vector<Real> g(n * n, 0.0);
            std::vector<Real> c(n);
            std::vector<Real> l(n);
            std::vector<Real> u(n);
            std::vector<Real> x(n);
            std::vector<Real> a(5 * n);
            for (Index j = 0; j < n; ++j)
            {
                const Index i = held[j];
                g[j * n + j] = 1.0;
                c[j] = signal[i];
                l[j] = signal[i] > 0.0 ? 0.0 : -cap;
                u[j] = signal[i] > 0.0 ? cap : 0.0;
                x[j] = w[i];
                for (Index r = 0; r < 4; ++r)
                {
                    a[r * n + j] = exposures[r * assets + i];
                }
                a[4 * n + j] = signal[i] > 0.0 ? 1.0 : -1.0;
            }
            EXPECT_LE(kktViolation(g, c, a, {0.0, 0.0, 0.0, 0.0, 2.0}, l, u, x), 1e-9) << assets;
        }
        // Already neutral: unchanged.
        const std::vector<Real> balanced = {0.5, 0.5, -0.5, -0.5};
        const std::vector<Real> ones(4, 1.0);
        const std::vector<Real> same = neutralize(balanced, {ones.data(), 1, 4}, 1.0);
        for (Index i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(same[i], balanced[i], 1e-15);
        }
        // A long leg alone cannot be dollar neutral at the same gross.
        const std::vector<Real> longOnly = {0.5, 0.5, 0.0, 0.0};
        EXPECT_THROW(neutralize(longOnly, {ones.data(), 1, 4}, 1.0), Undefined);
    }

    // ---- Signal portfolios (B13) ----

    // Frazzini and Pedersen (2014), equation 16, by hand: four candidates
    // with ranks 1 to 4 around a mean of 2.5.
    TEST(RankWeights, FollowFrazziniAndPedersen)
    {
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        const std::vector<Real> w = rank_weights(std::vector<Real>{3.0, 1.0, 2.0, nan, 5.0});
        EXPECT_EQ(w, (std::vector<Real>{0.25, -0.75, -0.25, 0.0, 0.75}));
        // Ties take their average rank: 1.5, 1.5, 3.5, 3.5.
        EXPECT_EQ(rank_weights(std::vector<Real>{1.0, 1.0, 2.0, 2.0}), (std::vector<Real>{-0.5, -0.5, 0.5, 0.5}));
        // Nothing to rank, or no dispersion: no portfolio that day.
        EXPECT_THROW(rank_weights(std::vector<Real>{1.0, nan}), Undefined);
        EXPECT_THROW(rank_weights(std::vector<Real>{2.0, 2.0, 2.0}), Undefined);
    }

    // The weights sum to zero, each leg to one, and only the order of the
    // scores matters: a monotone transform gives the same weights, bit for bit.
    TEST(RankWeights, AreInvariantToAMonotoneTransformOfTheScore)
    {
        std::mt19937_64 rng(23);
        std::normal_distribution<Real> normal(0.0, 1.0);
        for (const Index n : {Index{2}, Index{7}, Index{100}, Index{501}})
        {
            std::vector<Real> score(n);
            std::vector<Real> transformed(n);
            for (Index i = 0; i < n; ++i)
            {
                score[i] = std::round(4.0 * normal(rng)) / 4.0; // with ties
                transformed[i] = std::exp(score[i]) * 3.0 - 7.0;
            }
            const std::vector<Real> w = rank_weights(score);
            EXPECT_EQ(w, rank_weights(transformed)) << n;
            Real longLeg = 0.0;
            Real shortLeg = 0.0;
            for (const Real x : w)
            {
                (x > 0.0 ? longLeg : shortLeg) += x;
            }
            EXPECT_NEAR(longLeg, 1.0, 1e-14) << n;
            EXPECT_NEAR(shortLeg, -1.0, 1e-14) << n;
            // Higher score, at least as much weight.
            for (Index i = 0; i < n; ++i)
            {
                for (Index j = 0; j < n; ++j)
                {
                    if (score[i] > score[j])
                    {
                        ASSERT_GT(w[i], w[j]);
                    }
                }
            }
        }
    }

    TEST(LegWeights, WeighEachLegToOne)
    {
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        // Six candidates, mean score 3.5, mean rank 3.5; long the top two,
        // short the bottom two.
        const std::vector<Real> score = {6.0, 5.0, 4.0, 3.0, 2.0, 0.0, nan};
        const std::vector<std::int8_t> side = {1, 1, 0, 0, -1, -1, 0};
        EXPECT_EQ(leg_weights(score, side, LegWeighting::Equal, true), (std::vector<Real>{0.5, 0.5, 0.0, 0.0, -0.5, -0.5, 0.0}));
        // Ranks 6, 5 above 3.5: 2.5 and 1.5; ranks 2, 1 below: 1.5 and 2.5.
        EXPECT_EQ(leg_weights(score, side, LegWeighting::Rank, true), (std::vector<Real>{0.625, 0.375, 0.0, 0.0, -0.375, -0.625, 0.0}));
        // Scores 6, 5 above 3.33: 2.67, 1.67; 2, 0 below: 1.33, 3.33.
        const std::vector<Real> p = leg_weights(score, side, LegWeighting::Proportional, true);
        const Real mean = 20.0 / 6.0;
        EXPECT_NEAR(p[0], (6.0 - mean) / (11.0 - 2.0 * mean), 1e-15);
        EXPECT_NEAR(p[5], -(mean - 0.0) / (2.0 * mean - 2.0), 1e-15);
        // An asset of a leg on the other side of the mean weighs zero.
        const std::vector<std::int8_t> wide = {1, 1, 1, 1, 0, -1, 0};
        const std::vector<Real> r = leg_weights(score, wide, LegWeighting::Rank, true);
        EXPECT_EQ(r[3], 0.0);
        EXPECT_GT(r[2], 0.0);
        // Long the lowest scores (long=bottom): the most extreme is the lowest.
        const std::vector<std::int8_t> low = {-1, 0, 0, 0, 1, 1, 0};
        const std::vector<Real> b = leg_weights(score, low, LegWeighting::Rank, false);
        EXPECT_GT(b[5], b[4]);
        EXPECT_EQ(b[0], -1.0);
        // An empty long leg: no portfolio that day.
        EXPECT_THROW(leg_weights(score, std::vector<std::int8_t>(7, 0), LegWeighting::Equal, true), Undefined);
    }

    TEST(ProportionalWeights, SplitTheScoreIntoTwoLegs)
    {
        EXPECT_EQ(proportional_weights(std::vector<Real>{3.0, 1.0, -2.0, 0.0, -2.0}), (std::vector<Real>{0.75, 0.25, -0.5, 0.0, -0.5}));
        EXPECT_EQ(proportional_weights(std::vector<Real>{1.0, 3.0}), (std::vector<Real>{0.25, 0.75}));
        EXPECT_THROW(proportional_weights(std::vector<Real>{0.0, std::numeric_limits<Real>::quiet_NaN()}), Undefined);
    }

    TEST(TimeSeriesWeights, DivideEachPositionByTheNumberOfAssets)
    {
        const Real nan = std::numeric_limits<Real>::quiet_NaN();
        EXPECT_EQ(time_series_weights(std::vector<Real>{2.0, nan, -1.0, 0.5}), (std::vector<Real>{2.0 / 3.0, 0.0, -1.0 / 3.0, 0.5 / 3.0}));
        EXPECT_THROW(time_series_weights(std::vector<Real>{nan, nan}), Undefined);
    }

    // Frazzini and Pedersen (2014), equation 17: each leg at the target beta,
    // whatever its weights and betas; a leg of negative beta has no such
    // scaling.
    TEST(LeverLegs, PutsEachLegAtTheTargetBeta)
    {
        std::mt19937_64 rng(5);
        std::uniform_real_distribution<Real> u(0.2, 1.8);
        for (int trial = 0; trial < 50; ++trial)
        {
            std::vector<Real> score(12);
            std::vector<Real> beta(12);
            for (Index i = 0; i < 12; ++i)
            {
                beta[i] = u(rng);
                score[i] = -beta[i];
            }
            const std::vector<Real> w = lever_legs(rank_weights(score), beta, 1.0);
            Real longBeta = 0.0;
            Real shortBeta = 0.0;
            for (Index i = 0; i < 12; ++i)
            {
                (w[i] > 0.0 ? longBeta : shortBeta) += std::abs(w[i]) * beta[i];
            }
            EXPECT_NEAR(longBeta, 1.0, 1e-14);
            EXPECT_NEAR(shortBeta, 1.0, 1e-14);
        }
        EXPECT_EQ(lever_legs(std::vector<Real>{0.5, 0.5, -1.0}, std::vector<Real>{0.5, 0.5, 2.0}, 1.0), (std::vector<Real>{1.0, 1.0, -0.5}));
        EXPECT_THROW(lever_legs(std::vector<Real>{1.0, -1.0}, std::vector<Real>{-0.1, 1.0}, 1.0), Undefined);
    }

    // ---- Maximum Sharpe ----

    TEST(MaximumSharpe, MatchesTheTangencyPortfolioWithoutActiveBounds)
    {
        const Index assets = 6;
        const std::vector<Real> returns = factorReturns(2000, assets, 5);
        const Covariance covariance = sample_covariance({returns.data(), 2000, assets});
        const std::vector<Real> mu = {0.0010, 0.0012, 0.0008, 0.0011, 0.0009, 0.0013};
        // Bounds wide enough never to bind: weights proportional to the
        // inverse covariance times the expected returns.
        const std::vector<Real> w = maximum_sharpe(covariance.view(), mu, std::vector<Real>(assets, -5.0), std::vector<Real>(assets, 5.0));
        std::vector<Real> tangency(assets);
        {
            // Solve Sigma x = mu by the optimiser's own unconstrained
            // minimum of (1/2) x'Sx - mu'x is avoided: plain Gauss elimination.
            std::vector<Real> a(covariance.matrix);
            std::vector<Real> b(mu);
            for (Index k = 0; k < assets; ++k)
            {
                for (Index i = k + 1; i < assets; ++i)
                {
                    const Real factor = a[i * assets + k] / a[k * assets + k];
                    for (Index j = k; j < assets; ++j)
                    {
                        a[i * assets + j] -= factor * a[k * assets + j];
                    }
                    b[i] -= factor * b[k];
                }
            }
            for (Index k = assets; k-- > 0;)
            {
                Real value = b[k];
                for (Index j = k + 1; j < assets; ++j)
                {
                    value -= a[k * assets + j] * tangency[j];
                }
                tangency[k] = value / a[k * assets + k];
            }
            const Real total = sum(tangency);
            for (Real &x : tangency)
            {
                x /= total;
            }
        }
        for (Index i = 0; i < assets; ++i)
        {
            EXPECT_NEAR(w[i], tangency[i], 1e-7);
        }
    }

    TEST(MaximumSharpe, BeatsEveryRandomAdmissiblePortfolioWithinItsBounds)
    {
        Random random(6);
        const Index assets = 25;
        const std::vector<Real> returns = factorReturns(500, assets, 7);
        const Covariance covariance = sample_covariance({returns.data(), 500, assets});
        const std::vector<Real> mu = mean_returns({returns.data(), 500, assets});
        const auto sharpe = [&](const std::vector<Real> &w)
        {
            Real expected = 0.0;
            for (Index i = 0; i < assets; ++i)
            {
                expected += w[i] * mu[i];
            }
            return expected / std::sqrt(portfolio_variance(covariance.view(), w));
        };
        for (const Real cap : {1.0, 0.15, 0.05})
        {
            const std::vector<Real> lower(assets, 0.0);
            const std::vector<Real> upper(assets, cap);
            const std::vector<Real> w = maximum_sharpe(covariance.view(), mu, lower, upper);
            EXPECT_NEAR(sum(w), 1.0, 1e-12);
            for (const Real weight : w)
            {
                ASSERT_GE(weight, 0.0);
                ASSERT_LE(weight, cap);
            }
            const Real best = sharpe(w);
            for (int trial = 0; trial < 500; ++trial)
            {
                ASSERT_LE(sharpe(randomAdmissible(assets, 0.0, cap, random)), best + 1e-10) << "cap " << cap;
            }
            // A tighter cap cannot do better.
            EXPECT_LE(best, sharpe(maximum_sharpe(covariance.view(), mu, lower, std::vector<Real>(assets, 1.0))) + 1e-10);
        }
    }

    TEST(MaximumSharpe, RefusesWhenNoPortfolioHasAPositiveExpectedReturn)
    {
        const std::vector<Real> sigma = {0.04, 0.0,
                                         0.0, 0.01};
        const std::vector<Real> zero(2, 0.0);
        const std::vector<Real> one(2, 1.0);
        EXPECT_THROW(maximum_sharpe({sigma.data(), 2, 2}, std::vector<Real>{-0.01, -0.02}, zero, one), Error);
        // One asset with a positive expected return is enough.
        const std::vector<Real> w = maximum_sharpe({sigma.data(), 2, 2}, std::vector<Real>{-0.01, 0.02}, zero, one);
        EXPECT_NEAR(w[1], 1.0, 1e-9);
        EXPECT_NEAR(w[0], 0.0, 1e-9);
    }

    // ---- Risk parity ----

    // Acceptance criterion of work package B4: equal contributions to 1e-6.
    TEST(RiskParity, ContributionsAreEqual)
    {
        for (const Index assets : {Index{2}, Index{10}, Index{80}})
        {
            const std::vector<Real> returns = factorReturns(600, assets, 20 + assets);
            const Covariance covariance = sample_covariance({returns.data(), 600, assets});
            const std::vector<Real> w = risk_parity(covariance.view());
            EXPECT_NEAR(sum(w), 1.0, 1e-12);
            const std::vector<Real> contributions = risk_contributions(covariance.view(), w);
            EXPECT_NEAR(sum(contributions), 1.0, 1e-12);
            for (Index i = 0; i < assets; ++i)
            {
                EXPECT_GT(w[i], 0.0);
                EXPECT_NEAR(contributions[i], 1.0 / static_cast<Real>(assets), 1e-6);
            }
        }
    }

    TEST(RiskParity, IsInverseVolatilityForUncorrelatedAssets)
    {
        const std::vector<Real> sigma = {0.04, 0.0, 0.0,
                                         0.0, 0.01, 0.0,
                                         0.0, 0.0, 0.0025};
        const std::vector<Real> w = risk_parity({sigma.data(), 3, 3});
        // 1/0.2, 1/0.1, 1/0.05, normalised.
        EXPECT_NEAR(w[0], 5.0 / 35.0, 1e-10);
        EXPECT_NEAR(w[1], 10.0 / 35.0, 1e-10);
        EXPECT_NEAR(w[2], 20.0 / 35.0, 1e-10);
        const std::vector<Real> singular = {1.0, 1.0,
                                            1.0, 1.0};
        EXPECT_THROW(risk_parity({singular.data(), 2, 2}), Error);
    }

    // ---- The strategy in the engine ----

    namespace
    {

        AllocationConfig allocation(AllocationMethod method)
        {
            AllocationConfig c;
            c.method = method;
            c.lookback = 60;
            c.rebalancing.calendar.every = 20;
            return c;
        }

        BacktestConfig backtest(const CostModel *costs = nullptr)
        {
            BacktestConfig c;
            c.initial_capital = 1e6;
            c.costs = costs;
            return c;
        }

    } // namespace

    namespace
    {

        // Every asset loses 0.4 % a day, with noise, from day 150 to day 259:
        // over a window inside that period no portfolio has a positive mean
        // excess return, and the maximum Sharpe ratio is not defined (#24).
        testing::SyntheticMarket fallingMarket()
        {
            testing::SyntheticMarket m = testing::makeMarket(400, 4, 81);
            std::mt19937_64 rng(82);
            std::normal_distribution<Real> noise(0.0, 0.004);
            const std::vector<Real> original = m.close;
            for (Index t = 150; t < m.days; ++t)
            {
                for (Index i = 0; i < m.assets; ++i)
                {
                    const Real growth = t < 260 ? 0.996 + noise(rng) : original[m.at(t, i)] / original[m.at(t - 1, i)];
                    m.close[m.at(t, i)] = m.close[m.at(t - 1, i)] * growth;
                }
            }
            return m;
        }

    } // namespace

    // Acceptance criterion of B13: on a day where maximum_sharpe is not
    // defined, the run follows the declared rule and records the day.
    TEST(AllocationStrategy, ADayWithoutAPortfolioFollowsTheDeclaredRule)
    {
        const testing::SyntheticMarket m = fallingMarket();
        AllocationConfig config = allocation(AllocationMethod::MaximumSharpe);
        {
            AllocationStrategy fail(config);
            EXPECT_THROW(run_backtest(m.data(), fail, backtest()), Undefined);
        }
        config.on_undefined = OnUndefined::Hold;
        AllocationStrategy hold(config);
        const BacktestResult held = run_backtest(m.data(), hold, backtest());
        config.on_undefined = OnUndefined::Cash;
        AllocationStrategy cash(config);
        const BacktestResult sold = run_backtest(m.data(), cash, backtest());

        // The same days for both rules: the estimation reads the market only.
        ASSERT_GE(hold.undefined_days().size(), 2u);
        ASSERT_EQ(hold.undefined_days().size(), cash.undefined_days().size());
        for (Index k = 0; k < hold.undefined_days().size(); ++k)
        {
            EXPECT_EQ(hold.undefined_days()[k].date, cash.undefined_days()[k].date);
            EXPECT_NE(hold.undefined_days()[k].message.find("the maximum Sharpe ratio is not defined"), std::string::npos);
        }
        const EventIndex events(m.data());
        bool wentToCash = false;
        for (const UndefinedDay &day : hold.undefined_days())
        {
            // Hold: no decision that day, the book unchanged the day after.
            for (const AllocationRecord &r : hold.history())
            {
                ASSERT_NE(r.date, day.date);
            }
            const Index t = static_cast<Index>(std::find(m.dates.begin(), m.dates.end(), day.date) - m.dates.begin());
            for (Index i = 0; i < m.assets; ++i)
            {
                EXPECT_EQ(held.shares[(t + 1) * m.assets + i], held.shares[t * m.assets + i]);
            }
            // Cash: everything sold at the next close, the cause said.
            for (const AllocationRecord &r : cash.history())
            {
                if (r.date == day.date)
                {
                    wentToCash = true;
                    EXPECT_EQ(r.reasons.back().cause, RebalanceCause::Undefined);
                    for (const Real w : r.weights)
                    {
                        EXPECT_EQ(w, 0.0);
                    }
                    for (Index i = 0; i < m.assets; ++i)
                    {
                        EXPECT_EQ(sold.shares[(t + 1) * m.assets + i], 0.0);
                    }
                }
            }
        }
        EXPECT_TRUE(wentToCash);
        // The decision on such a day is the backtest on that day (B9).
        {
            const Index t = static_cast<Index>(std::find(m.dates.begin(), m.dates.end(), cash.undefined_days().front().date) - m.dates.begin());
            const MarketData data = m.data();
            MarketData cut = data;
            cut.dates = data.dates.first(t + 1);
            cut.close = data.close.first_rows(t + 1);
            cut.open = data.open.first_rows(t + 1);
            cut.high = data.high.first_rows(t + 1);
            cut.low = data.low.first_rows(t + 1);
            cut.volume = data.volume.first_rows(t + 1);
            cut.cash_rate = data.cash_rate.first(t + 1);
            cut.universe = data.universe.empty() ? data.universe : data.universe.first((t + 1) * m.assets);
            const DecisionAt at = decide_at(cut, config, backtest());
            ASSERT_EQ(at.undefined_days.size(), 1u);
            EXPECT_EQ(at.undefined_days.front().message, cash.undefined_days().front().message);
            for (Index k = 0; k <= t; ++k)
            {
                ASSERT_EQ(at.run.value[k], sold.value[k]);
            }
        }
        // The portfolio comes back once the ratio is defined again.
        EXPECT_GT(hold.history().back().date, hold.undefined_days().back().date);
        EXPECT_GT(cash.history().back().date, cash.undefined_days().back().date);
        // Any other error still stops the run.
        AllocationConfig capped = allocation(AllocationMethod::MinimumVariance);
        capped.max_weight = 0.2;
        capped.on_undefined = OnUndefined::Hold;
        AllocationStrategy infeasible(capped);
        EXPECT_THROW(run_backtest(m.data(), infeasible, backtest()), Error);
    }

    // #24: a grid no longer fails because one configuration has one day
    // without a portfolio, once that configuration declares what it does.
    TEST(AllocationGrid, ADayWithoutAPortfolioNoLongerFailsTheGrid)
    {
        const testing::SyntheticMarket m = fallingMarket();
        std::vector<AllocationConfig> grid = {allocation(AllocationMethod::MinimumVariance), allocation(AllocationMethod::MaximumSharpe)};
        EXPECT_THROW(run_allocation_grid(m.data(), grid, backtest()), Error);
        grid[1].on_undefined = OnUndefined::Hold;
        const GridResult result = run_allocation_grid(m.data(), grid, backtest(), 2);
        EXPECT_EQ(result.configurations, 2u);
        EXPECT_NE(result.descriptions[1].find("keeps what it holds"), std::string::npos);
    }

    TEST(AllocationStrategy, EveryMethodRunsAndRespectsItsBounds)
    {
        testing::SyntheticMarket m = testing::makeMarket(300, 12, 30);
        m.addSplit(3, 150, 2.0);
        for (const AllocationMethod method : {AllocationMethod::EqualWeight, AllocationMethod::MinimumVariance,
                                              AllocationMethod::MaximumSharpe, AllocationMethod::RiskParity})
        {
            AllocationConfig config = allocation(method);
            if (method != AllocationMethod::RiskParity)
            {
                config.max_weight = 0.25;
            }
            AllocationStrategy strategy(config);
            const BacktestResult r = run_backtest(m.data(), strategy, backtest());
            ASSERT_EQ(strategy.history().size(), 12u) << strategy.describe();
            for (const AllocationRecord &record : strategy.history())
            {
                EXPECT_EQ(record.eligible, 12u);
                EXPECT_NEAR(sum(record.weights), 1.0, 1e-12);
                for (const Real w : record.weights)
                {
                    EXPECT_GE(w, 0.0);
                    EXPECT_LE(w, config.max_weight);
                }
                EXPECT_TRUE(std::isfinite(record.in_sample_sharpe));
            }
            EXPECT_GT(r.journal.size(), 12u);
            EXPECT_FALSE(strategy.describe().empty());
        }
    }

    // The weights the engine holds after a rebalancing are the ones decided.
    TEST(AllocationStrategy, TheBookHoldsTheDecidedWeights)
    {
        const testing::SyntheticMarket m = testing::makeMarket(200, 8, 31);
        AllocationStrategy strategy(allocation(AllocationMethod::MinimumVariance));
        const BacktestResult r = run_backtest(m.data(), strategy, backtest());
        const AllocationRecord &first = strategy.history().front();
        EXPECT_EQ(first.date, m.dates[60]);
        // Decided on day 60, executed at the close of day 61.
        for (Index i = 0; i < m.assets; ++i)
        {
            const Real held = r.shares[m.at(61, i)] * m.close[m.at(61, i)] / r.value[61];
            EXPECT_NEAR(held, first.weights[i], 1e-10);
        }
    }

    // Finding 9: every rebalancing reconsiders every asset. An asset the
    // optimiser left out comes back when the data change.
    TEST(AllocationStrategy, AnAssetLeftOutCanComeBack)
    {
        testing::SyntheticMarket m = testing::makeMarket(260, 3, 32, {.dividends = false, .annualRate = 0.0});
        // At first asset 0 is asset 1 with three times the leverage: more
        // risk and no diversification, so minimum variance leaves it out.
        // Afterwards it is quiet and independent.
        std::mt19937_64 rng(1);
        std::normal_distribution<Real> normal(0.0, 1.0);
        Real price = 100.0;
        for (Index t = 0; t < m.days; ++t)
        {
            if (t > 0)
            {
                const Real other = m.close[m.at(t, 1)] / m.close[m.at(t - 1, 1)] - 1.0;
                price *= t < 130 ? 1.0 + 3.0 * other + 0.0005 * normal(rng) : 1.0 + 0.001 * normal(rng);
            }
            for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close})
            {
                (*table)[m.at(t, 0)] = price;
            }
        }
        AllocationConfig config = allocation(AllocationMethod::MinimumVariance);
        AllocationStrategy strategy(config);
        run_backtest(m.data(), strategy, backtest());
        const std::vector<AllocationRecord> &history = strategy.history();
        EXPECT_EQ(history.front().weights[0], 0.0);
        EXPECT_GT(history.back().weights[0], 0.5);
    }

    // Assets are held only once they have a full window of quotes, and are
    // sold when they stop quoting; members of the universe only.
    TEST(AllocationStrategy, HoldsOnlyWhatIsQuotedAndInTheUniverse)
    {
        testing::SyntheticMarket m = testing::makeMarket(200, 5, 33);
        for (Index t = 0; t < 50; ++t)
        {
            for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close})
            {
                (*table)[m.at(t, 4)] = std::numeric_limits<Real>::quiet_NaN();
            }
        }
        m.universe.assign(m.days * m.assets, 1);
        for (Index t = 150; t < m.days; ++t)
        {
            m.universe[m.at(t, 1)] = 0;
        }
        AllocationStrategy strategy(allocation(AllocationMethod::EqualWeight));
        run_backtest(m.data(), strategy, backtest());
        for (const AllocationRecord &record : strategy.history())
        {
            const Index day = static_cast<Index>(std::lower_bound(m.dates.begin(), m.dates.end(), record.date) - m.dates.begin());
            // Asset 4 has its first full window (61 closes) on day 110.
            EXPECT_EQ(record.weights[4] > 0.0, day >= 110) << "day " << day;
            EXPECT_EQ(record.weights[1] > 0.0, day < 150) << "day " << day;
            EXPECT_NEAR(sum(record.weights), 1.0, 1e-12);
        }
    }

    // Finding 5 again, through the engine: a cap the eligible assets cannot
    // fill stops the run.
    TEST(AllocationStrategy, AnInfeasibleCapStopsTheRun)
    {
        const testing::SyntheticMarket m = testing::makeMarket(150, 4, 34);
        AllocationConfig config = allocation(AllocationMethod::MinimumVariance);
        config.max_weight = 0.2;
        AllocationStrategy strategy(config);
        EXPECT_THROW(run_backtest(m.data(), strategy, backtest()), Error);

        config.method = AllocationMethod::RiskParity;
        EXPECT_THROW(AllocationStrategy{config}, Error);
        config = allocation(AllocationMethod::MinimumVariance);
        config.min_weight = -1.5;
        EXPECT_THROW(AllocationStrategy{config}, Error);
        config = allocation(AllocationMethod::MinimumVariance);
        config.lookback = 1;
        EXPECT_THROW(AllocationStrategy{config}, Error);
    }

    // A negative lower bound lets the optimiser sell short. The run must
    // allow it, and the data must say what borrowing the shares costs.
    TEST(AllocationStrategy, ShortPositionsNeedTheRunToAllowThem)
    {
        testing::SyntheticMarket m = testing::makeMarket(260, 6, 41, {.dividends = false, .annualRate = 0.0});
        // Asset 1 moves like asset 0 with one and a half times the leverage:
        // selling it against asset 0 removes risk, which minimum variance
        // does as soon as it may.
        std::mt19937_64 rng(2);
        std::normal_distribution<Real> normal(0.0, 1.0);
        Real price = 80.0;
        for (Index t = 0; t < m.days; ++t)
        {
            if (t > 0)
            {
                price *= 1.0 + 1.5 * (m.close[m.at(t, 0)] / m.close[m.at(t - 1, 0)] - 1.0) + 0.001 * normal(rng);
            }
            for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close})
            {
                (*table)[m.at(t, 1)] = price;
            }
        }
        AllocationConfig config = allocation(AllocationMethod::MinimumVariance);
        config.min_weight = -0.3;
        config.max_weight = 0.6;
        {
            AllocationStrategy strategy(config);
            EXPECT_THROW(run_backtest(m.data(), strategy, backtest()), Error);
        }
        BacktestConfig allowed = backtest();
        allowed.allow_short = true;
        {
            // Allowed, but no borrow rate given: refused.
            AllocationStrategy strategy(config);
            EXPECT_THROW(run_backtest(m.data(), strategy, allowed), Error);
        }
        const std::vector<Real> borrow(m.days, 0.01 / 252.0);
        MarketData data = m.data();
        data.borrow_rate = borrow;
        AllocationStrategy strategy(config);
        const BacktestResult r = run_backtest(data, strategy, allowed);
        bool shorted = false;
        Real fees = 0.0;
        for (const AllocationRecord &record : strategy.history())
        {
            EXPECT_NEAR(sum(record.weights), 1.0, 1e-12);
            for (const Real w : record.weights)
            {
                EXPECT_GE(w, -0.3);
                EXPECT_LE(w, 0.6);
                shorted |= w < 0.0;
            }
        }
        for (const Real fee : r.borrow_cost)
        {
            EXPECT_GE(fee, 0.0);
            fees += fee;
        }
        EXPECT_TRUE(shorted);
        EXPECT_GT(fees, 0.0);
        // A wider set of portfolios cannot have more variance in-sample.
        AllocationConfig longOnly = config;
        longOnly.min_weight = 0.0;
        AllocationStrategy reference(longOnly);
        run_backtest(m.data(), reference, backtest());
        EXPECT_NE(strategy.history().front().weights, reference.history().front().weights);
    }

    // With more assets than periods the sample covariance is refused, with
    // the remedy in the message; the shrunk one runs.
    TEST(AllocationStrategy, SampleCovarianceIsRefusedWhenSingular)
    {
        const testing::SyntheticMarket m = testing::makeMarket(120, 40, 35);
        AllocationConfig config = allocation(AllocationMethod::MinimumVariance);
        config.lookback = 30;
        config.covariance = CovarianceEstimator::Sample;
        AllocationStrategy sample(config);
        try
        {
            run_backtest(m.data(), sample, backtest());
            FAIL() << "a singular covariance was used";
        }
        catch (const Error &error)
        {
            EXPECT_NE(std::string(error.what()).find("shrunk estimator"), std::string::npos);
        }
        config.covariance = CovarianceEstimator::LedoitWolf;
        AllocationStrategy shrunk(config);
        EXPECT_NO_THROW(run_backtest(m.data(), shrunk, backtest()));
        EXPECT_GT(shrunk.history().front().shrinkage, 0.0);
    }

    TEST(AllocationStrategy, RebalancesOnTheFirstDayOfEachMonth)
    {
        const testing::SyntheticMarket m = testing::makeMarket(200, 4, 36);
        AllocationConfig config = allocation(AllocationMethod::EqualWeight);
        config.rebalancing.calendar.rule = CalendarRule::FirstDayOfMonth;
        AllocationStrategy strategy(config);
        run_backtest(m.data(), strategy, backtest());
        ASSERT_GE(strategy.history().size(), 5u);
        for (const AllocationRecord &record : strategy.history())
        {
            const Index day = static_cast<Index>(std::lower_bound(m.dates.begin(), m.dates.end(), record.date) - m.dates.begin());
            EXPECT_NE(format_date(m.dates[day]).substr(5, 2), format_date(m.dates[day - 1]).substr(5, 2));
        }
    }

    // Walk-forward with a growing window: each decision uses every return
    // before it, and still none after it.
    TEST(AllocationStrategy, ExpandingWindowUsesAllThePastAndOnlyThePast)
    {
        const testing::SyntheticMarket m = testing::makeMarket(200, 5, 39);
        AllocationConfig config = allocation(AllocationMethod::MinimumVariance);
        AllocationStrategy sliding(config);
        run_backtest(m.data(), sliding, backtest());
        config.expanding = true;
        AllocationStrategy growing(config);
        run_backtest(m.data(), growing, backtest());
        ASSERT_EQ(growing.history().size(), sliding.history().size());
        // On the first decision the two windows are nearly the same; later
        // they are not.
        EXPECT_NE(growing.history().back().weights, sliding.history().back().weights);
        EXPECT_NE(growing.describe().find("every daily return"), std::string::npos);

        // Changing the data after a decision day does not change that decision.
        testing::SyntheticMarket changed = m;
        for (Index t = 121; t < m.days; ++t)
        {
            for (std::vector<Real> *table : {&changed.open, &changed.high, &changed.low, &changed.close})
            {
                (*table)[changed.at(t, 2)] *= 1.5;
            }
        }
        AllocationStrategy again(config);
        run_backtest(changed.data(), again, backtest());
        for (Index k = 0; k < growing.history().size(); ++k)
        {
            if (growing.history()[k].date <= m.dates[120])
            {
                EXPECT_EQ(again.history()[k].weights, growing.history()[k].weights);
            }
        }
        EXPECT_NE(again.history().back().weights, growing.history().back().weights);
    }

    // Finding 12: on returns without any signal, the Sharpe ratio the
    // optimiser reports on its own window is far above what the same weights
    // earn afterwards. It measures overfitting, not skill.
    TEST(AllocationStrategy, InSampleSharpeOfTheOptimisedPortfolioIsBiasedUpwards)
    {
        // Twenty assets with the same expected return and no rate: any
        // difference between them over a window is noise.
        testing::SyntheticMarket m = testing::makeMarket(1500, 20, 37, {.dividends = false, .annualRate = 0.0});
        AllocationConfig config = allocation(AllocationMethod::MaximumSharpe);
        AllocationStrategy strategy(config);
        const BacktestResult r = run_backtest(m.data(), strategy, backtest());
        Real inSample = 0.0;
        for (const AllocationRecord &record : strategy.history())
        {
            inSample += record.in_sample_sharpe / static_cast<Real>(strategy.history().size());
        }
        const std::vector<Real> returns = simple_returns(std::span<const Real>(r.value).subspan(62));
        const Real realised = sharpe_ratio(returns) * std::sqrt(252.0);
        EXPECT_GT(inSample, 3.0);
        EXPECT_GT(inSample, realised + 2.0);
    }

    // Issue #103: the equal-weight comparison holds nothing on a rebalancing
    // day without an asset, sells what it held, and starts again.
    TEST(ComparedRuns, EqualWeightHoldsNothingWithoutAnAsset)
    {
        const testing::SyntheticMarket m = testing::makeMarket(300, 6, 39);
        std::vector<std::uint8_t> members(m.days * m.assets, 1);
        const auto open = [](Index t)
        { return (t >= 80 && t < 140) || t >= 200; };
        for (Index t = 0; t < m.days; ++t)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                members[t * m.assets + i] = open(t) ? 1 : 0;
            }
        }
        MarketData data = m.data();
        data.universe = members;
        const ProportionalCost cost(0.001);

        AllocationConfig config = allocation(AllocationMethod::EqualWeight);
        config.lookback = 20;
        config.rebalancing = every_n_days(10);
        AllocationStrategy strict(config);
        EXPECT_THROW(run_backtest(data, strict, backtest(&cost)), Error);

        config.idle_without_portfolio = true;
        const auto check = [&](const BacktestResult &run, Index delay)
        {
            for (Index t = 0; t < m.days; ++t)
            {
                // Between a change of the universe and the next execution, the
                // book still follows the last decision.
                bool settled = t >= delay;
                for (Index s = t >= delay ? t - delay : 0; settled && s <= t; ++s)
                {
                    settled = open(s) == open(t);
                }
                for (Index i = 0; settled && i < m.assets; ++i)
                {
                    EXPECT_EQ(run.shares[m.at(t, i)] != 0.0, open(t)) << t;
                }
            }
        };
        AllocationStrategy calendar(config);
        check(run_backtest(data, calendar, backtest(&cost)), 11);

        // Built once, then moved by its triggers only: the portfolio is built
        // on the first day with an asset, and again after a day without one.
        config.rebalancing = RebalancePolicy{};
        config.rebalancing.calendar.rule = CalendarRule::None;
        config.rebalancing.drift = DriftBand{};
        config.rebalancing.drift->absolute = 1e-6;
        config.rebalancing.drift->action = DriftAction::Reestimate;
        AllocationStrategy triggered(config);
        check(run_backtest(data, triggered, backtest(&cost)), 5);
    }

    // The unscaled portfolio behind a scaling holds nothing without an asset
    // either: prices it cannot trade do not change the size of the next one.
    TEST(ComparedRuns, AnIdleDayStopsTheUnscaledPortfolio)
    {
        testing::SyntheticMarket m = testing::makeMarket(300, 6, 40);
        std::vector<std::uint8_t> members(m.days * m.assets, 1);
        for (Index t = 80; t < 170; ++t)
        {
            std::fill_n(members.begin() + static_cast<std::ptrdiff_t>(t * m.assets), m.assets, std::uint8_t{0});
        }
        AllocationConfig config = allocation(AllocationMethod::EqualWeight);
        config.lookback = 20;
        config.rebalancing = every_n_days(10);
        config.rebalancing.realized_scaling = RealizedScaling{0.03, 63, 1, false, 1.0};
        config.idle_without_portfolio = true;
        BacktestConfig run = backtest();
        run.data_already_checked = true;
        const auto shares = [&]
        {
            MarketData data = m.data();
            data.universe = members;
            AllocationStrategy strategy(config);
            return run_backtest(data, strategy, run).shares;
        };
        const std::vector<Real> calm = shares();
        for (Index t = 91; t < 165; t += 2)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                m.close[m.at(t, i)] *= 1.2;
            }
        }
        EXPECT_NE(calm[m.at(299, 0)], 0.0);
        EXPECT_EQ(shares(), calm);
    }

    // A sale that finds no quote is dropped by the engine: the next
    // rebalancing day without an asset asks for it again.
    TEST(ComparedRuns, AnUnfilledSaleIsAskedAgain)
    {
        testing::SyntheticMarket m = testing::makeMarket(200, 4, 41);
        for (Index t = 40; t < 90; ++t)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                m.close[m.at(t, i)] = std::numeric_limits<Real>::quiet_NaN();
            }
        }
        AllocationConfig config = allocation(AllocationMethod::EqualWeight);
        config.lookback = 20;
        config.rebalancing = every_n_days(10);
        config.idle_without_portfolio = true;
        BacktestConfig run = backtest();
        run.data_already_checked = true;
        AllocationStrategy strategy(config);
        const BacktestResult result = run_backtest(m.data(), strategy, run);
        EXPECT_NE(result.shares[m.at(39, 0)], 0.0);
        // The window of day 100 still holds days without a quote.
        EXPECT_EQ(result.shares[m.at(102, 0)], 0.0);
        EXPECT_NE(result.shares[m.at(125, 0)], 0.0);
    }

    // Issue #111: with fewer assets than the risk-contribution cap allows, the
    // comparison holds nothing, on a rebalancing day as on a trigger, and
    // starts again when there are enough. A strategy still stops.
    TEST(ComparedRuns, EqualWeightHoldsNothingWithTooFewAssetsForTheRiskCap)
    {
        const testing::SyntheticMarket m = testing::makeMarket(300, 6, 42);
        std::vector<std::uint8_t> members(m.days * m.assets, 1);
        const auto enough = [](Index t)
        { return t >= 80 && t < 155; };
        for (Index t = 0; t < m.days; ++t)
        {
            for (Index i = 3; i < m.assets; ++i)
            {
                members[m.at(t, i)] = enough(t) ? 1 : 0;
            }
        }
        MarketData data = m.data();
        data.universe = members;
        AllocationConfig config = allocation(AllocationMethod::EqualWeight);
        config.lookback = 20;
        config.rebalancing = every_n_days(50);
        config.rebalancing.volatility = VolatilityModel{VolatilityEstimator::Window, 20, 0.0};
        config.rebalancing.risk_contribution_cap = RiskContributionCap{0.30, 0.0, CapAction::Redistribute};
        for (const bool drift : {false, true})
        {
            config.idle_without_portfolio = false;
            config.rebalancing.drift.reset();
            if (drift)
            {
                config.rebalancing.drift = DriftBand{};
                config.rebalancing.drift->absolute = 1e-6;
                config.rebalancing.drift->action = DriftAction::ToTarget;
            }
            AllocationStrategy strict(config);
            EXPECT_THROW(run_backtest(data, strict, backtest()), Error);
            config.idle_without_portfolio = true;
            AllocationStrategy strategy(config);
            const BacktestResult run = run_backtest(data, strategy, backtest());
            for (Index t = 0; t < m.days; ++t)
            {
                // Built on day 100. Without the drift, sold on day 200; with
                // it, on the first trigger after day 155.
                const bool holds = t > 100 && t <= (drift ? 155 : 200);
                if (drift && t > 155 && t < 162)
                {
                    continue;
                }
                EXPECT_EQ(run.shares[m.at(t, 0)] != 0.0, holds) << t;
            }
        }
    }

    // As many assets as the cap needs, and no more: the only portfolio that
    // respects it is the one of equal risk contributions.
    TEST(ComparedRuns, TheRiskCapAtItsLimitDoesNotStopTheRun)
    {
        const testing::SyntheticMarket m = testing::makeMarket(300, 4, 43);
        AllocationConfig config = allocation(AllocationMethod::RiskParity);
        config.lookback = 60;
        config.rebalancing = every_n_days(20);
        config.rebalancing.volatility = VolatilityModel{VolatilityEstimator::Window, 60, 0.0};
        config.rebalancing.risk_contribution_cap = RiskContributionCap{0.25, 0.1, CapAction::Redistribute};
        EXPECT_NO_THROW(run_with_comparisons(m.data(), config, backtest()));
    }

    // Finding 13: the comparison points come with the strategy, on the same
    // assets, the same days and the same costs.
    TEST(ComparedRuns, EqualWeightAndBuyAndHoldAreAlwaysReturned)
    {
        const testing::SyntheticMarket m = testing::makeMarket(300, 10, 38);
        const ProportionalCost cost(0.001);
        AllocationConfig config = allocation(AllocationMethod::MinimumVariance);
        config.max_weight = 0.3;
        std::vector<double> progress;
        RunControl control;
        control.progress = [&](double fraction)
        { progress.push_back(fraction); };
        const ComparedRuns runs = run_with_comparisons(m.data(), config, backtest(&cost), control);

        ASSERT_EQ(runs.strategy.value.size(), m.days);
        ASSERT_EQ(runs.equal_weight.value.size(), m.days);
        ASSERT_TRUE(runs.buy_and_hold.has_value());
        ASSERT_EQ(runs.buy_and_hold->value.size(), m.days);
        EXPECT_TRUE(runs.buy_and_hold_omitted.empty());
        EXPECT_FALSE(runs.description.empty());
        EXPECT_EQ(runs.allocations.size(), 12u);
        EXPECT_TRUE(std::is_sorted(progress.begin(), progress.end()));
        EXPECT_DOUBLE_EQ(progress.back(), 1.0);

        // Same execution days for the strategy and for equal weight.
        std::vector<Date> strategyDays;
        std::vector<Date> equalDays;
        for (const OrderRecord &order : runs.strategy.journal)
        {
            strategyDays.push_back(order.execution_date);
        }
        for (const OrderRecord &order : runs.equal_weight.journal)
        {
            equalDays.push_back(order.execution_date);
        }
        strategyDays.erase(std::unique(strategyDays.begin(), strategyDays.end()), strategyDays.end());
        equalDays.erase(std::unique(equalDays.begin(), equalDays.end()), equalDays.end());
        EXPECT_EQ(strategyDays, equalDays);

        // Equal weight: one tenth each after the first execution, with costs.
        for (Index i = 0; i < m.assets; ++i)
        {
            EXPECT_NEAR(runs.equal_weight.shares[m.at(61, i)] * m.close[m.at(61, i)] / runs.equal_weight.value[61], 0.1, 1e-10);
        }
        Real equalCosts = 0.0;
        for (const Real c : runs.equal_weight.costs)
        {
            equalCosts += c;
        }
        EXPECT_GT(equalCosts, 0.0);

        // Buy and hold: the strategy's first weights, bought once.
        for (const OrderRecord &order : runs.buy_and_hold->journal)
        {
            EXPECT_EQ(order.execution_date, m.dates[61]);
        }
        for (Index i = 0; i < m.assets; ++i)
        {
            EXPECT_NEAR(runs.buy_and_hold->shares[m.at(61, i)], runs.strategy.shares[m.at(61, i)], 1e-6 * (1.0 + runs.strategy.shares[m.at(61, i)]));
        }
        // Gross next to net: the same strategy without costs is worth more.
        ASSERT_TRUE(runs.gross.has_value());
        EXPECT_GT(runs.gross->value.back(), runs.strategy.value.back());
        for (const Real c : runs.gross->costs)
        {
            ASSERT_EQ(c, 0.0);
        }
        // Without costs there is nothing to compare: no gross run.
        const ComparedRuns freeRuns = run_with_comparisons(m.data(), config, backtest());
        EXPECT_FALSE(freeRuns.gross.has_value());
    }

    // Section 5.2: turnover, cost per year and break-even cost.
    TEST(CostSummary, TurnoverCostAndBreakEven)
    {
        const testing::SyntheticMarket m = testing::makeMarket(600, 10, 40);
        const Real rate = 0.001;
        const ProportionalCost cost(rate);
        AllocationConfig config = allocation(AllocationMethod::EqualWeight);
        const ComparedRuns runs = run_with_comparisons(m.data(), config, backtest(&cost));
        const CostSummary s = summarize_costs(runs.strategy, *runs.gross, m.cashRate, 0, 252.0, 0.95);

        EXPECT_GT(s.annualized_turnover, 0.0);
        // A proportional cost: the bill is the rate times the amount traded,
        // twice the one-way turnover.
        EXPECT_NEAR(s.annual_cost_bps, rate * 2.0 * s.annualized_turnover * 1e4, 0.02 * s.annual_cost_bps);
        ASSERT_TRUE(s.break_even_cost.has_value());
        const Estimate &breakEven = *s.break_even_cost;
        EXPECT_GT(breakEven.standard_error, 0.0);
        EXPECT_LT(breakEven.lower, breakEven.upper);
        EXPECT_FALSE(breakEven.convention.empty());

        // Property: run at its break-even cost, the strategy earns no excess
        // return, to the precision of the first-order formula.
        if (breakEven.value > 0.0)
        {
            const ProportionalCost atBreakEven(breakEven.value);
            const ComparedRuns again = run_with_comparisons(m.data(), config, backtest(&atBreakEven));
            std::vector<Real> excess = simple_returns(again.strategy.value);
            for (Index t = 0; t < excess.size(); ++t)
            {
                excess[t] -= m.cashRate[t + 1];
            }
            const Real grossMean = breakEven.value * 2.0 * s.annualized_turnover;
            EXPECT_NEAR(mean(excess) * 252.0, 0.0, 0.1 * grossMean);
        }

        // A run that never trades has no break-even cost.
        testing::Idle idle;
        const BacktestResult cashOnly = run_backtest(m.data(), idle, backtest());
        const CostSummary none = summarize_costs(cashOnly, cashOnly, m.cashRate, 0, 252.0, 0.95);
        EXPECT_EQ(none.annualized_turnover, 0.0);
        EXPECT_EQ(none.annual_cost_bps, 0.0);
        EXPECT_FALSE(none.break_even_cost.has_value());
        EXPECT_THROW(summarize_costs(runs.strategy, cashOnly, std::vector<Real>(5, 0.0), 0, 252.0, 0.95), Error);
    }

} // namespace quantBacktest
