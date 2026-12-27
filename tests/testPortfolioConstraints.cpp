#include <gtest/gtest.h>

#include "quantBacktest/construction/covariance.hpp"
#include "quantBacktest/construction/optimizer.hpp"
#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// Inequalities in the optimiser: sector limits and a limit on the trades
// (ADR-027).
namespace quantBacktest
{

    namespace
    {

        struct Problem
        {
            Index n = 0;
            Covariance covariance;
            std::vector<Real> mu;
            std::vector<Real> lower;
            std::vector<Real> upper;
            /// An admissible portfolio, held before the trade.
            std::vector<Real> held;
            std::vector<Index> sector;
            std::vector<Real> limits;
            std::vector<Real> atMost;

            PortfolioConstraints constraints() const
            {
                PortfolioConstraints c;
                c.lower = lower;
                c.upper = upper;
                c.limits = {limits.data(), atMost.size(), n};
                c.at_most = atMost;
                return c;
            }
        };

        // A one-factor market, `sectors` sectors, each held between nothing and
        // `cap`.
        Problem problem(Index n, Index sectors, Real cap, Real floor, std::uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::normal_distribution<Real> normal(0.0, 1.0);
            std::uniform_real_distribution<Real> uniform(0.0, 1.0);
            const Index periods = 2 * n + 60;
            std::vector<Real> beta(n);
            std::vector<Real> specific(n);
            for (Index i = 0; i < n; ++i)
            {
                beta[i] = 0.5 + uniform(rng);
                specific[i] = 0.005 + 0.02 * uniform(rng);
            }
            std::vector<Real> returns(periods * n);
            for (Index t = 0; t < periods; ++t)
            {
                const Real market = 0.01 * normal(rng);
                for (Index i = 0; i < n; ++i)
                {
                    returns[t * n + i] = beta[i] * market + specific[i] * normal(rng);
                }
            }
            Problem p;
            p.n = n;
            p.covariance = ledoit_wolf_covariance({returns.data(), periods, n});
            p.lower.assign(n, floor);
            p.upper.assign(n, 1.0);
            p.sector.resize(n);
            p.limits.assign(sectors * n, 0.0);
            p.atMost.assign(sectors, cap);
            Real total = 0.0;
            for (Index i = 0; i < n; ++i)
            {
                p.mu.push_back(0.0003 + 0.0008 * normal(rng));
                p.sector[i] = i % sectors;
                p.limits[p.sector[i] * n + i] = 1.0;
                p.held.push_back(0.5 + uniform(rng));
                total += p.held.back();
            }
            for (Real &w : p.held)
            {
                w /= total;
            }
            return p;
        }

        Real traded(const std::vector<Real> &w, const std::vector<Real> &from)
        {
            Real sum = 0.0;
            for (Index i = 0; i < w.size(); ++i)
            {
                sum += std::abs(w[i] - from[i]);
            }
            return sum;
        }

        Real sectorWeight(const Problem &p, const std::vector<Real> &w, Index s)
        {
            Real sum = 0.0;
            for (Index i = 0; i < p.n; ++i)
            {
                sum += p.sector[i] == s ? w[i] : 0.0;
            }
            return sum;
        }

        void expectAdmissible(const Problem &p, const std::vector<Real> &w, Real maximum)
        {
            EXPECT_NEAR(std::accumulate(w.begin(), w.end(), 0.0), 1.0, 1e-12);
            for (Index i = 0; i < p.n; ++i)
            {
                EXPECT_GE(w[i], p.lower[i]);
                EXPECT_LE(w[i], p.upper[i]);
            }
            for (Index s = 0; s < p.atMost.size(); ++s)
            {
                EXPECT_LE(sectorWeight(p, w, s), p.atMost[s] + 1e-12);
            }
            EXPECT_LE(traded(w, p.held), maximum + 1e-12);
        }

        Real utility(const Problem &p, const std::vector<Real> &c, const std::vector<Real> &w)
        {
            return std::inner_product(c.begin(), c.end(), w.begin(), 0.0) - 0.5 * portfolio_variance(p.covariance.view(), w);
        }

        // An upper bound on the utility of every admissible portfolio, by
        // Lagrangian duality, from the multipliers read on the solution: with
        // g the gradient of the objective at w, convexity gives
        // f(v) >= f(w) + g'(v - w), and the minimum of g'v over the admissible
        // v is bounded below by any choice of the multipliers of the sectors
        // and of the trades. The gap is zero at the optimum, and only there.
        Real dualityGap(const Problem &p, const std::vector<Real> &c, const std::vector<Real> &w, Real maximum)
        {
            const Index n = p.n;
            const Index sectors = p.atMost.size();
            std::vector<Real> g(n);
            Real scale = 0.0;
            for (Index i = 0; i < n; ++i)
            {
                g[i] = -c[i];
                for (Index j = 0; j < n; ++j)
                {
                    g[i] += p.covariance.view()(i, j) * w[j];
                }
                scale = std::max(scale, std::abs(g[i]));
            }
            // L(nu, m, t) = nu - m'cap - t T + sum_i min over v_i in the bounds
            // of (g_i - nu + m_s) v_i + t |v_i - h_i|.
            std::vector<Real> x(sectors + 2, 0.0);
            const auto bound = [&](const std::vector<Real> &y)
            {
                Real value = y[0] - y[1] * maximum;
                for (Index s = 0; s < sectors; ++s)
                {
                    value -= y[2 + s] * p.atMost[s];
                }
                for (Index i = 0; i < n; ++i)
                {
                    const Real slope = g[i] - y[0] + y[2 + p.sector[i]];
                    const auto at = [&](Real v)
                    { return slope * v + y[1] * std::abs(v - p.held[i]); };
                    value += std::min({at(p.lower[i]), at(p.upper[i]), at(std::clamp(p.held[i], p.lower[i], p.upper[i]))});
                }
                return value;
            };
            // At the optimum, an asset inside its bounds that trades has a zero
            // slope: g_i - nu + m_s + t sign(w_i - h_i) = 0. Those equations,
            // over the constraints that bind, give the multipliers (by Gauss-
            // Seidel on their least squares), and a random search improves
            // them where they leave some free.
            const Real primal = std::inner_product(g.begin(), g.end(), w.begin(), 0.0);
            const bool trades = traded(w, p.held) > maximum - 1e-9;
            std::vector<Index> inside;
            for (Index i = 0; i < n; ++i)
            {
                if (w[i] > p.lower[i] && w[i] < p.upper[i] && w[i] != p.held[i])
                {
                    inside.push_back(i);
                }
            }
            const auto coefficient = [&](Index i, Index j)
            {
                if (j == 0)
                {
                    return -1.0;
                }
                if (j == 1)
                {
                    return trades ? (w[i] > p.held[i] ? 1.0 : -1.0) : 0.0;
                }
                return p.sector[i] == j - 2 && sectorWeight(p, w, j - 2) > p.atMost[j - 2] - 1e-9 ? 1.0 : 0.0;
            };
            for (int sweep = 0; sweep < 20000; ++sweep)
            {
                for (Index j = 0; j < x.size(); ++j)
                {
                    Real top = 0.0;
                    Real bottom = 0.0;
                    for (const Index i : inside)
                    {
                        const Real a = coefficient(i, j);
                        Real residual = g[i];
                        for (Index k = 0; k < x.size(); ++k)
                        {
                            residual += k == j ? 0.0 : coefficient(i, k) * x[k];
                        }
                        top -= a * residual;
                        bottom += a * a;
                    }
                    if (bottom > 0.0)
                    {
                        x[j] = j == 0 ? top / bottom : std::max(top / bottom, 0.0);
                    }
                }
            }
            std::mt19937_64 rng(1);
            std::normal_distribution<Real> normal(0.0, 1.0);
            Real best = bound(x);
            for (Real step = scale; step > 1e-9 * scale; step *= 0.7)
            {
                for (int k = 0; k < 400; ++k)
                {
                    std::vector<Real> y = x;
                    const bool one = k % 2 == 0;
                    const Index only = rng() % y.size();
                    for (Index j = 0; j < y.size(); ++j)
                    {
                        if (!one || j == only)
                        {
                            y[j] += step * normal(rng);
                        }
                        if (j > 0)
                        {
                            y[j] = std::max(y[j], 0.0);
                        }
                    }
                    const Real value = bound(y);
                    if (value > best)
                    {
                        best = value;
                        x = y;
                    }
                }
            }
            return (primal - best) / scale;
        }

    } // namespace

    // Bounds alone keep the methods of ADR-010, bit for bit.
    TEST(PortfolioConstraints, BoundsAloneChangeNothing)
    {
        const Problem p = problem(20, 3, 1.0, 0.0, 1);
        PortfolioConstraints bounds;
        bounds.lower = p.lower;
        bounds.upper = p.upper;
        EXPECT_EQ(mean_variance(p.covariance.view(), p.mu, bounds), mean_variance(p.covariance.view(), p.mu, p.lower, p.upper));
        EXPECT_EQ(maximum_sharpe(p.covariance.view(), p.mu, bounds), maximum_sharpe(p.covariance.view(), p.mu, p.lower, p.upper));
    }

    // Limits that do not bind leave the solution where the other methods put
    // it: the primal active set, and the search along the frontier.
    TEST(PortfolioConstraints, LimitsThatDoNotBindAgreeWithTheOtherMethods)
    {
        for (const Index n : {Index{4}, Index{15}, Index{60}})
        {
            for (const Real floor : {0.0, -0.05})
            {
                const Problem p = problem(n, 3, 10.0, floor, 10 + n);
                PortfolioConstraints c = p.constraints();
                c.trades = TradeLimit{p.held, 50.0};
                const std::vector<Real> a = mean_variance(p.covariance.view(), p.mu, c);
                const std::vector<Real> b = mean_variance(p.covariance.view(), p.mu, p.lower, p.upper);
                const std::vector<Real> s = maximum_sharpe(p.covariance.view(), p.mu, c);
                const std::vector<Real> t = maximum_sharpe(p.covariance.view(), p.mu, p.lower, p.upper);
                for (Index i = 0; i < n; ++i)
                {
                    EXPECT_NEAR(a[i], b[i], 1e-9) << n;
                    EXPECT_NEAR(s[i], t[i], 1e-7) << n;
                }
            }
        }
    }

    // Two assets, by hand. Variances 0.04 and 0.01, no correlation: the
    // minimum variance is 20 % and 80 %. From 60 % and 40 %, trading 30 % in
    // all moves 15 % from one to the other.
    TEST(PortfolioConstraints, TwoAssetsByHand)
    {
        const std::vector<Real> sigma = {0.04, 0.0, 0.0, 0.01};
        const std::vector<Real> zero(2, 0.0);
        const std::vector<Real> one(2, 1.0);
        const std::vector<Real> held = {0.6, 0.4};
        PortfolioConstraints c;
        c.lower = zero;
        c.upper = one;
        c.trades = TradeLimit{held, 0.3};
        std::vector<Real> w = mean_variance({sigma.data(), 2, 2}, {}, c);
        EXPECT_NEAR(w[0], 0.45, 1e-15);
        EXPECT_NEAR(w[1], 0.55, 1e-15);
        c.trades->maximum = 0.0;
        EXPECT_EQ(mean_variance({sigma.data(), 2, 2}, {}, c), held);
        c.trades->maximum = 0.8;
        w = mean_variance({sigma.data(), 2, 2}, {}, c);
        EXPECT_NEAR(w[0], 0.2, 1e-15);
        // A cap of 70 % on the second asset, as a sector of its own.
        const std::vector<Real> row = {0.0, 1.0};
        const std::vector<Real> cap = {0.7};
        c.limits = {row.data(), 1, 2};
        c.at_most = cap;
        w = mean_variance({sigma.data(), 2, 2}, {}, c);
        EXPECT_NEAR(w[0], 0.3, 1e-15);
        EXPECT_NEAR(w[1], 0.7, 1e-15);
    }

    // The limits hold, and no admissible portfolio does better: the duality
    // gap of the solution is zero.
    TEST(PortfolioConstraints, SectorAndTradeLimitsHoldAtTheOptimum)
    {
        Index binding = 0;
        for (std::uint64_t seed = 0; seed < 12; ++seed)
        {
            const Index n = 8 + 3 * static_cast<Index>(seed);
            const Problem p = problem(n, 3, 0.4, seed % 2 == 0 ? 0.0 : -0.1, 200 + seed);
            for (const Real maximum : {0.1, 0.5, 1.2})
            {
                PortfolioConstraints c = p.constraints();
                c.trades = TradeLimit{p.held, maximum};
                const std::vector<Real> w = mean_variance(p.covariance.view(), p.mu, c);
                expectAdmissible(p, w, maximum);
                EXPECT_LT(dualityGap(p, p.mu, w, maximum), 1e-6) << "seed " << seed << ", maximum " << maximum;
                binding += traded(w, p.held) > maximum - 1e-9 ? 1 : 0;
            }
        }
        EXPECT_GT(binding, 12u);
    }

    // The gap does see a portfolio that is not the optimum.
    TEST(PortfolioConstraints, TheDualityGapSeesAWorsePortfolio)
    {
        const Problem p = problem(14, 3, 0.4, 0.0, 200);
        EXPECT_GT(dualityGap(p, p.mu, p.held, 0.5), 1e-2);
    }

    // The portfolio of highest Sharpe ratio s under constraints is also the
    // one of highest utility w'mu - w'Sigma w / (2k), k = variance / return:
    // the frontier meets it there.
    TEST(PortfolioConstraints, TheMaximumSharpeRatioIsOnTheConstrainedFrontier)
    {
        for (std::uint64_t seed = 0; seed < 15; ++seed)
        {
            const Index n = 6 + 5 * static_cast<Index>(seed % 8);
            const Problem p = problem(n, 3, 0.4, seed % 2 == 0 ? 0.0 : -0.1, 400 + seed);
            for (const Real maximum : {0.2, 0.6, 5.0})
            {
                PortfolioConstraints c = p.constraints();
                c.trades = TradeLimit{p.held, maximum};
                const std::vector<Real> w = maximum_sharpe(p.covariance.view(), p.mu, c);
                expectAdmissible(p, w, maximum);
                const Real k = portfolio_variance(p.covariance.view(), w) / std::inner_product(w.begin(), w.end(), p.mu.begin(), 0.0);
                ASSERT_GT(k, 0.0);
                std::vector<Real> scaled = p.mu;
                for (Real &x : scaled)
                {
                    x *= k;
                }
                const std::vector<Real> v = mean_variance(p.covariance.view(), scaled, c);
                for (Index i = 0; i < n; ++i)
                {
                    EXPECT_NEAR(w[i], v[i], 1e-7) << "seed " << seed << ", maximum " << maximum;
                }
            }
        }
    }

    // A lower limit is an upper one with the signs turned.
    TEST(PortfolioConstraints, AFloorOnASector)
    {
        const Problem p = problem(12, 3, 1.0, 0.0, 77);
        PortfolioConstraints c = p.constraints();
        const std::vector<Real> before = mean_variance(p.covariance.view(), {}, c);
        const Index least = sectorWeight(p, before, 0) < sectorWeight(p, before, 1) ? 0 : 1;
        std::vector<Real> row(p.n);
        for (Index i = 0; i < p.n; ++i)
        {
            row[i] = p.sector[i] == least ? -1.0 : 0.0;
        }
        const std::vector<Real> floor = {-0.45};
        c.limits = {row.data(), 1, p.n};
        c.at_most = floor;
        EXPECT_NEAR(sectorWeight(p, mean_variance(p.covariance.view(), {}, c), least), 0.45, 1e-12);
    }

    // Caps that add up to exactly the budget leave one weight per sector.
    TEST(PortfolioConstraints, CapsThatAddUpToTheBudgetAreFeasible)
    {
        const Problem p = problem(12, 4, 0.25, 0.0, 5);
        for (const std::vector<Real> &w : {mean_variance(p.covariance.view(), {}, p.constraints()), maximum_sharpe(p.covariance.view(), p.mu, p.constraints())})
        {
            for (Index s = 0; s < 4; ++s)
            {
                EXPECT_NEAR(sectorWeight(p, w, s), 0.25, 1e-12);
            }
        }
    }

    TEST(PortfolioConstraints, AProblemWithoutASolutionIsUndefined)
    {
        const Problem tight = problem(12, 3, 0.3, 0.0, 9);
        EXPECT_THROW(mean_variance(tight.covariance.view(), {}, tight.constraints()), Undefined);
        const Problem p = problem(12, 3, 0.4, 0.0, 9);
        PortfolioConstraints c = p.constraints();
        // Held: everything in one sector, 60 % too much; 50 % may be traded.
        std::vector<Real> held(12, 0.0);
        held[0] = 1.0;
        c.trades = TradeLimit{held, 0.5};
        EXPECT_THROW(mean_variance(p.covariance.view(), {}, c), Undefined);
        c.trades->maximum = 1.2 + 1e-9;
        EXPECT_NO_THROW(mean_variance(p.covariance.view(), {}, c));
        // No positive expected return is another matter, and says so.
        const std::vector<Real> down(12, -0.001);
        for (const std::vector<Real> &mu : {down, std::vector<Real>(12, 0.0)})
        {
            try
            {
                maximum_sharpe(p.covariance.view(), mu, p.constraints());
                FAIL();
            }
            catch (const Undefined &error)
            {
                EXPECT_NE(std::string(error.what()).find("positive expected excess return"), std::string::npos);
            }
        }
    }

    // The size of an index: the lazy inequalities stay few enough.
    TEST(PortfolioConstraints, FiveHundredAssets)
    {
        const Problem p = problem(500, 11, 0.12, 0.0, 3);
        PortfolioConstraints c = p.constraints();
        c.trades = TradeLimit{p.held, 0.2};
        const std::vector<Real> w = mean_variance(p.covariance.view(), {}, c);
        expectAdmissible(p, w, 0.2);
        EXPECT_NEAR(traded(w, p.held), 0.2, 1e-9);
        // Most assets are left alone, exactly.
        Index still = 0;
        for (Index i = 0; i < p.n; ++i)
        {
            still += w[i] == p.held[i] ? 1 : 0;
        }
        EXPECT_GT(still, 100u);
        EXPECT_GT(utility(p, std::vector<Real>(p.n, 0.0), w), utility(p, std::vector<Real>(p.n, 0.0), p.held));
    }

} // namespace quantBacktest
