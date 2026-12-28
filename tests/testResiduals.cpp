// Residual statistical arbitrage (ADR-026): the pure functions, then the
// strategy.
#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/residuals.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        constexpr Real NaN = std::numeric_limits<Real>::quiet_NaN();

        bool sameBits(Real a, Real b)
        {
            return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b) || (std::isnan(a) && std::isnan(b));
        }

        // Columns 0 and 1 are the hedges of sectors 0 and 1; column j >= 2 is a
        // stock of sector j % 2 whose cumulated residual is an
        // Ornstein-Uhlenbeck process.
        struct ResidualMarket
        {
            testing::SyntheticMarket m;
            std::vector<Real> fees;
            std::vector<std::int64_t> sectors;
            std::vector<std::int64_t> hedges;
            Real reversion = 15.0;
            bool daily = false;
            /// With components, the asset 0 hedges every stock, and the asset 1
            /// is one of them.
            Index components = 0;

            ResidualMarket(Index rows, Index stocks, std::uint64_t seed, Real b = 0.75)
            {
                const Index assets = stocks + 2;
                m = testing::makeMarket(rows, assets, 1, {false, 0.0, 0.0});
                m.open.clear();
                m.high.clear();
                m.low.clear();
                m.universe.assign(rows * assets, 1);
                fees.assign(rows * assets, 0.0);
                std::mt19937_64 rng(seed);
                std::normal_distribution<Real> normal(0.0, 1.0);
                std::vector<Real> x(assets, 0.0);
                for (Index i = 0; i < assets; ++i)
                {
                    m.close[i] = 100.0;
                }
                for (Index t = 0; t < rows; ++t)
                {
                    std::array<Real, 2> factor = {0.01 * normal(rng), 0.012 * normal(rng)};
                    for (Index i = 0; i < assets; ++i)
                    {
                        Real r = i < 2 ? factor[i] : 0.0;
                        if (i >= 2)
                        {
                            const Real next = b * x[i] + 0.01 * normal(rng);
                            r = (0.6 + 0.15 * static_cast<Real>(i)) * factor[i % 2] + next - x[i];
                            x[i] = next;
                        }
                        sectors.push_back(i < 2 ? -1 : static_cast<std::int64_t>(i % 2));
                        hedges.push_back(i < 2 ? static_cast<std::int64_t>(i) : -1);
                        if (t > 0)
                        {
                            close(t, i) = close(t - 1, i) * (1.0 + r);
                        }
                    }
                }
            }

            Real &close(Index day, Index asset) { return m.close[m.at(day, asset)]; }

            MarketData data() const
            {
                MarketData d = m.data();
                d.borrow_fee = {fees.data(), m.days, m.assets};
                return d;
            }

            ResidualConfig config(Index window = 30) const
            {
                ResidualConfig c;
                c.window = window;
                c.reversion = reversion;
                c.open_long = 1.25;
                c.open_short = 1.25;
                c.close_long = 0.5;
                c.close_short = 0.75;
                c.centered = true;
                c.size = 0.05;
                c.sectors = sectors;
                c.sectors_by_date = true;
                c.hedges = hedges;
                c.hedges_by_date = true;
                c.daily_hedge = daily;
                if (components > 0)
                {
                    c.components = components;
                    c.estimation = window + 10;
                    c.sectors.clear();
                    c.sectors_by_date = false;
                    for (std::int64_t &code : c.hedges)
                    {
                        code = code == 0 ? 7 : -1;
                    }
                }
                return c;
            }

            void delist(Index asset, Index day)
            {
                m.delistings.push_back({asset, m.dates[day], DelistingKind::Merger});
                for (Index t = day; t < m.days; ++t)
                {
                    close(t, asset) = NaN;
                }
            }

            /// The rows [first, first + rows), with the events of these days.
            ResidualMarket part(Index first, Index rows) const
            {
                ResidualMarket cut = *this;
                const auto keep = [&](auto &table, Index width)
                {
                    const auto begin = table.begin() + static_cast<std::ptrdiff_t>(first * width);
                    table = std::remove_reference_t<decltype(table)>(begin, begin + static_cast<std::ptrdiff_t>(rows * width));
                };
                keep(cut.m.dates, 1);
                keep(cut.m.close, m.assets);
                keep(cut.m.volume, m.assets);
                keep(cut.m.universe, m.assets);
                keep(cut.fees, m.assets);
                keep(cut.sectors, m.assets);
                keep(cut.hedges, m.assets);
                cut.m.days = rows;
                const Date from = cut.m.dates.front();
                const Date to = cut.m.dates.back();
                std::erase_if(cut.m.delistings, [&](const Delisting &d)
                              { return d.date <= from || d.date > to; });
                std::erase_if(cut.m.splits, [&](const Split &s)
                              { return s.date <= from || s.date > to; });
                std::erase_if(cut.m.dividends, [&](const Dividend &d)
                              { return d.ex_date <= from || d.ex_date > to; });
                return cut;
            }
        };

        AllocationConfig allocation(const ResidualConfig &residuals)
        {
            AllocationConfig c;
            c.method = AllocationMethod::StatArbResidual;
            c.residuals = residuals;
            c.rebalancing = RebalancePolicy{};
            return c;
        }

        BacktestConfig backtest(Index lag = 0, const CostModel *costs = nullptr)
        {
            BacktestConfig c;
            c.initial_capital = 1e6;
            c.allow_short = true;
            c.extra_lag_days = lag;
            c.costs = costs;
            return c;
        }

        // Every event at once.
        ResidualMarket eventful()
        {
            ResidualMarket e(220, 10, 5, 0.85);
            e.reversion = 7.0;
            const Index a = e.m.assets;
            e.delist(5, 120);
            e.close(90, 4) = NaN;
            for (Index t = 140; t < e.m.days; ++t)
            {
                e.m.universe[t * a + 6] = 0;
            }
            for (Index t = 60; t < 220; ++t)
            {
                // The stocks 2 and 3 now and then, and the hedge 1 for a week.
                e.fees[t * a + 2] = t % 10 < 3 ? NaN : 0.0;
                e.fees[t * a + 1] = t >= 150 && t < 155 ? NaN : 0.0;
                e.sectors[t * a + 8] = t < 170 ? 0 : 1;
            }
            e.m.addSplit(7, 80, 2.0);
            e.m.dividends.push_back({9, e.m.dates[100], 1.0});
            return e;
        }

        // The four strategies: a hedge per sector or components, set at the
        // openings or every day.
        std::vector<ResidualMarket> variants(const ResidualMarket &market)
        {
            std::vector<ResidualMarket> out;
            for (const Index components : {Index{0}, Index{2}})
            {
                for (const bool daily : {false, true})
                {
                    out.push_back(market);
                    out.back().components = components;
                    out.back().daily = daily;
                }
            }
            return out;
        }

        // The definition, written again: the cumulated residual of a regression
        // solved on centred sums, then its own regression on itself.
        struct Score
        {
            Real beta;
            Real mean;
            Real sigma;
            Real days;
        };
        Score direct(const std::vector<Real> &y, const std::vector<Real> &x)
        {
            const auto ols = [](const std::vector<long double> &u, const std::vector<long double> &v)
            {
                long double n = static_cast<long double>(u.size()), su = 0, sv = 0, suu = 0, suv = 0;
                for (Index k = 0; k < u.size(); ++k)
                {
                    su += u[k];
                    sv += v[k];
                    suu += u[k] * u[k];
                    suv += u[k] * v[k];
                }
                const long double slope = (n * suv - su * sv) / (n * suu - su * su);
                return std::pair{slope, (sv - slope * su) / n};
            };
            const auto [beta, alpha] = ols({x.begin(), x.end()}, {y.begin(), y.end()});
            std::vector<long double> path;
            long double sum = 0;
            for (Index k = 0; k < y.size(); ++k)
            {
                sum += y[k] - alpha - beta * x[k];
                path.push_back(sum);
            }
            const auto [b, a] = ols({path.begin(), path.end() - 1}, {path.begin() + 1, path.end()});
            long double squares = 0;
            for (Index k = 1; k < path.size(); ++k)
            {
                const long double z = path[k] - a - b * path[k - 1];
                squares += z * z;
            }
            const long double variance = squares / static_cast<long double>(path.size() - 2);
            return {static_cast<Real>(beta), static_cast<Real>(a / (1 - b)), static_cast<Real>(std::sqrt(variance / (1 - b * b))),
                    static_cast<Real>(b > 0 && b < 1 ? -1 / std::log(b) : static_cast<long double>(NaN))};
        }

        class Watched final : public Strategy
        {
          public:
            explicit Watched(const AllocationConfig &config)
                : inner(config) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                inner.decide(market, book, decision);
                live.push_back(inner.live_residuals());
                held.push_back(inner.held());
            }

            AllocationStrategy inner;
            std::vector<std::vector<LiveResidual>> live;
            std::vector<std::vector<Real>> held;
        };

        bool sameState(const ResidualState &a, const ResidualState &b)
        {
            return a.side == b.side && a.hedge == b.hedge && sameBits(a.beta, b.beta) && a.modelled == b.modelled && sameBits(a.score, b.score) &&
                   sameBits(a.reversion, b.reversion);
        }

        bool sameLive(const std::vector<LiveResidual> &a, const std::vector<LiveResidual> &b)
        {
            return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const LiveResidual &x, const LiveResidual &y)
                              { return x.stock == y.stock && x.opened == y.opened && sameState(x.state, y.state); });
        }

        bool sameBook(const ResidualBook &a, const ResidualBook &b)
        {
            return a.modelled() == b.modelled() && std::equal(a.stocks().begin(), a.stocks().end(), b.stocks().begin(), b.stocks().end(), sameState);
        }

    } // namespace

    // ---- The model ----

    TEST(ResidualModelFit, IsTheDirectComputation)
    {
        const ResidualMarket market(61, 12, 3);
        int kept = 0;
        for (Index i = 2; i < market.m.assets; ++i)
        {
            std::vector<Real> y, x;
            for (Index t = 1; t < 61; ++t)
            {
                y.push_back(market.m.close[market.m.at(t, i)] / market.m.close[market.m.at(t - 1, i)] - 1.0);
                x.push_back(market.m.close[market.m.at(t, i % 2)] / market.m.close[market.m.at(t - 1, i % 2)] - 1.0);
            }
            const Score expected = direct(y, x);
            const std::optional<ResidualModel> model = fit_residual(y, x);
            ASSERT_EQ(model.has_value(), !std::isnan(expected.days)) << i;
            if (model)
            {
                ++kept;
                EXPECT_NEAR(model->beta, expected.beta, 1e-11);
                EXPECT_NEAR(model->mean, expected.mean, 1e-11);
                EXPECT_NEAR(model->sigma, expected.sigma, 1e-11);
                EXPECT_NEAR(model->reversion, expected.days, 1e-7);
            }
        }
        EXPECT_GT(kept, 8);
    }

    // On a long window, the parameters planted.
    TEST(ResidualModelFit, RecoversAPlantedProcess)
    {
        std::mt19937_64 rng(8);
        std::normal_distribution<Real> normal(0.0, 1.0);
        const Real b = 0.9;
        std::vector<Real> y, x;
        const Real start = 0.02;
        Real residual = start;
        for (int t = 0; t < 40000; ++t)
        {
            const Real next = b * residual + 0.01 * normal(rng);
            // In opposite pairs: the error on beta is not cumulated.
            x.push_back(t % 2 == 0 ? 0.01 * normal(rng) : -x.back());
            y.push_back(1.3 * x.back() + next - residual);
            residual = next;
        }
        const std::optional<ResidualModel> model = fit_residual(y, x);
        ASSERT_TRUE(model);
        EXPECT_NEAR(model->beta, 1.3, 0.02);
        // sqrt(1e-4 / (1 - b^2)), and -1 / log(b).
        EXPECT_NEAR(model->sigma, 0.01 / std::sqrt(1.0 - b * b), 0.001);
        EXPECT_NEAR(model->reversion, -1.0 / std::log(b), 0.7);
        // The constant of the first regression takes a straight line off the
        // cumulated residual, which ends at zero: -mean is the average of the
        // residuals at the two ends of the window, not the last one (ADR-026).
        EXPECT_NEAR(-model->mean, 0.5 * (start + residual), 0.002);
    }

    TEST(ResidualModelFit, HasNoModelWithoutAResidualThatReverts)
    {
        std::mt19937_64 rng(9);
        std::normal_distribution<Real> normal(0.0, 0.01);
        std::vector<Real> x, scaled, alternating, trending;
        for (int t = 0; t < 60; ++t)
        {
            x.push_back(normal(rng));
            scaled.push_back(1.7 * x.back() + 0.001);
            // X alternates: b is negative.
            alternating.push_back(t % 2 == 0 ? 0.01 : -0.01);
            // X is a parabola: it leaves its mean faster and faster.
            trending.push_back(0.0001 * t);
        }
        const std::vector<Real> flat(60, 0.0);
        EXPECT_FALSE(fit_residual(scaled, x));
        EXPECT_FALSE(fit_residual(x, flat));
        EXPECT_FALSE(fit_residual(alternating, x));
        const std::optional<ResidualModel> slow = fit_residual(trending, x);
        EXPECT_TRUE(!slow || slow->reversion > 30.0);
    }

    // Equation 16, at each threshold and on both sides of it.
    namespace
    {

        // Returns of `assets` assets on three hidden factors, plus noise.
        std::vector<std::vector<Real>> factorReturns(Index assets, Index days, std::uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::normal_distribution<Real> normal(0.0, 1.0);
            std::vector<std::vector<Real>> out(assets, std::vector<Real>(days));
            std::vector<std::array<Real, 3>> loadings(assets);
            for (std::array<Real, 3> &l : loadings)
            {
                l = {1.0 + 0.3 * normal(rng), normal(rng), normal(rng)};
            }
            for (Index t = 0; t < days; ++t)
            {
                const std::array<Real, 3> f = {0.010 * normal(rng), 0.006 * normal(rng), 0.004 * normal(rng)};
                for (Index i = 0; i < assets; ++i)
                {
                    out[i][t] = loadings[i][0] * f[0] + loadings[i][1] * f[1] + loadings[i][2] * f[2] + 0.01 * (1.0 + static_cast<Real>(i % 4)) * normal(rng);
                }
            }
            return out;
        }

        std::vector<std::span<const Real>> views(const std::vector<std::vector<Real>> &rows)
        {
            return {rows.begin(), rows.end()};
        }

        // Gaussian elimination in long double: the residuals of y on a constant
        // and on `factors`.
        std::vector<Real> leastSquares(const std::vector<Real> &y, const std::vector<std::vector<Real>> &factors)
        {
            const Index n = y.size();
            const Index k = factors.size() + 1;
            const auto x = [&](Index t, Index j)
            { return j == 0 ? 0.01L : static_cast<long double>(factors[j - 1][t]); };
            std::vector<std::vector<long double>> a(k, std::vector<long double>(k + 1, 0.0L));
            for (Index r = 0; r < k; ++r)
            {
                for (Index t = 0; t < n; ++t)
                {
                    for (Index c = 0; c < k; ++c)
                    {
                        a[r][c] += x(t, r) * x(t, c);
                    }
                    a[r][k] += x(t, r) * y[t];
                }
            }
            for (Index p = 0; p < k; ++p)
            {
                for (Index r = 0; r < k; ++r)
                {
                    if (r != p)
                    {
                        const long double f = a[r][p] / a[p][p];
                        for (Index c = p; c <= k; ++c)
                        {
                            a[r][c] -= f * a[p][c];
                        }
                    }
                }
            }
            std::vector<Real> out(n);
            for (Index t = 0; t < n; ++t)
            {
                long double e = y[t];
                for (Index j = 0; j < k; ++j)
                {
                    e -= a[j][k] / a[j][j] * x(t, j);
                }
                out[t] = static_cast<Real>(e);
            }
            return out;
        }

    } // namespace

    // The definition of an eigenvector, with more days than assets and with
    // fewer: rho v = lambda v, unit length, decreasing, and the returns of two
    // portfolios are uncorrelated, of variance lambda.
    TEST(Eigenportfolios, AreThoseOfTheCorrelationMatrix)
    {
        for (const auto &[assets, days] : {std::pair<Index, Index>{12, 80}, {40, 25}})
        {
            std::vector<std::vector<Real>> returns = factorReturns(assets, days, 3);
            // One that does not move.
            returns[5].assign(days, 0.0);
            const Index m = 6;
            const std::optional<Eigenportfolios> found = eigenportfolios(views(returns), m);
            ASSERT_TRUE(found);
            ASSERT_EQ(found->eigenvalues.size(), m);
            ASSERT_EQ(found->weights.size(), m * assets);
            std::vector<Real> mean(assets), sigma(assets);
            const Real scale = static_cast<Real>(days - 1);
            for (Index i = 0; i < assets; ++i)
            {
                for (const Real r : returns[i])
                {
                    mean[i] += r / static_cast<Real>(days);
                }
                for (const Real r : returns[i])
                {
                    sigma[i] += (r - mean[i]) * (r - mean[i]) / scale;
                }
                sigma[i] = std::sqrt(sigma[i]);
            }
            const auto q = [&](Index k, Index i)
            { return found->weights[k * assets + i]; };
            for (Index k = 0; k < m; ++k)
            {
                EXPECT_EQ(q(k, 5), 0.0);
                if (k > 0)
                {
                    EXPECT_LE(found->eigenvalues[k], found->eigenvalues[k - 1]);
                }
                Real length = 0.0;
                for (Index i = 0; i < assets; ++i)
                {
                    length += q(k, i) * sigma[i] * q(k, i) * sigma[i];
                    if (i == 5)
                    {
                        continue;
                    }
                    Real product = 0.0;
                    for (Index j = 0; j < assets; ++j)
                    {
                        Real rho = 0.0;
                        for (Index t = 0; j != 5 && t < days; ++t)
                        {
                            rho += (returns[i][t] - mean[i]) * (returns[j][t] - mean[j]) / (scale * sigma[i] * sigma[j]);
                        }
                        product += rho * q(k, j) * sigma[j];
                    }
                    EXPECT_NEAR(product, found->eigenvalues[k] * q(k, i) * sigma[i], 1e-10);
                }
                EXPECT_NEAR(length, 1.0, 1e-10);
                for (Index l = 0; l <= k; ++l)
                {
                    Real covariance = 0.0;
                    for (Index t = 0; t < days; ++t)
                    {
                        Real a = 0.0, b = 0.0;
                        for (Index i = 0; i < assets; ++i)
                        {
                            a += q(k, i) * (returns[i][t] - mean[i]);
                            b += q(l, i) * (returns[i][t] - mean[i]);
                        }
                        covariance += a * b / scale;
                    }
                    EXPECT_NEAR(covariance, k == l ? found->eigenvalues[k] : 0.0, 1e-10);
                }
            }
        }
        // All of them: the eigenvalues sum to the number of assets.
        const std::vector<std::vector<Real>> returns = factorReturns(8, 50, 4);
        const std::optional<Eigenportfolios> all = eigenportfolios(views(returns), 8);
        ASSERT_TRUE(all);
        EXPECT_NEAR(std::accumulate(all->eigenvalues.begin(), all->eigenvalues.end(), 0.0), 8.0, 1e-10);
        // More than there are: assets, days, or assets that are not another.
        EXPECT_FALSE(eigenportfolios(views(returns), 9));
        EXPECT_FALSE(eigenportfolios(views(factorReturns(30, 10, 4)), 10));
        std::vector<std::vector<Real>> twins = factorReturns(4, 50, 4);
        twins[3] = twins[2];
        EXPECT_TRUE(eigenportfolios(views(twins), 3));
        EXPECT_FALSE(eigenportfolios(views(twins), 4));
    }

    TEST(ComponentResiduals, AreTheDirectComputation)
    {
        const Index assets = 20, days = 90, window = 40, m = 3;
        const std::vector<std::vector<Real>> returns = factorReturns(assets, days, 8);
        const std::vector<Real> hedge = factorReturns(1, window, 9)[0];
        const auto models = fit_component_residuals(views(returns), hedge, m);
        const std::optional<Eigenportfolios> portfolios = eigenportfolios(views(returns), m);
        ASSERT_TRUE(portfolios);
        std::vector<std::vector<Real>> factors(m, std::vector<Real>(window, 0.0));
        for (Index k = 0; k < m; ++k)
        {
            for (Index t = 0; t < window; ++t)
            {
                for (Index i = 0; i < assets; ++i)
                {
                    factors[k][t] += portfolios->weights[k * assets + i] * returns[i][days - window + t];
                }
            }
        }
        Index compared = 0;
        for (Index i = 0; i < assets; ++i)
        {
            const std::vector<Real> y(returns[i].end() - static_cast<std::ptrdiff_t>(window), returns[i].end());
            // The process does not see a factor that the residual has nothing
            // of: `direct` on the residual and the hedge's own residual.
            const std::vector<Real> residual = leastSquares(y, factors);
            const Score expected = direct(residual, leastSquares(hedge, {residual}));
            const Score onHedge = direct(y, hedge);
            if (std::isnan(expected.days))
            {
                EXPECT_FALSE(models[i]);
                continue;
            }
            ASSERT_TRUE(models[i]);
            ++compared;
            EXPECT_NEAR(models[i]->beta, onHedge.beta, 1e-10);
            EXPECT_NEAR(models[i]->mean, expected.mean, 1e-9);
            EXPECT_NEAR(models[i]->sigma, expected.sigma, 1e-9);
            EXPECT_NEAR(models[i]->reversion / expected.days, 1.0, 1e-6);
        }
        EXPECT_GT(compared, 10u);
        // A hedge that does not move, and too few assets for the components.
        for (const auto &none : {fit_component_residuals(views(returns), std::vector<Real>(window, 0.01), m),
                                 fit_component_residuals(std::vector<std::span<const Real>>{returns[0], returns[1]}, hedge, m)})
        {
            EXPECT_TRUE(std::none_of(none.begin(), none.end(), [](const auto &model)
                                     { return model.has_value(); }));
        }
    }

    TEST(ResidualSignal, IsEquationSixteen)
    {
        const ResidualConfig config = ResidualMarket(40, 2, 1).config();
        const std::array<Real, 12> s = {-1.26, -1.25, -1.24, -0.51, -0.50, -0.49, 0.74, 0.75, 0.76, 1.24, 1.25, 1.26};
        const std::array<std::pair<int, std::array<int, 12>>, 3> table = {{
            {-1, {1, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1}},
            {0, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1}},
            {1, {1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1}},
        }};
        for (const auto &[before, after] : table)
        {
            for (Index k = 0; k < s.size(); ++k)
            {
                EXPECT_EQ(latch_step(before, residual_signal(s[k], config, true, true)), after[k]) << before << " at " << s[k];
            }
        }
        // Without a loan of its short leg, a side does not open; the other one
        // still closes.
        EXPECT_EQ(latch_step(-1, residual_signal(-2.0, config, false, true)), 0);
        EXPECT_EQ(latch_step(1, residual_signal(2.0, config, true, false)), 0);
    }

    // Acceptance test 18 of ADR-022: the sides are those of equation 16
    // applied by hand to the s-scores, with and without centred means, and a
    // residual too slow closes and prevents an opening.
    TEST(ResidualFold, ThePlantedResidualsGiveTheirSides)
    {
        const ResidualMarket market(260, 10, 17, 0.88);
        const MarketData data = market.data();
        const EventIndex events(data);
        const Index w = 40;
        for (const bool centered : {true, false})
        {
            ResidualConfig config = market.config(w);
            config.centered = centered;
            config.reversion = 9.0;
            ResidualBook book(config);
            std::vector<ResidualChange> changes;
            std::vector<int> side(market.m.assets, 0);
            std::set<RebalanceCause> causes;
            for (Index t = 0; t < market.m.days; ++t)
            {
                changes.clear();
                book.advance(MarketView(data, events, t), changes);
                for (const ResidualChange &c : changes)
                {
                    causes.insert(c.cause);
                }
                if (t < w)
                {
                    EXPECT_EQ(book.modelled(), 0u);
                    continue;
                }
                std::vector<Score> scores(market.m.assets, {NaN, NaN, NaN, NaN});
                Real sum = 0.0;
                Index kept = 0;
                for (Index i = 2; i < market.m.assets; ++i)
                {
                    std::vector<Real> y, x;
                    for (Index s = t - w + 1; s <= t; ++s)
                    {
                        y.push_back(data.close(s, i) / data.close(s - 1, i) - 1.0);
                        x.push_back(data.close(s, i % 2) / data.close(s - 1, i % 2) - 1.0);
                    }
                    scores[i] = direct(y, x);
                    if (scores[i].days < 9.0)
                    {
                        sum += scores[i].mean;
                        ++kept;
                    }
                }
                EXPECT_EQ(book.modelled(), kept) << t;
                for (Index i = 2; i < market.m.assets; ++i)
                {
                    const ResidualState &state = book.stocks()[i];
                    ASSERT_EQ(state.modelled, scores[i].days < 9.0) << t << " " << i;
                    if (!state.modelled)
                    {
                        side[i] = 0;
                    }
                    else
                    {
                        const Real centre = centered ? sum / static_cast<Real>(kept) : 0.0;
                        const Real s = (0.0 - scores[i].mean + centre) / scores[i].sigma;
                        ASSERT_NEAR(state.score, s, 1e-8);
                        if (s < -1.25)
                        {
                            side[i] = 1;
                        }
                        else if (s > 1.25)
                        {
                            side[i] = -1;
                        }
                        else if ((side[i] == 1 && s > -0.5) || (side[i] == -1 && s < 0.75))
                        {
                            side[i] = 0;
                        }
                    }
                    ASSERT_EQ(state.side, side[i]) << t << " " << i;
                }
                EXPECT_EQ(book.stocks()[0].side, 0);
                EXPECT_EQ(book.stocks()[1].side, 0);
            }
            EXPECT_EQ(causes, (std::set<RebalanceCause>{RebalanceCause::PairOpened, RebalanceCause::PairClosed, RebalanceCause::ModelRejected}));
        }
    }

    // ---- What is read ----

    TEST(ResidualFold, NothingAfterTheDayIsRead)
    {
        for (const ResidualMarket &market : variants(eventful()))
        {
            const MarketData data = market.data();
            const EventIndex events(data);
            const ResidualConfig config = market.config();
            std::mt19937_64 rng(4);
            std::uniform_real_distribution<Real> uniform(0.0, 1.0);
            for (Index t = 45; t < market.m.days; t += 7)
            {
                const ResidualBook full = fold_residuals(data, events, config, t);
                const ResidualMarket cut = market.part(0, t + 1);
                const MarketData cutData = cut.data();
                EXPECT_TRUE(sameBook(full, fold_residuals(cutData, EventIndex(cutData), cut.config(), t))) << t;

                ResidualMarket scrambled = market;
                for (Index k = (t + 1) * market.m.assets; k < market.m.close.size(); ++k)
                {
                    scrambled.m.close[k] = uniform(rng) < 0.1 ? NaN : 1.0 + 200.0 * uniform(rng);
                    scrambled.m.universe[k] = uniform(rng) < 0.5 ? 1 : 0;
                    scrambled.fees[k] = uniform(rng) < 0.5 ? NaN : 0.0;
                    scrambled.sectors[k] = static_cast<std::int64_t>(3.0 * uniform(rng)) - 1;
                    scrambled.hedges[k] = static_cast<std::int64_t>(k % market.m.assets) - 2;
                }
                const Date today = market.m.dates[t];
                for (Split &s : scrambled.m.splits)
                {
                    s.ratio = s.date > today ? 7.0 : s.ratio;
                }
                for (Dividend &d : scrambled.m.dividends)
                {
                    d.amount = d.ex_date > today ? 50.0 : d.amount;
                }
                if (t + 1 < market.m.days)
                {
                    scrambled.m.delistings.push_back({3, market.m.dates[t + 1], DelistingKind::Merger});
                }
                const MarketData other = scrambled.data();
                EXPECT_TRUE(sameBook(full, fold_residuals(other, EventIndex(other), scrambled.config(), t))) << t;
            }
        }
    }

    TEST(ResidualFold, ReadsTotalReturns)
    {
        const ResidualMarket plain(120, 4, 21);
        ResidualMarket events = plain;
        events.m.addSplit(3, 90, 4.0);
        // The share pays 2 on day 100: its later closes are lower by as much,
        // in proportion.
        const Index asset = 4;
        const Real ratio = (events.close(100, asset) - 2.0) / events.close(100, asset);
        for (Index t = 100; t < 120; ++t)
        {
            events.close(t, asset) *= ratio;
        }
        events.m.dividends.push_back({asset, events.m.dates[100], 2.0});
        const MarketData a = plain.data();
        const MarketData b = events.data();
        const ResidualBook expected = fold_residuals(a, EventIndex(a), plain.config(), 119);
        const ResidualBook book = fold_residuals(b, EventIndex(b), events.config(), 119);
        ASSERT_GT(expected.modelled(), 2u);
        for (Index i = 2; i < 6; ++i)
        {
            EXPECT_EQ(book.stocks()[i].side, expected.stocks()[i].side);
            EXPECT_EQ(book.stocks()[i].modelled, expected.stocks()[i].modelled);
            if (expected.stocks()[i].modelled)
            {
                EXPECT_NEAR(book.stocks()[i].score, expected.stocks()[i].score, 1e-9);
            }
        }
    }

    // Point 9 of ADR-022: a side forgets the first day of the data on the first
    // day its s-score is outside both intervals in which equation 16 keeps the
    // side it had.
    TEST(ResidualFold, TheFirstDayIsForgotten)
    {
        const ResidualMarket market(260, 10, 23);
        bool differed = false;
        for (Index offset = 20; offset < 80; offset += 3)
        {
            const ResidualMarket later = market.part(offset, market.m.days - offset);
            const MarketData a = market.data();
            const MarketData b = later.data();
            const EventIndex eventsA(a);
            const EventIndex eventsB(b);
            ResidualBook full(market.config());
            ResidualBook young(later.config());
            std::vector<ResidualChange> changes;
            std::vector<bool> forgotten(market.m.assets, false);
            for (Index t = 0; t < market.m.days; ++t)
            {
                full.advance(MarketView(a, eventsA, t), changes);
                if (t < offset)
                {
                    continue;
                }
                young.advance(MarketView(b, eventsB, t - offset), changes);
                for (Index i = 2; i < market.m.assets && t - offset >= 30; ++i)
                {
                    const ResidualState &x = full.stocks()[i];
                    const ResidualState &y = young.stocks()[i];
                    EXPECT_TRUE(sameBits(x.score, y.score)) << t;
                    const bool keeps = x.modelled && ((x.score >= -1.25 && x.score <= -0.5) || (x.score >= 0.75 && x.score <= 1.25));
                    forgotten[i] = forgotten[i] || !keeps;
                    differed |= x.side != y.side;
                    if (forgotten[i])
                    {
                        EXPECT_EQ(x.side, y.side) << t << " " << i;
                    }
                }
            }
            EXPECT_TRUE(std::all_of(forgotten.begin() + 2, forgotten.end(), [](bool f)
                                    { return f; }));
        }
        EXPECT_TRUE(differed);
    }

    // ---- The events ----

    namespace
    {

        // A day on which `stock` holds a position on `side` that it still
        // holds five days later, `npos` if there is none.
        Index openDay(const ResidualMarket &market, Index stock, int side)
        {
            const MarketData data = market.data();
            const EventIndex events(data);
            ResidualBook book(market.config());
            std::vector<ResidualChange> changes;
            Index run = 0;
            for (Index t = 0; t < market.m.days; ++t)
            {
                book.advance(MarketView(data, events, t), changes);
                run = book.stocks()[stock].side == side ? run + 1 : 0;
                if (run == 5)
                {
                    return t - 2;
                }
            }
            return npos;
        }

        // The changes of `stock` on day `day`, and the book after `last`.
        std::pair<std::vector<ResidualChange>, std::vector<int>> changesOn(const ResidualMarket &market, Index stock, Index day, Index last)
        {
            const MarketData data = market.data();
            const EventIndex events(data);
            ResidualBook book(market.config());
            std::vector<ResidualChange> out;
            std::vector<int> sides;
            for (Index t = 0; t <= last; ++t)
            {
                std::vector<ResidualChange> changes;
                book.advance(MarketView(data, events, t), changes);
                if (t >= day)
                {
                    sides.push_back(book.stocks()[stock].side);
                }
                for (const ResidualChange &c : changes)
                {
                    if (c.stock == stock && t == day)
                    {
                        out.push_back(c);
                    }
                }
            }
            return {out, sides};
        }

    } // namespace

    TEST(ResidualFold, AnEventClosesThePosition)
    {
        const ResidualMarket plain(400, 6, 31);
        const Index stock = 3;
        const Index hedge = 1;
        const Index a = plain.m.assets;
        for (const int side : {1, -1})
        {
            const Index day = openDay(plain, stock, side);
            ASSERT_NE(day, npos);
            const auto check = [&](const char *name, const std::function<void(ResidualMarket &)> &change, int reopens)
            {
                ResidualMarket market = plain;
                change(market);
                const auto [changes, sides] = changesOn(market, stock, day, day + 1);
                ASSERT_EQ(changes.size(), 1u) << name << " " << side;
                EXPECT_EQ(changes[0].cause, RebalanceCause::PairBroken) << name;
                EXPECT_EQ(changes[0].side, side) << name;
                EXPECT_EQ(changes[0].hedge, hedge) << name;
                EXPECT_EQ(sides[0], 0) << name;
                if (reopens == 0)
                {
                    EXPECT_EQ(sides[1], 0) << name;
                }
            };
            check("stock delisted", [&](ResidualMarket &m)
                  { m.delist(stock, day); }, 0);
            check("hedge delisted", [&](ResidualMarket &m)
                  { m.delist(hedge, day); }, 0);
            check("stock out", [&](ResidualMarket &m)
                  { m.m.universe[day * a + stock] = 0; }, 1);
            check("hedge out", [&](ResidualMarket &m)
                  { m.m.universe[day * a + hedge] = 0; }, 1);
            // The short leg: the hedge of a long, the stock of a short.
            check("recalled", [&](ResidualMarket &m)
                  { m.fees[day * a + (side > 0 ? hedge : stock)] = NaN; }, 1);
            check("sector", [&](ResidualMarket &m)
                  { m.sectors[day * a + stock] = 0; }, 1);
            check("no sector", [&](ResidualMarket &m)
                  { m.sectors[day * a + stock] = -1; }, 1);

            // The long leg needs no loan.
            ResidualMarket lent = plain;
            lent.fees[day * a + (side > 0 ? stock : hedge)] = NaN;
            EXPECT_EQ(changesOn(lent, stock, day, day).second[0], side);

            // A missing close: nothing that day, then no model for a window.
            for (const Index missing : {stock, hedge})
            {
                ResidualMarket gap = plain;
                gap.close(day, missing) = NaN;
                const auto [none, sides] = changesOn(gap, stock, day, day + 32);
                EXPECT_TRUE(none.empty());
                EXPECT_EQ(sides[0], side);
                for (Index k = 1; k <= 30; ++k)
                {
                    EXPECT_EQ(sides[k], 0) << k;
                }
                const auto next = changesOn(gap, stock, day + 1, day + 1).first;
                ASSERT_EQ(next.size(), 1u);
                EXPECT_EQ(next[0].cause, RebalanceCause::ModelRejected);
                EXPECT_TRUE(std::isnan(next[0].observed));
                EXPECT_EQ(next[0].limit, 15.0);
            }
        }
    }

    TEST(ResidualFold, ASectorHasOneHedge)
    {
        ResidualMarket market(60, 4, 2);
        const Index a = market.m.assets;
        for (Index t = 0; t < 60; ++t)
        {
            market.hedges[t * a + 2] = 1;
        }
        const MarketData data = market.data();
        EXPECT_THROW(fold_residuals(data, EventIndex(data), market.config(), 5), Error);
        // One of the two out of the universe leaves its place to the other.
        for (Index t = 0; t < 60; ++t)
        {
            market.m.universe[t * a + 1] = 0;
        }
        const MarketData replaced = market.data();
        const EventIndex events(replaced);
        const std::vector<Index> hedges = residual_hedges(MarketView(replaced, events, 40), market.config());
        EXPECT_EQ(hedges, (std::vector<Index>{npos, npos, npos, 2, 0, 2}));
    }

    // ---- The strategy ----

    TEST(ResidualsStrategy, TheCacheIsTheFold)
    {
        for (const ResidualMarket &market : variants(eventful()))
        {
            const MarketData data = market.data();
            const EventIndex events(data);
            Watched strategy(allocation(market.config()));
            (void)run_backtest(data, strategy, backtest());
            for (Index t = 0; t < market.m.days; t += 3)
            {
                const ResidualBook book = fold_residuals(data, events, market.config(), t);
                std::vector<LiveResidual> expected;
                for (Index i = 0; i < market.m.assets; ++i)
                {
                    if (book.stocks()[i].side != 0 || book.stocks()[i].modelled)
                    {
                        expected.push_back({i, book.stocks()[i], std::nullopt});
                    }
                }
                std::vector<LiveResidual> live = strategy.live[t];
                for (LiveResidual &p : live)
                {
                    EXPECT_EQ(p.opened.has_value(), p.state.side != 0);
                    p.opened.reset();
                }
                EXPECT_TRUE(sameLive(live, expected)) << t;
            }
        }
    }

    TEST(ResidualsStrategy, DecideAtIsTheBacktestOnEveryDay)
    {
        for (ResidualMarket &market : variants(eventful()))
        {
            // A closing that finds no quote on its execution day, of a stock that
            // does not open again at once: it can only be sent again.
            {
                AllocationStrategy strategy(allocation(market.config()));
                (void)run_backtest(market.data(), strategy, backtest());
                const auto &positions = strategy.residuals();
                const auto position = std::find_if(positions.begin(), positions.end(), [&](const ResidualRecord &p)
                                                   { return p.stock > 1 && p.stock != 5 && p.opened >= market.m.dates[60] && p.closed && p.cause == RebalanceCause::PairClosed; });
                ASSERT_NE(position, positions.end());
                const auto day = std::find(market.m.dates.begin(), market.m.dates.end(), *position->closed);
                market.close(static_cast<Index>(day - market.m.dates.begin()) + 1, position->stock) = NaN;
            }
            const AllocationConfig config = allocation(market.config());
            for (const Index lag : {Index{0}, Index{1}})
            {
                Watched full(config);
                (void)run_backtest(market.data(), full, backtest(lag));
                const std::vector<AllocationRecord> &history = full.inner.history();
                std::set<RebalanceCause> causes;
                for (const AllocationRecord &r : history)
                {
                    for (const RebalanceReason &reason : r.reasons)
                    {
                        causes.insert(reason.cause);
                    }
                }
                if (lag == 0)
                {
                    std::set<RebalanceCause> expected{RebalanceCause::PairOpened, RebalanceCause::PairClosed, RebalanceCause::PairBroken,
                                                      RebalanceCause::ModelRejected, RebalanceCause::Resent};
                    if (market.daily)
                    {
                        expected.insert(RebalanceCause::HedgeAdjusted);
                    }
                    EXPECT_EQ(causes, expected) << market.components << " " << market.daily;
                }
                for (Index t = 0; t < market.m.days; ++t)
                {
                    const ResidualMarket cut = market.part(0, t + 1);
                    const DecisionAt d = decide_at(cut.data(), allocation(cut.config()), backtest(lag));
                    const auto found = std::find_if(history.begin(), history.end(), [&](const AllocationRecord &r)
                                                    { return r.date == market.m.dates[t]; });
                    ASSERT_EQ(d.rebalances, found != history.end()) << t;
                    if (d.rebalances)
                    {
                        EXPECT_TRUE(std::equal(d.record->weights.begin(), d.record->weights.end(), found->weights.begin(), found->weights.end(), sameBits)) << t;
                        EXPECT_EQ(d.record->eligible, found->eligible);
                        ASSERT_EQ(d.record->reasons.size(), found->reasons.size());
                        for (Index k = 0; k < found->reasons.size(); ++k)
                        {
                            EXPECT_EQ(d.record->reasons[k].cause, found->reasons[k].cause);
                            EXPECT_EQ(d.record->reasons[k].asset, found->reasons[k].asset);
                            EXPECT_EQ(d.record->reasons[k].other, found->reasons[k].other);
                            EXPECT_TRUE(sameBits(d.record->reasons[k].observed, found->reasons[k].observed));
                        }
                    }
                    EXPECT_TRUE(std::equal(d.held.begin(), d.held.end(), full.held[t].begin(), full.held[t].end(), sameBits)) << t;
                    EXPECT_TRUE(sameLive(d.residuals, full.live[t])) << t;
                }
            }
        }
    }

    // Each target is rebuilt from the positions of the run, an untouched
    // asset being one whose positions did not change that day.
    TEST(ResidualsStrategy, ATargetIsTheSumOfTheOpenLegs)
    {
        const ResidualMarket market(260, 12, 41);
        const ProportionalCost costs(0.0005);
        const ComparedRuns runs = run_with_comparisons(market.data(), allocation(market.config()), backtest(0, &costs));
        ASSERT_GT(runs.residuals.size(), 40u);
        for (const AllocationRecord &record : runs.allocations)
        {
            std::vector<Real> expected(market.m.assets, 0.0);
            std::vector<bool> sent(market.m.assets, false);
            for (const ResidualRecord &p : runs.residuals)
            {
                if (p.opened <= record.date && (!p.closed || *p.closed > record.date))
                {
                    expected[p.stock] += 0.05 * p.side;
                    expected[p.hedge] -= 0.05 * p.side * p.beta;
                }
                if (p.opened == record.date || p.closed == record.date)
                {
                    sent[p.stock] = true;
                    sent[p.hedge] = true;
                }
            }
            for (Index i = 0; i < market.m.assets; ++i)
            {
                ASSERT_EQ(!std::isnan(record.weights[i]), sent[i]);
                if (sent[i])
                {
                    EXPECT_NEAR(record.weights[i], expected[i], 1e-14);
                }
            }
        }
        for (const ResidualRecord &p : runs.residuals)
        {
            EXPECT_EQ(p.side, p.score < 0 ? 1 : -1);
            EXPECT_GT(std::abs(p.score), 1.25);
            EXPECT_EQ(p.hedge, p.stock % 2);
        }
        // The comparisons.
        EXPECT_FALSE(runs.buy_and_hold);
        EXPECT_NE(runs.buy_and_hold_omitted, "");
        EXPECT_NE(runs.equal_weight_rule, "");
        const auto first = std::find_if(runs.equal_weight.journal.begin(), runs.equal_weight.journal.end(), [](const OrderRecord &o)
                                        { return o.status == OrderStatus::Filled; });
        ASSERT_NE(first, runs.equal_weight.journal.end());
        EXPECT_GE(first->decision_date, market.m.dates[30]);
        EXPECT_TRUE(std::none_of(runs.equal_weight.journal.begin(), runs.equal_weight.journal.end(), [](const OrderRecord &o)
                                 { return o.asset < 2; }));
        EXPECT_GT(runs.gross->value.back(), runs.strategy.value.back());
        // The spread that was planted reverts: the strategy earns it, before
        // costs. It says nothing of a real market.
        EXPECT_GT(runs.gross->value.back(), 1e6);
    }

    // Executed at the close it is decided on and without cost, the book is
    // neutral to every hedge after every close: the value held in the stocks,
    // times the betas of the day, is that of the hedge. Set at the openings,
    // it is not.
    TEST(ResidualsStrategy, ADailyHedgeIsNeutralEveryDay)
    {
        for (const ResidualMarket &market : variants(ResidualMarket(200, 10, 17)))
        {
            const ProportionalCost free(0.0);
            BacktestConfig config = backtest(0, &free);
            config.timing = ExecutionTiming::SameClose;
            const MarketData data = market.data();
            Watched strategy(allocation(market.config()));
            const BacktestResult run = run_backtest(data, strategy, config);
            const Index a = market.m.assets;
            Real worst = 0.0;
            Index open = 0;
            for (Index t = 0; t < market.m.days; ++t)
            {
                std::vector<Real> left(a, 0.0);
                for (const LiveResidual &p : strategy.live[t])
                {
                    if (p.state.side != 0)
                    {
                        left[p.state.hedge] += p.state.beta * run.shares[t * a + p.stock] * data.close(t, p.stock) / run.value[t];
                        ++open;
                    }
                }
                for (Index h = 0; h < (market.components > 0 ? 1u : 2u); ++h)
                {
                    worst = std::max(worst, std::abs(left[h] + run.shares[t * a + h] * data.close(t, h) / run.value[t]));
                }
            }
            EXPECT_GT(open, 200u);
            if (market.daily)
            {
                EXPECT_LT(worst, 1e-12);
            }
            else
            {
                EXPECT_GT(worst, 1e-4);
            }
        }
    }

    // An order that waits: the hedge of a stock not bought yet is that of the
    // size asked for, on every day until it is held.
    TEST(ResidualsStrategy, ADailyHedgeWaitsForNothing)
    {
        for (ResidualMarket &market : variants(ResidualMarket(160, 8, 23)))
        {
            if (!market.daily)
            {
                continue;
            }
            Watched strategy(allocation(market.config()));
            (void)run_backtest(market.data(), strategy, backtest(3));
            const Index a = market.m.assets;
            Index waiting = 0;
            for (const AllocationRecord &record : strategy.inner.history())
            {
                const Index t = static_cast<Index>(std::find(market.m.dates.begin(), market.m.dates.end(), record.date) - market.m.dates.begin());
                std::vector<Real> expected(a, 0.0);
                std::vector<bool> used(a, false);
                for (const LiveResidual &p : strategy.live[t])
                {
                    if (p.state.side != 0)
                    {
                        const Real now = strategy.held[t][p.stock];
                        const bool holds = now != 0.0 && (now > 0.0) == (p.state.side > 0);
                        waiting += holds ? 0 : 1;
                        used[p.state.hedge] = true;
                        expected[p.state.hedge] -= p.state.beta * (holds ? now : 0.05 * p.state.side);
                    }
                }
                for (Index h = 0; h < 2; ++h)
                {
                    if (used[h])
                    {
                        EXPECT_NEAR(std::isnan(record.weights[h]) ? strategy.held[t][h] : record.weights[h], expected[h], 1e-14) << t;
                    }
                }
            }
            EXPECT_GT(waiting, 20u);
        }
    }

    TEST(ResidualFold, WithComponentsOneAssetHedgesEveryStock)
    {
        ResidualMarket market(120, 6, 2);
        market.components = 2;
        const MarketData data = market.data();
        const EventIndex events(data);
        ResidualConfig config = market.config();
        EXPECT_EQ(residual_hedges(MarketView(data, events, 40), config), (std::vector<Index>{npos, 0, 0, 0, 0, 0, 0, 0}));
        // The correlation matrix reads 40 returns: no model before.
        EXPECT_EQ(fold_residuals(data, events, config, 39).modelled(), 0u);
        EXPECT_GT(fold_residuals(data, events, config, 40).modelled(), 0u);
        EXPECT_TRUE(residual_eligible(MarketView(data, events, 39), config).empty());
        EXPECT_EQ(residual_eligible(MarketView(data, events, 40), config).size(), 7u);
        // As many components as stocks leave no residual.
        config.components = 7;
        EXPECT_EQ(fold_residuals(data, events, config, 60).modelled(), 0u);
        config = market.config();
        config.hedges[60 * market.m.assets + 1] = 3;
        EXPECT_THROW(fold_residuals(data, events, config, 60), Error);
        // A close missing: the stock waits for the matrix, the others do not.
        market.close(70, 4) = NaN;
        const MarketData gap = market.data();
        const EventIndex gaps(gap);
        for (Index t = 71; t <= 110; ++t)
        {
            EXPECT_FALSE(fold_residuals(gap, gaps, market.config(), t).stocks()[4].modelled);
        }
        EXPECT_GT(fold_residuals(gap, gaps, market.config(), 75).modelled(), 0u);
        const std::vector<Index> eligible = residual_eligible(MarketView(gap, gaps, 111), market.config());
        EXPECT_EQ(std::count(eligible.begin(), eligible.end(), Index{4}), 1);
    }

    // One position, executed at the closes of its own signals without cost:
    // the profit is the leg times the return of the stock less beta times that
    // of the hedge.
    TEST(ResidualsStrategy, TheProfitOfOnePosition)
    {
        const ResidualMarket market(200, 1, 6);
        const ProportionalCost free(0.0);
        BacktestConfig config = backtest(0, &free);
        config.timing = ExecutionTiming::SameClose;
        const MarketData data = market.data();
        // Alone, a stock has no other mean to be centred on.
        ResidualConfig residuals = market.config();
        residuals.centered = false;
        AllocationStrategy strategy(allocation(residuals));
        const BacktestResult run = run_backtest(data, strategy, config);
        ASSERT_GT(strategy.residuals().size(), 4u);
        const auto row = [&](Date d)
        { return static_cast<Index>(std::find(market.m.dates.begin(), market.m.dates.end(), d) - market.m.dates.begin()); };
        for (const ResidualRecord &p : strategy.residuals())
        {
            if (!p.closed)
            {
                continue;
            }
            const Index from = row(p.opened);
            const Index to = row(*p.closed);
            const Real leg = 0.05 * run.value[from];
            const Real stock = data.close(to, p.stock) / data.close(from, p.stock) - 1.0;
            const Real hedge = data.close(to, p.hedge) / data.close(from, p.hedge) - 1.0;
            EXPECT_NEAR(run.value[to] - run.value[from], p.side * leg * (stock - p.beta * hedge), 1e-6);
        }
    }

    TEST(ResidualsStrategy, RefusesWhatHasNoMeaning)
    {
        const ResidualMarket market(60, 4, 1);
        const AllocationConfig good = allocation(market.config());
        (void)AllocationStrategy(good);
        for (const auto change : {+[](AllocationConfig &c)
                                  { c.residuals->window = 4; },
                                  +[](AllocationConfig &c)
                                  { c.residuals->reversion = 0.0; },
                                  +[](AllocationConfig &c)
                                  { c.residuals->open_long = NaN; },
                                  +[](AllocationConfig &c)
                                  { c.residuals->close_long = 1.25; },
                                  +[](AllocationConfig &c)
                                  { c.residuals->close_short = -0.1; },
                                  +[](AllocationConfig &c)
                                  { c.residuals->size = 1.1; },
                                  +[](AllocationConfig &c)
                                  { c.residuals->hedges.clear(); },
                                  +[](AllocationConfig &c)
                                  { c.residuals.reset(); },
                                  +[](AllocationConfig &c)
                                  { c.method = AllocationMethod::EqualWeight; },
                                  +[](AllocationConfig &c)
                                  { c.rebalancing = every_n_days(1); },
                                  +[](AllocationConfig &c)
                                  { c.rebalancing.cooldown = 1; },
                                  +[](AllocationConfig &c)
                                  { c.max_gross = 1.0; },
                                  +[](AllocationConfig &c)
                                  { c.max_weight = 0.5; }})
        {
            AllocationConfig bad = good;
            change(bad);
            EXPECT_THROW(AllocationStrategy{bad}, Error);
        }
        ResidualMarket onComponents = market;
        onComponents.components = 2;
        const AllocationConfig fine = allocation(onComponents.config());
        (void)AllocationStrategy(fine);
        for (const auto change : {+[](ResidualConfig &c)
                                  { c.estimation = 29; },
                                  +[](ResidualConfig &c)
                                  { c.components = 27; },
                                  +[](ResidualConfig &c)
                                  { c.components = 0; },
                                  +[](ResidualConfig &c)
                                  { c.sectors = c.hedges; }})
        {
            AllocationConfig bad = fine;
            change(*bad.residuals);
            EXPECT_THROW(AllocationStrategy{bad}, Error);
        }
        BacktestConfig longOnly = backtest();
        longOnly.allow_short = false;
        EXPECT_THROW(check_against(good, longOnly), Error);
    }

} // namespace quantBacktest
