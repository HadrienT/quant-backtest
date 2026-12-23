// Pairs trading (ADR-022): the pure functions, then the strategy. The numbers
// of the tests are the acceptance tests of the ADR.
#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/grid.hpp"
#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/costs/impact.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        constexpr Real NaN = std::numeric_limits<Real>::quiet_NaN();

        // A market with borrow fees by asset beside the arrays of
        // SyntheticMarket.
        struct PairMarket
        {
            testing::SyntheticMarket m;
            /// Zero, or NaN where the asset cannot be borrowed.
            std::vector<Real> fees;

            PairMarket() = default;
            /// `rows` business days, every close at 100, everything in the
            /// universe and free to borrow.
            PairMarket(Index rows, Index assets)
            {
                m = testing::makeMarket(rows, assets, 1, {false, 0.0, 0.0});
                m.open.clear();
                m.high.clear();
                m.low.clear();
                m.close.assign(rows * assets, 100.0);
                m.universe.assign(rows * assets, 1);
                fees.assign(rows * assets, 0.0);
            }

            MarketData data() const
            {
                MarketData d = m.data();
                d.borrow_fee = {fees.data(), m.days, m.assets};
                return d;
            }

            Real &close(Index day, Index asset) { return m.close[m.at(day, asset)]; }

            /// The first `rows` days, events after them included or not.
            PairMarket through(Index rows, bool laterEvents) const
            {
                PairMarket cut = *this;
                cut.m.days = rows;
                cut.m.dates.resize(rows);
                for (std::vector<Real> *table : {&cut.m.close, &cut.m.volume, &cut.fees})
                {
                    table->resize(rows * m.assets);
                }
                cut.m.universe.resize(rows * m.assets);
                if (!laterEvents)
                {
                    const Date last = m.dates[rows - 1];
                    std::erase_if(cut.m.dividends, [&](const Dividend &d)
                                  { return d.ex_date > last; });
                    std::erase_if(cut.m.splits, [&](const Split &s)
                                  { return s.date > last; });
                    std::erase_if(cut.m.delistings, [&](const Delisting &d)
                                  { return d.date > last; });
                }
                return cut;
            }

            /// Without its first `rows` days.
            PairMarket after(Index rows) const
            {
                PairMarket cut = *this;
                cut.m.days = m.days - rows;
                const auto drop = [&](auto &table, Index n)
                { table.erase(table.begin(), table.begin() + static_cast<std::ptrdiff_t>(n)); };
                drop(cut.m.dates, rows);
                drop(cut.m.close, rows * m.assets);
                drop(cut.m.volume, rows * m.assets);
                drop(cut.m.universe, rows * m.assets);
                drop(cut.fees, rows * m.assets);
                const Date first = m.dates[rows];
                std::erase_if(cut.m.dividends, [&](const Dividend &d)
                              { return d.ex_date <= first; });
                std::erase_if(cut.m.splits, [&](const Split &s)
                              { return s.date <= first; });
                std::erase_if(cut.m.delistings, [&](const Delisting &d)
                              { return d.date <= first; });
                return cut;
            }
        };

        CalendarSchedule everyFrom(Index every, Date anchor)
        {
            return {CalendarRule::EveryNDays, every, anchor};
        }

        PairsConfig tradingDays(Index formation, Index trading, Index pairs, Real openAt, PairNormalization normalized = PairNormalization::Formation)
        {
            return {{formation, false}, trading, pairs, openAt, normalized};
        }

        Real sampleDeviation(const std::vector<Real> &x)
        {
            Real mean = 0.0;
            for (const Real v : x)
            {
                mean += v / static_cast<Real>(x.size());
            }
            Real squares = 0.0;
            for (const Real v : x)
            {
                squares += (v - mean) * (v - mean);
            }
            return std::sqrt(squares / static_cast<Real>(x.size() - 1));
        }

        // Two assets, the second at 100 for ever; the first at 100 on day 0,
        // then at 100 (1 + x) with a small zigzag over the formation period,
        // which ends on day `Formed`. The set then trades Every - 1 days and
        // ends on day Formed + Every.
        struct Planted
        {
            static constexpr Index Formed = 20;
            static constexpr Index Every = 10;

            PairMarket market;
            std::vector<Real> x;

            explicit Planted(Index rows = Formed + Every + 1)
                : market(rows, 2)
            {
                for (Index t = 1; t <= Formed; ++t)
                {
                    x.push_back((t % 2 == 0 ? 0.01 : -0.01) * (1.0 + 0.1 * static_cast<Real>(t % 5)));
                }
                write();
            }

            void write()
            {
                for (Index t = 1; t <= Formed; ++t)
                {
                    market.close(t, 0) = 100.0 * (1.0 + x[t - 1]);
                }
            }

            Real sigma() const { return sampleDeviation(x); }

            /// The difference of the indices, in standard deviations, on the
            /// k-th trading day of the set, with normalized=formation.
            void trade(Index k, Real z) { market.close(Formed + k, 0) = 100.0 * (1.0 + z * sigma()); }

            CalendarSchedule calendar() const { return everyFrom(Every, market.m.dates[Formed]); }

            /// The side after the close of each day after the formation.
            std::vector<int> sides(const PairsConfig &config) const
            {
                const MarketData data = market.data();
                const EventIndex events(data);
                std::vector<int> out;
                for (Index t = Formed + 1; t < market.m.days; ++t)
                {
                    const PairSet set = fold_pairs(data, events, config, calendar(), Formed, t);
                    EXPECT_EQ(set.pairs().size(), 1u);
                    out.push_back(set.pairs().front().side);
                }
                return out;
            }
        };

        bool sameBits(Real a, Real b)
        {
            return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b) || (std::isnan(a) && std::isnan(b));
        }

        bool samePair(const FormedPair &a, const FormedPair &b)
        {
            return a.first == b.first && a.second == b.second && sameBits(a.distance, b.distance) && sameBits(a.sigma, b.sigma);
        }

        bool sameSet(const PairSet &a, const PairSet &b)
        {
            return a.ended() == b.ended() && a.formed() == b.formed() &&
                   std::equal(a.pairs().begin(), a.pairs().end(), b.pairs().begin(), b.pairs().end(),
                              [](const PairState &x, const PairState &y)
                              { return samePair(x.pair, y.pair) && x.side == y.side && x.broken == y.broken && sameBits(x.spread, y.spread); });
        }

        // Pairs of assets that share a path and differ by a mean-reverting
        // spread, which now and then changes sign in a day, with dividends,
        // splits and every event that closes a pair or drops an order.
        PairMarket eventful(Index days, Index couples, std::uint64_t seed)
        {
            PairMarket market(days, 2 * couples);
            testing::SyntheticMarket &m = market.m;
            if (days / 2 + 5 * m.assets > days)
            {
                throw Error("too few days for the splits of this market");
            }
            std::mt19937_64 rng(seed);
            std::normal_distribution<Real> normal(0.0, 1.0);
            std::uniform_real_distribution<Real> uniform(0.0, 1.0);
            for (Index c = 0; c < couples; ++c)
            {
                Real path = 0.0;
                Real spread = 0.0;
                for (Index t = 0; t < days; ++t)
                {
                    path += 0.012 * normal(rng);
                    spread = 0.9 * spread + 0.012 * normal(rng);
                    if (uniform(rng) < 0.04)
                    {
                        spread = -1.6 * spread;
                    }
                    m.close[m.at(t, 2 * c)] = (50.0 + 10.0 * static_cast<Real>(c)) * std::exp(path + 0.5 * spread);
                    m.close[m.at(t, 2 * c + 1)] = 80.0 * std::exp(path - 0.5 * spread);
                }
            }
            for (Index i = 0; i < m.assets; ++i)
            {
                for (Index t = 20 + 3 * i; t < days; t += 61)
                {
                    m.dividends.push_back({i, m.dates[t], 0.3});
                }
                if (i % 3 == 1)
                {
                    m.addSplit(i, days / 2 + 5 * i, i % 2 == 0 ? 0.5 : 2.0);
                }
                for (Index t = 0; t < days; ++t)
                {
                    if (uniform(rng) < 0.004)
                    {
                        market.close(t, i) = NaN;
                    }
                    if (uniform(rng) < 0.02)
                    {
                        market.fees[m.at(t, i)] = NaN;
                    }
                }
            }
            return market;
        }

        void delist(PairMarket &market, Index asset, Index day)
        {
            market.m.delistings.push_back({asset, market.m.dates[day], DelistingKind::Merger});
            for (Index t = day; t < market.m.days; ++t)
            {
                market.close(t, asset) = NaN;
            }
        }

        void leaveUniverse(PairMarket &market, Index asset, Index day)
        {
            for (Index t = day; t < market.m.days; ++t)
            {
                market.m.universe[market.m.at(t, asset)] = 0;
            }
        }

    } // namespace

    // Acceptance test 1: the step alone, at each threshold of Gatev, Goetzmann
    // and Rouwenhorst with open_at = 2, from each side.
    TEST(PairLatch, TheStepOfPairsTrading)
    {
        const std::array<Real, 7> z = {-2.1, -2.0, -1.0, 0.0, 1.0, 2.0, 2.1};
        const std::array<std::pair<int, std::array<int, 7>>, 3> table = {{
            {-1, {1, 0, 0, 0, -1, -1, -1}},
            {0, {1, 0, 0, 0, 0, 0, -1}},
            {1, {1, 1, 1, 0, 0, 0, -1}},
        }};
        for (const Real sigma : {1.0, 0.25, 0.03})
        {
            for (const auto &[before, after] : table)
            {
                for (Index k = 0; k < z.size(); ++k)
                {
                    EXPECT_EQ(latch_step(before, pair_signal(z[k] * sigma, sigma, 2.0, true, true)), after[k]) << before << " at " << z[k];
                }
            }
        }
        // The short leg of side +1 is the second asset, of side -1 the first.
        // A side that cannot open does not keep the other one open.
        EXPECT_EQ(latch_step(0, pair_signal(-3.0, 1.0, 2.0, true, false)), 0);
        EXPECT_EQ(latch_step(0, pair_signal(-3.0, 1.0, 2.0, false, true)), 1);
        EXPECT_EQ(latch_step(0, pair_signal(3.0, 1.0, 2.0, false, true)), 0);
        EXPECT_EQ(latch_step(0, pair_signal(3.0, 1.0, 2.0, true, false)), -1);
        EXPECT_EQ(latch_step(-1, pair_signal(-3.0, 1.0, 2.0, true, false)), 0);
        EXPECT_EQ(latch_step(1, pair_signal(3.0, 1.0, 2.0, false, true)), 0);
        // Zero up to the rounding of the indices is a crossing, a small
        // difference is not.
        EXPECT_EQ(latch_step(1, pair_signal(-9e-13, 0.01, 2.0, true, true)), 0);
        EXPECT_EQ(latch_step(-1, pair_signal(9e-13, 0.01, 2.0, true, true)), 0);
        EXPECT_EQ(latch_step(1, pair_signal(-1.1e-12, 0.01, 2.0, true, true)), 1);
        EXPECT_EQ(latch_step(-1, pair_signal(1.1e-12, 0.01, 2.0, true, true)), -1);
    }

    // The same step under equation 16 of Avellaneda and Lee (2010), cutoffs of
    // p. 19: buy under -1.25, sell short above 1.25, close a long above -0.50
    // and a short under 0.75.
    TEST(PairLatch, TheSameStepUnderEquationSixteen)
    {
        const auto signal = [](Real s)
        { return LatchSignal{s < -1.25 ? 1 : (s > 1.25 ? -1 : 0), s > -0.50, s < 0.75}; };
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
                EXPECT_EQ(latch_step(before, signal(s[k])), after[k]) << before << " at " << s[k];
            }
        }
    }

    // Acceptance test 2: a planted spread, up to the day the set ends.
    TEST(PairFold, APlantedSpreadGivesItsSides)
    {
        Planted planted;
        const std::array<Real, 10> z = {1.9, 2.1, 1.0, 0.1, -0.1, -1.9, -2.1, 2.5, 1.0, 1.0};
        for (Index k = 0; k < z.size(); ++k)
        {
            planted.trade(k + 1, z[k]);
        }
        const PairsConfig config = tradingDays(20, 1, 1, 2.0);
        EXPECT_EQ(planted.sides(config), (std::vector<int>{0, -1, -1, -1, 0, 0, 1, -1, -1, 0}));

        // The changes, each with what was observed.
        const MarketData data = planted.market.data();
        const EventIndex events(data);
        PairSet set(MarketView(data, events, Planted::Formed), config);
        EXPECT_EQ(set.eligible(), 2u);
        EXPECT_NEAR(set.pairs().front().pair.sigma, planted.sigma(), 1e-15);
        std::vector<PairChange> changes;
        for (Index t = Planted::Formed + 1; t < data.dates.size(); ++t)
        {
            EXPECT_FALSE(set.ended());
            set.advance(MarketView(data, events, t), planted.calendar(), changes);
        }
        EXPECT_TRUE(set.ended());
        const std::vector<std::tuple<RebalanceCause, int, Real>> expected = {
            {RebalanceCause::PairOpened, -1, 2.1}, {RebalanceCause::PairClosed, -1, -0.1}, {RebalanceCause::PairOpened, 1, -2.1}, {RebalanceCause::PairClosed, 1, 2.5}, {RebalanceCause::PairOpened, -1, 2.5}, {RebalanceCause::PairEnded, -1, NaN}};
        ASSERT_EQ(changes.size(), expected.size());
        for (Index k = 0; k < changes.size(); ++k)
        {
            const auto &[cause, side, spread] = expected[k];
            EXPECT_EQ(changes[k].cause, cause) << k;
            EXPECT_EQ(changes[k].side, side) << k;
            if (std::isnan(spread))
            {
                EXPECT_TRUE(std::isnan(changes[k].spread)) << k;
            }
            else
            {
                // A few roundings of a difference of indices near one, over a
                // standard deviation of 0.012.
                EXPECT_NEAR(changes[k].spread, spread, 1e-12) << k;
            }
        }
    }

    // With two rebalancings of trading, the set goes through the first one.
    TEST(PairFold, ASetEndsOnTheRebalancingItWasGiven)
    {
        Planted planted(Planted::Formed + 2 * Planted::Every + 1);
        for (Index k = 1; k <= 2 * Planted::Every; ++k)
        {
            planted.trade(k, 2.5);
        }
        std::vector<int> expected(2 * Planted::Every, -1);
        expected.back() = 0;
        EXPECT_EQ(planted.sides(tradingDays(20, 2, 1, 2.0)), expected);
        // With one, it ends ten days before and stays so.
        std::fill(expected.begin() + Planted::Every - 1, expected.end(), 0);
        EXPECT_EQ(planted.sides(tradingDays(20, 1, 1, 2.0)), expected);
    }

    // Acceptance test 3: where the normalised prices start again.
    TEST(PairFold, TheBaseOfTheNormalisedPrices)
    {
        Planted planted;
        // The last row of the formation period at 1.5 of its own standard
        // deviation: a fixed point, contracting by about 1.5 / sqrt(20) x the
        // share of the last row, reached to the bit.
        for (int iteration = 0; iteration < 200; ++iteration)
        {
            planted.x.back() = 1.5 * planted.sigma();
        }
        planted.write();
        for (Index k = 1; k <= Planted::Every; ++k)
        {
            planted.trade(k, 2.5);
        }
        EXPECT_NEAR(planted.x.back() / planted.sigma(), 1.5, 1e-12);
        const MarketData data = planted.market.data();
        const EventIndex events(data);
        const auto after = [&](PairNormalization normalized)
        {
            return fold_pairs(data, events, tradingDays(20, 1, 1, 2.0, normalized), planted.calendar(), Planted::Formed, Planted::Formed + 1).pairs().front();
        };
        EXPECT_EQ(after(PairNormalization::Formation).side, -1);
        EXPECT_NEAR(after(PairNormalization::Formation).spread, 2.5, 1e-12);
        EXPECT_EQ(after(PairNormalization::Trading).side, 0);
        // Only the return since the formation day counts there: from 1.5 to
        // 2.5 standard deviations, over an index of 1 + 1.5 sigma.
        const Real sigma = planted.sigma();
        EXPECT_NEAR(after(PairNormalization::Trading).spread, 1.0 / (1.0 + 1.5 * sigma), 1e-12);

        // A jump on the day after the formation opens the pair with
        // normalized=trading: the return of that day is not lost.
        Planted jump;
        jump.market.close(Planted::Formed + 1, 0) = jump.market.close(Planted::Formed, 0) * (1.0 + 2.5 * jump.sigma());
        const MarketData jumped = jump.market.data();
        const EventIndex none(jumped);
        const PairSet set =
            fold_pairs(jumped, none, tradingDays(20, 1, 1, 2.0, PairNormalization::Trading), jump.calendar(), Planted::Formed, Planted::Formed + 1);
        EXPECT_EQ(set.pairs().front().side, -1);
        EXPECT_NEAR(set.pairs().front().spread, 2.5, 1e-12);
    }

    // On the formation day itself every side is 0, however far the prices.
    TEST(PairFold, NoPairIsOpenOnItsFormationDay)
    {
        Planted planted;
        planted.x.back() = 0.2;
        planted.write();
        const MarketData data = planted.market.data();
        const EventIndex events(data);
        const PairSet set = fold_pairs(data, events, tradingDays(20, 1, 1, 2.0), planted.calendar(), Planted::Formed, Planted::Formed);
        EXPECT_GT(set.pairs().front().spread, 2.0);
        EXPECT_EQ(set.pairs().front().side, 0);
    }

    namespace
    {

        // The pairs from their definition, with no help from the code tested:
        // indices as products of daily returns, every couple of assets sorted.
        std::vector<FormedPair> pairsByHand(const testing::SyntheticMarket &m, Index base, Index formed, Index wanted)
        {
            const Index days = formed - base;
            std::vector<std::vector<Real>> index(m.assets);
            std::vector<Index> eligible;
            for (Index i = 0; i < m.assets; ++i)
            {
                Real level = 1.0;
                for (Index t = base + 1; t <= formed; ++t)
                {
                    Real ratio = 1.0;
                    Real dividend = 0.0;
                    for (const Split &s : m.splits)
                    {
                        ratio *= s.asset == i && s.date == m.dates[t] ? s.ratio : 1.0;
                    }
                    for (const Dividend &d : m.dividends)
                    {
                        dividend += d.asset == i && d.ex_date == m.dates[t] ? d.amount : 0.0;
                    }
                    level *= ratio * (m.close[m.at(t, i)] + dividend) / m.close[m.at(t - 1, i)];
                    index[i].push_back(level);
                }
                if (std::none_of(index[i].begin(), index[i].end(), [](Real v)
                                 { return std::isnan(v); }))
                {
                    eligible.push_back(i);
                }
            }
            const auto distance = [&](Index a, Index b)
            {
                Real sum = 0.0;
                for (Index k = 0; k < days; ++k)
                {
                    sum += std::pow(index[a][k] - index[b][k], 2);
                }
                return sum;
            };
            std::set<std::tuple<Real, Index, Index>> matches;
            for (const Index a : eligible)
            {
                std::tuple<Real, Index, Index> best{std::numeric_limits<Real>::infinity(), 0, 0};
                for (const Index b : eligible)
                {
                    if (b != a)
                    {
                        best = std::min(best, std::tuple{distance(std::min(a, b), std::max(a, b)), std::min(a, b), std::max(a, b)});
                    }
                }
                matches.insert(best);
            }
            std::vector<FormedPair> out;
            for (const auto &[d, a, b] : matches)
            {
                std::vector<Real> difference;
                for (Index k = 0; k < days; ++k)
                {
                    difference.push_back(index[a][k] - index[b][k]);
                }
                const Real sigma = sampleDeviation(difference);
                if (sigma > 1e-12 && out.size() < wanted)
                {
                    out.push_back({a, b, d, sigma});
                }
            }
            return out;
        }

        void expectPairs(const std::vector<FormedPair> &pairs, const std::vector<FormedPair> &expected)
        {
            ASSERT_EQ(pairs.size(), expected.size());
            for (Index k = 0; k < pairs.size(); ++k)
            {
                EXPECT_EQ(pairs[k].first, expected[k].first) << k;
                EXPECT_EQ(pairs[k].second, expected[k].second) << k;
                // Sums of 60 products of indices computed in another order.
                EXPECT_NEAR(pairs[k].distance / expected[k].distance, 1.0, 1e-10) << k;
                EXPECT_NEAR(pairs[k].sigma / expected[k].sigma, 1.0, 1e-10) << k;
            }
        }

    } // namespace

    // Acceptance test 4.
    TEST(PairFormation, TheClosestPairsAreThoseOfADirectComputation)
    {
        testing::SyntheticMarket m = testing::makeMarket(64, 12, 7);
        m.addSplit(4, 30, 2.0);
        m.addSplit(9, 41, 0.1);
        // Asset 10 is a noisy copy of asset 3.
        for (Index t = 0; t < m.days; ++t)
        {
            m.close[m.at(t, 10)] = 0.5 * m.close[m.at(t, 3)] * (1.0 + 1e-4 * static_cast<Real>(t * t % 7));
        }
        std::erase_if(m.dividends, [](const Dividend &d)
                      { return d.asset == 3 || d.asset == 10; });
        const auto formed = [&](Index pairs)
        {
            const MarketData data = m.data();
            const EventIndex events(data);
            const MarketView view(data, events, 63);
            const PairsConfig config = tradingDays(60, 1, pairs, 2.0);
            return form_pairs(view, config, formation_eligible(view, config));
        };
        const std::vector<FormedPair> all = formed(12);
        expectPairs(all, pairsByHand(m, 3, 63, 12));
        ASSERT_GE(all.size(), 6u);
        EXPECT_EQ(all[0].first, 3u);
        EXPECT_EQ(all[0].second, 10u);
        // (A, B) and (B, A) are one pair; an asset can be in several.
        std::set<std::pair<Index, Index>> distinct;
        std::vector<Index> uses(m.assets, 0);
        for (const FormedPair &p : all)
        {
            EXPECT_LT(p.first, p.second);
            EXPECT_TRUE(distinct.emplace(p.first, p.second).second);
            ++uses[p.first];
            ++uses[p.second];
        }
        EXPECT_GT(*std::max_element(uses.begin(), uses.end()), 1u);
        // Fewer asked: the first ones.
        const std::vector<FormedPair> three = formed(3);
        ASSERT_EQ(three.size(), 3u);
        for (Index k = 0; k < 3; ++k)
        {
            EXPECT_TRUE(samePair(three[k], all[k]));
        }

        // One missing quote in the period, on its base or on its last day:
        // the asset is in no pair. The day before the base does not count.
        for (const Index day : {Index{3}, Index{30}, Index{63}, Index{2}})
        {
            const Real close = m.close[m.at(day, 3)];
            m.close[m.at(day, 3)] = NaN;
            const std::vector<FormedPair> without = formed(12);
            const bool present = std::any_of(without.begin(), without.end(), [](const FormedPair &p)
                                             { return p.first == 3; });
            EXPECT_EQ(present, day == 2) << day;
            const MarketData data = m.data();
            const EventIndex events(data);
            const std::vector<Index> eligible = formation_eligible(MarketView(data, events, 63), tradingDays(60, 1, 12, 2.0));
            EXPECT_EQ(std::count(eligible.begin(), eligible.end(), Index{3}), day == 2 ? 1 : 0) << day;
            expectPairs(without, pairsByHand(m, 3, 63, 12));
            m.close[m.at(day, 3)] = close;
        }

        // The same column twice, then ten times its price: not a pair, and
        // the next closest one takes the place.
        for (const Real scale : {1.0, 10.0 / 3.0})
        {
            for (Index t = 0; t < m.days; ++t)
            {
                m.close[m.at(t, 10)] = scale * m.close[m.at(t, 3)];
            }
            const std::vector<FormedPair> pairs = formed(3);
            expectPairs(pairs, pairsByHand(m, 3, 63, 3));
            EXPECT_FALSE(pairs[0].first == 3 && pairs[0].second == 10);
        }
    }

    // An equality of distances goes to the first assets.
    TEST(PairFormation, AnEqualityGoesToTheFirstAssets)
    {
        // Assets 1, 2 and 3 are the same series but for 2, a step away from
        // the others by the same amount up and down.
        PairMarket market(12, 4);
        for (Index t = 1; t < 12; ++t)
        {
            market.close(t, 0) = 100.0 * std::pow(1.03, static_cast<Real>(t));
            market.close(t, 1) = t % 2 == 0 ? 101.0 : 100.0;
            market.close(t, 3) = t % 2 == 0 ? 101.0 : 100.0;
        }
        const MarketData data = market.data();
        const EventIndex events(data);
        const MarketView view(data, events, 11);
        const PairsConfig config = tradingDays(11, 1, 4, 2.0);
        const std::vector<FormedPair> pairs = form_pairs(view, config, formation_eligible(view, config));
        // 1 and 3 are the same series: skipped. 2 is as far from 1 as from 3,
        // and goes with 1. 0 is the furthest, with one of the higher ones.
        ASSERT_EQ(pairs.size(), 2u);
        EXPECT_EQ(std::pair(pairs[0].first, pairs[0].second), std::pair(Index{1}, Index{2}));
        EXPECT_EQ(std::pair(pairs[1].first, pairs[1].second), std::pair(Index{0}, Index{1}));
        EXPECT_THROW(PairSet(view, config), Undefined);
    }

    // Outside the universe on the formation day, an asset is not eligible;
    // outside it before, it is.
    TEST(PairFormation, TheUniverseIsThatOfTheFormationDay)
    {
        PairMarket market = eventful(70, 3, 5);
        std::fill(market.m.close.begin(), market.m.close.end(), 10.0);
        market.m.universe[market.m.at(40, 1)] = 0;
        market.m.universe[market.m.at(60, 2)] = 0;
        const MarketData data = market.data();
        const EventIndex events(data);
        EXPECT_EQ(formation_eligible(MarketView(data, events, 60), tradingDays(30, 1, 1, 2.0)), (std::vector<Index>{0, 1, 3, 4, 5}));
        // The period must start in the data, and hold two returns.
        EXPECT_THROW(formation_eligible(MarketView(data, events, 29), tradingDays(30, 1, 1, 2.0)), Error);
    }

    // The rule of `momentum`: the last date on or before the same day of the
    // month, months earlier.
    TEST(PairFormation, TheBaseIsCountedInMonthsOnTheCalendar)
    {
        // 2000-01-03, a Monday, and every business day after it.
        const testing::SyntheticMarket m = testing::makeMarket(300, 1, 1);
        const auto row = [&](Date date)
        { return static_cast<Index>(std::lower_bound(m.dates.begin(), m.dates.end(), date) - m.dates.begin()); };
        const Index march31 = row(11047);
        EXPECT_EQ(format_date(m.dates[march31]), "2000-03-31");
        // There is no 31 February, and the 29th was a Tuesday.
        EXPECT_EQ(format_date(m.dates[period_base(m.dates, march31, {1, true})]), "2000-02-29");
        EXPECT_EQ(format_date(m.dates[period_base(m.dates, march31, {2, true})]), "2000-01-31");
        // 2 April 2000 was a Sunday: the Friday before it.
        const Index may2 = row(11079);
        EXPECT_EQ(format_date(m.dates[may2]), "2000-05-02");
        EXPECT_EQ(format_date(m.dates[period_base(m.dates, may2, {1, true})]), "2000-03-31");
        // Before the first date, in months or in days.
        EXPECT_EQ(period_base(m.dates, march31, {3, true}), npos);
        EXPECT_EQ(period_base(m.dates, 5, {5, false}), 0u);
        EXPECT_EQ(period_base(m.dates, 5, {6, false}), npos);
    }

    // Acceptance test 5: no comparison on a day without a quote, and the next
    // close takes the return since the last one, with the events of the gap.
    TEST(PairFold, AGapIsNeverFilledIn)
    {
        const Index formed = 20;
        const std::vector<Real> closes = {100, 101, 105, 105, NaN, 99, 99, 100, 101, 100, 99, 97, 95.5, 95};
        const std::vector<int> expected = {0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 1, 1};
        // A standard deviation of 0.02 on the formation rows: nine zigzags of
        // a and two rows at zero, 18 a^2 / 19 = 0.02^2.
        const Real a = 0.02 * std::sqrt(19.0 / 18.0);
        const auto market = [&](auto &&change)
        {
            PairMarket out(formed + 1 + closes.size(), 2);
            for (Index t = 1; t <= 18; ++t)
            {
                out.close(t, 0) = 100.0 * (1.0 + (t % 2 == 0 ? a : -a));
            }
            for (Index k = 0; k < closes.size(); ++k)
            {
                out.close(formed + 1 + k, 0) = closes[k];
            }
            change(out);
            return out;
        };
        const auto sides = [&](const PairMarket &m)
        {
            const MarketData data = m.data();
            const EventIndex events(data);
            std::vector<int> out;
            for (Index t = formed + 1; t < m.m.days; ++t)
            {
                const PairSet set = fold_pairs(data, events, tradingDays(formed, 1, 1, 2.0, PairNormalization::Trading),
                                               everyFrom(50, m.m.dates[formed]), formed, t);
                const PairState &state = set.pairs().front();
                EXPECT_NEAR(state.pair.sigma, 0.02, 1e-15);
                EXPECT_EQ(std::isnan(state.spread), t == formed + 5) << t;
                out.push_back(state.side);
            }
            return out;
        };
        const Index gap = formed + 5;
        EXPECT_EQ(sides(market([](PairMarket &) {})), expected);
        EXPECT_EQ(sides(market([&](PairMarket &m)
                               {
                                   m.m.splits.push_back({0, m.m.dates[gap], 2.0});
                                   for (Index t = gap; t < m.m.days; ++t)
                                   {
                                       m.close(t, 0) /= 2.0;
                                   } })),
                  expected);
        EXPECT_EQ(sides(market([&](PairMarket &m)
                               {
                                   m.m.dividends.push_back({0, m.m.dates[gap], 1.0});
                                   for (Index t = gap; t < m.m.days; ++t)
                                   {
                                       m.close(t, 0) -= 1.0;
                                   } })),
                  expected);
    }

    // The return over a gap, term by term: the holder of one share gets
    // 0.5 per share before a split of 3, then 0.2 per share after it.
    TEST(PairFold, TheReturnOverAGapIsThatOfTheHolder)
    {
        PairMarket market(6, 1);
        market.close(1, 0) = 60.0;
        market.close(2, 0) = NaN;
        market.close(3, 0) = NaN;
        market.close(4, 0) = 21.0;
        market.close(5, 0) = 42.0;
        const std::vector<Date> &dates = market.m.dates;
        market.m.dividends = {{0, dates[2], 0.5}, {0, dates[4], 0.2}};
        market.m.splits = {{0, dates[3], 3.0}};
        const MarketData data = market.data();
        const EventIndex events(data);
        const MarketView view(data, events, 5);
        TotalReturnIndex index(100.0);
        index.advance(view, 1, 0);
        EXPECT_DOUBLE_EQ(index.level(), 0.6);
        index.advance(view, 2, 0);
        index.advance(view, 3, 0);
        EXPECT_FALSE(index.quoted());
        EXPECT_DOUBLE_EQ(index.level(), 0.6);
        index.advance(view, 4, 0);
        EXPECT_TRUE(index.quoted());
        EXPECT_DOUBLE_EQ(index.level(), 0.6 * (3.0 * 21.0 + 0.5 + 3.0 * 0.2) / 60.0);
        const Real before = index.level();
        index.advance(view, 5, 0);
        EXPECT_DOUBLE_EQ(index.level(), 2.0 * before);
    }

    // Two prices back where their indices start have met: the pair closes that
    // day, whatever the roundings of the days between.
    TEST(PairFold, PricesThatMeetExactlyClose)
    {
        constexpr Index formed = 12;
        std::mt19937_64 rng(61);
        std::uniform_real_distribution<Real> price(5.0, 150.0);
        std::normal_distribution<Real> move(0.0, 0.003);
        std::uniform_real_distribution<Real> jump(0.03, 0.08);
        std::uniform_int_distribution<Index> length(1, 7);
        const auto cents = [](Real p)
        { return std::round(100.0 * p) / 100.0; };
        Index rounded = 0;
        for (int k = 0; k < 500; ++k)
        {
            const Real start = cents(price(rng));
            PairMarket market(formed + 12, 2);
            for (Index t = 0; t < market.m.days; ++t)
            {
                market.close(t, 0) = t > 0 && t < formed ? cents(start * (1.0 + move(rng))) : start;
            }
            // Beyond the threshold for a few days, then the first price again.
            const Index meet = formed + 2 + length(rng);
            const Real side = k % 2 == 0 ? 1.0 : -1.0;
            for (Index t = formed + 2; t < meet; ++t)
            {
                market.close(t, 0) = cents(start * (1.0 + side * jump(rng)));
            }
            const MarketData data = market.data();
            const EventIndex events(data);
            for (const PairNormalization normalized : {PairNormalization::Formation, PairNormalization::Trading})
            {
                const PairsConfig config = tradingDays(formed, 1, 1, 2.0, normalized);
                const CalendarSchedule calendar = everyFrom(50, market.m.dates[formed]);
                const PairSet before = fold_pairs(data, events, config, calendar, formed, meet - 1);
                ASSERT_EQ(before.pairs().front().side, side > 0.0 ? -1 : 1) << k;
                const PairState met = fold_pairs(data, events, config, calendar, formed, meet).pairs().front();
                EXPECT_EQ(met.side, 0) << k;
                rounded += met.spread != 0.0 ? 1 : 0;
            }
        }
        // The case is not a rare one: the difference is often not zero.
        EXPECT_GT(rounded, 300u);
    }

    // The error of an index after 18 months, against the ratio of two prices:
    // the tolerance of a crossing is 1e-12. Measured on these paths: at most
    // 4e-15.
    TEST(PairFold, TheRoundingOfAnIndexIsWellUnderTheTolerance)
    {
        std::mt19937_64 rng(7);
        std::normal_distribution<Real> move(0.0, 0.02);
        Real worst = 0.0;
        for (int k = 0; k < 200; ++k)
        {
            PairMarket market(379, 1);
            for (Index t = 1; t < market.m.days; ++t)
            {
                market.close(t, 0) = std::max(1.0, std::round(100.0 * market.close(t - 1, 0) * std::exp(move(rng))) / 100.0);
            }
            const MarketData data = market.data();
            const EventIndex events(data);
            const MarketView view(data, events, 378);
            TotalReturnIndex index(market.close(0, 0));
            for (Index t = 1; t < market.m.days; ++t)
            {
                index.advance(view, t, 0);
                const Real exact = market.close(t, 0) / market.close(0, 0);
                worst = std::max(worst, std::abs(index.level() - exact) / exact);
            }
        }
        EXPECT_LT(worst, 1e-14);
        RecordProperty("worst", std::to_string(worst * 1e15) + "e-15");
    }

    // Acceptance test 7: the pairs and sides of day t read nothing after it,
    // whatever is there.
    TEST(PairFold, NothingAfterTheDayIsRead)
    {
        PairMarket market = eventful(150, 4, 11);
        delist(market, 5, 90);
        leaveUniverse(market, 2, 110);
        const Index assets = market.m.assets;
        const PairsConfig config = tradingDays(25, 2, 3, 1.0);
        const CalendarSchedule calendar = everyFrom(12, market.m.dates[30]);
        const MarketData full = market.data();
        const EventIndex events(full);
        std::mt19937_64 rng(3);
        std::uniform_real_distribution<Real> uniform(0.0, 1.0);
        Index compared = 0;
        Index open = 0;
        for (Index t = 30; t < market.m.days; ++t)
        {
            const PairMarket cut = market.through(t + 1, true);
            const MarketData cutData = cut.data();
            const EventIndex cutEvents(cutData);
            // Every table scrambled after t, and events added there.
            PairMarket other = market.through(market.m.days, true);
            std::erase_if(other.m.dividends, [&](const Dividend &d)
                          { return d.ex_date > market.m.dates[t]; });
            std::erase_if(other.m.splits, [&](const Split &s)
                          { return s.date > market.m.dates[t]; });
            std::erase_if(other.m.delistings, [&](const Delisting &d)
                          { return d.date > market.m.dates[t]; });
            for (Index s = t + 1; s < market.m.days; ++s)
            {
                for (Index i = 0; i < assets; ++i)
                {
                    other.close(s, i) = uniform(rng) < 0.1 ? NaN : 1.0 + 100.0 * uniform(rng);
                    other.fees[other.m.at(s, i)] = uniform(rng) < 0.5 ? NaN : 0.01;
                    other.m.universe[other.m.at(s, i)] = uniform(rng) < 0.5 ? 0 : 1;
                }
            }
            if (t + 1 < market.m.days)
            {
                for (Index i = 0; i < assets; ++i)
                {
                    other.m.dividends.push_back({i, market.m.dates[t + 1], 7.0});
                    other.m.splits.push_back({i, market.m.dates[t + 1], 5.0});
                    other.m.delistings.push_back({i, market.m.dates[t + 1], DelistingKind::Performance});
                }
            }
            const MarketData otherData = other.data();
            const EventIndex otherEvents(otherData);
            for (Index formed = 30; formed <= t; formed += 12)
            {
                const PairSet expected = fold_pairs(full, events, config, calendar, formed, t);
                EXPECT_TRUE(sameSet(expected, fold_pairs(cutData, cutEvents, config, calendar, formed, t))) << formed << " " << t;
                EXPECT_TRUE(sameSet(expected, fold_pairs(otherData, otherEvents, config, calendar, formed, t))) << formed << " " << t;
                ++compared;
                open += std::any_of(expected.pairs().begin(), expected.pairs().end(), [](const PairState &p)
                                    { return p.side != 0; })
                            ? 1
                            : 0;
            }
        }
        EXPECT_GT(compared, 600u);
        EXPECT_GT(open, 50u);
    }

    // The parameters that could never form or open a pair are refused.
    TEST(PairsConfiguration, RefusesWhatHasNoMeaning)
    {
        const auto refused = [](PairsConfig config, RebalancePolicy policy)
        { EXPECT_THROW(validate(config, policy), Error); };
        RebalancePolicy monthly;
        monthly.calendar.rule = CalendarRule::FirstDayOfMonth;
        const PairsConfig good{{12, true}, 6, 20, 2.0, PairNormalization::Formation};
        validate(good, monthly);
        for (const auto change : {+[](PairsConfig &c)
                                  { c.formation = {0, true}; },
                                  +[](PairsConfig &c)
                                  { c.formation = {1, false}; },
                                  +[](PairsConfig &c)
                                  { c.trading = 0; },
                                  +[](PairsConfig &c)
                                  { c.pairs = 0; },
                                  +[](PairsConfig &c)
                                  { c.open_at = 0.0; },
                                  +[](PairsConfig &c)
                                  { c.open_at = NaN; }})
        {
            PairsConfig bad = good;
            change(bad);
            refused(bad, monthly);
        }
        // Counted from the first date of the data, the formation days would
        // depend on it.
        RebalancePolicy policy = every_n_days(21);
        refused(good, policy);
        policy.calendar.anchor = 10959;
        validate(good, policy);
        refused(good, RebalancePolicy{});
        policy = monthly;
        policy.cooldown = 1;
        refused(good, policy);
        policy = monthly;
        policy.min_trade = 0.01;
        refused(good, policy);
        policy = monthly;
        policy.drift = DriftBand{0.05};
        refused(good, policy);
    }

    // ---- The strategy ----

    namespace
    {

        AllocationConfig allocation(const PairsConfig &pairs, const CalendarSchedule &calendar, OnUndefined onUndefined = OnUndefined::Fail)
        {
            AllocationConfig c;
            c.method = AllocationMethod::PairsDistance;
            c.pairs = pairs;
            c.rebalancing = RebalancePolicy{};
            c.rebalancing.calendar = calendar;
            c.on_undefined = onUndefined;
            return c;
        }

        BacktestConfig backtest(ExecutionTiming timing = ExecutionTiming::NextClose, Index lag = 0, const CostModel *costs = nullptr)
        {
            BacktestConfig c;
            c.initial_capital = 1e6;
            c.allow_short = true;
            c.timing = timing;
            c.extra_lag_days = lag;
            c.costs = costs;
            return c;
        }

        // Runs the strategy and keeps what it said on each day.
        class Watched final : public Strategy
        {
          public:
            explicit Watched(const AllocationConfig &config)
                : inner(config) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                inner.decide(market, book, decision);
                live.push_back(inner.live_pairs());
                held.push_back(inner.held());
                decisions.push_back(decision.kind == DecisionKind::None ? std::vector<Real>(market.assets(), NaN) : decision.values);
            }

            AllocationStrategy inner;
            std::vector<std::vector<LivePair>> live;
            std::vector<std::vector<Real>> held;
            std::vector<std::vector<Real>> decisions;
        };

        bool sameWeights(const std::vector<Real> &a, const std::vector<Real> &b)
        {
            return std::equal(a.begin(), a.end(), b.begin(), b.end(), sameBits);
        }

        bool sameReasons(const std::vector<RebalanceReason> &a, const std::vector<RebalanceReason> &b)
        {
            return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const RebalanceReason &x, const RebalanceReason &y)
                              { return x.cause == y.cause && x.asset == y.asset && x.other == y.other && sameBits(x.observed, y.observed) &&
                                       sameBits(x.limit, y.limit); });
        }

        bool sameLive(const std::vector<LivePair> &a, const std::vector<LivePair> &b)
        {
            return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const LivePair &x, const LivePair &y)
                              { return x.formed == y.formed && samePair(x.pair, y.pair) && x.side == y.side && x.opened == y.opened &&
                                       sameBits(x.spread, y.spread); });
        }

        std::set<RebalanceCause> causesOf(const std::vector<AllocationRecord> &history)
        {
            std::set<RebalanceCause> out;
            for (const AllocationRecord &r : history)
            {
                for (const RebalanceReason &reason : r.reasons)
                {
                    out.insert(reason.cause);
                }
            }
            return out;
        }

        // The run of the tests on every rule at once: 200 days, 8 assets,
        // three sets of three pairs alive at once.
        struct Eventful
        {
            PairMarket market = eventful(200, 4, 11);
            PairsConfig pairs = tradingDays(25, 3, 3, 1.0);
            CalendarSchedule calendar;

            Eventful()
            {
                delist(market, 5, 120);
                leaveUniverse(market, 2, 150);
                calendar = everyFrom(12, market.m.dates[30]);
                // An order that finds no quote on its execution day, without
                // then with one more day of lag, on an asset no pair moves in
                // the week that follows: it can only be sent again.
                for (const Index lag : {Index{0}, Index{1}})
                {
                    AllocationStrategy strategy(allocation(pairs, calendar));
                    const BacktestResult r = run_backtest(market.data(), strategy, backtest(ExecutionTiming::NextClose, lag));
                    const auto order = std::find_if(r.journal.begin(), r.journal.end(), [&](const OrderRecord &o)
                                                    { return o.status == OrderStatus::Filled && o.decision_date >= market.m.dates[60 + 70 * lag] &&
                                                             std::none_of(r.journal.begin(), r.journal.end(), [&](const OrderRecord &next)
                                                                          { return next.asset == o.asset && next.decision_date > o.decision_date &&
                                                                                   next.decision_date <= o.decision_date + 7; }); });
                    if (order == r.journal.end())
                    {
                        throw Error("no order to leave without a quote: change the seed of the market");
                    }
                    const auto day = std::find(market.m.dates.begin(), market.m.dates.end(), order->execution_date);
                    market.close(static_cast<Index>(day - market.m.dates.begin()), order->asset) = NaN;
                }
            }
        };

        // Without a missing quote, a missing fee, a delisting or an exit from
        // the universe: every order is filled.
        Eventful quiet()
        {
            Eventful e;
            e.market = eventful(200, 4, 11);
            Real last = 0.0;
            for (Index i = 0; i < e.market.m.assets; ++i)
            {
                for (Index t = 0; t < e.market.m.days; ++t)
                {
                    Real &close = e.market.close(t, i);
                    close = std::isnan(close) ? last : close;
                    last = close;
                }
            }
            std::fill(e.market.fees.begin(), e.market.fees.end(), 0.0);
            return e;
        }

    } // namespace

    // Acceptance test 6: what the strategy keeps from one day to the next is
    // what the fold computes from the data, on every day, and does not depend
    // on the first day of the data.
    TEST(PairsStrategy, TheCacheIsTheFold)
    {
        const Eventful e;
        const auto check = [&](const PairMarket &market, Index offset)
        {
            Watched strategy(allocation(e.pairs, e.calendar));
            const MarketData data = market.data();
            const EventIndex events(data);
            (void)run_backtest(data, strategy, backtest());
            Index most = 0;
            for (Index t = 0; t < market.m.days; ++t)
            {
                std::vector<LivePair> expected;
                Index sets = 0;
                for (Index formed = 30 - offset; formed <= t; formed += 12)
                {
                    const PairSet set = fold_pairs(data, events, e.pairs, e.calendar, formed, t);
                    sets += set.ended() ? 0 : 1;
                    for (const PairState &p : set.pairs())
                    {
                        if (!set.ended() && !p.broken)
                        {
                            expected.push_back({market.m.dates[formed], p.pair, p.side, std::nullopt, p.spread});
                        }
                    }
                }
                most = std::max(most, sets);
                std::vector<LivePair> live = strategy.live[t];
                for (LivePair &p : live)
                {
                    EXPECT_EQ(p.opened.has_value(), p.side != 0);
                    p.opened.reset();
                }
                EXPECT_TRUE(sameLive(live, expected)) << t;
            }
            EXPECT_EQ(most, 3u);
            return strategy.live;
        };
        const auto full = check(e.market, 0);
        // Data that start four days later: the same pairs, sides and spreads.
        const auto later = check(e.market.after(4), 4);
        for (Index t = 4; t < full.size(); ++t)
        {
            EXPECT_TRUE(sameLive(full[t], later[t - 4])) << t;
        }
    }

    // Acceptance test 8: the decision of a day, taken by a replay of the data
    // up to it, is that of the backtest, bit for bit.
    TEST(PairsStrategy, DecideAtIsTheBacktestOnEveryDay)
    {
        const Eventful e;
        const AllocationConfig config = allocation(e.pairs, e.calendar);
        for (const Index lag : {Index{0}, Index{1}})
        {
            Watched full(config);
            const BacktestResult run = run_backtest(e.market.data(), full, backtest(ExecutionTiming::NextClose, lag));
            const std::vector<AllocationRecord> &history = full.inner.history();
            EXPECT_EQ(causesOf(history), (std::set<RebalanceCause>{RebalanceCause::PairOpened, RebalanceCause::PairClosed, RebalanceCause::PairEnded,
                                                                   RebalanceCause::PairBroken, RebalanceCause::Resent}));
            // Of the events: a delisting, an exit, a recall, a reversal and an
            // order not filled.
            std::set<Date> broken;
            bool reversal = false;
            for (const AllocationRecord &r : history)
            {
                for (Index k = 0; k < r.reasons.size(); ++k)
                {
                    if (r.reasons[k].cause == RebalanceCause::PairBroken)
                    {
                        broken.insert(r.date);
                    }
                    reversal |= k > 0 && r.reasons[k].cause == RebalanceCause::PairOpened && r.reasons[k - 1].cause == RebalanceCause::PairClosed &&
                                r.reasons[k].asset == r.reasons[k - 1].asset && r.reasons[k].other == r.reasons[k - 1].other;
                }
            }
            EXPECT_TRUE(reversal);
            EXPECT_TRUE(broken.contains(e.market.m.dates[120]));
            EXPECT_TRUE(broken.contains(e.market.m.dates[150]));
            EXPECT_GT(broken.size(), 2u);
            EXPECT_TRUE(std::any_of(run.journal.begin(), run.journal.end(), [](const OrderRecord &o)
                                    { return o.status == OrderStatus::RejectedNoQuote; }));

            for (Index t = 0; t < e.market.m.days; ++t)
            {
                const PairMarket cut = e.market.through(t + 1, false);
                const DecisionAt d = decide_at(cut.data(), config, backtest(ExecutionTiming::NextClose, lag));
                const auto found = std::find_if(history.begin(), history.end(), [&](const AllocationRecord &r)
                                                { return r.date == e.market.m.dates[t]; });
                ASSERT_EQ(d.rebalances, found != history.end()) << t << " with lag " << lag;
                if (d.rebalances)
                {
                    EXPECT_TRUE(sameWeights(d.record->weights, found->weights)) << t;
                    EXPECT_TRUE(sameReasons(d.record->reasons, found->reasons)) << t;
                    EXPECT_EQ(d.record->eligible, found->eligible) << t;
                }
                EXPECT_TRUE(sameWeights(d.held, full.held[t])) << t;
                EXPECT_TRUE(sameLive(d.pairs, full.live[t])) << t;
            }
        }
    }

    // Acceptance test 9: the memory is `formation` plus `trading`.
    TEST(PairsStrategy, TheStartOfTheBookIsForgotten)
    {
        const Eventful e = quiet();
        const AllocationConfig config = allocation(e.pairs, e.calendar);
        const auto run = [&](Index start)
        {
            Watched strategy(config);
            BacktestConfig c = backtest();
            c.start_index = start;
            (void)run_backtest(e.market.data(), strategy, c);
            EXPECT_FALSE(causesOf(strategy.inner.history()).contains(RebalanceCause::Resent));
            return strategy;
        };
        const Watched early = run(30);
        const Watched late = run(80);
        // The rebalancings after day 80: 90, 102 and 114, the third one.
        const Index forgotten = 114;
        EXPECT_FALSE(sameLive(early.live[forgotten - 1 - 30], late.live[forgotten - 1 - 80]));
        Index decisions = 0;
        for (Index t = forgotten; t <= forgotten + 3 * 12; ++t)
        {
            EXPECT_TRUE(sameLive(early.live[t - 30], late.live[t - 80])) << t;
            if (t > forgotten)
            {
                EXPECT_TRUE(sameWeights(early.decisions[t - 30], late.decisions[t - 80])) << t;
                decisions += std::any_of(late.decisions[t - 80].begin(), late.decisions[t - 80].end(), [](Real w)
                                         { return !std::isnan(w); })
                                 ? 1
                                 : 0;
            }
        }
        EXPECT_GT(decisions, 10u);
    }

    // Acceptance test 10: each target is the sum of the open legs of the
    // asset at their initial size, and nothing else trades.
    TEST(PairsStrategy, ATargetIsTheSumOfTheOpenLegs)
    {
        const Eventful e = quiet();
        const MarketData data = e.market.data();
        const EventIndex events(data);
        Watched strategy(allocation(e.pairs, e.calendar));
        const BacktestResult r = run_backtest(data, strategy, backtest());
        Index several = 0;
        Index netted = 0;
        for (Index t = 31; t < e.market.m.days; ++t)
        {
            std::vector<int> legs(data.assets, 0);
            std::vector<int> count(data.assets, 0);
            std::vector<bool> changed(data.assets, false);
            for (Index formed = 30; formed < t; formed += 12)
            {
                const PairSet before = fold_pairs(data, events, e.pairs, e.calendar, formed, t - 1);
                const PairSet after = fold_pairs(data, events, e.pairs, e.calendar, formed, t);
                for (Index k = 0; k < after.pairs().size(); ++k)
                {
                    const PairState &p = after.pairs()[k];
                    for (const auto &[asset, sign] : {std::pair{p.pair.first, 1}, std::pair{p.pair.second, -1}})
                    {
                        legs[asset] += sign * p.side;
                        count[asset] += p.side != 0 ? 1 : 0;
                        changed[asset] = changed[asset] || p.side != before.pairs()[k].side;
                    }
                }
            }
            for (Index i = 0; i < data.assets; ++i)
            {
                const Real expected = changed[i] ? static_cast<Real>(legs[i]) / 9.0 : NaN;
                EXPECT_TRUE(sameBits(strategy.decisions[t][i], expected)) << t << " " << i;
                several += count[i] > 1 ? 1 : 0;
                netted += count[i] > 0 && legs[i] == 0 ? 1 : 0;
            }
        }
        EXPECT_GT(several, 20u);
        EXPECT_GT(netted, 0u);

        // Between two orders the shares do not move, splits aside.
        for (Index t = 1; t < e.market.m.days; ++t)
        {
            for (Index i = 0; i < data.assets; ++i)
            {
                const bool traded = std::any_of(r.journal.begin(), r.journal.end(), [&](const OrderRecord &o)
                                                { return o.asset == i && o.execution_date == data.dates[t]; });
                if (!traded)
                {
                    EXPECT_EQ(r.shares[t * data.assets + i], r.shares[(t - 1) * data.assets + i] * events.split_ratio(t, i));
                }
            }
        }
    }

    // Acceptance test 11: the profit of one pair is the leg times the
    // difference of the two returns (section 2.3, equations 2 and 3).
    TEST(PairsStrategy, TheProfitOfOnePair)
    {
        Planted planted;
        const std::array<Real, 10> z = {2.5, 3.1, 1.4, 0.3, -0.7, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (Index k = 0; k < z.size(); ++k)
        {
            planted.trade(k + 1, z[k]);
            planted.market.close(Planted::Formed + 1 + k, 1) = 100.0;
        }
        const Index opened = Planted::Formed + 1;
        const Index closed = Planted::Formed + 5;
        for (const Index trading : {Index{1}, Index{4}})
        {
            const ProportionalCost free(0.0);
            AllocationStrategy strategy(allocation(tradingDays(20, trading, 1, 2.0), planted.calendar()));
            const BacktestResult r = run_backtest(planted.market.data(), strategy, backtest(ExecutionTiming::SameClose, 0, &free));
            EXPECT_EQ(r.value[opened], 1e6);
            const Real leg = 1e6 / static_cast<Real>(trading);
            const Real higher = planted.market.close(closed, 0) / planted.market.close(opened, 0) - 1.0;
            // Short the first asset, long the second, which does not move.
            EXPECT_NEAR(r.value[closed] - 1e6, leg * (0.0 - higher), 1e-9);
            EXPECT_GT(r.value[closed], 1e6);
            EXPECT_EQ(r.value.back(), r.value[closed]);
            ASSERT_EQ(strategy.pairs().size(), 2u);
            const PairRecord &pair = strategy.pairs().front();
            EXPECT_EQ(pair.formed, planted.market.m.dates[Planted::Formed]);
            ASSERT_EQ(pair.openings.size(), 1u);
            EXPECT_EQ(pair.openings[0].side, -1);
            EXPECT_EQ(pair.openings[0].opened, planted.market.m.dates[opened]);
            EXPECT_EQ(pair.openings[0].closed, planted.market.m.dates[closed]);
            EXPECT_EQ(pair.openings[0].cause, RebalanceCause::PairClosed);
        }
    }

    // Acceptance test 12: the timing moves the executions, never the
    // decisions.
    TEST(PairsStrategy, WaitingChangesNoDecision)
    {
        const Eventful e = quiet();
        const ProportionalCost free(0.0);
        const AllocationConfig config = allocation(e.pairs, e.calendar);
        std::vector<std::vector<std::vector<Real>>> decisions;
        Index delay = 0;
        for (const auto &[timing, lag] : {std::pair{ExecutionTiming::SameClose, Index{0}}, std::pair{ExecutionTiming::NextClose, Index{0}},
                                          std::pair{ExecutionTiming::NextClose, Index{1}}})
        {
            Watched strategy(config);
            const BacktestResult r = run_backtest(e.market.data(), strategy, backtest(timing, lag, &free));
            decisions.push_back(strategy.decisions);
            ASSERT_FALSE(r.journal.empty());
            const std::vector<Date> &dates = e.market.m.dates;
            for (const OrderRecord &o : r.journal)
            {
                EXPECT_EQ(o.status, OrderStatus::Filled);
                const auto row = std::lower_bound(dates.begin(), dates.end(), o.decision_date);
                EXPECT_EQ(o.execution_date, *(row + static_cast<std::ptrdiff_t>(delay)));
            }
            ++delay;
        }
        for (Index t = 0; t < e.market.m.days; ++t)
        {
            EXPECT_TRUE(sameWeights(decisions[0][t], decisions[1][t])) << t;
            EXPECT_TRUE(sameWeights(decisions[0][t], decisions[2][t])) << t;
        }

        // A crossing the day after an opening, while the opening waits.
        Planted planted;
        for (Index k = 1; k <= Planted::Every; ++k)
        {
            planted.trade(k, k == 1 ? 2.5 : -0.1);
        }
        Watched strategy(allocation(tradingDays(20, 1, 1, 2.0), planted.calendar()));
        const BacktestResult r = run_backtest(planted.market.data(), strategy, backtest(ExecutionTiming::NextClose, 1));
        const Index opened = Planted::Formed + 1;
        EXPECT_TRUE(sameWeights(strategy.decisions[opened], {-1.0, 1.0}));
        EXPECT_TRUE(sameWeights(strategy.decisions[opened + 1], {0.0, 0.0}));
        EXPECT_LT(r.shares[2 * (opened + 2)], 0.0);
        for (Index t = opened + 3; t < planted.market.m.days; ++t)
        {
            EXPECT_EQ(r.shares[2 * t], 0.0);
            EXPECT_EQ(r.shares[2 * t + 1], 0.0);
        }
    }

    // Acceptance test 13: each event closes the pair on its day, for the rest
    // of its set.
    TEST(PairsStrategy, AnEventClosesThePairUntilItsSetEnds)
    {
        const Index event = Planted::Formed + 4;
        const Index next = Planted::Formed + Planted::Every;
        const auto planted = []
        {
            Planted p(Planted::Formed + 2 * Planted::Every + 1);
            for (Index k = 1; k < 2 * Planted::Every; ++k)
            {
                p.trade(k, 2.5);
            }
            return p;
        };
        // The short leg is the first asset; the second one is the long leg.
        for (const char *what : {"short delisted", "long delisted", "long leaves", "short leaves", "recall", "long not borrowable"})
        {
            const std::string name = what;
            Planted p = planted();
            PairMarket &m = p.market;
            if (name.ends_with("delisted"))
            {
                delist(m, name.starts_with("short") ? 0 : 1, event);
            }
            else if (name.ends_with("leaves"))
            {
                leaveUniverse(m, name.starts_with("short") ? 0 : 1, event);
            }
            else
            {
                m.fees[m.m.at(event, name == "recall" ? 0 : 1)] = NaN;
            }
            Watched strategy(allocation(tradingDays(20, 1, 1, 2.0), p.calendar(), OnUndefined::Hold));
            const BacktestResult r = run_backtest(m.data(), strategy, backtest());
            const auto open = [&](Index t)
            { return r.shares[2 * t] != 0.0 || r.shares[2 * t + 1] != 0.0; };
            EXPECT_TRUE(open(event - 1)) << name;
            const std::vector<PairOpening> &openings = strategy.inner.pairs().front().openings;
            ASSERT_EQ(openings.size(), 1u) << name;
            if (name == "long not borrowable")
            {
                // Only the leg sold short has to be borrowed.
                EXPECT_EQ(openings[0].closed, m.m.dates[next]) << name;
                EXPECT_EQ(openings[0].cause, RebalanceCause::PairEnded) << name;
                continue;
            }
            EXPECT_EQ(openings[0].closed, m.m.dates[event]) << name;
            EXPECT_EQ(openings[0].cause, RebalanceCause::PairBroken) << name;
            EXPECT_TRUE(sameWeights(strategy.decisions[event], {0.0, 0.0})) << name;
            EXPECT_TRUE(strategy.live[event].empty()) << name;
            for (Index t = event + 1; t <= next; ++t)
            {
                EXPECT_FALSE(open(t)) << name << " " << t;
            }
        }

        // A flat pair with a delisted leg is out too, without a decision.
        Planted flat;
        for (Index k = 1; k <= Planted::Every; ++k)
        {
            flat.trade(k, 1.0);
        }
        leaveUniverse(flat.market, 1, event);
        flat.market.m.universe[flat.market.m.at(event + 1, 1)] = 1;
        flat.trade(6, 2.5);
        Watched strategy(allocation(tradingDays(20, 1, 1, 2.0), flat.calendar(), OnUndefined::Hold));
        (void)run_backtest(flat.market.data(), strategy, backtest());
        EXPECT_EQ(strategy.live[event - 1].size(), 1u);
        EXPECT_TRUE(strategy.live[event].empty());
        EXPECT_TRUE(strategy.inner.history().empty());
    }

    // On one day the end of the set comes first, then the events, then the
    // step. The other asset stays at 100; the days are rows, 10 the formation
    // day and 20 the end of the set.
    TEST(PairsStrategy, OneDayFollowsOneOrder)
    {
        struct Position
        {
            int side;
            Index opened;
            Index closed;
            RebalanceCause cause;
            bool operator==(const Position &) const = default;
        };
        const auto run = [](std::vector<Real> path, std::vector<Index> notBorrowable)
        {
            PairMarket market(24, 2);
            for (Index t = 1; t <= 10; ++t)
            {
                market.close(t, 0) = t % 2 == 1 ? 101.0 : 99.0;
            }
            for (Index k = 0; k < path.size(); ++k)
            {
                market.close(11 + k, 0) = path[k];
            }
            for (const Index t : notBorrowable)
            {
                market.fees[market.m.at(t, 0)] = NaN;
            }
            Watched strategy(allocation(tradingDays(10, 1, 1, 2.0), everyFrom(10, market.m.dates[10]), OnUndefined::Hold));
            (void)run_backtest(market.data(), strategy, backtest());
            const auto row = [&](Date date)
            { return static_cast<Index>(std::find(market.m.dates.begin(), market.m.dates.end(), date) - market.m.dates.begin()); };
            std::vector<Position> out;
            for (const PairOpening &o : strategy.inner.pairs().front().openings)
            {
                out.push_back({o.side, row(o.opened), o.closed ? row(*o.closed) : npos, o.cause});
            }
            // A pair of a live set that is open says when this position was
            // decided, not the first one.
            for (Index t = 11; t < 20; ++t)
            {
                for (const LivePair &live : strategy.live[t])
                {
                    const auto held = std::find_if(out.begin(), out.end(), [&](const Position &x)
                                                   { return x.opened <= t && t < x.closed; });
                    EXPECT_EQ(live.side, held == out.end() ? 0 : held->side) << t;
                    EXPECT_EQ(live.opened, held == out.end() ? std::nullopt : std::optional<Date>(market.m.dates[held->opened])) << t;
                }
            }
            return out;
        };
        const std::vector<Real> twice{101.0, 104.0, 105.0, 99.0, 104.0, 105.0, 101.0, 101.0, 101.0, 101.0};
        EXPECT_EQ(run(twice, {}), (std::vector<Position>{{-1, 12, 14, RebalanceCause::PairClosed}, {-1, 15, 20, RebalanceCause::PairEnded}}));
        // Crossed and recalled on row 14: the recall, and no second position.
        EXPECT_EQ(run(twice, {14}), (std::vector<Position>{{-1, 12, 14, RebalanceCause::PairBroken}}));
        // Recalled on the day the set ends: the end.
        const std::vector<Real> held{101.0, 104.0, 105.0, 105.0, 104.0, 105.0, 105.0, 105.0, 105.0, 105.0};
        EXPECT_EQ(run(held, {20}), (std::vector<Position>{{-1, 12, 20, RebalanceCause::PairEnded}}));
        // Beyond the threshold on that day only: nothing opens.
        std::vector<Real> late(10, 101.0);
        late.back() = 105.0;
        EXPECT_TRUE(run(late, {}).empty());
        late[8] = 105.0;
        EXPECT_EQ(run(late, {}), (std::vector<Position>{{-1, 19, 20, RebalanceCause::PairEnded}}));
    }

    // The last line of the events: the old side closes, the new one opens when
    // its short leg can be borrowed.
    TEST(PairsStrategy, AReversalWaitsForItsShortLeg)
    {
        // Short the first asset then long it, and the other way round.
        for (const Real sign : {1.0, -1.0})
        {
            Planted p;
            for (Index k = 1; k <= Planted::Every; ++k)
            {
                p.trade(k, sign * (k < 4 ? 2.5 : -2.5));
            }
            const Index reversal = Planted::Formed + 4;
            const AllocationConfig config = allocation(tradingDays(20, 1, 1, 2.0), p.calendar());
            {
                Watched strategy(config);
                (void)run_backtest(p.market.data(), strategy, backtest());
                EXPECT_TRUE(sameWeights(strategy.decisions[reversal], {sign, -sign}));
                const std::vector<RebalanceReason> &reasons = strategy.inner.history()[1].reasons;
                ASSERT_EQ(reasons.size(), 2u);
                EXPECT_EQ(reasons[0].cause, RebalanceCause::PairClosed);
                EXPECT_EQ(reasons[0].limit, 0.0);
                EXPECT_EQ(reasons[1].cause, RebalanceCause::PairOpened);
                EXPECT_EQ(reasons[1].asset, 0u);
                EXPECT_EQ(reasons[1].other, 1u);
                EXPECT_EQ(reasons[1].limit, -2.0 * sign);
                EXPECT_NEAR(reasons[1].observed, -2.5 * sign, 1e-12);
            }
            const Index shorted = sign > 0.0 ? 1 : 0;
            p.market.fees[p.market.m.at(reversal, shorted)] = NaN;
            p.market.fees[p.market.m.at(reversal + 1, shorted)] = NaN;
            Watched strategy(config);
            (void)run_backtest(p.market.data(), strategy, backtest());
            EXPECT_TRUE(sameWeights(strategy.decisions[reversal], {0.0, 0.0}));
            ASSERT_EQ(strategy.live[reversal].size(), 1u);
            ASSERT_EQ(strategy.live[reversal + 1].size(), 1u);
            EXPECT_EQ(strategy.live[reversal + 1].front().side, 0);
            EXPECT_TRUE(sameWeights(strategy.decisions[reversal + 2], {sign, -sign}));
        }
    }

    // Acceptance test 14: the book reaches the target although the engine
    // drops what it cannot fill.
    TEST(PairsStrategy, AnOrderNotFilledIsSentAgain)
    {
        // Opens on the first day after the formation, closes on the sixth.
        const auto planted = []
        {
            Planted p;
            for (Index k = 1; k <= Planted::Every; ++k)
            {
                p.trade(k, k < 6 ? 2.5 : -0.5);
            }
            return p;
        };
        const Index opened = Planted::Formed + 1;
        const Index closed = Planted::Formed + 6;
        const auto resent = [](const AllocationStrategy &strategy)
        {
            std::vector<std::pair<Date, Index>> out;
            for (const AllocationRecord &r : strategy.history())
            {
                for (const RebalanceReason &reason : r.reasons)
                {
                    if (reason.cause == RebalanceCause::Resent)
                    {
                        out.emplace_back(r.date, reason.asset);
                    }
                }
            }
            return out;
        };
        using Sent = std::vector<std::pair<Date, Index>>;
        const PairsConfig config = tradingDays(20, 1, 1, 2.0);

        // Neither leg quoted on its execution day, nor the day after for one.
        for (const Index lag : {Index{0}, Index{1}})
        {
            Planted p = planted();
            const std::vector<Date> &dates = p.market.m.dates;
            p.market.close(opened + 1 + lag, 1) = NaN;
            p.market.close(closed + 1 + lag, 0) = NaN;
            Watched strategy(allocation(config, p.calendar(), OnUndefined::Hold));
            const BacktestResult r = run_backtest(p.market.data(), strategy, backtest(ExecutionTiming::NextClose, lag));
            // At the first close with a quote: the day after. With one more
            // day of lag the order waits one day, and is sent once.
            EXPECT_EQ(resent(strategy.inner), (Sent{{dates[opened + 2 + lag], 1}, {dates[closed + 2 + lag], 0}})) << lag;
            const Index filled = opened + 3 + 2 * lag;
            EXPECT_EQ(r.shares[2 * (filled - 1) + 1], 0.0) << lag;
            EXPECT_NEAR(r.shares[2 * filled + 1] * 100.0 / r.value[filled], 1.0, 1e-12) << lag;
            if (lag == 0)
            {
                EXPECT_LT(r.shares[2 * (closed + 2)], 0.0);
                EXPECT_EQ(r.shares[2 * (closed + 3)], 0.0);
                EXPECT_EQ(r.shares[2 * (closed + 3) + 1], 0.0);
            }
        }
        // No quote for three days: nothing is sent on a day without one.
        {
            Planted p = planted();
            for (Index t = opened + 1; t <= opened + 3; ++t)
            {
                p.market.close(t, 1) = NaN;
            }
            Watched strategy(allocation(config, p.calendar(), OnUndefined::Hold));
            (void)run_backtest(p.market.data(), strategy, backtest());
            EXPECT_EQ(resent(strategy.inner), (Sent{{p.market.m.dates[opened + 4], 1}}));
        }
        // No cost estimate: the volume of the 21 days before is missing on
        // the execution day (costs impact).
        {
            Planted p = planted();
            const Index rows = p.market.m.days;
            std::vector<Real> volatility(2 * rows, 0.01);
            std::vector<Real> volume(2 * rows, 1e9);
            volume[p.market.m.at(opened + 1, 0)] = NaN;
            volume[p.market.m.at(closed + 1, 1)] = NaN;
            const SquareRootImpactCost impact({volatility.data(), rows, 2}, {volume.data(), rows, 2}, 0.5);
            Watched strategy(allocation(config, p.calendar(), OnUndefined::Hold));
            const BacktestResult r = run_backtest(p.market.data(), strategy, backtest(ExecutionTiming::NextClose, 0, &impact));
            const std::vector<Date> &dates = p.market.m.dates;
            EXPECT_EQ(resent(strategy.inner), (Sent{{dates[opened + 1], 0}, {dates[closed + 1], 1}}));
            EXPECT_LT(r.shares[2 * (opened + 2)], 0.0);
            EXPECT_EQ(r.shares[2 * (closed + 2)], 0.0);
            EXPECT_EQ(r.shares[2 * (closed + 2) + 1], 0.0);
        }
        // Not enough cash: a reversal whose sale finds no quote. The purchase
        // of two legs has the cash of one, and is completed the day after.
        {
            Planted p;
            for (Index k = 1; k <= Planted::Every; ++k)
            {
                p.trade(k, k < 4 ? -2.5 : 2.5);
            }
            const Index reversal = Planted::Formed + 4;
            p.market.close(reversal + 1, 0) = NaN;
            Watched strategy(allocation(config, p.calendar(), OnUndefined::Hold));
            const BacktestResult r = run_backtest(p.market.data(), strategy, backtest());
            const auto partial = std::find_if(r.journal.begin(), r.journal.end(), [](const OrderRecord &o)
                                              { return o.status == OrderStatus::PartiallyFilled; });
            ASSERT_NE(partial, r.journal.end());
            EXPECT_EQ(partial->asset, 1u);
            const Date again = p.market.m.dates[reversal + 2];
            EXPECT_EQ(resent(strategy.inner), (Sent{{p.market.m.dates[reversal + 1], 1}, {again, 0}, {again, 1}}));
            const Index reached = reversal + 3;
            EXPECT_NEAR(r.shares[2 * reached] * p.market.close(reached, 0) / r.value[reached], -1.0, 1e-12);
            EXPECT_NEAR(r.shares[2 * reached + 1] * 100.0 / r.value[reached], 1.0, 1e-12);
        }
        // Rounded to zero shares, a leg is filled: it is not sent again.
        {
            Planted p = planted();
            for (Index t = 0; t < p.market.m.days; ++t)
            {
                p.market.close(t, 1) = 3e6;
            }
            BacktestConfig c = backtest();
            c.whole_shares = true;
            Watched strategy(allocation(config, p.calendar(), OnUndefined::Hold));
            const BacktestResult r = run_backtest(p.market.data(), strategy, c);
            EXPECT_TRUE(resent(strategy.inner).empty());
            EXPECT_EQ(r.shares[2 * (opened + 1) + 1], 0.0);
            EXPECT_LT(r.shares[2 * (opened + 1)], 0.0);
        }
    }

    // Acceptance test 15: a day when fewer pairs than asked can be formed.
    TEST(PairsStrategy, TooFewPairs)
    {
        Eventful e = quiet();
        // Three assets of four couples left on day 101, for the formation of
        // day 102 only: with five days of formation the others do not see it.
        const PairsConfig config = tradingDays(5, 3, 3, 0.8);
        for (Index i = 3; i < e.market.m.assets; ++i)
        {
            e.market.close(101, i) = NaN;
        }
        const auto run = [&](OnUndefined rule)
        {
            Watched strategy(allocation(config, e.calendar, rule));
            (void)run_backtest(e.market.data(), strategy, backtest());
            return strategy;
        };
        try
        {
            run(OnUndefined::Fail);
            FAIL() << "the run should stop";
        }
        catch (const Undefined &error)
        {
            EXPECT_NE(std::string(error.what()).find("of the 3 pairs asked can be formed on " + format_date(e.market.m.dates[102])), std::string::npos)
                << error.what();
        }

        const MarketData data = e.market.data();
        const EventIndex events(data);
        const auto setsAt = [&](const Watched &strategy, Index t)
        {
            std::set<Date> out;
            for (const LivePair &p : strategy.live[t])
            {
                out.insert(p.formed);
            }
            return out;
        };
        const std::vector<Date> &dates = e.market.m.dates;
        const Watched hold = run(OnUndefined::Hold);
        ASSERT_EQ(hold.inner.undefined_days().size(), 1u);
        EXPECT_EQ(hold.inner.undefined_days().front().date, dates[102]);
        EXPECT_EQ(setsAt(hold, 101), (std::set<Date>{dates[66], dates[78], dates[90]}));
        EXPECT_EQ(setsAt(hold, 113), (std::set<Date>{dates[78], dates[90]}));
        EXPECT_EQ(setsAt(hold, 114), (std::set<Date>{dates[90], dates[114]}));
        for (Index t = 102; t < 114; ++t)
        {
            // The others are what the fold says.
            std::vector<int> sides;
            for (const Index formed : {Index{78}, Index{90}})
            {
                const PairSet set = fold_pairs(data, events, config, e.calendar, formed, t);
                for (const PairState &p : set.pairs())
                {
                    sides.push_back(p.side);
                }
            }
            std::vector<int> live;
            for (const LivePair &p : hold.live[t])
            {
                live.push_back(p.side);
            }
            EXPECT_EQ(live, sides) << t;
        }

        const Watched cash = run(OnUndefined::Cash);
        EXPECT_TRUE(sameWeights(cash.decisions[102], std::vector<Real>(data.assets, 0.0)));
        const auto record = std::find_if(cash.inner.history().begin(), cash.inner.history().end(), [&](const AllocationRecord &r)
                                         { return r.date == dates[102]; });
        ASSERT_NE(record, cash.inner.history().end());
        EXPECT_EQ(record->reasons.front().cause, RebalanceCause::Undefined);
        ASSERT_GT(record->reasons.size(), 1u);
        for (Index k = 1; k < record->reasons.size(); ++k)
        {
            EXPECT_EQ(record->reasons[k].cause, RebalanceCause::PairEnded);
        }
        EXPECT_TRUE(cash.live[102].empty());
        EXPECT_TRUE(cash.live[113].empty());
        EXPECT_EQ(setsAt(cash, 114), std::set<Date>{dates[114]});
        for (Index i = 0; i < data.assets; ++i)
        {
            EXPECT_EQ(cash.held[104][i], 0.0) << i;
        }
        EXPECT_GT(cash.inner.history().back().date, dates[114]);
    }

    // What would block a closing, or act on the weights, is refused, and a run
    // that does not allow short positions.
    TEST(PairsStrategy, RefusesWhatDoesNotGoWithPairs)
    {
        const Planted p;
        const AllocationConfig good = allocation(tradingDays(20, 1, 1, 2.0), p.calendar());
        const auto refused = [&](auto &&change)
        {
            AllocationConfig bad = good;
            change(bad);
            EXPECT_THROW(AllocationStrategy{bad}, Error);
        };
        refused([](AllocationConfig &c)
                { c.pairs.reset(); });
        refused([](AllocationConfig &c)
                { c.method = AllocationMethod::EqualWeight; });
        refused([](AllocationConfig &c)
                { c.max_weight = 0.1; });
        refused([](AllocationConfig &c)
                { c.min_weight = -0.1; });
        refused([](AllocationConfig &c)
                { c.max_gross = 1.0; });
        refused([](AllocationConfig &c)
                { c.cohorts = 2; });
        refused([](AllocationConfig &c)
                { c.rebalancing.min_trade = 0.01; });
        refused([](AllocationConfig &c)
                { c.rebalancing.calendar.anchor.reset(); });
        EXPECT_TRUE(good.sells_short());
        EXPECT_FALSE(good.borrows());
        BacktestConfig c = backtest();
        c.allow_short = false;
        EXPECT_THROW(check_against(good, c), Error);
        EXPECT_THROW(run_with_comparisons(p.market.data(), good, c), Error);
        EXPECT_THROW(decide_at(p.market.data(), good, c), Error);
        check_against(good, backtest());
    }

    // The conventions of a run hold the paper, every parameter and the two
    // rules on which the paper is silent.
    TEST(PairsStrategy, TheConventionsSayEveryRule)
    {
        const std::string text = AllocationStrategy(allocation({{12, true}, 6, 20, 2.0, PairNormalization::Trading}, {CalendarRule::FirstDayOfMonth, 0, {}},
                                                               OnUndefined::Hold))
                                     .describe();
        for (const char *what : {"Gatev, Goetzmann and Rouwenhorst 2006", "12 months (formation)", "trading=6", "pairs=20", "open_at=2", "normalized=trading",
                                 "end=next_rebalancing", "first=fixed_share", "outside=close", "shared=reset", kPairBrokenRule, kPairReversalRule,
                                 kPairResentRule, "if the short leg can be borrowed that day", "the sides are read after every close", "has no quote changes nothing", "first day of each month", "the set of that day is empty"})
        {
            EXPECT_NE(text.find(what), std::string::npos) << what << "\n"
                                                          << text;
        }
    }

    // Acceptance test 17, the part of the engine: the comparisons of the run.
    TEST(PairsStrategy, TheComparisonsOfTheRun)
    {
        Eventful e = quiet();
        const MarketData data = e.market.data();
        const EventIndex events(data);
        const ProportionalCost cost(0.001);
        const AllocationConfig config = allocation(e.pairs, e.calendar);
        std::vector<double> progress;
        RunControl control;
        control.progress = [&](double fraction)
        { progress.push_back(fraction); };
        const ComparedRuns runs = run_with_comparisons(data, config, backtest(ExecutionTiming::NextClose, 0, &cost), control);
        EXPECT_TRUE(std::is_sorted(progress.begin(), progress.end()));
        EXPECT_DOUBLE_EQ(progress.back(), 1.0);

        EXPECT_FALSE(runs.buy_and_hold.has_value());
        EXPECT_FALSE(runs.buy_and_hold_omitted.empty());
        ASSERT_GT(runs.pairs.size(), 30u);

        // Equal weight: 1/n of each eligible asset, from the first formation
        // on; day 1 of its book is the day after it.
        std::set<Date> traded;
        for (const OrderRecord &o : runs.equal_weight.journal)
        {
            traded.insert(o.decision_date);
        }
        std::set<Date> formations;
        for (Index t = 30; t + 1 < e.market.m.days; t += 12)
        {
            formations.insert(data.dates[t]);
        }
        EXPECT_EQ(traded, formations);
        for (Index t = 0; t <= 30; ++t)
        {
            EXPECT_EQ(runs.equal_weight.value[t], 1e6);
        }
        for (Index i = 0; i < data.assets; ++i)
        {
            EXPECT_NEAR(runs.equal_weight.shares[31 * data.assets + i] * e.market.close(31, i) / runs.equal_weight.value[31], 0.125, 1e-12);
        }

        // Gross: the same decisions, without the costs.
        ASSERT_TRUE(runs.gross.has_value());
        ASSERT_EQ(runs.gross->journal.size(), runs.strategy.journal.size());
        for (Index k = 0; k < runs.strategy.journal.size(); ++k)
        {
            EXPECT_EQ(runs.gross->journal[k].decision_date, runs.strategy.journal[k].decision_date);
            EXPECT_EQ(runs.gross->journal[k].asset, runs.strategy.journal[k].asset);
        }
        EXPECT_GT(runs.gross->value.back(), runs.strategy.value.back());

        // The same whatever the number of threads.
        const std::vector<AllocationConfig> same(8, config);
        const GridResult one = run_allocation_grid(data, same, backtest(), 1);
        const GridResult eight = run_allocation_grid(data, same, backtest(), 8);
        EXPECT_TRUE(sameWeights(one.returns, eight.returns));
        for (Index m = 1; m < 8; ++m)
        {
            EXPECT_TRUE(sameBits(eight.final_values[0], eight.final_values[m]));
        }
    }

    // An asset outside the universe on a formation day is not in the
    // comparison until the next one.
    TEST(PairsStrategy, TheEqualWeightComparisonFollowsTheEligibleAssets)
    {
        Eventful e = quiet();
        e.market.m.universe[e.market.m.at(42, 6)] = 0;
        const ComparedRuns runs = run_with_comparisons(e.market.data(), allocation(e.pairs, e.calendar), backtest());
        const auto weight = [&](Index t, Index i)
        { return runs.equal_weight.shares[t * 8 + i] * e.market.close(t, i) / runs.equal_weight.value[t]; };
        EXPECT_NEAR(weight(31, 6), 1.0 / 8.0, 1e-12);
        EXPECT_EQ(weight(43, 6), 0.0);
        EXPECT_NEAR(weight(43, 0), 1.0 / 7.0, 1e-12);
        EXPECT_NEAR(weight(55, 6), 1.0 / 8.0, 1e-12);
    }

    // In the universe is not enough: an asset without a quote on one day of
    // the formation period cannot be matched, so the comparison does not hold
    // it either, and a formation day without any eligible asset holds nothing.
    TEST(PairsStrategy, TheEqualWeightComparisonHoldsWhatCanBeMatched)
    {
        Eventful e = quiet();
        // The periods are the 25 days that end on rows 30, 42, 54, 66, 78, 90.
        e.market.close(20, 6) = NaN;
        for (Index i = 0; i < e.market.m.assets; ++i)
        {
            e.market.close(60, i) = NaN;
        }
        const ComparedRuns runs = run_with_comparisons(e.market.data(), allocation(e.pairs, e.calendar, OnUndefined::Hold), backtest());
        const auto weight = [&](Index t, Index i)
        { return runs.equal_weight.shares[t * 8 + i] * e.market.close(t, i) / runs.equal_weight.value[t]; };
        for (Index i = 0; i < e.market.m.assets; ++i)
        {
            EXPECT_NEAR(weight(31, i), i == 6 ? 0.0 : 1.0 / 7.0, 1e-12) << i;
            EXPECT_NEAR(weight(55, i), 1.0 / 8.0, 1e-12) << i;
            // Rows 66 and 78 look back on row 60, row 90 does not.
            for (Index t = 67; t <= 90; ++t)
            {
                EXPECT_EQ(weight(t, i), 0.0) << t << " " << i;
            }
            EXPECT_NEAR(weight(91, i), 1.0 / 8.0, 1e-12) << i;
        }
    }

    // A formation period too short for a standard deviation is not a day with
    // too few pairs: the run stops, whatever on_undefined says.
    TEST(PairsStrategy, AFormationOfOneReturnStopsTheRun)
    {
        PairMarket market(12, 4);
        std::mt19937_64 rng(11);
        std::normal_distribution<Real> normal(0.0, 0.03);
        for (Index t = 0; t < market.m.days; ++t)
        {
            for (Index i = 0; i < market.m.assets; ++i)
            {
                market.close(t, i) = 100.0 * std::exp(normal(rng));
            }
            const std::chrono::year_month_day first{std::chrono::year{2020}, std::chrono::month{static_cast<unsigned>(t + 1)}, std::chrono::day{1}};
            market.m.dates[t] = static_cast<Date>(std::chrono::sys_days{first}.time_since_epoch().count());
        }
        const auto run = [&](Index months)
        {
            AllocationStrategy strategy(allocation({{months, true}, 2, 1, 2.0, PairNormalization::Formation}, {CalendarRule::FirstDayOfMonth, 0, {}}, OnUndefined::Hold));
            (void)run_backtest(market.data(), strategy, backtest());
        };
        run(2);
        try
        {
            run(1);
            FAIL() << "one monthly return has no standard deviation";
        }
        catch (const Error &error)
        {
            EXPECT_NE(std::string(error.what()).find("fewer than 2 daily returns"), std::string::npos) << error.what();
        }
    }

} // namespace quantBacktest
