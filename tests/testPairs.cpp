// Pairs trading (ADR-022): the pure functions, then the strategy. The numbers
// of the tests are the acceptance tests of the ADR.
#include <gtest/gtest.h>

#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/core/error.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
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

} // namespace quantBacktest
