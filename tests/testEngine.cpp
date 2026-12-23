// Property tests of the companion, section 16, and findings 2 and 8 of its
// section 2.
#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/spread_estimators.hpp"
#include "quantBacktest/data/returns.hpp"
#include "quantBacktest/engine/backtest.hpp"
#include "quantBacktest/engine/vectorized.hpp"

#include "support/synthetic_market.hpp"

#include <atomic>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        using testing::SyntheticMarket;

        constexpr Real NaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr Real Capital = 1e6;

        std::vector<Real> equalWeights(Index assets, Real invested = 1.0)
        {
            return std::vector<Real>(assets, invested / static_cast<Real>(assets));
        }

        BacktestConfig config(ExecutionTiming timing = ExecutionTiming::NextClose, const CostModel *costs = nullptr)
        {
            BacktestConfig c;
            c.initial_capital = Capital;
            c.timing = timing;
            c.costs = costs;
            return c;
        }

        // Spreads estimated from the market's own bars, and the cost that
        // reads them.
        struct EstimatedSpread
        {
            EstimatedSpread(const SyntheticMarket &m, SpreadEstimator estimator)
                : table(estimated_spreads(m.data(), estimator, 21, 10)),
                  cost({table.data(), m.days, m.assets}, "estimated over the 21 days before the execution") {}

            std::vector<Real> table;
            SpreadCost cost;
        };

        // A market with events of every kind: dividends, a split, a reverse
        // split, interest on cash.
        SyntheticMarket eventfulMarket(Index days = 400, Index assets = 6, std::uint64_t seed = 42)
        {
            SyntheticMarket m = testing::makeMarket(days, assets, seed);
            m.addSplit(1, days / 3, 2.0);
            m.addSplit(3, days / 2, 0.25);
            return m;
        }

        // Targets the rows of a table: row t is decided on day t.
        class Scheduled final : public Strategy
        {
          public:
            Scheduled(const std::vector<Real> &targets, Index assets)
                : targets_(targets), assets_(assets) {}

            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                const Index t = market.day();
                if ((t + 1) * assets_ <= targets_.size())
                {
                    decision.kind = DecisionKind::TargetWeights;
                    decision.values.assign(targets_.begin() + static_cast<std::ptrdiff_t>(t * assets_),
                                           targets_.begin() + static_cast<std::ptrdiff_t>((t + 1) * assets_));
                }
            }

          private:
            const std::vector<Real> &targets_;
            Index assets_;
        };

        // One decision, in shares or in weights, on a given day.
        class Once final : public Strategy
        {
          public:
            Once(Index day, DecisionKind kind, std::vector<Real> values)
                : day_(day), kind_(kind), values_(std::move(values)) {}

            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                if (market.day() == day_)
                {
                    decision.kind = kind_;
                    decision.values = values_;
                }
            }

          private:
            Index day_;
            DecisionKind kind_;
            std::vector<Real> values_;
        };

        // Notes what the book says was not filled, on each day.
        class Observed final : public Strategy
        {
          public:
            explicit Observed(Strategy &inner)
                : inner_(inner) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                seen.emplace_back(book.unfilled.begin(), book.unfilled.end());
                inner_.decide(market, book, decision);
            }

            std::vector<std::vector<Index>> seen;

          private:
            Strategy &inner_;
        };

        void expectConservation(const SyntheticMarket &m, const BacktestResult &r, Index start = 0)
        {
            ASSERT_EQ(r.value.size(), m.days - start);
            Real previous = Capital;
            for (Index k = 0; k < r.value.size(); ++k)
            {
                const Real tolerance = 1e-9 * std::abs(r.value[k]);
                Real positions = 0.0;
                for (Index i = 0; i < m.assets; ++i)
                {
                    const Real shares = r.shares[k * m.assets + i];
                    if (shares != 0.0)
                    {
                        positions += shares * m.close[m.at(start + k, i)];
                    }
                }
                ASSERT_NEAR(r.value[k], r.cash[k] + positions, tolerance) << "value on day " << k;
                ASSERT_NEAR(r.value[k] - previous,
                            r.position_pnl[k] + r.dividends[k] + r.interest[k] - r.costs[k] - r.borrow_cost[k], tolerance)
                    << "change of value on day " << k;
                previous = r.value[k];
            }
        }

    } // namespace

    // ---- Section 16: conservation ----

    TEST(Engine, ConservationWithEventsAndCosts)
    {
        const SyntheticMarket m = eventfulMarket();
        const ProportionalCost commission(0.0005);
        const EstimatedSpread spread(m, SpreadEstimator::CorwinSchultz);
        const CostStack costs({&commission, &spread.cost});
        for (const ExecutionTiming timing : {ExecutionTiming::NextOpen, ExecutionTiming::NextClose, ExecutionTiming::SameClose})
        {
            testing::Momentum strategy(20, 5);
            const BacktestResult r = run_backtest(m.data(), strategy, config(timing, &costs));
            expectConservation(m, r);
            Real paid = 0.0;
            Real dividends = 0.0;
            Real interest = 0.0;
            for (Index k = 0; k < r.value.size(); ++k)
            {
                paid += r.costs[k];
                dividends += r.dividends[k];
                interest += r.interest[k];
            }
            EXPECT_GT(paid, 0.0);
            EXPECT_GT(dividends, 0.0);
            EXPECT_GT(interest, 0.0);
            Real journalCosts = 0.0;
            for (const OrderRecord &order : r.journal)
            {
                journalCosts += order.cost;
            }
            EXPECT_NEAR(journalCosts, paid, 1e-9 * paid);
        }
    }

    // ---- Section 16: no future ----

    TEST(Engine, ChangingTheFutureChangesNothingBefore)
    {
        SyntheticMarket m = eventfulMarket();
        const Index cut = 250;
        // Gaps in the quotes, some of them on the last common day: what fills
        // them must not come from the other side.
        const auto removeQuote = [&](Index t, Index asset)
        {
            for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close})
            {
                (*table)[m.at(t, asset)] = NaN;
            }
        };
        for (const Index t : {Index{100}, Index{101}, Index{102}})
        {
            removeQuote(t, 4);
        }
        for (const Index asset : {Index{0}, Index{2}, Index{4}, Index{5}})
        {
            removeQuote(cut, asset);
        }
        // Same history up to `cut`, another world after it: prices, a new
        // dividend and a new split.
        SyntheticMarket other = m;
        std::mt19937_64 rng(1);
        std::uniform_real_distribution<Real> shock(0.5, 1.5);
        for (Index t = cut + 1; t < m.days; ++t)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                const Real factor = shock(rng);
                for (std::vector<Real> *table : {&other.open, &other.high, &other.low, &other.close})
                {
                    (*table)[other.at(t, i)] *= factor;
                }
            }
            other.cashRate[t] *= 3.0;
        }
        other.dividends.push_back({0, m.dates[cut + 1], 5.0});
        other.addSplit(2, cut + 2, 3.0);
        // And the series simply stopping there.
        SyntheticMarket truncated = m;
        truncated.days = cut + 1;
        truncated.dates.resize(cut + 1);
        truncated.cashRate.resize(cut + 1);
        for (std::vector<Real> *table : {&truncated.open, &truncated.high, &truncated.low, &truncated.close, &truncated.volume})
        {
            table->resize((cut + 1) * m.assets);
        }

        // Each world estimates its spreads from its own bars.
        const ProportionalCost commission(0.0005);
        const EstimatedSpread spread(m, SpreadEstimator::AbdiRanaldo);
        const EstimatedSpread otherSpread(other, SpreadEstimator::AbdiRanaldo);
        const EstimatedSpread truncatedSpread(truncated, SpreadEstimator::AbdiRanaldo);
        const CostStack costs({&commission, &spread.cost});
        const CostStack otherCosts({&commission, &otherSpread.cost});
        const CostStack truncatedCosts({&commission, &truncatedSpread.cost});
        for (const ExecutionTiming timing : {ExecutionTiming::NextOpen, ExecutionTiming::NextClose, ExecutionTiming::SameClose})
        {
            testing::Momentum s1(20, 5);
            testing::Momentum s2(20, 5);
            testing::Momentum s3(20, 5);
            const BacktestResult base = run_backtest(m.data(), s1, config(timing, &costs));
            for (const BacktestResult &alt : {run_backtest(other.data(), s2, config(timing, &otherCosts)),
                                              run_backtest(truncated.data(), s3, config(timing, &truncatedCosts))})
            {
                // Bit for bit, not "close to".
                for (Index t = 0; t <= cut; ++t)
                {
                    ASSERT_EQ(alt.value[t], base.value[t]) << "day " << t;
                    ASSERT_EQ(alt.cash[t], base.cash[t]) << "day " << t;
                    ASSERT_EQ(alt.costs[t], base.costs[t]) << "day " << t;
                    for (Index i = 0; i < m.assets; ++i)
                    {
                        ASSERT_EQ(alt.shares[t * m.assets + i], base.shares[t * m.assets + i]);
                    }
                }
                Index compared = 0;
                for (Index k = 0; k < base.journal.size() && base.journal[k].execution_date <= m.dates[cut]; ++k)
                {
                    ASSERT_LT(k, alt.journal.size());
                    EXPECT_EQ(alt.journal[k].decision_date, base.journal[k].decision_date);
                    EXPECT_EQ(alt.journal[k].asset, base.journal[k].asset);
                    EXPECT_EQ(alt.journal[k].status, base.journal[k].status);
                    EXPECT_EQ(alt.journal[k].quantity, base.journal[k].quantity);
                    // A rejected order has no price: NaN on both sides.
                    EXPECT_TRUE(alt.journal[k].price == base.journal[k].price ||
                                (std::isnan(alt.journal[k].price) && std::isnan(base.journal[k].price)));
                    ++compared;
                }
                EXPECT_GT(compared, 50u);
                // The gap of the last common day was a held position.
                EXPECT_GT(base.stale_positions[cut], 0u);
            }
        }
    }

    // Inside the day too: an order executed at the open of day t owes nothing
    // to the high, the low or the close of that day.
    TEST(Engine, AnOpenExecutionDoesNotSeeTheRestOfItsDay)
    {
        const SyntheticMarket m = eventfulMarket();
        const ProportionalCost commission(0.0005);
        const EstimatedSpread spread(m, SpreadEstimator::CorwinSchultz);
        const CostStack costs({&commission, &spread.cost});
        testing::Momentum s1(20, 5);
        const BacktestResult base = run_backtest(m.data(), s1, config(ExecutionTiming::NextOpen, &costs));

        // Decisions fall on multiples of 5: day 201 is an execution day.
        const Index day = 201;
        SyntheticMarket other = m;
        for (Index i = 0; i < m.assets; ++i)
        {
            other.close[other.at(day, i)] *= 1.2;
            other.high[other.at(day, i)] *= 1.3;
            other.low[other.at(day, i)] *= 0.9;
        }
        const EstimatedSpread otherSpread(other, SpreadEstimator::CorwinSchultz);
        const CostStack otherCosts({&commission, &otherSpread.cost});
        testing::Momentum s2(20, 5);
        const BacktestResult alt = run_backtest(other.data(), s2, config(ExecutionTiming::NextOpen, &otherCosts));

        Index fills = 0;
        for (Index k = 0; k < base.journal.size() && base.journal[k].execution_date <= m.dates[day]; ++k)
        {
            ASSERT_EQ(alt.journal[k].quantity, base.journal[k].quantity);
            ASSERT_EQ(alt.journal[k].price, base.journal[k].price);
            ASSERT_EQ(alt.journal[k].cost, base.journal[k].cost);
            fills += base.journal[k].execution_date == m.dates[day] ? 1 : 0;
        }
        EXPECT_GT(fills, 0u);
        EXPECT_EQ(alt.cash[day], base.cash[day]);
        EXPECT_NE(alt.value[day], base.value[day]);
    }

    // A strategy that tries to read tomorrow is stopped by the view.
    TEST(Engine, AStrategyCannotReadTomorrow)
    {
        class Cheater final : public Strategy
        {
            void decide(const MarketView &market, const BookView &, Decision &) override
            {
                (void)market.close(market.day() + 1, 0);
            }
        };
        const SyntheticMarket m = testing::makeMarket(30, 2, 1);
        Cheater cheater;
        EXPECT_THROW(run_backtest(m.data(), cheater, config()), Error);
    }

    // ---- Section 16: zero costs, the event-driven engine equals the vectorized computation ----

    TEST(Engine, WithoutCostsMatchesTheVectorizedBacktest)
    {
        const SyntheticMarket m = eventfulMarket(300, 5, 9);
        // Weights that change every day, never fully invested.
        std::mt19937_64 rng(3);
        std::uniform_real_distribution<Real> uniform(0.0, 1.0);
        std::vector<Real> targets(m.days * m.assets);
        for (Index t = 0; t < m.days; ++t)
        {
            Real sum = 0.0;
            for (Index i = 0; i < m.assets; ++i)
            {
                targets[m.at(t, i)] = uniform(rng);
                sum += targets[m.at(t, i)];
            }
            const Real invested = 0.5 + 0.5 * uniform(rng);
            for (Index i = 0; i < m.assets; ++i)
            {
                targets[m.at(t, i)] *= invested / sum;
            }
        }
        Scheduled strategy(targets, m.assets);
        const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextClose));

        // Decided on day t, executed at the close of t+1, held during t+2.
        std::vector<Real> held(m.days * m.assets, 0.0);
        for (Index t = 2; t < m.days; ++t)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                held[m.at(t, i)] = targets[m.at(t - 2, i)];
            }
        }
        const std::vector<Real> returns = total_returns(m.data());
        const std::vector<Real> vectorized = vectorized_values({returns.data(), m.days, m.assets}, {held.data(), m.days, m.assets}, m.cashRate, Capital);

        for (Index t = 0; t < m.days; ++t)
        {
            ASSERT_NEAR(r.value[t], vectorized[t], 1e-10 * vectorized[t]) << "day " << t;
        }
        EXPECT_NE(r.value.back(), Capital);
    }

    // ---- Section 16: cost monotonicity ----

    TEST(Engine, FinalValueDecreasesWithTheCostRate)
    {
        const SyntheticMarket m = eventfulMarket();
        Real previous = std::numeric_limits<Real>::infinity();
        for (const Real rate : {0.0, 0.0001, 0.0005, 0.002, 0.01})
        {
            const ProportionalCost cost(rate);
            testing::ConstantWeights strategy(equalWeights(m.assets), 5);
            const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextClose, &cost));
            EXPECT_LT(r.value.back(), previous) << "rate " << rate;
            previous = r.value.back();
        }
    }

    // ---- Section 16: split invariance ----

    TEST(Engine, ASplitDoesNotChangeTheValueCurve)
    {
        const SyntheticMarket plain = testing::makeMarket(300, 4, 21);
        SyntheticMarket split = plain;
        split.addSplit(0, 120, 2.0);
        split.addSplit(2, 200, 0.5);
        split.addSplit(2, 201, 8.0);

        const ProportionalCost commission(0.0005);
        const EstimatedSpread plainSpread(plain, SpreadEstimator::CorwinSchultz);
        const EstimatedSpread splitSpread(split, SpreadEstimator::CorwinSchultz);
        const CostStack plainCosts({&commission, &plainSpread.cost});
        const CostStack splitCosts({&commission, &splitSpread.cost});
        for (const ExecutionTiming timing : {ExecutionTiming::NextOpen, ExecutionTiming::NextClose, ExecutionTiming::SameClose})
        {
            testing::Momentum s1(20, 5);
            testing::Momentum s2(20, 5);
            const BacktestResult a = run_backtest(plain.data(), s1, config(timing, &plainCosts));
            const BacktestResult b = run_backtest(split.data(), s2, config(timing, &splitCosts));
            for (Index t = 0; t < plain.days; ++t)
            {
                ASSERT_NEAR(b.value[t], a.value[t], 1e-9 * a.value[t]) << "day " << t;
                ASSERT_NEAR(b.cash[t], a.cash[t], 1e-9 * a.value[t]) << "day " << t;
            }
            // The shares did change: twice as many of asset 0 after its split.
            const Index last = plain.days - 1;
            EXPECT_NEAR(b.shares[plain.at(last, 0)], 2.0 * a.shares[plain.at(last, 0)], 1e-6 * std::abs(a.shares[plain.at(last, 0)]) + 1e-9);
            EXPECT_GT(a.journal.size(), 100u);
        }
    }

    // ---- Section 16: buy and hold ----

    TEST(Engine, BuyAndHoldTradesOnceAndKeepsItsShares)
    {
        SyntheticMarket m = eventfulMarket();
        m.cashRate.clear();
        testing::BuyAndHold strategy(equalWeights(m.assets, 0.9));
        const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextOpen));

        ASSERT_EQ(r.journal.size(), m.assets);
        std::vector<Real> shares(m.assets, 0.0);
        for (const OrderRecord &order : r.journal)
        {
            EXPECT_EQ(order.decision_date, m.dates[0]);
            EXPECT_EQ(order.execution_date, m.dates[1]);
            EXPECT_EQ(order.status, OrderStatus::Filled);
            EXPECT_DOUBLE_EQ(order.price, m.open[m.at(1, order.asset)]);
            shares[order.asset] = order.quantity;
        }

        // Final value recomputed outside the engine: the initial shares, as
        // multiplied by the splits, plus the cash left and every dividend.
        Real cash = Capital;
        for (Index i = 0; i < m.assets; ++i)
        {
            cash -= shares[i] * m.open[m.at(1, i)];
        }
        const MarketData data = m.data();
        const EventIndex events(data);
        for (Index t = 2; t < m.days; ++t)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                shares[i] *= events.split_ratio(t, i);
                cash += shares[i] * events.dividend(t, i);
            }
        }
        Real expected = cash;
        for (Index i = 0; i < m.assets; ++i)
        {
            expected += shares[i] * m.close[m.at(m.days - 1, i)];
            EXPECT_NEAR(r.shares[m.at(m.days - 1, i)], shares[i], 1e-9 * shares[i]);
        }
        EXPECT_NEAR(r.value.back(), expected, 1e-9 * expected);
        EXPECT_NEAR(r.cash[1], 0.1 * Capital, 1e-6);
    }

    // A dividend goes to whoever held the shares at the close before the
    // ex-date: selling at the open of the ex-date keeps it, buying then does
    // not earn it.
    TEST(Engine, TheDividendBelongsToTheHolderOfThePreviousClose)
    {
        SyntheticMarket m;
        m.days = 4;
        m.assets = 1;
        m.dates = {10959, 10960, 10961, 10962};
        m.open = {50.0, 50.0, 49.0, 49.0};
        m.close = {50.0, 50.0, 49.0, 49.0};
        m.dividends = {{0, 10961, 1.0}};
        {
            // Bought at the open of day 1, sold at the open of the ex-date.
            const std::vector<Real> targets = {1.0, 0.0};
            Scheduled strategy(targets, 1);
            const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextOpen));
            EXPECT_DOUBLE_EQ(r.dividends[2], Capital / 50.0);
            EXPECT_DOUBLE_EQ(r.shares[2], 0.0);
        }
        {
            // Bought at the open of the ex-date.
            const std::vector<Real> targets = {NaN, 1.0};
            Scheduled strategy(targets, 1);
            const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextOpen));
            EXPECT_GT(r.shares[2], 0.0);
            EXPECT_DOUBLE_EQ(r.dividends[2], 0.0);
        }
    }

    // ---- Section 16: the risk-free asset alone ----

    TEST(Engine, CashAloneEarnsTheRateAndNeverDrawsDown)
    {
        const SyntheticMarket m = testing::makeMarket(260, 3, 4);
        testing::Idle strategy;
        const BacktestResult r = run_backtest(m.data(), strategy, config());
        Real expected = Capital;
        EXPECT_DOUBLE_EQ(r.value[0], Capital);
        for (Index t = 1; t < m.days; ++t)
        {
            expected *= 1.0 + m.cashRate[t];
            ASSERT_NEAR(r.value[t], expected, 1e-9 * expected);
            ASSERT_GE(r.value[t], r.value[t - 1]);
            ASSERT_EQ(r.position_pnl[t], 0.0);
        }
        EXPECT_TRUE(r.journal.empty());
        // About 3 % over a year of 260 business days.
        EXPECT_NEAR(r.value.back() / Capital - 1.0, 0.03, 0.002);
    }

    // ---- Section 16: scale invariance ----

    TEST(Engine, DoublingTheCapitalDoublesEverything)
    {
        const SyntheticMarket m = eventfulMarket();
        const ProportionalCost cost(0.0005);
        testing::Momentum s1(20, 5);
        testing::Momentum s2(20, 5);
        BacktestConfig c = config(ExecutionTiming::NextOpen, &cost);
        const BacktestResult a = run_backtest(m.data(), s1, c);
        c.initial_capital = 2.0 * Capital;
        const BacktestResult b = run_backtest(m.data(), s2, c);
        for (Index t = 0; t < m.days; ++t)
        {
            ASSERT_NEAR(b.value[t], 2.0 * a.value[t], 1e-12 * a.value[t]);
            ASSERT_NEAR(b.costs[t], 2.0 * a.costs[t], 1e-12 * a.value[t]);
            ASSERT_NEAR(b.turnover[t], a.turnover[t], 1e-12);
        }
    }

    TEST(Engine, SameInputsSameBits)
    {
        const SyntheticMarket m = eventfulMarket();
        const EstimatedSpread spread(m, SpreadEstimator::CorwinSchultz);
        testing::Momentum s1(20, 5);
        testing::Momentum s2(20, 5);
        const BacktestResult a = run_backtest(m.data(), s1, config(ExecutionTiming::NextOpen, &spread.cost));
        const BacktestResult b = run_backtest(m.data(), s2, config(ExecutionTiming::NextOpen, &spread.cost));
        EXPECT_EQ(a.value, b.value);
        EXPECT_EQ(a.shares, b.shares);
        EXPECT_EQ(a.journal.size(), b.journal.size());
    }

    // ---- Finding 2: a missing price is never interpolated ----

    TEST(Engine, AMissingCloseKeepsTheLastPriceAndIsNotTradable)
    {
        SyntheticMarket m;
        m.days = 5;
        m.assets = 1;
        m.dates = {10959, 10960, 10961, 10962, 10963};
        m.close = {100.0, 100.0, NaN, 120.0, 120.0};

        // Bought at the close of day 1; day 2 has no quote.
        Once buy(0, DecisionKind::Orders, {10.0});
        const BacktestResult held = run_backtest(m.data(), buy, config());
        EXPECT_DOUBLE_EQ(held.value[1], Capital);
        // Not 110, the average of its neighbours: the last known price.
        EXPECT_DOUBLE_EQ(held.value[2], Capital);
        EXPECT_EQ(held.stale_positions[2], 1u);
        EXPECT_EQ(held.stale_positions[3], 0u);
        EXPECT_DOUBLE_EQ(held.value[3], Capital + 10.0 * 20.0);

        // The value on the gap day does not depend on the next price.
        SyntheticMarket later = m;
        later.close[3] = 500.0;
        Once buyAgain(0, DecisionKind::Orders, {10.0});
        EXPECT_EQ(run_backtest(later.data(), buyAgain, config()).value[2], held.value[2]);

        // An order due on the gap day is rejected, and is not executed later.
        Once late(1, DecisionKind::Orders, {10.0});
        const BacktestResult rejected = run_backtest(m.data(), late, config());
        ASSERT_EQ(rejected.journal.size(), 1u);
        EXPECT_EQ(rejected.journal[0].status, OrderStatus::RejectedNoQuote);
        EXPECT_EQ(rejected.journal[0].execution_date, m.dates[2]);
        EXPECT_EQ(rejected.journal[0].quantity, 0.0);
        EXPECT_TRUE(std::isnan(rejected.journal[0].price));
        EXPECT_DOUBLE_EQ(rejected.value.back(), Capital);
        EXPECT_EQ(rejected.quality.count(QualityCode::MissingQuotes), 1u);
    }

    // ---- Finding 8: signal and execution are not at the same close for free ----

    TEST(Engine, ExecutionComesAfterTheDecisionAtTheDeclaredPrice)
    {
        const SyntheticMarket m = testing::makeMarket(60, 3, 8);
        const std::vector<Real> weights = equalWeights(m.assets);
        const auto dayOf = [&](Date date)
        {
            return static_cast<Index>(std::lower_bound(m.dates.begin(), m.dates.end(), date) - m.dates.begin());
        };

        {
            testing::ConstantWeights strategy(weights, 10);
            const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextClose));
            ASSERT_FALSE(r.journal.empty());
            for (const OrderRecord &order : r.journal)
            {
                const Index decided = dayOf(order.decision_date);
                EXPECT_EQ(dayOf(order.execution_date), decided + 1);
                EXPECT_DOUBLE_EQ(order.price, m.close[m.at(decided + 1, order.asset)]);
            }
            EXPECT_NE(r.conventions.execution.find("close of t+1"), std::string::npos);
        }
        {
            testing::ConstantWeights strategy(weights, 10);
            BacktestConfig c = config(ExecutionTiming::NextOpen);
            c.extra_lag_days = 2;
            const BacktestResult r = run_backtest(m.data(), strategy, c);
            ASSERT_FALSE(r.journal.empty());
            for (const OrderRecord &order : r.journal)
            {
                const Index decided = dayOf(order.decision_date);
                EXPECT_EQ(dayOf(order.execution_date), decided + 3);
                EXPECT_DOUBLE_EQ(order.price, m.open[m.at(decided + 3, order.asset)]);
            }
            EXPECT_NE(r.conventions.execution.find("2 day(s) of extra delay"), std::string::npos);
        }
    }

    TEST(Engine, TradingAtTheSignalCloseNeedsAnExplicitCost)
    {
        const SyntheticMarket m = testing::makeMarket(60, 3, 8);
        testing::ConstantWeights free(equalWeights(m.assets), 10);
        EXPECT_THROW(run_backtest(m.data(), free, config(ExecutionTiming::SameClose)), Error);

        const ProportionalCost cost(0.001);
        testing::ConstantWeights paying(equalWeights(m.assets), 10);
        const BacktestResult r = run_backtest(m.data(), paying, config(ExecutionTiming::SameClose, &cost));
        ASSERT_FALSE(r.journal.empty());
        for (const OrderRecord &order : r.journal)
        {
            EXPECT_EQ(order.execution_date, order.decision_date);
            EXPECT_GT(order.cost, 0.0);
        }
        // Bought on day 0 at its close: the cost is the only change of value.
        EXPECT_NEAR(r.value[0], Capital / 1.001, 1e-6);
        EXPECT_NE(r.conventions.costs.find("10 basis points"), std::string::npos);
    }

    // ---- Costs inside the sizing ----

    TEST(Engine, TargetWeightsAreReachedNetOfCosts)
    {
        const SyntheticMarket m = testing::makeMarket(30, 4, 8, {.dividends = false, .annualRate = 0.0});
        const ProportionalCost cost(0.01);
        const std::vector<Real> weights = {0.4, 0.3, 0.2, 0.1};
        testing::BuyAndHold strategy(weights);
        const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextClose, &cost));
        const Real value = r.value[1];
        EXPECT_NEAR(value, Capital / 1.01, 1e-6);
        EXPECT_NEAR(r.cash[1], 0.0, 1e-6);
        for (Index i = 0; i < m.assets; ++i)
        {
            EXPECT_NEAR(r.shares[m.at(1, i)] * m.close[m.at(1, i)] / value, weights[i], 1e-12);
        }
        // From cash to fully invested: half of the amount traded over the value.
        EXPECT_NEAR(r.turnover[1], 0.5 * value / Capital, 1e-12);
    }

    TEST(Engine, OrdersWithoutACostEstimateAreRejected)
    {
        const SyntheticMarket m = testing::makeMarket(60, 2, 8);
        const EstimatedSpread spread(m, SpreadEstimator::CorwinSchultz);
        const SpreadCost &cost = spread.cost;
        testing::ConstantWeights strategy(equalWeights(m.assets), 10);
        const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextClose, &cost));
        for (const OrderRecord &order : r.journal)
        {
            const bool early = order.execution_date < m.dates[21];
            EXPECT_EQ(order.status, early ? OrderStatus::RejectedNoCostEstimate : OrderStatus::Filled);
        }
        EXPECT_DOUBLE_EQ(r.value[20], r.cash[20]);
        EXPECT_GT(r.traded_notional[21], 0.0);

        // The same run started after the warm-up trades from its first day.
        BacktestConfig c = config(ExecutionTiming::NextClose, &cost);
        c.start_index = 30;
        testing::ConstantWeights later(equalWeights(m.assets), 10);
        const BacktestResult warm = run_backtest(m.data(), later, c);
        ASSERT_EQ(warm.value.size(), m.days - 30);
        EXPECT_EQ(warm.dates.front(), m.dates[30]);
        EXPECT_DOUBLE_EQ(warm.value[0], Capital);
        ASSERT_FALSE(warm.journal.empty());
        EXPECT_EQ(warm.journal.front().status, OrderStatus::Filled);
        EXPECT_EQ(warm.journal.front().execution_date, m.dates[31]);
        expectConservation(m, warm, 30);
    }

    // ---- Orders not filled (ADR-022, point 6) ----

    // The book lists the assets whose last order was not filled in full, from
    // the close of its execution until another order replaces it.
    TEST(Engine, TheBookListsTheOrdersItDropped)
    {
        // Asset 0 has no quote on day 2, asset 1 no cost estimate on day 4.
        SyntheticMarket m;
        m.days = 9;
        m.assets = 2;
        for (Index t = 0; t < m.days; ++t)
        {
            m.dates.push_back(static_cast<Date>(10959 + t));
            m.close.insert(m.close.end(), {t == 2 ? NaN : 10.0, 20.0});
        }
        const std::vector<Real> spreads = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, NaN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const SpreadCost cost({spreads.data(), m.days, m.assets}, "declared");
        using Assets = std::vector<Index>;

        // Asset 0 is dropped on day 2 and bought on day 5; asset 1 is bought
        // on day 2, and its second order dropped on day 4.
        const std::vector<Real> targets = {NaN, NaN, 0.2, 0.2, NaN, NaN, NaN, 0.4, 0.2, NaN};
        {
            Scheduled scheduled(targets, m.assets);
            Observed strategy(scheduled);
            const BacktestResult r = run_backtest(m.data(), strategy, config(ExecutionTiming::NextClose, &cost));
            EXPECT_EQ(strategy.seen, (std::vector<Assets>{{}, {}, {0}, {0}, {0, 1}, {1}, {1}, {1}, {1}}));
            EXPECT_EQ(r.journal[0].status, OrderStatus::RejectedNoQuote);
            EXPECT_EQ(r.journal[2].status, OrderStatus::RejectedNoCostEstimate);
        }
        // One more day of lag: nothing is listed while an order waits for the
        // asset, on the last days of the data as before.
        {
            const std::vector<Real> once = {0.2, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN};
            const std::vector<Real> again = {0.2, NaN, NaN, NaN, 0.2, NaN};
            BacktestConfig c = config(ExecutionTiming::NextClose, &cost);
            c.extra_lag_days = 1;
            Scheduled one(once, m.assets);
            Observed dropped(one);
            (void)run_backtest(m.data(), dropped, c);
            EXPECT_EQ(dropped.seen, (std::vector<Assets>{{}, {}, {0}, {0}, {0}, {0}, {0}, {0}, {0}}));
            Scheduled two(again, m.assets);
            Observed sent(two);
            (void)run_backtest(m.data(), sent, c);
            // Listed at the close of day 2, where the new order is decided:
            // it waits on day 3 and executes on day 4.
            EXPECT_EQ(sent.seen, (std::vector<Assets>{{}, {}, {0}, {}, {}, {}, {}, {}, {}}));
            // The same readings on data that end while it waits.
            SyntheticMarket cut = m;
            cut.days = 4;
            cut.dates.resize(4);
            cut.close.resize(4 * m.assets);
            const SpreadCost cutCost({spreads.data(), cut.days, cut.assets}, "declared");
            c.costs = &cutCost;
            Scheduled same(again, m.assets);
            Observed early(same);
            (void)run_backtest(cut.data(), early, c);
            EXPECT_EQ(early.seen, (std::vector<Assets>{{}, {}, {0}, {}}));
        }
        // A new order that finds its target already held leaves nothing to
        // send again.
        {
            const std::vector<Real> given_up = {NaN, NaN, 0.2, NaN, NaN, NaN, 0.0, NaN};
            Scheduled scheduled(given_up, m.assets);
            Observed strategy(scheduled);
            const BacktestResult r = run_backtest(m.data(), strategy, config());
            EXPECT_EQ(r.journal.size(), 1u);
            EXPECT_EQ(strategy.seen, (std::vector<Assets>{{}, {}, {0}, {0}, {}, {}, {}, {}, {}}));
        }
        // A target already held asks for nothing, even without a quote.
        {
            const std::vector<Real> zero = {NaN, NaN, 0.0, NaN};
            Scheduled scheduled(zero, m.assets);
            Observed strategy(scheduled);
            const BacktestResult r = run_backtest(m.data(), strategy, config());
            EXPECT_TRUE(r.journal.empty());
            EXPECT_EQ(strategy.seen, std::vector<Assets>(m.days));
        }
        // The same for orders in shares and for targets sized at the decision
        // close.
        {
            Once shares(1, DecisionKind::Orders, {100.0, 0.0});
            Observed orders(shares);
            (void)run_backtest(m.data(), orders, config());
            EXPECT_EQ(orders.seen[3], Assets{0});
            BacktestConfig c = config();
            c.sizing = Sizing::AtDecisionClose;
            Once weights(1, DecisionKind::TargetWeights, {0.2, 0.2});
            Observed sized(weights);
            (void)run_backtest(m.data(), sized, c);
            EXPECT_EQ(sized.seen[3], Assets{0});
        }
    }

    // Cut for want of cash, it is listed; cut because it cannot be borrowed,
    // or rounded to whole shares, it is not.
    TEST(Engine, TheBookDoesNotListWhatNoLaterDayWouldFill)
    {
        using Assets = std::vector<Index>;
        SyntheticMarket m;
        m.days = 5;
        m.assets = 2;
        for (Index t = 0; t < m.days; ++t)
        {
            m.dates.push_back(static_cast<Date>(10959 + t));
            m.close.insert(m.close.end(), {10.0, 3.0 * Capital});
        }
        {
            Once strategy(0, DecisionKind::Orders, {Capital / 5.0, 0.0});
            Observed observed(strategy);
            const BacktestResult r = run_backtest(m.data(), observed, config());
            ASSERT_EQ(r.journal.size(), 1u);
            EXPECT_EQ(r.journal[0].status, OrderStatus::PartiallyFilled);
            EXPECT_EQ(observed.seen[1], Assets{0});
            EXPECT_EQ(observed.seen[4], Assets{0});
        }
        {
            BacktestConfig c = config();
            c.whole_shares = true;
            Once strategy(0, DecisionKind::TargetWeights, {NaN, 0.5});
            Observed observed(strategy);
            const BacktestResult r = run_backtest(m.data(), observed, c);
            ASSERT_EQ(r.journal.size(), 1u);
            EXPECT_EQ(r.journal[0].quantity, 0.0);
            EXPECT_EQ(observed.seen, std::vector<Assets>(m.days));
        }
        {
            const std::vector<Real> fees(m.days * m.assets, NaN);
            MarketData data = m.data();
            data.borrow_fee = {fees.data(), m.days, m.assets};
            BacktestConfig c = config();
            c.allow_short = true;
            Once strategy(0, DecisionKind::TargetWeights, {-0.5, NaN});
            Observed observed(strategy);
            const BacktestResult r = run_backtest(data, observed, c);
            ASSERT_EQ(r.journal.size(), 1u);
            EXPECT_EQ(r.journal[0].status, OrderStatus::RejectedNoBorrow);
            EXPECT_EQ(observed.seen, std::vector<Assets>(m.days));
        }
    }

    // ---- Cash ----

    TEST(Engine, ARejectedSaleDoesNotTurnIntoBorrowing)
    {
        SyntheticMarket m;
        m.days = 5;
        m.assets = 2;
        m.dates = {10959, 10960, 10961, 10962, 10963};
        m.close = {10.0, 20.0,
                   10.0, 20.0,
                   10.0, 20.0,
                   NaN, 20.0,
                   10.0, 20.0};
        // Fully in asset 0, then asked to switch to asset 1 on the day asset
        // 0 has no quote.
        const std::vector<Real> targets = {1.0, 0.0,
                                           NaN, NaN,
                                           0.0, 1.0};
        {
            Scheduled strategy(targets, m.assets);
            const BacktestResult r = run_backtest(m.data(), strategy, config());
            EXPECT_GE(r.cash[3], -1e-6);
            EXPECT_NEAR(r.shares[m.at(3, 1)], 0.0, 1e-6);
            EXPECT_DOUBLE_EQ(r.shares[m.at(3, 0)], Capital / 10.0);
            bool sawRejection = false;
            bool sawPartial = false;
            for (const OrderRecord &order : r.journal)
            {
                sawRejection |= order.status == OrderStatus::RejectedNoQuote && order.asset == 0;
                sawPartial |= order.status == OrderStatus::PartiallyFilled && order.asset == 1;
            }
            EXPECT_TRUE(sawRejection);
            EXPECT_TRUE(sawPartial);
        }
        {
            Scheduled strategy(targets, m.assets);
            BacktestConfig c = config();
            c.allow_borrowing = true;
            const BacktestResult r = run_backtest(m.data(), strategy, c);
            EXPECT_NEAR(r.cash[3], -Capital, 1e-6);
            EXPECT_NEAR(r.shares[m.at(3, 1)], Capital / 20.0, 1e-9);
        }
    }

    TEST(Engine, ANegativeBalancePaysTheDebitRate)
    {
        SyntheticMarket m = testing::makeMarket(20, 1, 8);
        std::vector<Real> debit(m.days, 0.001);
        MarketData data = m.data();
        data.debit_rate = debit;
        BacktestConfig c = config();
        c.allow_borrowing = true;
        testing::BuyAndHold strategy({2.0});
        const BacktestResult r = run_backtest(data, strategy, c);
        EXPECT_NEAR(r.cash[1], -Capital * (1.0 + m.cashRate[1]), 1e-6);
        EXPECT_NEAR(r.interest[2], 0.001 * r.cash[1], 1e-9);
        EXPECT_LT(r.interest[2], 0.0);
        expectConservation(m, r);
    }

    // ---- Short positions ----

    // A short position: the proceeds go to cash, a rise of the price is a
    // loss, the dividend detached is paid, and the shares borrowed cost the
    // borrow rate. Conservation holds with the fee as one more term.
    TEST(Engine, AShortPositionPaysDividendsAndTheBorrowFee)
    {
        SyntheticMarket m;
        m.days = 5;
        m.assets = 1;
        m.dates = {10959, 10960, 10961, 10962, 10963};
        m.close = {100.0, 100.0, 110.0, 108.0, 108.0};
        m.dividends = {{0, 10962, 2.0}};
        const std::vector<Real> borrow = {0.0, 0.0, 0.001, 0.001, 0.001};
        MarketData data = m.data();
        data.borrow_rate = borrow;
        BacktestConfig c = config();
        c.allow_short = true;

        // 50 shares sold at the close of day 1, at 100.
        Once sell(0, DecisionKind::Orders, {-50.0});
        const BacktestResult r = run_backtest(data, sell, c);
        EXPECT_DOUBLE_EQ(r.shares[1], -50.0);
        EXPECT_DOUBLE_EQ(r.cash[1], Capital + 5000.0);
        EXPECT_DOUBLE_EQ(r.value[1], Capital);
        // Day 2: the price rises by 10, the fee is 0.1 % of the 5000 borrowed.
        EXPECT_DOUBLE_EQ(r.position_pnl[2], -500.0);
        EXPECT_DOUBLE_EQ(r.borrow_cost[2], 5.0);
        EXPECT_DOUBLE_EQ(r.value[2], Capital - 505.0);
        // Day 3: a dividend of 2 per share is owed on the 50 shares; the fee
        // is on the 5500 borrowed at the previous close.
        EXPECT_DOUBLE_EQ(r.dividends[3], -100.0);
        EXPECT_DOUBLE_EQ(r.borrow_cost[3], 5.5);
        EXPECT_DOUBLE_EQ(r.position_pnl[3], 100.0);
        expectConservation(m, r);
        EXPECT_NE(r.conventions.cash.find("borrow rate"), std::string::npos);

        // Target weights: 50 % short, the rest in cash.
        Once shortHalf(0, DecisionKind::TargetWeights, {-0.5});
        const BacktestResult weighted = run_backtest(data, shortHalf, c);
        EXPECT_DOUBLE_EQ(weighted.shares[1], -0.5 * Capital / 100.0);
        EXPECT_DOUBLE_EQ(weighted.cash[1], 1.5 * Capital);

        // Covering: a target of zero buys back exactly what was sold.
        const std::vector<Real> targets = {-0.5, std::numeric_limits<Real>::quiet_NaN(), 0.0};
        Scheduled cover(targets, 1);
        const BacktestResult covered = run_backtest(data, cover, c);
        EXPECT_EQ(covered.shares[3], 0.0);
        EXPECT_EQ(covered.borrow_cost[4], 0.0);
        expectConservation(m, covered);
    }

    // A long-short strategy on a full market, with events and costs.
    TEST(Engine, ConservationWithShortPositions)
    {
        SyntheticMarket m = eventfulMarket();
        const std::vector<Real> borrow(m.days, 0.02 / 252.0);
        MarketData data = m.data();
        data.borrow_rate = borrow;
        const ProportionalCost cost(0.0005);
        BacktestConfig c = config(ExecutionTiming::NextOpen, &cost);
        c.allow_short = true;
        // Long the first half of the assets, short the second, rebalanced.
        std::vector<Real> weights(m.assets);
        for (Index i = 0; i < m.assets; ++i)
        {
            weights[i] = i < m.assets / 2 ? 0.5 : -0.2;
        }
        testing::ConstantWeights strategy(weights, 10);
        const BacktestResult r = run_backtest(data, strategy, c);
        expectConservation(m, r);
        Real fees = 0.0;
        Real owed = 0.0;
        for (Index k = 0; k < r.value.size(); ++k)
        {
            fees += r.borrow_cost[k];
            owed += std::min(r.dividends[k], 0.0);
        }
        EXPECT_GT(fees, 0.0);
        EXPECT_LT(r.shares[m.at(m.days - 1, m.assets - 1)], 0.0);
        EXPECT_GT(r.shares[m.at(m.days - 1, 0)], 0.0);
    }

    // ---- Borrow fees by asset (B16, section 5) ----

    // Each short pays the fee of its own asset, on the value borrowed at the
    // previous close; a table whose columns all hold one rate charges what
    // that rate charges.
    TEST(Engine, ABorrowFeeByAssetChargesEachAssetItsOwnRate)
    {
        SyntheticMarket m;
        m.days = 4;
        m.assets = 2;
        m.dates = {10959, 10960, 10961, 10962};
        m.close = {100.0, 50.0, 100.0, 50.0, 100.0, 50.0, 100.0, 50.0};
        const std::vector<Real> fee = {0.0, 0.0, 0.0, 0.0, 0.001, 0.01, 0.001, 0.01};
        MarketData data = m.data();
        data.borrow_fee = MatrixView(fee.data(), 4, 2);
        BacktestConfig c = config();
        c.allow_short = true;
        Once sell(0, DecisionKind::Orders, {-10.0, -10.0});
        const BacktestResult r = run_backtest(data, sell, c);
        // 1000 borrowed at 0.1 %, 500 at 1 %.
        EXPECT_DOUBLE_EQ(r.borrow_cost[2], 1.0 + 5.0);
        expectConservation(m, r);
        EXPECT_NE(r.conventions.cash.find("borrow fee of each asset"), std::string::npos);

        const std::vector<Real> same(8, 0.002);
        const std::vector<Real> rate(4, 0.002);
        MarketData table = m.data();
        table.borrow_fee = MatrixView(same.data(), 4, 2);
        MarketData series = m.data();
        series.borrow_rate = rate;
        Once a(0, DecisionKind::Orders, {-10.0, -10.0});
        Once b(0, DecisionKind::Orders, {-10.0, -10.0});
        const BacktestResult byTable = run_backtest(table, a, c);
        const BacktestResult bySeries = run_backtest(series, b, c);
        for (Index k = 0; k < m.days; ++k)
        {
            EXPECT_NEAR(byTable.borrow_cost[k], bySeries.borrow_cost[k], 1e-12);
        }

        // One or the other, and never an infinite fee.
        MarketData both = table;
        both.borrow_rate = rate;
        Once x(0, DecisionKind::Orders, {-10.0, -10.0});
        EXPECT_THROW(run_backtest(both, x, c), Error);
        std::vector<Real> infinite = same;
        infinite[3] = std::numeric_limits<Real>::infinity();
        MarketData bad = m.data();
        bad.borrow_fee = MatrixView(infinite.data(), 4, 2);
        EXPECT_THROW(run_backtest(bad, x, c), Error);
    }

    // A missing fee: the asset cannot be borrowed that day. A short held is
    // recalled before any order, and pays no fee for the period; a sale that
    // would borrow is cut to what borrows nothing.
    TEST(Engine, AnAssetThatCannotBeBorrowedIsRecalledAndNotSoldShort)
    {
        SyntheticMarket m;
        m.days = 6;
        m.assets = 1;
        m.dates = {10959, 10960, 10961, 10962, 10963, 10966};
        m.close = {100.0, 100.0, 104.0, 102.0, 101.0, 100.0};
        const std::vector<Real> fee = {0.001, 0.001, NaN, 0.001, NaN, 0.001};
        MarketData data = m.data();
        data.borrow_fee = MatrixView(fee.data(), 6, 1);
        BacktestConfig c = config();
        c.allow_short = true;

        // Sold short at the close of day 1, recalled at the close of day 2.
        Once sell(0, DecisionKind::Orders, {-50.0});
        const BacktestResult r = run_backtest(data, sell, c);
        EXPECT_EQ(r.shares[1], -50.0);
        EXPECT_EQ(r.shares[2], 0.0);
        EXPECT_EQ(r.borrow_cost[2], 0.0);
        ASSERT_EQ(r.journal.size(), 2u);
        EXPECT_EQ(r.journal[1].status, OrderStatus::Recalled);
        EXPECT_EQ(r.journal[1].quantity, 50.0);
        EXPECT_EQ(r.journal[1].price, 104.0);
        EXPECT_EQ(r.journal[1].execution_date, m.dates[2]);
        expectConservation(m, r);

        // A short sale on that day is rejected; it goes through the next.
        Once late(1, DecisionKind::Orders, {-50.0});
        const BacktestResult rejected = run_backtest(data, late, c);
        EXPECT_EQ(rejected.shares[2], 0.0);
        ASSERT_EQ(rejected.journal.size(), 1u);
        EXPECT_EQ(rejected.journal[0].status, OrderStatus::RejectedNoBorrow);
        EXPECT_EQ(rejected.journal[0].requested, -50.0);
        EXPECT_EQ(rejected.journal[0].quantity, 0.0);
        Once next(2, DecisionKind::Orders, {-50.0});
        EXPECT_EQ(run_backtest(data, next, c).shares[3], -50.0);

        // From long to short on a day without a fee: the long is sold, the
        // short part is not.
        const std::vector<Real> targets = {0.3, NaN, NaN, -0.3};
        Scheduled flip(targets, 1);
        const BacktestResult flipped = run_backtest(data, flip, c);
        EXPECT_GT(flipped.shares[3], 0.0);
        EXPECT_EQ(flipped.shares[4], 0.0);
        EXPECT_EQ(flipped.journal.back().status, OrderStatus::RejectedNoBorrow);
        EXPECT_EQ(flipped.journal.back().quantity, -flipped.shares[3]);
        expectConservation(m, flipped);
    }

    // A long-short strategy on a full market whose fees differ by asset and
    // sometimes miss: the book stays balanced.
    TEST(Engine, ConservationWithBorrowFeesByAsset)
    {
        SyntheticMarket m = eventfulMarket();
        std::vector<Real> fee(m.days * m.assets);
        for (Index t = 0; t < m.days; ++t)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                fee[m.at(t, i)] = (t / 7 + i) % 5 == 0 ? NaN : (0.005 + 0.05 * static_cast<Real>(i)) / 252.0;
            }
        }
        MarketData data = m.data();
        data.borrow_fee = MatrixView(fee.data(), m.days, m.assets);
        const ProportionalCost cost(0.0005);
        BacktestConfig c = config(ExecutionTiming::NextOpen, &cost);
        c.allow_short = true;
        std::vector<Real> weights(m.assets);
        for (Index i = 0; i < m.assets; ++i)
        {
            weights[i] = i < m.assets / 2 ? 0.5 : -0.2;
        }
        testing::ConstantWeights strategy(weights, 10);
        const BacktestResult r = run_backtest(data, strategy, c);
        expectConservation(m, r);
        Index recalled = 0;
        Index rejected = 0;
        for (const OrderRecord &order : r.journal)
        {
            recalled += order.status == OrderStatus::Recalled ? 1 : 0;
            rejected += order.status == OrderStatus::RejectedNoBorrow ? 1 : 0;
        }
        EXPECT_GT(recalled, 0u);
        EXPECT_GT(rejected, 0u);
        for (Index k = 0; k < r.value.size(); ++k)
        {
            for (Index i = 0; i < m.assets; ++i)
            {
                // Never short on a day its shares cannot be borrowed.
                if (is_missing(fee[m.at(k, i)]))
                {
                    ASSERT_GE(r.shares[k * m.assets + i], 0.0) << "asset " << i << " on day " << k;
                }
            }
        }
    }

    // ---- Whole shares ----

    TEST(Engine, WholeSharesRoundOrdersTowardsZero)
    {
        const SyntheticMarket m = testing::makeMarket(120, 5, 12, {.dividends = false, .annualRate = 0.0});
        const ProportionalCost cost(0.001);
        BacktestConfig c = config(ExecutionTiming::NextClose, &cost);
        c.whole_shares = true;
        testing::ConstantWeights strategy(equalWeights(m.assets), 20);
        const BacktestResult r = run_backtest(m.data(), strategy, c);
        ASSERT_FALSE(r.journal.empty());
        for (const OrderRecord &order : r.journal)
        {
            EXPECT_EQ(order.quantity, std::trunc(order.quantity));
            EXPECT_LE(std::abs(order.quantity), std::abs(order.requested));
        }
        for (Index k = 0; k < r.value.size(); ++k)
        {
            ASSERT_GE(r.cash[k], 0.0);
            for (Index i = 0; i < m.assets; ++i)
            {
                ASSERT_EQ(r.shares[k * m.assets + i], std::trunc(r.shares[k * m.assets + i]));
            }
        }
        expectConservation(m, r);
        // What rounding does not spend stays in cash: less than one share of
        // each asset, plus the cost reserve.
        Real oneOfEach = 0.0;
        for (Index i = 0; i < m.assets; ++i)
        {
            oneOfEach += m.close[m.at(1, i)];
        }
        EXPECT_LT(r.cash[1], oneOfEach + 0.002 * Capital);
        EXPECT_NE(r.conventions.execution.find("whole shares"), std::string::npos);
    }

    // ---- What the engine refuses ----

    TEST(Engine, RefusesShortsUniverseBreachesAndBadData)
    {
        SyntheticMarket m = testing::makeMarket(30, 2, 8);
        {
            testing::BuyAndHold strategy({-0.5, 0.5});
            EXPECT_THROW(run_backtest(m.data(), strategy, config()), Error);
        }
        {
            Once strategy(0, DecisionKind::Orders, {-1.0, 0.0});
            EXPECT_THROW(run_backtest(m.data(), strategy, config()), Error);
        }
        {
            SyntheticMarket restricted = m;
            restricted.universe.assign(m.days * m.assets, 1);
            restricted.universe[restricted.at(0, 1)] = 0;
            testing::BuyAndHold outside({0.5, 0.5});
            EXPECT_THROW(run_backtest(restricted.data(), outside, config()), Error);
            testing::BuyAndHold inside({0.5, 0.0});
            EXPECT_NO_THROW(run_backtest(restricted.data(), inside, config()));
        }
        {
            SyntheticMarket bad = m;
            bad.close[bad.at(3, 0)] = -1.0;
            testing::Idle strategy;
            try
            {
                run_backtest(bad.data(), strategy, config());
                FAIL() << "negative price accepted";
            }
            catch (const Error &error)
            {
                EXPECT_NE(std::string(error.what()).find("a price is zero, negative or infinite"), std::string::npos);
            }
        }
        {
            testing::Idle strategy;
            BacktestConfig c = config();
            c.initial_capital = 0.0;
            EXPECT_THROW(run_backtest(m.data(), strategy, c), Error);
            c = config();
            c.start_index = m.days;
            EXPECT_THROW(run_backtest(m.data(), strategy, c), Error);
            SyntheticMarket noOpen = m;
            noOpen.open.clear();
            EXPECT_THROW(run_backtest(noOpen.data(), strategy, config(ExecutionTiming::NextOpen)), Error);
        }
    }

    // A run on data checked beforehand gives the same book.
    TEST(Engine, SkippingTheQualityControlsChangesNoFigure)
    {
        const SyntheticMarket m = eventfulMarket();
        testing::Momentum s1(20, 5);
        testing::Momentum s2(20, 5);
        BacktestConfig c = config(ExecutionTiming::NextOpen);
        const BacktestResult full = run_backtest(m.data(), s1, c);
        c.data_already_checked = true;
        const BacktestResult fast = run_backtest(m.data(), s2, c);
        EXPECT_EQ(fast.value, full.value);
        EXPECT_EQ(fast.shares, full.shares);

        // Misshapen data is still refused.
        MarketData data = m.data();
        data.close = {m.close.data(), m.days - 1, m.assets};
        testing::Idle idle;
        EXPECT_THROW(run_backtest(data, idle, c), Error);
    }

    // ---- Progress and cancellation ----

    TEST(Engine, ReportsProgressAndStopsWhenCancelled)
    {
        const SyntheticMarket m = testing::makeMarket(500, 2, 8);
        std::vector<double> seen;
        RunControl control;
        control.progress = [&](double fraction)
        { seen.push_back(fraction); };
        testing::Idle strategy;
        run_backtest(m.data(), strategy, config(), control);
        ASSERT_FALSE(seen.empty());
        EXPECT_TRUE(std::is_sorted(seen.begin(), seen.end()));
        EXPECT_DOUBLE_EQ(seen.back(), 1.0);
        EXPECT_LE(seen.size(), 102u);

        std::atomic<bool> cancel{false};
        control.cancel = &cancel;
        control.progress = [&](double fraction)
        { cancel = fraction >= 0.5; };
        EXPECT_THROW(run_backtest(m.data(), strategy, config(), control), Cancelled);
    }

} // namespace quantBacktest
