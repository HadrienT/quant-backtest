// A live desk calls `decide_at` after every close, with the data up to that
// close. These tests replay it day by day and compare it with one backtest:
// the sequence of live decisions must be the orders of the backtest, bit for
// bit, whatever the lag, the triggers, the holidays and the gaps (issue #90).

#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/rebalance_policy.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/engine/backtest.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        // The rows of a market for which `keep` is set. Events keep their
        // dates: one that falls on a dropped row is off the calendar.
        testing::SyntheticMarket rowsOf(const testing::SyntheticMarket &m, const std::vector<char> &keep)
        {
            testing::SyntheticMarket out = m;
            out.days = static_cast<Index>(std::count(keep.begin(), keep.end(), 1));
            const auto filter = [&](auto &table, Index width)
            {
                Index to = 0;
                for (Index t = 0; t < m.days && !table.empty(); ++t)
                {
                    for (Index i = 0; keep[t] && i < width; ++i)
                    {
                        table[to++] = table[t * width + i];
                    }
                }
                table.resize(to);
            };
            filter(out.dates, 1);
            filter(out.cashRate, 1);
            filter(out.universe, m.assets);
            for (std::vector<Real> *table : {&out.open, &out.high, &out.low, &out.close, &out.volume})
            {
                filter(*table, m.assets);
            }
            return out;
        }

        // What is known after the close of `day`: no later row. The events
        // dated after it stay, as in a live call: the engine must not use them.
        testing::SyntheticMarket upTo(const testing::SyntheticMarket &m, Index day)
        {
            std::vector<char> keep(m.days, 0);
            std::fill_n(keep.begin(), day + 1, 1);
            return rowsOf(m, keep);
        }

        bool sameBits(const std::vector<Real> &a, const std::vector<Real> &b)
        {
            return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), sizeof(Real) * a.size()) == 0);
        }

        bool sameOrder(const OrderRecord &a, const OrderRecord &b)
        {
            return a.decision_date == b.decision_date && a.execution_date == b.execution_date && a.asset == b.asset && a.status == b.status &&
                   sameBits({a.requested, a.quantity, a.price, a.cost}, {b.requested, b.quantity, b.price, b.cost});
        }

        // The allocation, with what it decided and saw on each day.
        class Recorder final : public Strategy
        {
          public:
            explicit Recorder(const AllocationConfig &config)
                : inner(config) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                ++days;
                inner.decide(market, book, decision);
                decided.push_back(decision.kind == DecisionKind::None ? std::optional<std::vector<Real>>() : decision.values);
                held.push_back(inner.held());
                pending.push_back(book.pending);
            }

            AllocationStrategy inner;
            Index days = 0;
            std::vector<std::optional<std::vector<Real>>> decided;
            std::vector<std::vector<Real>> held;
            std::vector<Index> pending;
        };

        // Sends the decisions it was given, and knows nothing else.
        class Sender final : public Strategy
        {
          public:
            Sender(std::vector<std::optional<std::vector<Real>>> decisions, Index first)
                : decisions_(std::move(decisions)), first_(first) {}

            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                const std::optional<std::vector<Real>> &d = decisions_[market.day() - first_];
                if (d)
                {
                    decision.kind = DecisionKind::TargetWeights;
                    decision.values = *d;
                }
            }

          private:
            std::vector<std::optional<std::vector<Real>>> decisions_;
            Index first_;
        };

        struct LiveCase
        {
            testing::SyntheticMarket market;
            AllocationConfig allocation;
            BacktestConfig backtest;
        };

        // A random market (holidays, gaps in the quotes, splits, dividends, a
        // delisting, universe changes), strategy, policy and execution.
        LiveCase randomCase(std::uint64_t seed, const CostModel &costs)
        {
            std::mt19937_64 rng(seed * 7919 + 17);
            const auto below = [&](Index n)
            { return static_cast<Index>(rng() % n); };
            LiveCase c;

            const Index rows = 95 + below(30);
            testing::SyntheticMarket m = testing::makeMarket(rows, 5 + below(3), seed + 1000);
            m.addSplit(0, 40 + below(rows - 45), below(2) == 0 ? 2.0 : 0.5);
            m.addSplit(3, 40 + below(rows - 45), 3.0);
            m.universe.assign(rows * m.assets, 1);
            if (below(2) == 0)
            {
                const Index from = 35 + below(rows - 50);
                for (Index t = from; t < std::min(rows, from + 5 + below(30)); ++t)
                {
                    m.universe[m.at(t, 1)] = 0;
                }
            }
            const auto unquote = [&](Index t, Index asset)
            {
                for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close, &m.volume})
                {
                    (*table)[m.at(t, asset)] = kNaN;
                }
            };
            for (Index gap = 0; gap < 5; ++gap)
            {
                const Index asset = below(2) == 0 ? 0 : 2;
                const Index from = 1 + below(rows - 5);
                for (Index t = from; t <= from + below(4); ++t)
                {
                    unquote(t, asset);
                }
            }
            if (below(3) == 0)
            {
                const Index out = 50 + below(rows - 55);
                m.delistings.push_back({4, m.dates[out], below(2) == 0 ? DelistingKind::Performance : DelistingKind::Merger});
                std::erase_if(m.dividends, [&](const Dividend &d)
                              { return d.asset == 4 && d.ex_date >= m.dates[out]; });
                for (Index t = out; t < rows; ++t)
                {
                    unquote(t, 4);
                }
            }
            // Holidays, one of them three days long: rows that do not exist.
            std::vector<char> keep(rows, 1);
            for (Index k = 0; k < 4; ++k)
            {
                keep[1 + below(rows - 2)] = 0;
            }
            const Index closed = 30 + below(rows - 40);
            std::fill_n(keep.begin() + static_cast<std::ptrdiff_t>(closed), 3, 0);
            c.market = rowsOf(m, keep);

            AllocationConfig &a = c.allocation;
            a.method = std::vector{AllocationMethod::EqualWeight, AllocationMethod::MinimumVariance, AllocationMethod::RiskParity}[below(3)];
            a.lookback = 15 + below(15);
            a.on_undefined = below(2) == 0 ? OnUndefined::Hold : OnUndefined::Cash;
            RebalancePolicy &p = a.rebalancing;
            p.calendar.rule = std::vector{CalendarRule::None, CalendarRule::EveryNDays, CalendarRule::EveryNDays, CalendarRule::FirstDayOfWeek,
                                          CalendarRule::FirstDayOfMonth}[below(5)];
            if (p.calendar.rule == CalendarRule::EveryNDays)
            {
                p.calendar.every = 2 + below(25);
                p.calendar.anchor = c.market.dates[below(40)];
            }
            // About one seed in ten has no trigger.
            // One without a calendar has the drift: it needs a trigger.
            const Index triggers = below(8) | (p.calendar.rule == CalendarRule::None ? 1 : 0);
            if ((triggers & 1) != 0)
            {
                const DriftAction action = std::vector{DriftAction::ToTarget, DriftAction::ToBandEdge, DriftAction::Reestimate}[below(3)];
                p.drift = below(2) == 0 ? DriftBand{0.005 + 0.001 * static_cast<Real>(below(10)), kNaN, action} : DriftBand{kNaN, 0.05, action};
            }
            if ((triggers & 2) != 0)
            {
                p.volatility_cap = VolatilityCap{0.25, 0.05, below(2) == 0 ? CapAction::Redistribute : CapAction::ToCash};
            }
            if ((triggers & 4) != 0)
            {
                p.volatility_target = VolatilityTarget{0.10, 0.05, 1.0};
            }
            if (p.has_triggers() && a.method != AllocationMethod::MinimumVariance && below(3) == 0)
            {
                p.risk_contribution_cap = RiskContributionCap{0.6, 0.05, CapAction::ToCash};
            }
            if (p.has_risk_rules())
            {
                p.volatility = below(2) == 0 ? VolatilityModel{VolatilityEstimator::Window, 12, 0.0} : VolatilityModel{VolatilityEstimator::Ewma, 14, 0.94};
            }
            p.cooldown = below(4);
            p.min_trade = below(2) == 0 ? 0.0 : 0.002;

            // Every lag with every timing over twelve seeds in a row.
            c.backtest.initial_capital = 1e6;
            c.backtest.extra_lag_days = seed % 4;
            c.backtest.timing = std::vector{ExecutionTiming::NextClose, ExecutionTiming::NextOpen, ExecutionTiming::SameClose}[(seed / 4) % 3];
            c.backtest.costs = &costs;
            c.backtest.sizing = below(2) == 0 ? Sizing::AtExecution : Sizing::AtDecisionClose;
            c.backtest.whole_shares = below(2) == 0;
            c.backtest.start_index = below(3) == 0 ? 10 + below(20) : 0;
            return c;
        }

        // Days, over the seeds, on which the lag held a trigger back: without
        // any, the property would hold for a strategy that never waits.
        struct Coverage
        {
            Index orders = 0;
            Index waitingWithTriggers = 0;
        };

        // A run can stop, for example when a trigger buys back an asset that
        // left the universe: the live call must then stop on that day, with
        // the same message. The days before it are left to compare.
        void cutWhereTheRunStops(LiveCase &c)
        {
            Recorder full(c.allocation);
            std::string message;
            try
            {
                run_backtest(c.market.data(), full, c.backtest);
                return;
            }
            catch (const Error &error)
            {
                message = error.what();
            }
            ASSERT_GT(full.days, 1u) << message;
            const Index day = c.backtest.start_index + full.days - 1;
            const testing::SyntheticMarket known = upTo(c.market, day);
            try
            {
                decide_at(known.data(), c.allocation, c.backtest);
                FAIL() << "the run stops, not the live decision: " << message;
            }
            catch (const Error &error)
            {
                EXPECT_EQ(error.what(), message);
            }
            c.market = upTo(c.market, day - 1);
        }

        void liveIsTheBacktest(LiveCase c, Coverage &coverage)
        {
            cutWhereTheRunStops(c);
            if (::testing::Test::HasFatalFailure())
            {
                return;
            }
            Recorder full(c.allocation);
            const MarketData data = c.market.data();
            const BacktestResult run = run_backtest(data, full, c.backtest);
            const Index first = c.backtest.start_index;

            std::vector<std::optional<std::vector<Real>>> live;
            for (Index day = first; day < c.market.days; ++day)
            {
                const testing::SyntheticMarket known = upTo(c.market, day);
                const DecisionAt d = decide_at(known.data(), c.allocation, c.backtest);
                const Index k = day - first;
                ASSERT_EQ(d.rebalances, full.decided[k].has_value()) << format_date(d.as_of) << ", " << full.pending[k] << " waiting";
                EXPECT_TRUE(sameBits(d.held, full.held[k])) << format_date(d.as_of);
                live.push_back(d.rebalances ? d.record->weights : std::optional<std::vector<Real>>());
                if (d.rebalances)
                {
                    ASSERT_TRUE(sameBits(*live.back(), *full.decided[k])) << format_date(d.as_of);
                    // Only the calendar decides while an order waits.
                    const RebalanceCause cause = d.record->reasons.front().cause;
                    EXPECT_TRUE(full.pending[k] == 0 || cause == RebalanceCause::Calendar) << cause_name(cause) << " on " << format_date(d.as_of);
                }
                EXPECT_EQ(d.run.decision_targets.empty(), !d.rebalances || c.backtest.sizing == Sizing::AtExecution) << format_date(d.as_of);
                coverage.waitingWithTriggers += c.allocation.rebalancing.has_triggers() && full.pending[k] > 0 ? 1 : 0;
            }

            // Sending the live decisions gives the orders and the book of the
            // backtest.
            Sender sender(std::move(live), first);
            const BacktestResult sent = run_backtest(data, sender, c.backtest);
            ASSERT_EQ(sent.journal.size(), run.journal.size());
            for (Index k = 0; k < run.journal.size(); ++k)
            {
                ASSERT_TRUE(sameOrder(sent.journal[k], run.journal[k])) << "order " << k << ", decided on " << format_date(run.journal[k].decision_date);
            }
            EXPECT_TRUE(sameBits(sent.shares, run.shares));
            EXPECT_TRUE(sameBits(sent.cash, run.cash));
            EXPECT_TRUE(sameBits(sent.value, run.value));
            coverage.orders += run.journal.size();
        }

    } // namespace

    // Random strategies, triggers, lags of 0 to 3 days, timings and markets
    // with holidays and gaps. QB_LIVE_SEEDS runs more seeds than the suite.
    TEST(LiveReplay, TheDecisionsDayByDayAreTheOrdersOfTheBacktest)
    {
        const char *asked = std::getenv("QB_LIVE_SEEDS");
        const std::uint64_t seeds = asked != nullptr ? std::stoull(asked) : 48;
        const ProportionalCost costs(0.0005);
        Coverage coverage;
        for (std::uint64_t seed = 0; seed < seeds; ++seed)
        {
            SCOPED_TRACE("seed " + std::to_string(seed));
            liveIsTheBacktest(randomCase(seed, costs), coverage);
            if (HasFatalFailure())
            {
                return;
            }
        }
        // At least one day held back and ten orders per seed on average.
        EXPECT_GE(coverage.waitingWithTriggers, seeds);
        EXPECT_GE(coverage.orders, 10 * seeds);
    }

    // What the strategy is told of the decisions that wait does not depend on
    // where the data end: an order due after the last day waits too.
    TEST(LiveReplay, ADecisionDueAfterTheDataStillWaits)
    {
        class Daily final : public Strategy
        {
          public:
            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                pending.push_back(book.pending);
                if (market.day() % 5 < 2)
                {
                    decision.kind = DecisionKind::TargetWeights;
                    decision.values.assign(market.assets(), 0.1);
                }
            }
            std::vector<Index> pending;
        };
        const testing::SyntheticMarket m = testing::makeMarket(30, 3, 5);
        for (Index lag = 0; lag <= 3; ++lag)
        {
            BacktestConfig config;
            config.initial_capital = 1e6;
            config.extra_lag_days = lag;
            for (Index day = 0; day < m.days; ++day)
            {
                Daily strategy;
                run_backtest(upTo(m, day).data(), strategy, config);
                // Decided on the `lag` days before today, and due after today.
                Index waiting = 0;
                for (Index s = day - std::min(day, lag); s < day; ++s)
                {
                    waiting += s % 5 < 2 ? 1 : 0;
                }
                ASSERT_EQ(strategy.pending.back(), waiting) << "lag " << lag << ", day " << day;
            }
        }
    }

} // namespace quantBacktest
