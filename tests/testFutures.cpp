// Futures in the accounting engine and strategies over futures products
// (B10, ADR-019). Property tests: conservation, replication of a financed
// stock position by tailed futures, margins, expiry, roll, no future.

#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/futures_roots.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr Real kMultiplier = 50.0;

        // A spot index (column 0, an equity without dividends) and quarterly
        // futures on it priced at cost of carry, F[t] = S[t] D[t] with D[t]
        // the growth of cash from t to the expiry: the basis is exactly the
        // financing, which makes the replication exact.
        struct FuturesMarket
        {
            testing::SyntheticMarket spot;
            Index days = 0;
            Index assets = 0;
            std::vector<Real> close;
            std::vector<Real> open;
            std::vector<Real> cashRate;
            std::vector<Index> expiryRow;
            std::vector<InstrumentSpec> specs;
            std::vector<Real> initialTable;
            std::vector<Real> maintenanceTable;

            Real growth(Index from, Index to) const
            {
                Real g = 1.0;
                for (Index k = from + 1; k <= to; ++k)
                {
                    g *= 1.0 + cashRate[k];
                }
                return g;
            }

            Real spotAt(Index t) const { return spot.close[spot.at(t, 0)]; }
            Index at(Index t, Index i) const { return t * assets + i; }

            MarketData data() const
            {
                MarketData m;
                m.dates = std::span<const Date>(spot.dates).first(days);
                m.assets = assets;
                m.close = {close.data(), days, assets};
                m.open = {open.data(), days, assets};
                m.cash_rate = std::span<const Real>(cashRate).first(days);
                m.instruments = specs;
                if (!initialTable.empty())
                {
                    m.initial_margin = {initialTable.data(), days, assets};
                }
                if (!maintenanceTable.empty())
                {
                    m.maintenance_margin = {maintenanceTable.data(), days, assets};
                }
                return m;
            }

            // The first `rows` days.
            FuturesMarket through(Index rows) const
            {
                FuturesMarket cut = *this;
                cut.days = rows;
                cut.close.resize(rows * assets);
                cut.open.resize(rows * assets);
                cut.cashRate.resize(rows);
                if (!cut.initialTable.empty())
                {
                    cut.initialTable.resize(rows * assets);
                }
                if (!cut.maintenanceTable.empty())
                {
                    cut.maintenanceTable.resize(rows * assets);
                }
                return cut;
            }
        };

        // Contracts expiring on rows 60, 120, 180...: one per `every` rows.
        FuturesMarket makeFutures(Index days, Index contracts, std::uint64_t seed, Index every = 60, Real initial = 0.08, Real maintenance = 0.06)
        {
            FuturesMarket f;
            testing::MarketOptions options;
            options.dividends = false;
            options.annualRate = 0.04;
            // Longer than the data, so that every expiry has a date.
            f.spot = testing::makeMarket(std::max(days, contracts * every + 1), 1, seed, options);
            f.days = days;
            f.assets = 1 + contracts;
            f.cashRate = f.spot.cashRate;
            f.close.assign(days * f.assets, kNaN);
            f.open.assign(days * f.assets, kNaN);
            f.specs.resize(f.assets);
            for (Index c = 0; c < contracts; ++c)
            {
                const Index row = (c + 1) * every;
                f.expiryRow.push_back(row);
                InstrumentSpec &s = f.specs[1 + c];
                s.kind = InstrumentKind::Future;
                s.multiplier = kMultiplier;
                s.expiry = f.spot.dates[row];
                s.final_settlement = f.spotAt(row);
                s.initial_margin = initial;
                s.maintenance_margin = maintenance;
            }
            for (Index t = 0; t < days; ++t)
            {
                f.close[f.at(t, 0)] = f.spotAt(t);
                f.open[f.at(t, 0)] = f.spot.open[f.spot.at(t, 0)];
                for (Index c = 0; c < contracts; ++c)
                {
                    if (t < f.expiryRow[c])
                    {
                        const Real carry = f.growth(t, f.expiryRow[c]);
                        f.close[f.at(t, 1 + c)] = f.spotAt(t) * carry;
                        f.open[f.at(t, 1 + c)] = f.spot.open[f.spot.at(t, 0)] * carry;
                    }
                }
            }
            return f;
        }

        BacktestConfig config(Real capital = 1e6)
        {
            BacktestConfig c;
            c.initial_capital = capital;
            return c;
        }

        // Calls a function each day to fill the decision.
        template <typename F>
        class Scripted final : public Strategy
        {
          public:
            explicit Scripted(F f)
                : f_(std::move(f)) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override { f_(market, book, decision); }

          private:
            F f_;
        };

        template <typename F>
        Scripted<F> scripted(F f)
        {
            return Scripted<F>(std::move(f));
        }

        Index count(const BacktestResult &r, OrderStatus status)
        {
            return static_cast<Index>(std::count_if(r.journal.begin(), r.journal.end(), [&](const OrderRecord &o)
                                                    { return o.status == status; }));
        }

    } // namespace

    // ---- The accounting engine ----

    // A futures position counts nothing in the value: its daily change of
    // quantity x multiplier x settlement is paid into cash, and the
    // conservation of the value holds every day.
    TEST(Futures, VariationMarginIsPaidInCashEveryDay)
    {
        const FuturesMarket f = makeFutures(100, 2, 70);
        const ProportionalCost cost(0.0001);
        BacktestConfig c = config();
        c.costs = &cost;
        auto strategy = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 5)
                {
                    d.kind = DecisionKind::Orders;
                    d.values[1] = 3.0;
                }
            });
        const BacktestResult r = run_backtest(f.data(), strategy, c);
        for (Index t = 1; t < r.dates.size(); ++t)
        {
            const Real change = r.value[t] - r.value[t - 1];
            EXPECT_NEAR(change, r.position_pnl[t] + r.dividends[t] + r.interest[t] - r.costs[t] - r.borrow_cost[t], 1e-6);
            // Value is cash: nothing else is held.
            EXPECT_NEAR(r.value[t], r.cash[t], 1e-9);
            if (t > 7 && t < 59)
            {
                const Real move = f.close[f.at(t, 1)] - f.close[f.at(t - 1, 1)];
                EXPECT_NEAR(r.position_pnl[t], 3.0 * kMultiplier * move, 1e-6);
                EXPECT_NEAR(r.initial_margin[t], 3.0 * kMultiplier * f.close[f.at(t, 1)] * 0.08, 1e-6);
                EXPECT_EQ(r.shares[t * f.assets + 1], 3.0);
            }
        }
        // The purchase exchanged no cash but its cost.
        const OrderRecord &buy = r.journal.front();
        EXPECT_NEAR(r.cash[6] - r.cash[5], r.interest[6] + r.position_pnl[6] - buy.cost, 1e-6);
        EXPECT_NEAR(buy.cost, 0.0001 * 3.0 * kMultiplier * buy.price, 1e-9);
        EXPECT_NEAR(r.traded_notional[6], 3.0 * kMultiplier * buy.price, 1e-6);
        EXPECT_NE(r.conventions.futures.find("variation margin"), std::string::npos);
    }

    // Cornell and French (1983), Hull 11th edition section 3.4: a futures
    // position tailed by the growth of cash to the next day replicates the
    // financed underlying exactly when the rates are known and the basis is
    // the carry. Here both books are equal to rounding, every day.
    TEST(Futures, TailedFuturesReplicateTheFinancedUnderlying)
    {
        const FuturesMarket f = makeFutures(110, 1, 71, 100);
        const Index expiry = f.expiryRow[0];
        const FuturesMarket cut = f.through(expiry);
        const MarketData data = cut.data();
        const Real h = 3000.0;
        const ProportionalCost free(0.0);
        BacktestConfig c = config(1e6);
        c.timing = ExecutionTiming::SameClose;
        c.costs = &free;
        c.allow_borrowing = true;
        c.whole_contracts = false;

        auto stock = scripted(
            [&](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 0)
                {
                    d.kind = DecisionKind::Orders;
                    d.values[0] = h;
                }
            });
        // Held over (t, t+1]: h / (m D[t+1]), D[t+1] the growth of cash from
        // t+1 to the expiry (deterministic rates: known to the oracle).
        auto futures = scripted(
            [&](const MarketView &m, const BookView &book, Decision &d)
            {
                const Index t = m.day();
                if (t + 1 >= expiry)
                {
                    return;
                }
                d.kind = DecisionKind::Orders;
                d.values[1] = h / (kMultiplier * f.growth(t + 1, expiry)) - book.shares[1];
            });
        const BacktestResult a = run_backtest(data, stock, c);
        const BacktestResult b = run_backtest(data, futures, c);
        for (Index t = 0; t + 1 < expiry; ++t)
        {
            EXPECT_NEAR(a.value[t], b.value[t], 1e-6) << t;
        }
        EXPECT_GT(std::abs(a.value[expiry - 2] - 1e6), 1e3);
    }

    TEST(Futures, PositionsAreWholeContractsRoundedToTheNearest)
    {
        const FuturesMarket f = makeFutures(40, 1, 72);
        const Real notional = f.close[f.at(11, 1)] * kMultiplier;
        for (const Real wanted : {0.6, 0.4, 2.5001, -1.7})
        {
            auto strategy = scripted(
                [&](const MarketView &m, const BookView &book, Decision &d)
                {
                    if (m.day() == 10)
                    {
                        d.kind = DecisionKind::TargetWeights;
                        d.values[1] = wanted * notional / book.value;
                    }
                });
            const BacktestResult r = run_backtest(f.data(), strategy, config());
            // Sized at the price of the execution day, near the one above.
            EXPECT_EQ(r.shares[15 * f.assets + 1], std::round(wanted)) << wanted;
        }
    }

    TEST(Futures, APositionOpenAtExpiryIsSettledAtTheFinalPrice)
    {
        FuturesMarket f = makeFutures(100, 1, 73);
        const Index expiry = f.expiryRow[0];
        auto strategy = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 10)
                {
                    d.kind = DecisionKind::Orders;
                    d.values[1] = 2.0;
                }
            });
        const BacktestResult r = run_backtest(f.data(), strategy, config());
        ASSERT_EQ(count(r, OrderStatus::Expired), 1u);
        const OrderRecord &settled = r.journal.back();
        EXPECT_EQ(settled.execution_date, f.spot.dates[expiry]);
        EXPECT_EQ(settled.quantity, -2.0);
        EXPECT_EQ(settled.price, f.specs[1].final_settlement);
        EXPECT_EQ(r.shares[expiry * f.assets + 1], 0.0);
        EXPECT_NEAR(r.position_pnl[expiry], 2.0 * kMultiplier * (f.specs[1].final_settlement - f.close[f.at(expiry - 1, 1)]), 1e-6);

        // Unknown final settlement: the run stops, it is never guessed.
        f.specs[1].final_settlement = kNaN;
        auto again = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 10)
                {
                    d.kind = DecisionKind::Orders;
                    d.values[1] = 2.0;
                }
            });
        EXPECT_THROW(run_backtest(f.data(), again, config()), Error);

        // An order executed on the expiry day is refused.
        auto late = scripted(
            [&](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == expiry - 1)
                {
                    d.kind = DecisionKind::Orders;
                    d.values[1] = 1.0;
                }
            });
        const BacktestResult refused = run_backtest(f.data(), late, config());
        EXPECT_EQ(count(refused, OrderStatus::RejectedExpired), 1u);
    }

    // Without borrowing, a futures position opens only as far as the cash
    // left covers its initial margin.
    TEST(Futures, TheInitialMarginLimitsTheExposure)
    {
        const FuturesMarket f = makeFutures(60, 1, 74, 60, 0.10, 0.08);
        auto strategy = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 3)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[1] = 20.0; // twice what the margin allows
                }
            });
        const BacktestResult r = run_backtest(f.data(), strategy, config(1e6));
        const OrderRecord &buy = r.journal.front();
        EXPECT_EQ(buy.status, OrderStatus::ReducedForMargin);
        EXPECT_EQ(buy.quantity, std::trunc(buy.quantity));
        EXPECT_LE(r.initial_margin[4], r.cash[4] + 1e-6);
        // Within one contract of the limit.
        EXPECT_GT(r.initial_margin[4] + 0.10 * kMultiplier * buy.price, r.cash[4]);
        // Short futures are allowed without stock borrowing.
        auto shortSide = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 3)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[1] = -2.0;
                }
            });
        const BacktestResult s = run_backtest(f.data(), shortSide, config(1e6));
        EXPECT_LT(s.shares[10 * f.assets + 1], 0.0);
        EXPECT_EQ(s.borrow_cost[10], 0.0);
    }

    // What the margin cut is listed as not filled, until a new order.
    TEST(Futures, AnOrderCutForItsMarginIsListedAsNotFilled)
    {
        const FuturesMarket f = makeFutures(60, 1, 74, 60, 0.10, 0.08);
        std::vector<std::vector<Index>> unfilled;
        auto strategy = scripted(
            [&](const MarketView &m, const BookView &book, Decision &d)
            {
                unfilled.emplace_back(book.unfilled.begin(), book.unfilled.end());
                if (m.day() == 3 || m.day() == 6)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[1] = m.day() == 3 ? 20.0 : 2.0;
                }
            });
        const BacktestResult r = run_backtest(f.data(), strategy, config(1e6));
        ASSERT_EQ(r.journal.front().status, OrderStatus::ReducedForMargin);
        for (Index t = 0; t < 10; ++t)
        {
            EXPECT_EQ(unfilled[t], t >= 4 && t < 7 ? std::vector<Index>{1} : std::vector<Index>{}) << t;
        }
    }

    // Pairs are read on prices, not on rolled indices (ADR-022): refused at
    // the first decision, in a run and at one date.
    TEST(FuturesRoots, PairsAreRefused)
    {
        const FuturesMarket f = makeFutures(160, 3, 80);
        const FuturesBook book{{{"ES", {1, 2, 3}}}, 8};
        AllocationConfig allocation;
        allocation.method = AllocationMethod::PairsDistance;
        allocation.pairs = PairsConfig{{20, false}, 2, 1, 2.0, PairNormalization::Formation};
        allocation.rebalancing.calendar.rule = CalendarRule::FirstDayOfMonth;
        // The spot and its future are one pair of columns: without the
        // refusal, the run would trade them.
        BacktestConfig c = config();
        c.allow_short = true;
        const std::vector<Real> borrow(f.days, 0.0);
        MarketData data = f.data();
        data.borrow_rate = borrow;
        const auto message = [&](auto &&call)
        {
            try
            {
                call();
            }
            catch (const Error &error)
            {
                return std::string(error.what());
            }
            return std::string("nothing");
        };
        const std::string run = message([&]
                                        { (void)run_with_comparisons(data, allocation, c, {}, &book); });
        EXPECT_NE(run.find("does not run over futures products"), std::string::npos) << run;
        const std::string decision = message([&]
                                             { (void)decide_at(data, allocation, c, {}, &book); });
        EXPECT_NE(decision.find("does not run over futures products"), std::string::npos) << decision;
    }

    // Below the maintenance margin at a close, the futures are reduced at the
    // next execution, back to the initial margin.
    TEST(Futures, AMarginCallLiquidatesBackToTheInitialMargin)
    {
        FuturesMarket f = makeFutures(60, 1, 75, 60, 0.10, 0.08);
        // A flat spot, then a crash of 12 % on day 20.
        for (Index t = 0; t < f.days; ++t)
        {
            const Real spot = t < 20 ? 100.0 : 88.0;
            f.close[f.at(t, 0)] = f.open[f.at(t, 0)] = spot;
            f.close[f.at(t, 1)] = f.open[f.at(t, 1)] = spot * f.growth(t, f.expiryRow[0]);
        }
        auto strategy = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 3)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[1] = 6.0;
                }
            });
        const BacktestResult r = run_backtest(f.data(), strategy, config(1e6));
        ASSERT_EQ(r.margin_calls.size(), 1u);
        EXPECT_EQ(r.margin_calls.front(), f.spot.dates[20]);
        EXPECT_LT(r.value[20], r.maintenance_margin[20]);
        const auto cut = std::find_if(r.journal.begin(), r.journal.end(), [](const OrderRecord &o)
                                      { return o.status == OrderStatus::Liquidated; });
        ASSERT_NE(cut, r.journal.end());
        EXPECT_EQ(cut->decision_date, f.spot.dates[20]);
        EXPECT_EQ(cut->execution_date, f.spot.dates[21]);
        EXPECT_LT(cut->quantity, 0.0);
        EXPECT_EQ(cut->quantity, std::trunc(cut->quantity));
        EXPECT_LE(r.initial_margin[21], r.value[21] * 1.001);
        EXPECT_GE(r.value[21], r.maintenance_margin[21]);
    }

    TEST(Futures, MarginsFromATableAreUsedAndNeverFilledIn)
    {
        FuturesMarket f = makeFutures(60, 1, 76);
        f.specs[1].initial_margin = kNaN;
        f.specs[1].maintenance_margin = kNaN;
        f.initialTable.assign(f.days * f.assets, kNaN);
        f.maintenanceTable.assign(f.days * f.assets, kNaN);
        for (Index t = 0; t < f.days; ++t)
        {
            f.initialTable[f.at(t, 1)] = 12000.0;
            f.maintenanceTable[f.at(t, 1)] = 11000.0;
        }
        const auto buyTwo = []
        { return scripted(
              [](const MarketView &m, const BookView &, Decision &d)
              {
                  if (m.day() == 3)
                  {
                      d.kind = DecisionKind::Orders;
                      d.values[1] = 2.0;
                  }
              }); };
        auto strategy = buyTwo();
        const BacktestResult r = run_backtest(f.data(), strategy, config());
        EXPECT_EQ(r.initial_margin[10], 24000.0);
        EXPECT_EQ(r.maintenance_margin[10], 22000.0);

        // A hole in the table while the position is open stops the run.
        FuturesMarket hole = f;
        hole.initialTable[hole.at(30, 1)] = kNaN;
        auto again = buyTwo();
        EXPECT_THROW(run_backtest(hole.data(), again, config()), Error);

        // Two sources for one margin are refused.
        FuturesMarket both = f;
        both.specs[1].initial_margin = 0.1;
        auto third = buyTwo();
        EXPECT_THROW(run_backtest(both.data(), third, config()), Error);
    }

    TEST(Futures, InconsistentSpecsAreRefused)
    {
        const FuturesMarket good = makeFutures(40, 1, 77);
        auto nothing = scripted([](const MarketView &, const BookView &, Decision &) {});
        FuturesMarket f = good;
        f.specs[1].expiry.reset();
        EXPECT_THROW(run_backtest(f.data(), nothing, config()), Error);
        f = good;
        f.specs[1].multiplier = 0.0;
        EXPECT_THROW(run_backtest(f.data(), nothing, config()), Error);
        f = good;
        f.specs[1].maintenance_margin = 0.2;
        EXPECT_THROW(run_backtest(f.data(), nothing, config()), Error);
        f = good;
        f.specs[0].multiplier = 10.0;
        EXPECT_THROW(run_backtest(f.data(), nothing, config()), Error);
    }

    // ---- Products, roll and allocation ----

    TEST(FuturesRoots, ActiveContractAndChainedIndex)
    {
        const FuturesMarket f = makeFutures(200, 3, 78);
        const MarketData data = f.data();
        const FuturesBook book{{{"ES", {3, 1, 2}}}, 8};
        const RootMarket roots(data, book);
        ASSERT_EQ(roots.columns().size(), 2u);
        EXPECT_EQ(roots.columns()[0].asset, 0u);
        EXPECT_EQ(roots.columns()[1].root, "ES");
        for (Index t = 0; t < f.days; ++t)
        {
            Index expected = npos;
            for (Index c = 0; c < 3; ++c)
            {
                if (f.spot.dates[f.expiryRow[c]] - f.spot.dates[t] > 8)
                {
                    expected = 1 + c;
                    break;
                }
            }
            EXPECT_EQ(roots.active(0, t), expected) << t;
        }
        // The index return is the return of the contract active at the
        // previous close plus the cash rate: here, at cost of carry, the
        // return of the spot. The roll adds no jump.
        for (Index t = 1; t < 170; ++t)
        {
            const Real index = roots.data().close(t, 1) / roots.data().close(t - 1, 1) - 1.0;
            const Index c = roots.active(0, t - 1);
            const Real contract = f.close[f.at(t, c)] / f.close[f.at(t - 1, c)] - 1.0;
            EXPECT_NEAR(index, contract + f.cashRate[t], 1e-12);
        }
        // A row reads no later row.
        const FuturesMarket cut = f.through(120);
        const RootMarket early(cut.data(), book);
        for (Index t = 0; t < 120; ++t)
        {
            EXPECT_EQ(early.data().close(t, 1), roots.data().close(t, 1));
        }
        // Every future belongs to a product.
        EXPECT_THROW(RootMarket(data, FuturesBook{{{"ES", {1, 2}}}, 8}), Error);
    }

    // A table by column of the data, read by a strategy over products: an
    // equity reads its column, a product that of its active contract, and a
    // product without one nothing (issue #77).
    TEST(FuturesRoots, TablesOfTheDataAreReadThroughTheActiveContract)
    {
        const FuturesMarket f = makeFutures(260, 3, 78);
        const MarketData data = f.data();
        const RootMarket roots(data, FuturesBook{{{"ES", {1, 2, 3}}}, 8});
        std::vector<std::int64_t> table(f.days * f.assets);
        std::iota(table.begin(), table.end(), std::int64_t{0});
        bool without = false;
        for (Index t = 0; t < f.days; ++t)
        {
            const MarketView view(roots.data(), roots.events(), t);
            EXPECT_EQ(view.table_assets(), f.assets);
            const Index now = roots.active(0, t);
            without |= now == npos;
            const std::int64_t product = now == npos ? -1 : table[f.at(t, now)];
            EXPECT_EQ(view.table_row<std::int64_t>(table, t, -1), (std::vector<std::int64_t>{table[f.at(t, 0)], product})) << t;
            // One row for every date.
            const std::int64_t fixed = now == npos ? -1 : table[now];
            EXPECT_EQ(view.table_row<std::int64_t>(std::span<const std::int64_t>(table).first(f.assets), t, -1, false),
                      (std::vector<std::int64_t>{0, fixed}))
                << t;
        }
        EXPECT_TRUE(without);
        // Never a later row, nor one the table does not have.
        const MarketView view(roots.data(), roots.events(), 100);
        EXPECT_TRUE(view.shows_products());
        EXPECT_THROW(view.table_column(101, 0), Error);
        EXPECT_THROW(view.table_row<std::int64_t>(table, 101, -1), Error);
        EXPECT_THROW(view.table_row<std::int64_t>(std::span<const std::int64_t>(table).first(100 * f.assets), 100, -1), Error);
        // Without products, a column is its own.
        const EventIndex events(data);
        const MarketView plain(data, events, 100);
        EXPECT_FALSE(plain.shows_products());
        EXPECT_EQ(plain.table_assets(), f.assets);
        EXPECT_EQ(plain.table_column(100, 2), 2u);

        // The fee of the equity is its own, a short product borrows nothing.
        std::vector<Real> fees(f.days * f.assets, kNaN);
        fees[f.at(50, 0)] = 0.0;
        MarketData borrowed = data;
        borrowed.borrow_fee = {fees.data(), f.days, f.assets};
        const RootMarket lent(borrowed, FuturesBook{{{"ES", {1, 2, 3}}}, 8});
        const MarketView shown(lent.data(), lent.events(), 100);
        EXPECT_TRUE(shown.can_be_borrowed(50, 0));
        EXPECT_FALSE(shown.can_be_borrowed(51, 0));
        EXPECT_TRUE(shown.can_be_borrowed(51, 1));
    }

    // An allocation over the spot and the product: the exposure is always in
    // the active contract once the roll is executed, the roll trades both
    // legs, and no position reaches an expiry.
    TEST(FuturesRoots, TheAllocationHoldsTheActiveContractAndRolls)
    {
        const FuturesMarket f = makeFutures(300, 5, 79);
        const MarketData data = f.data();
        const FuturesBook book{{{"ES", {1, 2, 3, 4, 5}}}, 8};
        AllocationConfig allocation;
        allocation.method = AllocationMethod::EqualWeight;
        allocation.lookback = 20;
        allocation.rebalancing.calendar.rule = CalendarRule::FirstDayOfMonth;
        const ProportionalCost cost(0.0002);
        BacktestConfig c = config();
        c.costs = &cost;
        const ComparedRuns runs = run_with_comparisons(data, allocation, c, {}, &book);
        const RootMarket roots(data, book);
        const BacktestResult &r = runs.strategy;
        EXPECT_EQ(count(r, OrderStatus::Expired), 0u);
        EXPECT_EQ(count(r, OrderStatus::RejectedExpired), 0u);
        Index rolls = 0;
        for (Index t = 22; t < f.days; ++t)
        {
            const Index active = roots.active(0, t - 1);
            if (roots.active(0, t) == npos)
            {
                // The last contract is within its roll window: nothing to
                // roll to, it is held.
                break;
            }
            Real exposure = 0.0;
            for (Index k = 1; k < f.assets; ++k)
            {
                const Real held = r.shares[t * f.assets + k];
                exposure += held == 0.0 ? 0.0 : held * kMultiplier * f.close[f.at(t, k)];
                // The day after the switch, the old contract may still be
                // held: the roll is executed at that close.
                if (held != 0.0)
                {
                    EXPECT_TRUE(k == active || k == roots.active(0, t)) << t;
                }
            }
            if (active != roots.active(0, t))
            {
                ++rolls;
            }
            // About half the value in futures notional, the rest in the spot.
            if (exposure != 0.0)
            {
                EXPECT_NEAR(exposure / r.value[t], 0.5, 0.06) << t;
            }
        }
        EXPECT_GE(rolls, 3u);
        ASSERT_EQ(runs.columns.size(), 2u);
        ASSERT_EQ(runs.allocations.front().weights.size(), 2u);
        // The buy and hold of a product rolls too.
        EXPECT_EQ(count(*runs.buy_and_hold, OrderStatus::Expired), 0u);
        // A market with futures needs its book.
        EXPECT_THROW(run_with_comparisons(data, allocation, c), Error);
    }

    // The decision at one date over futures is the backtest on that day.
    TEST(FuturesRoots, DecideAtIsTheBacktestOnEveryDay)
    {
        const FuturesMarket f = makeFutures(160, 3, 80);
        const FuturesBook book{{{"ES", {1, 2, 3}}}, 8};
        AllocationConfig allocation;
        allocation.method = AllocationMethod::MinimumVariance;
        allocation.lookback = 30;
        allocation.rebalancing = every_n_days(10);
        allocation.rebalancing.drift = DriftBand{0.05, kNaN, DriftAction::ToTarget};
        const ComparedRuns full = run_with_comparisons(f.data(), allocation, config(), {}, &book);
        for (Index day = 31; day < f.days; day += 3)
        {
            const FuturesMarket cut = f.through(day + 1);
            const DecisionAt d = decide_at(cut.data(), allocation, config(), {}, &book);
            const auto found = std::find_if(full.allocations.begin(), full.allocations.end(),
                                            [&](const AllocationRecord &r)
                                            { return r.date == f.spot.dates[day]; });
            ASSERT_EQ(d.rebalances, found != full.allocations.end()) << day;
            if (d.rebalances)
            {
                EXPECT_EQ(std::memcmp(d.record->weights.data(), found->weights.data(), sizeof(Real) * 2), 0);
            }
            for (Index i = 0; i < f.assets; ++i)
            {
                EXPECT_EQ(d.run.shares[day * f.assets + i], full.strategy.shares[day * f.assets + i]);
            }
        }
    }

    // With days of extra lag too (issue #90). A roll waits like any order: the
    // live decision must not send it again before it is executed. A day
    // without a rebalancing but with targets is a roll.
    TEST(FuturesRoots, ALiveRollIsSentOnceWhateverTheLag)
    {
        const FuturesMarket f = makeFutures(160, 3, 80);
        const FuturesBook book{{{"ES", {1, 2, 3}}}, 8};
        for (const bool drift : {false, true})
        {
            AllocationConfig allocation;
            allocation.method = AllocationMethod::EqualWeight;
            allocation.lookback = 30;
            allocation.rebalancing = every_n_days(drift ? 25 : 90);
            if (drift)
            {
                allocation.rebalancing.drift = DriftBand{0.01, kNaN, DriftAction::ToTarget};
            }
            for (Index lag = 0; lag <= 3; ++lag)
            {
                SCOPED_TRACE("lag " + std::to_string(lag) + (drift ? ", drift" : ", calendar only"));
                BacktestConfig c = config();
                c.extra_lag_days = lag;
                c.sizing = Sizing::AtDecisionClose;
                c.whole_shares = true;
                const ComparedRuns full = run_with_comparisons(f.data(), allocation, c, {}, &book);
                Index rolls = 0;
                std::optional<Index> sent;
                for (Index day = 30; day + lag + 1 < f.days; ++day)
                {
                    const DecisionAt d = decide_at(f.through(day + 1).data(), allocation, c, {}, &book);
                    const Date today = f.spot.dates[day];
                    const auto &orders = full.strategy.journal;
                    ASSERT_EQ(d.rebalances, std::any_of(full.allocations.begin(), full.allocations.end(), [&](const AllocationRecord &r)
                                                        { return r.date == today; }))
                        << day;
                    const bool traded = std::any_of(orders.begin(), orders.end(), [&](const OrderRecord &o)
                                                    { return o.decision_date == today && o.status != OrderStatus::Expired; });
                    const std::vector<Real> &targets = d.run.decision_targets;
                    if (targets.empty())
                    {
                        EXPECT_FALSE(traded) << day;
                        continue;
                    }
                    if (!d.rebalances)
                    {
                        ++rolls;
                        ASSERT_TRUE(traded) << day;
                    }
                    // Only the calendar decides while an order waits.
                    if (!d.rebalances || d.record->reasons.front().cause != RebalanceCause::Calendar)
                    {
                        EXPECT_TRUE(!sent || day > *sent + lag) << day << ", the order of " << *sent << " still waiting";
                    }
                    sent = day;
                    for (Index i = 0; i < f.assets; ++i)
                    {
                        const bool cut = std::any_of(orders.begin(), orders.end(), [&](const OrderRecord &o)
                                                     { return o.decision_date == today && o.asset == i && o.status != OrderStatus::Filled; });
                        if (!std::isnan(targets[i]) && !cut)
                        {
                            EXPECT_EQ(full.strategy.shares[f.at(day + 1 + lag, i)], targets[i]) << day << ", asset " << i;
                        }
                    }
                }
                EXPECT_GE(rolls, 1u);
            }
        }
    }

    // ---- Sizing at the decision close (issue #45) ----

    namespace
    {

        // Target weights that depend on the day only, so that a replay on
        // the data cut at any day decides the same: the spot, and the
        // nearest contract that does not expire in the next five rows.
        struct DailyWeights
        {
            const FuturesMarket *f;

            void operator()(const MarketView &m, const BookView &, Decision &d) const
            {
                const Index t = m.day();
                if (t % 3 != 0)
                {
                    return;
                }
                const auto draw = [t](Index k)
                {
                    const std::uint64_t h = (static_cast<std::uint64_t>(t) * 2654435761u + k * 40503u) % 10007u;
                    return static_cast<Real>(h) / 10007.0;
                };
                d.kind = DecisionKind::TargetWeights;
                d.values[0] = 0.1 + 0.5 * draw(1);
                for (Index c = 0; c < f->expiryRow.size(); ++c)
                {
                    if (f->expiryRow[c] > t + 5)
                    {
                        d.values[1 + c] = -2.0 + 4.0 * draw(2);
                        if (c > 0)
                        {
                            d.values[c] = 0.0;
                        }
                        break;
                    }
                }
            }
        };

    } // namespace

    // The targets known after the close of P are the positions held after
    // the next execution, unless the journal of that execution says why not.
    TEST(DecisionCloseSizing, TheTargetsAreThePositionsAfterTheExecution)
    {
        const FuturesMarket f = makeFutures(170, 3, 81, 60, 0.10, 0.08);
        const ProportionalCost cost(0.0005);
        BacktestConfig c = config(1e6);
        c.costs = &cost;
        c.whole_shares = true;
        c.sizing = Sizing::AtDecisionClose;
        DailyWeights weights{&f};
        auto strategy = scripted(weights);
        const BacktestResult full = run_backtest(f.data(), strategy, c);
        Index compared = 0, explained = 0;
        for (Index p = 3; p + 1 < f.days; p += 3)
        {
            const FuturesMarket cut = f.through(p + 1);
            auto replay = scripted(weights);
            const BacktestResult r = run_backtest(cut.data(), replay, c);
            ASSERT_EQ(r.decision_targets.size(), f.assets) << p;
            const Index d = p + 1;
            for (Index i = 0; i < f.assets; ++i)
            {
                const Real target = r.decision_targets[i];
                if (std::isnan(target))
                {
                    continue;
                }
                EXPECT_EQ(target, std::trunc(target)) << p << " " << i;
                const Real held = full.shares[d * f.assets + i];
                const auto record = std::find_if(full.journal.begin(), full.journal.end(), [&](const OrderRecord &o)
                                                 { return o.asset == i && o.execution_date == f.data().dates[d] && o.status != OrderStatus::Expired; });
                if (record != full.journal.end() && record->status != OrderStatus::Filled)
                {
                    ++explained;
                    continue;
                }
                EXPECT_EQ(held, target) << "decided on row " << p << ", asset " << i;
                ++compared;
            }
        }
        EXPECT_GT(compared, 80u);
        EXPECT_LT(explained, compared / 4);
    }

    // Sized at the decision close, the count is that of the close of P;
    // sized at execution, that of the close of D: they differ.
    TEST(DecisionCloseSizing, SizesWithTheCloseOfTheDecisionDay)
    {
        const FuturesMarket f = makeFutures(40, 1, 82);
        auto strategy = scripted(
            [](const MarketView &m, const BookView &, Decision &d)
            {
                if (m.day() == 5)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[0] = 0.9;
                }
            });
        BacktestConfig c = config(1e6);
        c.whole_shares = true;
        c.sizing = Sizing::AtDecisionClose;
        const BacktestResult atClose = run_backtest(f.data(), strategy, c);
        c.sizing = Sizing::AtExecution;
        const BacktestResult atExecution = run_backtest(f.data(), strategy, c);
        const Real closeP = f.close[f.at(5, 0)];
        const Real closeD = f.close[f.at(6, 0)];
        const Real valueP = atClose.value[5];
        EXPECT_EQ(atClose.shares[6 * f.assets], std::trunc(0.9 * valueP / closeP));
        // Without costs the execution leaves the value as it is: value[6] is
        // the value at the close of D, interest of the day included.
        EXPECT_EQ(atExecution.shares[6 * f.assets], std::trunc(0.9 * atExecution.value[6] / closeD));
        EXPECT_NE(atClose.shares[6 * f.assets], atExecution.shares[6 * f.assets]);
        EXPECT_NE(atClose.conventions.execution.find("sized at the close of the decision day"), std::string::npos);
    }

    // Futures are rounded towards zero at the decision close, to the nearest
    // at execution: a target of 0.6 contract holds none, or one.
    TEST(DecisionCloseSizing, FuturesAreRoundedTowardsZero)
    {
        const FuturesMarket f = makeFutures(40, 1, 83);
        const Real notional = f.close[f.at(5, 1)] * kMultiplier;
        auto strategy = scripted(
            [&](const MarketView &m, const BookView &book, Decision &d)
            {
                if (m.day() == 5)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[1] = 0.6 * notional / book.value;
                }
            });
        BacktestConfig c = config(1e6);
        c.sizing = Sizing::AtDecisionClose;
        const BacktestResult atClose = run_backtest(f.data(), strategy, c);
        EXPECT_EQ(atClose.shares[6 * f.assets + 1], 0.0);
        c.sizing = Sizing::AtExecution;
        const BacktestResult atExecution = run_backtest(f.data(), strategy, c);
        EXPECT_EQ(std::abs(atExecution.shares[6 * f.assets + 1]), 1.0);
    }

    // A split between the decision and the execution: the target follows it,
    // in the new count of shares.
    TEST(DecisionCloseSizing, ATargetFollowsASplitBeforeItsExecution)
    {
        testing::SyntheticMarket m = testing::makeMarket(30, 2, 84);
        m.addSplit(0, 11, 4.0);
        auto strategy = scripted(
            [](const MarketView &v, const BookView &, Decision &d)
            {
                if (v.day() == 10)
                {
                    d.kind = DecisionKind::TargetWeights;
                    d.values[0] = 0.5;
                    d.values[1] = 0.3;
                }
            });
        BacktestConfig c = config(1e6);
        c.whole_shares = true;
        c.sizing = Sizing::AtDecisionClose;
        const BacktestResult r = run_backtest(m.data(), strategy, c);
        const Real target = std::trunc(0.5 * r.value[10] / m.close[m.at(10, 0)]);
        EXPECT_EQ(r.shares[11 * 2], 4.0 * target);
        EXPECT_EQ(r.shares[11 * 2 + 1], std::trunc(0.3 * r.value[10] / m.close[m.at(10, 1)]));
    }

} // namespace quantBacktest
