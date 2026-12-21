// B17: the delisting return (companion, sections 3.1 and 16). A position held
// on its asset's delisting day is closed at the last close times one plus the
// return of the declared rule (Shumway 1997).
#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/engine/backtest.hpp"
#include "quantBacktest/quality/quality_report.hpp"

#include "support/synthetic_market.hpp"

#include <cmath>
#include <string>
#include <limits>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        using testing::SyntheticMarket;

        constexpr Real NaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr Real Capital = 1e6;

        // One decision on day 0, in shares or weights.
        class Once final : public Strategy
        {
          public:
            Once(DecisionKind kind, std::vector<Real> values)
                : kind_(kind), values_(std::move(values)) {}

            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                if (market.day() == 0)
                {
                    decision.kind = kind_;
                    decision.values = values_;
                }
            }

          private:
            DecisionKind kind_;
            std::vector<Real> values_;
        };

        // Two assets over five days; the first stops trading after day 2.
        SyntheticMarket delistedMarket(DelistingKind kind)
        {
            SyntheticMarket m;
            m.days = 5;
            m.assets = 2;
            m.dates = {10959, 10960, 10961, 10962, 10963};
            m.close = {100.0, 20.0, 100.0, 21.0, 50.0, 22.0, NaN, 23.0, NaN, 24.0};
            m.delistings = {{0, 10962, kind}};
            return m;
        }

        BacktestConfig config(bool allowShort = false)
        {
            BacktestConfig c;
            c.initial_capital = Capital;
            c.allow_short = allowShort;
            return c;
        }

        // value = cash + positions at their last price, and its change is
        // explained by the P&L of positions (no costs, no rate here).
        void expectConservation(const SyntheticMarket &m, const BacktestResult &r)
        {
            Real previous = Capital;
            std::vector<Real> last(m.assets, NaN);
            for (Index k = 0; k < r.value.size(); ++k)
            {
                Real positions = 0.0;
                for (Index i = 0; i < m.assets; ++i)
                {
                    const Real close = m.close[m.at(k, i)];
                    if (!std::isnan(close))
                    {
                        last[i] = close;
                    }
                    positions += r.shares[k * m.assets + i] * (r.shares[k * m.assets + i] == 0.0 ? 0.0 : last[i]);
                }
                ASSERT_NEAR(r.value[k], r.cash[k] + positions, 1e-9 * Capital) << "day " << k;
                ASSERT_NEAR(r.value[k] - previous, r.position_pnl[k] + r.dividends[k] + r.interest[k] - r.costs[k] - r.borrow_cost[k], 1e-9 * Capital)
                    << "day " << k;
                previous = r.value[k];
            }
        }

        const OrderRecord *delisted(const BacktestResult &r)
        {
            for (const OrderRecord &o : r.journal)
            {
                if (o.status == OrderStatus::Delisted)
                {
                    return &o;
                }
            }
            return nullptr;
        }

    } // namespace

    TEST(Delisting, APerformanceDelistingPaysTheLastCloseLessThirtyPercent)
    {
        const SyntheticMarket m = delistedMarket(DelistingKind::Performance);
        // 1000 shares bought at the close of day 1, at 100.
        Once buy(DecisionKind::Orders, {1000.0, 0.0});
        const BacktestResult r = run_backtest(m.data(), buy, config());
        EXPECT_DOUBLE_EQ(r.shares[1 * 2], 1000.0);
        // Day 3, its delisting day: closed at 50 x 0.7 = 35 before anything else.
        EXPECT_DOUBLE_EQ(r.shares[3 * 2], 0.0);
        EXPECT_DOUBLE_EQ(r.position_pnl[3], 1000.0 * (35.0 - 50.0));
        EXPECT_DOUBLE_EQ(r.cash[3], Capital - 100000.0 + 35000.0);
        const OrderRecord *order = delisted(r);
        ASSERT_NE(order, nullptr);
        EXPECT_EQ(order->execution_date, 10962);
        EXPECT_DOUBLE_EQ(order->quantity, -1000.0);
        EXPECT_DOUBLE_EQ(order->price, 35.0);
        EXPECT_DOUBLE_EQ(order->cost, 0.0);
        expectConservation(m, r);
        EXPECT_NE(r.conventions.corporate_actions.find("Shumway 1997"), std::string::npos);
    }

    TEST(Delisting, AMergerPaysTheLastClose)
    {
        for (const DelistingKind kind : {DelistingKind::Merger, DelistingKind::Other})
        {
            const SyntheticMarket m = delistedMarket(kind);
            Once buy(DecisionKind::Orders, {1000.0, 0.0});
            const BacktestResult r = run_backtest(m.data(), buy, config());
            EXPECT_DOUBLE_EQ(r.position_pnl[3], 0.0);
            EXPECT_DOUBLE_EQ(r.cash[3], Capital - 100000.0 + 50000.0);
            ASSERT_NE(delisted(r), nullptr);
            EXPECT_DOUBLE_EQ(delisted(r)->price, 50.0);
            expectConservation(m, r);
        }
    }

    TEST(Delisting, AShortPositionGainsTheDelistingReturn)
    {
        const SyntheticMarket m = delistedMarket(DelistingKind::Performance);
        MarketData data = m.data();
        const std::vector<Real> borrow(m.days, 0.0);
        data.borrow_rate = borrow;
        Once sell(DecisionKind::Orders, {-1000.0, 0.0});
        const BacktestResult r = run_backtest(data, sell, config(true));
        // Bought back at 35: the short gains 15 a share on the day.
        EXPECT_DOUBLE_EQ(r.position_pnl[3], 15000.0);
        EXPECT_DOUBLE_EQ(r.shares[3 * 2], 0.0);
        EXPECT_DOUBLE_EQ(r.cash[3], Capital + 100000.0 - 35000.0);
        EXPECT_EQ(r.borrow_cost[4], 0.0);
        expectConservation(m, r);
    }

    TEST(Delisting, WithoutItThePositionKeepsItsLastPrice)
    {
        SyntheticMarket m = delistedMarket(DelistingKind::Performance);
        m.delistings.clear();
        Once buy(DecisionKind::Orders, {1000.0, 0.0});
        const BacktestResult r = run_backtest(m.data(), buy, config());
        EXPECT_DOUBLE_EQ(r.shares[4 * 2], 1000.0);
        EXPECT_DOUBLE_EQ(r.value[4], Capital - 100000.0 + 50000.0 + 0.0);
        EXPECT_EQ(delisted(r), nullptr);
        EXPECT_NE(r.conventions.corporate_actions.find("keeps its last price"), std::string::npos);
    }

    TEST(Delisting, ChangesNothingBeforeItsDay)
    {
        // Section 16, no future: the run up to the day before the delisting
        // is the same with or without it, bit for bit.
        SyntheticMarket with = delistedMarket(DelistingKind::Performance);
        SyntheticMarket without = with;
        without.delistings.clear();
        Once a(DecisionKind::TargetWeights, {0.5, 0.5});
        Once b(DecisionKind::TargetWeights, {0.5, 0.5});
        const BacktestResult r1 = run_backtest(with.data(), a, config());
        const BacktestResult r2 = run_backtest(without.data(), b, config());
        for (Index k = 0; k < 3; ++k)
        {
            EXPECT_EQ(r1.value[k], r2.value[k]) << "day " << k;
            EXPECT_EQ(r1.cash[k], r2.cash[k]) << "day " << k;
        }
        EXPECT_NE(r1.value[3], r2.value[3]);
    }

    TEST(Delisting, AnOrderAfterItIsRejectedForLackOfAQuote)
    {
        SyntheticMarket m = delistedMarket(DelistingKind::Merger);
        class Late final : public Strategy
        {
          public:
            void decide(const MarketView &market, const BookView &, Decision &decision) override
            {
                if (market.day() == 3)
                {
                    decision.kind = DecisionKind::Orders;
                    decision.values = {10.0, 0.0};
                }
            }
        } late;
        const BacktestResult r = run_backtest(m.data(), late, config());
        ASSERT_FALSE(r.journal.empty());
        EXPECT_EQ(r.journal.back().status, OrderStatus::RejectedNoQuote);
        EXPECT_DOUBLE_EQ(r.shares[4 * 2], 0.0);
    }

    TEST(Delisting, AQuoteOnOrAfterTheDelistingDayIsAnError)
    {
        SyntheticMarket m = delistedMarket(DelistingKind::Performance);
        // The caller gave the last trading day instead of the first day out.
        m.delistings = {{0, 10961, DelistingKind::Performance}};
        const QualityReport q = check_market_data(m.data());
        EXPECT_FALSE(q.usable());
        Once idle(DecisionKind::Orders, {0.0, 0.0});
        EXPECT_THROW(run_backtest(m.data(), idle, config()), Error);
    }

    TEST(Delisting, AFutureIsNeverDelisted)
    {
        SyntheticMarket m = delistedMarket(DelistingKind::Performance);
        const std::vector<Delisting> none;
        std::vector<InstrumentSpec> specs(2);
        specs[0].kind = InstrumentKind::Future;
        specs[0].multiplier = 50.0;
        specs[0].expiry = 10963;
        specs[0].initial_margin = 0.1;
        specs[0].maintenance_margin = 0.08;
        MarketData data = m.data();
        data.instruments = specs;
        data.delistings = none;
        validate_instruments(data);
        try
        {
            data.delistings = m.delistings;
            validate_instruments(data);
            FAIL() << "a delisted future was accepted";
        }
        catch (const Error &e)
        {
            EXPECT_NE(std::string(e.what()).find("it is not delisted"), std::string::npos) << e.what();
        }
    }

} // namespace quantBacktest
