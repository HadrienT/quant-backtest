// Rebalancing policy (ADR-018) and the decision at one date (B9). Property
// tests: every rule is checked against what it promises, on every day of a
// run, not against numbers written by hand.

#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/optimizer.hpp"
#include "quantBacktest/construction/rebalance_policy.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"

#include "support/synthetic_market.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        AllocationConfig equalWeight(const RebalancePolicy &policy)
        {
            AllocationConfig c;
            c.method = AllocationMethod::EqualWeight;
            c.lookback = 60;
            c.rebalancing = policy;
            return c;
        }

        BacktestConfig backtest()
        {
            BacktestConfig c;
            c.initial_capital = 1e6;
            return c;
        }

        VolatilityModel window(Index n)
        {
            return {VolatilityEstimator::Window, n, 0.0};
        }

        // The first `rows` days of a market.
        testing::SyntheticMarket through(const testing::SyntheticMarket &m, Index rows)
        {
            testing::SyntheticMarket cut = m;
            cut.days = rows;
            cut.dates.resize(rows);
            for (std::vector<Real> *table : {&cut.open, &cut.high, &cut.low, &cut.close, &cut.volume})
            {
                table->resize(rows * m.assets);
            }
            if (!cut.cashRate.empty())
            {
                cut.cashRate.resize(rows);
            }
            return cut;
        }

        // The market without its first `rows` days.
        testing::SyntheticMarket after(const testing::SyntheticMarket &m, Index rows)
        {
            testing::SyntheticMarket cut = m;
            cut.days = m.days - rows;
            cut.dates.erase(cut.dates.begin(), cut.dates.begin() + static_cast<std::ptrdiff_t>(rows));
            for (std::vector<Real> *table : {&cut.open, &cut.high, &cut.low, &cut.close, &cut.volume})
            {
                table->erase(table->begin(), table->begin() + static_cast<std::ptrdiff_t>(rows * m.assets));
            }
            cut.cashRate.erase(cut.cashRate.begin(), cut.cashRate.begin() + static_cast<std::ptrdiff_t>(rows));
            std::erase_if(cut.dividends, [&](const Dividend &d)
                          { return d.ex_date <= m.dates[rows]; });
            return cut;
        }

        // Asset `asset` becomes `factor` times as volatile from day `from`;
        // its bars are flat (open = high = low = close).
        void volatilityJump(testing::SyntheticMarket &m, Index asset, Index from, Real factor)
        {
            std::vector<Real> original(m.days);
            for (Index t = 0; t < m.days; ++t)
            {
                original[t] = m.close[m.at(t, asset)];
            }
            for (Index t = from; t < m.days; ++t)
            {
                m.close[m.at(t, asset)] = m.close[m.at(t - 1, asset)] * std::pow(original[t] / original[t - 1], factor);
            }
            for (Index t = 0; t < m.days; ++t)
            {
                for (std::vector<Real> *table : {&m.open, &m.high, &m.low})
                {
                    (*table)[m.at(t, asset)] = m.close[m.at(t, asset)];
                }
            }
            std::erase_if(m.dividends, [&](const Dividend &d)
                          { return d.asset == asset; });
        }

        // Calls the strategy and keeps, for each day, what the book held and
        // whether a decision was taken and whether one was pending.
        class Spy final : public Strategy
        {
          public:
            explicit Spy(const AllocationConfig &config)
                : inner(config) {}

            void decide(const MarketView &market, const BookView &book, Decision &decision) override
            {
                inner.decide(market, book, decision);
                held.push_back(inner.held());
                decided.push_back(decision.kind != DecisionKind::None);
                pending.push_back(book.pending);
            }

            AllocationStrategy inner;
            std::vector<std::vector<Real>> held;
            std::vector<char> decided;
            std::vector<Index> pending;
        };

        Index dayOf(const testing::SyntheticMarket &m, Date date)
        {
            return static_cast<Index>(std::lower_bound(m.dates.begin(), m.dates.end(), date) - m.dates.begin());
        }

        bool hasCause(const AllocationRecord &record, RebalanceCause cause, Index asset = npos)
        {
            return std::any_of(record.reasons.begin(), record.reasons.end(),
                               [&](const RebalanceReason &r)
                               { return r.cause == cause && (asset == npos || r.asset == asset); });
        }

        Real total(const std::vector<Real> &x)
        {
            return std::accumulate(x.begin(), x.end(), 0.0);
        }

    } // namespace

    // ---- Calendar ----

    // The calendar is anchored on a date: two runs whose data start on
    // different days rebalance on the same dates.
    TEST(RebalanceCalendar, EveryNDaysIsAnchoredOnADateNotOnARow)
    {
        const testing::SyntheticMarket full = testing::makeMarket(260, 4, 50);
        const testing::SyntheticMarket later = after(full, 7);
        RebalancePolicy policy = every_n_days(20);
        policy.calendar.anchor = full.dates[100];

        const auto dates = [&](const testing::SyntheticMarket &m)
        {
            AllocationStrategy strategy(equalWeight(policy));
            run_backtest(m.data(), strategy, backtest());
            std::vector<Date> out;
            for (const AllocationRecord &r : strategy.history())
            {
                out.push_back(r.date);
            }
            return out;
        };
        const std::vector<Date> a = dates(full);
        const std::vector<Date> b = dates(later);
        ASSERT_GE(a.size(), 7u);
        EXPECT_EQ(a, b);
        EXPECT_EQ(a.front(), full.dates[100]);

        // Without an anchor, the first date of each data set: the dates move.
        AllocationStrategy unanchoredFull(equalWeight(every_n_days(20)));
        AllocationStrategy unanchoredLater(equalWeight(every_n_days(20)));
        run_backtest(full.data(), unanchoredFull, backtest());
        run_backtest(later.data(), unanchoredLater, backtest());
        EXPECT_NE(unanchoredFull.history().back().date, unanchoredLater.history().back().date);

        // The old rule `t % N == 0` is the rule without an anchor.
        for (const AllocationRecord &r : unanchoredFull.history())
        {
            EXPECT_EQ(dayOf(full, r.date) % 20, 0u);
        }
    }

    TEST(RebalanceCalendar, AnAnchorOutsideTheDataIsRefused)
    {
        const testing::SyntheticMarket m = testing::makeMarket(120, 3, 51);
        RebalancePolicy policy = every_n_days(10);
        policy.calendar.anchor = m.dates[0] - 3;
        AllocationStrategy before(equalWeight(policy));
        EXPECT_THROW(run_backtest(m.data(), before, backtest()), Error);
        policy.calendar.anchor = m.dates[4] + 1; // a Saturday
        AllocationStrategy weekend(equalWeight(policy));
        EXPECT_THROW(run_backtest(m.data(), weekend, backtest()), Error);
    }

    TEST(RebalanceCalendar, FirstTradingDayOfWeekMonthAndQuarter)
    {
        const testing::SyntheticMarket m = testing::makeMarket(400, 1, 52);
        Index weeks = 0;
        Index quarters = 0;
        for (Index t = 1; t < m.days; ++t)
        {
            // The synthetic calendar has every business day: weeks start on
            // Monday, 2000-01-03 being one.
            const bool monday = (m.dates[t] - m.dates[0]) % 7 == 0;
            EXPECT_EQ(calendar_fires({CalendarRule::FirstDayOfWeek, 0, std::nullopt}, m.dates, t), monday);
            weeks += monday;
            const std::string today = format_date(m.dates[t]);
            const std::string yesterday = format_date(m.dates[t - 1]);
            const bool newMonth = today.substr(5, 2) != yesterday.substr(5, 2);
            const int month = std::stoi(today.substr(5, 2));
            const bool newQuarter = newMonth && (month - 1) % 3 == 0;
            EXPECT_EQ(calendar_fires({CalendarRule::FirstDayOfMonth, 0, std::nullopt}, m.dates, t), newMonth);
            EXPECT_EQ(calendar_fires({CalendarRule::FirstDayOfQuarter, 0, std::nullopt}, m.dates, t), newQuarter);
            quarters += newQuarter;
        }
        EXPECT_GT(weeks, 70u);
        EXPECT_EQ(quarters, 6u);
        // The first day of the data has no day before it: it starts nothing.
        EXPECT_FALSE(calendar_fires({CalendarRule::FirstDayOfMonth, 0, std::nullopt}, m.dates, 0));
    }

    // ---- Drift ----

    // With a band and no cost, on every day where nothing is pending, the
    // strategy rebalances exactly when a weight held is outside its band.
    TEST(RebalanceDrift, RebalancesExactlyWhenAWeightLeavesItsBand)
    {
        const testing::SyntheticMarket m = testing::makeMarket(400, 5, 53);
        RebalancePolicy policy;
        policy.drift = DriftBand{0.03, std::numeric_limits<Real>::quiet_NaN(), DriftAction::ToTarget};
        Spy spy(equalWeight(policy));
        run_backtest(m.data(), spy, backtest());
        const std::vector<AllocationRecord> &history = spy.inner.history();
        ASSERT_GE(history.size(), 4u);
        EXPECT_EQ(history.front().reasons.front().cause, RebalanceCause::Initial);
        EXPECT_LT(history.size(), 60u);
        std::size_t k = 0;
        for (Index t = 61; t < m.days; ++t)
        {
            while (k + 1 < history.size() && history[k + 1].date < m.dates[t])
            {
                ++k;
            }
            if (spy.pending[t] > 0)
            {
                continue;
            }
            Real gap = 0.0;
            for (Index i = 0; i < m.assets; ++i)
            {
                gap = std::max(gap, std::abs(spy.held[t][i] - 0.2));
            }
            EXPECT_EQ(static_cast<bool>(spy.decided[t]), gap > 0.03 + 1e-12) << format_date(m.dates[t]);
        }
        for (Index r = 1; r < history.size(); ++r)
        {
            EXPECT_TRUE(hasCause(history[r], RebalanceCause::Drift));
        }
    }

    // Back to the edge of the band trades less than back to the target, and
    // touches only the assets out of their band.
    TEST(RebalanceDrift, BackToTheEdgeTradesLessThanBackToTheTarget)
    {
        const testing::SyntheticMarket m = testing::makeMarket(500, 6, 54);
        RebalancePolicy policy = every_n_days(250);
        policy.drift = DriftBand{0.02, 0.25, DriftAction::ToTarget};
        AllocationStrategy toTarget(equalWeight(policy));
        const BacktestResult a = run_backtest(m.data(), toTarget, backtest());
        policy.drift->action = DriftAction::ToBandEdge;
        Spy toEdge(equalWeight(policy));
        const BacktestResult b = run_backtest(m.data(), toEdge, backtest());
        EXPECT_LT(total(b.turnover), total(a.turnover));
        Index partial = 0;
        for (const AllocationRecord &r : toEdge.inner.history())
        {
            if (r.reasons.front().cause != RebalanceCause::Drift)
            {
                continue;
            }
            ++partial;
            for (Index i = 0; i < m.assets; ++i)
            {
                EXPECT_EQ(!std::isnan(r.weights[i]), hasCause(r, RebalanceCause::Drift, i));
                if (!std::isnan(r.weights[i]))
                {
                    // On the edge: the target plus or minus the narrower width.
                    EXPECT_NEAR(std::abs(r.weights[i] - 1.0 / 6.0), std::min(0.02, 0.25 / 6.0), 1e-12);
                }
            }
        }
        EXPECT_GT(partial, 3u);
    }

    TEST(RebalanceDrift, NoTriggerDuringTheCooldown)
    {
        const testing::SyntheticMarket m = testing::makeMarket(400, 5, 55);
        RebalancePolicy policy;
        policy.drift = DriftBand{0.005, std::numeric_limits<Real>::quiet_NaN(), DriftAction::ToTarget};
        policy.cooldown = 10;
        AllocationStrategy strategy(equalWeight(policy));
        run_backtest(m.data(), strategy, backtest());
        const std::vector<AllocationRecord> &h = strategy.history();
        ASSERT_GE(h.size(), 10u);
        for (Index r = 1; r < h.size(); ++r)
        {
            EXPECT_GT(dayOf(m, h[r].date) - dayOf(m, h[r - 1].date), 10u);
        }
    }

    // ---- Minimum trade ----

    TEST(RebalancePolicy, NoWeightChangesByLessThanTheMinimumTradeExceptAnExit)
    {
        testing::SyntheticMarket m = testing::makeMarket(400, 8, 56);
        // Asset 7 leaves the universe on day 200: its exit is always traded.
        m.universe.assign(m.days * m.assets, 1);
        for (Index t = 200; t < m.days; ++t)
        {
            m.universe[m.at(t, 7)] = 0;
        }
        AllocationConfig config = equalWeight(every_n_days(20));
        config.method = AllocationMethod::MinimumVariance;
        config.rebalancing.min_trade = 0.02;
        Spy spy(config);
        run_backtest(m.data(), spy, backtest());
        Index skipped = 0;
        bool exited = false;
        for (const AllocationRecord &r : spy.inner.history())
        {
            const Index t = dayOf(m, r.date);
            for (Index i = 0; i < m.assets; ++i)
            {
                if (std::isnan(r.weights[i]))
                {
                    ++skipped;
                    continue;
                }
                const Real held = spy.held[t][i];
                const bool exit = r.weights[i] == 0.0 && held != 0.0;
                exited |= exit && i == 7;
                EXPECT_TRUE(exit || std::abs(r.weights[i] - held) >= 0.02);
            }
        }
        EXPECT_GT(skipped, 0u);
        EXPECT_TRUE(exited);
    }

    // ---- Volatility cap ----

    // A full target: an asset above the cap is scaled by cap / sigma; with
    // ToCash the rest goes to cash, with Redistribute to the other assets.
    TEST(RebalanceVolatilityCap, SizesEveryTargetByTheCap)
    {
        const testing::SyntheticMarket m = testing::makeMarket(300, 6, 57);
        RebalancePolicy policy = every_n_days(20);
        policy.volatility = window(40);
        policy.volatility_cap = VolatilityCap{0.35, 0.0, CapAction::ToCash};
        AllocationStrategy cash(equalWeight(policy));
        run_backtest(m.data(), cash, backtest());
        policy.volatility_cap->action = CapAction::Redistribute;
        AllocationStrategy spread(equalWeight(policy));
        run_backtest(m.data(), spread, backtest());

        const auto calendar = [](const AllocationStrategy &s)
        {
            std::vector<AllocationRecord> out;
            std::copy_if(s.history().begin(), s.history().end(), std::back_inserter(out),
                         [](const AllocationRecord &r)
                         { return r.reasons.front().cause == RebalanceCause::Calendar; });
            return out;
        };
        const std::vector<AllocationRecord> toCash = calendar(cash);
        const std::vector<AllocationRecord> redistributed = calendar(spread);
        const EventIndex events(m.data());
        ASSERT_EQ(toCash.size(), redistributed.size());
        ASSERT_GE(toCash.size(), 10u);
        Index capped = 0;
        Index mixed = 0;
        for (Index r = 0; r < toCash.size(); ++r)
        {
            const AllocationRecord &a = toCash[r];
            const AllocationRecord &b = redistributed[r];
            ASSERT_EQ(a.date, b.date);
            const MarketView view(m.data(), events, dayOf(m, a.date));
            std::vector<Index> all(m.assets);
            std::iota(all.begin(), all.end(), Index{0});
            const std::vector<Real> sigma = volatilities(ex_ante_covariance(view, all, window(40), true), m.assets, 252.0);
            for (Index i = 0; i < m.assets; ++i)
            {
                const Real expected = std::min(1.0, 0.35 / sigma[i]) / 6.0;
                EXPECT_NEAR(a.weights[i], expected, 1e-12);
                EXPECT_EQ(hasCause(a, RebalanceCause::Volatility, i), sigma[i] > 0.35);
                if (sigma[i] > 0.35)
                {
                    ++capped;
                    EXPECT_NEAR(b.weights[i], expected, 1e-12);
                }
                else
                {
                    EXPECT_GE(b.weights[i], expected - 1e-12);
                }
            }
            // Some weight can be placed: nothing goes to cash.
            const Index here = static_cast<Index>(std::count_if(sigma.begin(), sigma.end(), [](Real x)
                                                                { return x > 0.35; }));
            if (here < m.assets)
            {
                ++mixed;
                EXPECT_NEAR(total(b.weights), 1.0, 1e-9);
            }
            else
            {
                EXPECT_NEAR(total(b.weights), total(a.weights), 1e-12);
            }
        }
        EXPECT_GT(capped, 5u);
        EXPECT_GE(mixed, 3u);
    }

    // As a trigger: when an asset becomes much more volatile between two
    // calendar days, its position is cut within days, never increased, and
    // cut again only when its volatility has risen by more than the band
    // since the last cut: the band keeps it from trading every day.
    TEST(RebalanceVolatilityCap, AVolatilityJumpCutsThePositionByStepsOfTheBand)
    {
        testing::SyntheticMarket m = testing::makeMarket(300, 5, 58);
        volatilityJump(m, 0, 150, 5.0);
        RebalancePolicy policy = every_n_days(100);
        policy.volatility = VolatilityModel{VolatilityEstimator::Ewma, 40, 0.94};
        policy.volatility_cap = VolatilityCap{0.40, 0.15, CapAction::ToCash};
        Spy spy(equalWeight(policy));
        run_backtest(m.data(), spy, backtest());
        std::vector<Index> days;
        std::vector<Real> observed;
        for (const AllocationRecord &r : spy.inner.history())
        {
            const auto reason = std::find_if(r.reasons.begin(), r.reasons.end(),
                                             [](const RebalanceReason &x)
                                             { return x.cause == RebalanceCause::Volatility && x.asset == 0; });
            if (r.reasons.front().cause != RebalanceCause::Volatility || reason == r.reasons.end())
            {
                continue;
            }
            const Index t = dayOf(m, r.date);
            if (t < 150 || t >= 200)
            {
                continue;
            }
            EXPECT_LT(r.weights[0], spy.held[t][0]);
            EXPECT_GT(reason->observed, 0.40 * 1.15);
            if (!observed.empty())
            {
                EXPECT_GT(reason->observed, observed.back() * 1.15);
            }
            days.push_back(t);
            observed.push_back(reason->observed);
        }
        ASSERT_GE(days.size(), 2u);
        EXPECT_LT(days.front(), 160u);
        EXPECT_LT(days.size(), 20u);
    }

    // ---- Risk-contribution cap ----

    TEST(RebalanceRiskContribution, NoAssetCarriesMoreThanTheCap)
    {
        testing::SyntheticMarket m = testing::makeMarket(300, 5, 59);
        volatilityJump(m, 2, 1, 3.0);
        RebalancePolicy policy = every_n_days(20);
        policy.volatility = window(60);
        policy.risk_contribution_cap = RiskContributionCap{0.30, 0.1, CapAction::Redistribute};
        Spy spy(equalWeight(policy));
        run_backtest(m.data(), spy, backtest());
        const EventIndex events(m.data());
        Index binding = 0;
        for (const AllocationRecord &r : spy.inner.history())
        {
            const Index t = dayOf(m, r.date);
            const MarketView view(m.data(), events, t);
            std::vector<Index> all(m.assets);
            std::iota(all.begin(), all.end(), Index{0});
            const std::vector<Real> cov = ex_ante_covariance(view, all, window(60), true);
            std::vector<Real> w = r.weights;
            for (Index i = 0; i < m.assets; ++i)
            {
                w[i] = std::isnan(w[i]) ? spy.held[t][i] : w[i];
            }
            const std::vector<Real> shares = risk_contributions({cov.data(), m.assets, m.assets}, w);
            EXPECT_LE(*std::max_element(shares.begin(), shares.end()), 0.30 + 1e-8);
            if (r.reasons.front().cause == RebalanceCause::Calendar)
            {
                // Redistributed: nothing goes to cash.
                EXPECT_NEAR(total(w), 1.0, 1e-9);
                binding += hasCause(r, RebalanceCause::RiskContribution, 2);
            }
        }
        EXPECT_GT(binding, 5u);
        // Between rebalancings, nothing pending, no share above the band.
        for (Index t = 61; t < m.days; ++t)
        {
            if (spy.pending[t] > 0 || spy.decided[t])
            {
                continue;
            }
            const MarketView view(m.data(), events, t);
            std::vector<Index> all(m.assets);
            std::iota(all.begin(), all.end(), Index{0});
            const std::vector<Real> cov = ex_ante_covariance(view, all, window(60), true);
            const std::vector<Real> shares = risk_contributions({cov.data(), m.assets, m.assets}, spy.held[t]);
            EXPECT_LE(*std::max_element(shares.begin(), shares.end()), 0.30 * 1.1 + 1e-12);
        }
    }

    TEST(RebalanceRiskContribution, AnImpossibleCapStopsTheRun)
    {
        // Three positions: one carries at least a third of the variance,
        // whether the excess goes to the others or to cash.
        const testing::SyntheticMarket m = testing::makeMarket(200, 3, 60);
        RebalancePolicy policy = every_n_days(20);
        policy.volatility = window(60);
        policy.risk_contribution_cap = RiskContributionCap{0.20, 0.0, CapAction::Redistribute};
        for (const CapAction action : {CapAction::Redistribute, CapAction::ToCash})
        {
            policy.risk_contribution_cap->action = action;
            AllocationStrategy strategy(equalWeight(policy));
            EXPECT_THROW(run_backtest(m.data(), strategy, backtest()), Error);
        }
        // Six positions and to cash: met by holding less of the riskiest.
        testing::SyntheticMarket six = testing::makeMarket(200, 6, 60);
        volatilityJump(six, 0, 1, 3.0);
        policy.risk_contribution_cap = RiskContributionCap{0.20, 0.0, CapAction::ToCash};
        AllocationStrategy cash(equalWeight(policy));
        ASSERT_NO_THROW(run_backtest(six.data(), cash, backtest()));
        EXPECT_LT(total(cash.history().front().weights), 1.0);
    }

    // Issue #120: with a cap of one over the number of assets, the only
    // portfolio is the one of equal risk contributions; cutting the worst share
    // again and again got there too slowly.
    TEST(RebalanceRiskContribution, ACapOfOneOverTheNumberOfAssetsIsMet)
    {
        constexpr Index n = 20;
        for (std::uint64_t seed = 1; seed <= 3; ++seed)
        {
            // One factor with exposures of both signs, and own variances.
            const testing::SyntheticMarket draws = testing::makeMarket(3, n, seed);
            std::vector<Real> covariance(n * n);
            const auto unit = [&](Index row, Index i)
            { return std::fmod(std::abs(draws.close[draws.at(row, i)]) * 97.0, 1.0); };
            for (Index a = 0; a < n; ++a)
            {
                for (Index b = 0; b < n; ++b)
                {
                    covariance[a * n + b] = 1e-4 * (2.0 * unit(1, a) - 0.5) * (2.0 * unit(1, b) - 0.5);
                }
                const Real own = 0.005 + 0.025 * unit(2, a);
                covariance[a * n + a] += own * own;
            }
            std::vector<Index> assets(n);
            std::iota(assets.begin(), assets.end(), Index{0});
            for (const CapAction action : {CapAction::ToCash, CapAction::Redistribute})
            {
                std::vector<Real> w(n, 1.0 / n);
                ASSERT_NO_THROW(cap_risk_contributions(w, covariance, 1.0 / n, action, 1.0, {}, assets, nullptr)) << seed;
                const std::vector<Real> shares = risk_contributions({covariance.data(), n, n}, w);
                EXPECT_LE(*std::max_element(shares.begin(), shares.end()), 1.0 / n + 1e-8);
                EXPECT_GT(*std::min_element(w.begin(), w.end()), 0.0);
                EXPECT_LE(total(w), 1.0 + 1e-12);
                // The largest one: fully invested when it redistributes; to
                // cash, no weight goes up and one stays where it was.
                const std::vector<Real> equal = risk_parity({covariance.data(), n, n});
                for (Index i = 0; i < n; ++i)
                {
                    EXPECT_NEAR(w[i] / total(w), equal[i], 1e-9);
                }
                if (action == CapAction::Redistribute)
                {
                    EXPECT_NEAR(total(w), 1.0, 1e-12);
                }
                if (action == CapAction::ToCash)
                {
                    EXPECT_NEAR(*std::max_element(w.begin(), w.end()), 1.0 / n, 1e-12);
                }
            }
        }
    }

    // A cap well above 1 / n whose cuts are slow, because of a hedge between
    // the assets: the result keeps nearly all of what the cuts would.
    TEST(RebalanceRiskContribution, SlowCutsKeepWhatTheCapAllows)
    {
        std::vector<Real> covariance{150, 74, -4, 74, 206, -3, -4, -3, 6};
        for (Real &x : covariance)
        {
            x *= 1e-6;
        }
        const std::vector<Index> assets{0, 1, 2};
        std::vector<Real> w(3, 1.0 / 3.0);
        std::vector<RebalanceReason> reasons;
        cap_risk_contributions(w, covariance, 0.5, CapAction::ToCash, 1.0, {}, assets, &reasons);
        const std::vector<Real> shares = risk_contributions({covariance.data(), 3, 3}, w);
        EXPECT_LE(*std::max_element(shares.begin(), shares.end()), 0.5 + 1e-9);
        EXPECT_GT(total(w), 0.89);
        EXPECT_LE(*std::max_element(w.begin(), w.end()), 1.0 / 3.0);
        EXPECT_LE(reasons.size(), 3u);
    }

    // An asset that may not receive weight, and the upper bound, limit the size
    // of the portfolio.
    TEST(RebalanceRiskContribution, ACapOfOneOverTheNumberOfAssetsKeepsTheBounds)
    {
        const std::vector<Real> covariance{1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 4e-4};
        const std::vector<Index> assets{0, 1, 2};
        const std::vector<std::uint8_t> receives{0, 1, 1};
        std::vector<Real> w{0.2, 0.3, 0.5};
        cap_risk_contributions(w, covariance, 1.0 / 3.0, CapAction::Redistribute, 1.0, receives, assets, nullptr);
        EXPECT_NEAR(w[0], 0.2, 1e-9);
        EXPECT_NEAR(w[1], 0.2, 1e-9);
        EXPECT_NEAR(w[2], 0.1, 1e-9);
        w = {0.2, 0.3, 0.5};
        cap_risk_contributions(w, covariance, 1.0 / 3.0, CapAction::Redistribute, 0.35, {}, assets, nullptr);
        EXPECT_NEAR(w[0], 0.35, 1e-9);
        EXPECT_NEAR(w[2], 0.175, 1e-9);
    }

    // ---- An asset that leaves the universe between two estimations ----

    namespace
    {

        // Every asset is a member, except the first one from day `out` to day
        // `back` (excluded).
        std::vector<std::uint8_t> firstAssetLeaves(const testing::SyntheticMarket &m, Index out, Index back)
        {
            std::vector<std::uint8_t> members(m.days * m.assets, 1);
            for (Index t = out; t < back; ++t)
            {
                members[m.at(t, 0)] = 0;
            }
            return members;
        }

    } // namespace

    // Issue #110. Whatever the trigger, a decision never asks for a part of
    // an asset outside the universe: it sells it, or leaves it as it is, and
    // the asset comes back at the next estimation only.
    TEST(RebalanceUniverse, ATriggerSellsWhatLeftTheUniverseOrLeavesIt)
    {
        testing::SyntheticMarket m = testing::makeMarket(400, 6, 63);
        volatilityJump(m, 0, 130, 4.0);
        const std::vector<std::uint8_t> members = firstAssetLeaves(m, 110, 200);
        MarketData data = m.data();
        data.universe = members;

        std::vector<std::pair<std::string, RebalancePolicy>> cases;
        const RebalancePolicy calendar = every_n_days(100); // days 100, 200, 300
        const Real none = std::numeric_limits<Real>::quiet_NaN();
        for (const DriftAction action : {DriftAction::ToTarget, DriftAction::ToBandEdge})
        {
            RebalancePolicy p = calendar;
            p.drift = DriftBand{0.005, none, action};
            cases.emplace_back(action == DriftAction::ToTarget ? "drift to target" : "drift to edge", p);
        }
        for (const CapAction action : {CapAction::ToCash, CapAction::Redistribute})
        {
            const std::string where = action == CapAction::ToCash ? " to cash" : " redistributed";
            RebalancePolicy p = calendar;
            p.volatility = VolatilityModel{VolatilityEstimator::Ewma, 40, 0.94};
            p.volatility_cap = VolatilityCap{0.30, 0.05, action};
            cases.emplace_back("volatility cap" + where, p);
            p.volatility_cap.reset();
            p.risk_contribution_cap = RiskContributionCap{0.30, 0.05, action};
            cases.emplace_back("risk contribution" + where, p);
            p.drift = DriftBand{0.005, none, DriftAction::ToTarget};
            cases.emplace_back("risk contribution and drift" + where, p);
        }
        RebalancePolicy target = calendar;
        target.volatility = window(40);
        target.volatility_target = VolatilityTarget{0.10, 0.05, 1.0};
        cases.emplace_back("volatility target", target);

        for (const auto &[name, policy] : cases)
        {
            SCOPED_TRACE(name);
            Spy spy(equalWeight(policy));
            BacktestConfig run = backtest();
            run.data_already_checked = true;
            ASSERT_NO_THROW(run_backtest(data, spy, run));
            Index sales = 0;
            for (const AllocationRecord &r : spy.inner.history())
            {
                const Index t = dayOf(m, r.date);
                if (t < 110 || t >= 200)
                {
                    continue;
                }
                EXPECT_TRUE(std::isnan(r.weights[0]) || r.weights[0] == 0.0) << t;
                sales += r.weights[0] == 0.0 && spy.held[t][0] != 0.0;
            }
            EXPECT_EQ(sales, 1u);
            EXPECT_NE(spy.held[109][0], 0.0);
            EXPECT_EQ(spy.held[199][0], 0.0);
            // Back in the universe on the calendar of day 200.
            EXPECT_NE(spy.held[202][0], 0.0);
        }
    }

    // An asset that no rule moves stays as it is: a run that was possible
    // before issue #110 has not changed.
    TEST(RebalanceUniverse, AnAssetOutsideThatNoRuleMovesIsNotTraded)
    {
        testing::SyntheticMarket m = testing::makeMarket(200, 6, 64);
        volatilityJump(m, 1, 120, 5.0);
        const std::vector<std::uint8_t> members = firstAssetLeaves(m, 110, 200);
        MarketData data = m.data();
        data.universe = members;
        RebalancePolicy policy = every_n_days(100);
        policy.volatility = VolatilityModel{VolatilityEstimator::Ewma, 40, 0.94};
        policy.volatility_cap = VolatilityCap{0.60, 0.1, CapAction::Redistribute};
        Spy spy(equalWeight(policy));
        BacktestConfig run = backtest();
        run.data_already_checked = true;
        run_backtest(data, spy, run);
        Index partial = 0;
        for (const AllocationRecord &r : spy.inner.history())
        {
            if (dayOf(m, r.date) > 110)
            {
                ++partial;
                EXPECT_TRUE(std::isnan(r.weights[0]));
                // The weight taken from the second goes to the other four.
                EXPECT_GT(r.weights[2], spy.held[dayOf(m, r.date)][2]);
            }
        }
        EXPECT_GT(partial, 0u);
        EXPECT_NE(spy.held.back()[0], 0.0);
    }

    // A change below the minimum trade is no trade, outside the universe as
    // inside: the asset is not sold for it.
    TEST(RebalanceUniverse, AChangeBelowTheMinimumTradeDoesNotSell)
    {
        testing::SyntheticMarket m = testing::makeMarket(200, 6, 66);
        volatilityJump(m, 1, 105, 6.0);
        const std::vector<std::uint8_t> members = firstAssetLeaves(m, 110, 200);
        MarketData data = m.data();
        data.universe = members;
        BacktestConfig run = backtest();
        run.data_already_checked = true;
        for (const DriftAction action : {DriftAction::ToTarget, DriftAction::ToBandEdge})
        {
            RebalancePolicy policy = every_n_days(100);
            policy.drift = DriftBand{0.03, std::numeric_limits<Real>::quiet_NaN(), action};
            policy.min_trade = 0.025;
            Spy spy(equalWeight(policy));
            run_backtest(data, spy, run);
            Index later = 0;
            for (const AllocationRecord &r : spy.inner.history())
            {
                const Index t = dayOf(m, r.date);
                if (t >= 110 && !hasCause(r, RebalanceCause::Drift, 0))
                {
                    ++later;
                    EXPECT_TRUE(std::isnan(r.weights[0]) || std::abs(spy.held[t][0] - 1.0 / 6.0) >= 0.025) << t;
                }
            }
            EXPECT_GT(later, 0u);
            EXPECT_NE(spy.held[112][0], 0.0);
        }
    }

    // Sold by a trigger, the asset is not bought back by the next one, even
    // when it is a member again: its weight waits in cash for an estimation.
    TEST(RebalanceUniverse, WhatWasSoldWaitsForTheNextEstimation)
    {
        const testing::SyntheticMarket m = testing::makeMarket(260, 6, 65);
        const std::vector<std::uint8_t> members = firstAssetLeaves(m, 110, 130);
        MarketData data = m.data();
        data.universe = members;
        for (const DriftAction action : {DriftAction::ToTarget, DriftAction::ToBandEdge})
        {
            RebalancePolicy policy = every_n_days(100);
            policy.drift = DriftBand{0.003, std::numeric_limits<Real>::quiet_NaN(), action};
            Spy spy(equalWeight(policy));
            run_backtest(data, spy, backtest());
            Index later = 0;
            for (Index t = 130; t < 200; ++t)
            {
                later += spy.decided[t] ? 1 : 0;
                EXPECT_EQ(spy.held[t][0], 0.0) << t;
            }
            EXPECT_GT(later, 0u);
            EXPECT_NE(spy.held[202][0], 0.0);
        }
    }

    // ---- Volatility target ----

    TEST(RebalanceVolatilityTarget, SaysSoWhenTheGrossLimitBinds)
    {
        // A target no portfolio reaches: the gross limit binds at every
        // rebalancing. Four equal weights sum to one exactly, so the scale is
        // exactly one (with seven it is one ulp away: the reason used to
        // depend on that). The record says the rule sized the
        // portfolio each time, with the volatility it measured.
        const testing::SyntheticMarket m = testing::makeMarket(400, 4, 61);
        RebalancePolicy policy = every_n_days(21);
        policy.volatility = window(60);
        policy.volatility_target = VolatilityTarget{5.0, 0.2, 1.0};
        AllocationStrategy strategy(equalWeight(policy));
        run_backtest(m.data(), strategy, backtest());
        ASSERT_GT(strategy.history().size(), 5u);
        for (const AllocationRecord &r : strategy.history())
        {
            ASSERT_FALSE(r.reasons.empty());
            EXPECT_EQ(r.reasons.back().cause, RebalanceCause::PortfolioVolatility);
            EXPECT_GT(r.reasons.back().observed, 0.0);
            EXPECT_LT(r.reasons.back().observed, 5.0);
            EXPECT_EQ(r.reasons.back().limit, 5.0);
            EXPECT_NEAR(total(r.weights), 1.0, 1e-12);
        }
    }

    TEST(RebalanceVolatilityTarget, TargetsTheVolatilityWithinTheGrossLimit)
    {
        const testing::SyntheticMarket m = testing::makeMarket(400, 5, 61);
        RebalancePolicy policy = every_n_days(63);
        policy.volatility = VolatilityModel{VolatilityEstimator::Ewma, 60, 0.94};
        policy.volatility_target = VolatilityTarget{0.08, 0.2, 1.0};
        Spy spy(equalWeight(policy));
        run_backtest(m.data(), spy, backtest());
        const EventIndex events(m.data());
        Index triggered = 0;
        for (const AllocationRecord &r : spy.inner.history())
        {
            const Index t = dayOf(m, r.date);
            const MarketView view(m.data(), events, t);
            std::vector<Index> all(m.assets);
            std::iota(all.begin(), all.end(), Index{0});
            const std::vector<Real> cov = ex_ante_covariance(view, all, *policy.volatility, true);
            std::vector<Real> w = r.weights;
            for (Index i = 0; i < m.assets; ++i)
            {
                if (std::isnan(w[i]))
                {
                    w[i] = spy.held[t][i];
                }
            }
            const Real sigma = std::sqrt(portfolio_variance({cov.data(), m.assets, m.assets}, w) * 252.0);
            Real gross = 0.0;
            for (const Real x : w)
            {
                gross += std::abs(x);
            }
            EXPECT_LE(gross, 1.0 + 1e-12);
            EXPECT_TRUE(std::abs(sigma - 0.08) < 1e-9 || (sigma < 0.08 && std::abs(gross - 1.0) < 1e-12)) << sigma;
            triggered += r.reasons.front().cause == RebalanceCause::PortfolioVolatility;
            // Every target sized by the rule says so, with the volatility it
            // measured before scaling, the gross limit binding or not.
            ASSERT_FALSE(r.reasons.empty());
            EXPECT_EQ(r.reasons.back().cause, RebalanceCause::PortfolioVolatility);
            EXPECT_EQ(r.reasons.back().limit, 0.08);
        }
        EXPECT_GT(triggered, 0u);
        // Between rebalancings, with nothing pending, the volatility held
        // stays inside the band, or a rebalancing is decided that day. The
        // first portfolio is decided on day 63 and held from day 64.
        for (Index t = 64; t < m.days; ++t)
        {
            if (spy.pending[t] > 0 || spy.decided[t])
            {
                continue;
            }
            const MarketView view(m.data(), events, t);
            std::vector<Index> all(m.assets);
            std::iota(all.begin(), all.end(), Index{0});
            const std::vector<Real> cov = ex_ante_covariance(view, all, *policy.volatility, true);
            const Real sigma = std::sqrt(portfolio_variance({cov.data(), m.assets, m.assets}, spy.held[t]) * 252.0);
            const Real gross = total(spy.held[t]);
            EXPECT_LE(sigma, 0.08 * 1.2 + 1e-12);
            // Below the band only when the gross limit leaves no room.
            EXPECT_TRUE(sigma >= 0.08 * 0.8 - 1e-12 || std::min(0.08 / sigma, 1.0 / gross) <= 1.0 / 0.8 + 1e-12);
        }
    }

    // ---- Scaling by the realized volatility (B12) ----

    // The unscaled portfolio the scaling measures is the run without the
    // scaling: executed on the close of its decision, without costs,
    // dividends or cash, its daily returns are the shadow's. Each target of
    // the scaled run is the unscaled one times (target / volatility)^power
    // within the gross limit, the volatility being that of those returns over
    // the window; nothing is held before the window is full.
    TEST(RebalanceRealizedScaling, ScalesByTheVolatilityOfTheUnscaledPortfolio)
    {
        testing::MarketOptions options;
        options.dividends = false;
        options.annualRate = 0.0;
        const testing::SyntheticMarket m = testing::makeMarket(400, 5, 71, options);
        const ProportionalCost free(0.0);
        BacktestConfig run = backtest();
        run.costs = &free;
        run.timing = ExecutionTiming::SameClose;
        run.allow_borrowing = true;
        AllocationConfig unscaled = equalWeight(every_n_days(21));
        unscaled.method = AllocationMethod::MinimumVariance;
        Spy plain(unscaled);
        const BacktestResult base = run_backtest(m.data(), plain, run);
        const std::vector<AllocationRecord> &baseHistory = plain.inner.history();
        ASSERT_GE(baseHistory.size(), 10u);
        std::vector<Real> returns(m.days, 0.0);
        for (Index t = 1; t < m.days; ++t)
        {
            returns[t] = base.value[t] / base.value[t - 1] - 1.0;
        }
        const Index first = dayOf(m, baseHistory.front().date);

        for (const auto &[power, demean] : {std::pair{1, false}, std::pair{2, true}})
        {
            AllocationConfig scaled = unscaled;
            scaled.rebalancing.realized_scaling = RealizedScaling{0.1, 42, power, demean, 3.0};
            Spy spy(scaled);
            run_backtest(m.data(), spy, run);
            const std::vector<AllocationRecord> &history = spy.inner.history();
            ASSERT_FALSE(history.empty());
            // The first target traded is the first with 42 returns behind it.
            Index skipped = 0;
            while (dayOf(m, baseHistory[skipped].date) - first < 42)
            {
                ++skipped;
            }
            ASSERT_EQ(history.size(), baseHistory.size() - skipped);
            Index capped = 0;
            for (Index k = 0; k < history.size(); ++k)
            {
                const AllocationRecord &r = history[k];
                const AllocationRecord &b = baseHistory[k + skipped];
                ASSERT_EQ(r.date, b.date);
                const Index t = dayOf(m, r.date);
                const Real sigma = realized_volatility(std::span<const Real>(returns).subspan(t - 41, 42), demean, 252.0);
                ASSERT_EQ(r.reasons.back().cause, RebalanceCause::PortfolioVolatility);
                EXPECT_NEAR(r.reasons.back().observed / sigma, 1.0, 1e-10);
                const Real ratio = 0.1 / r.reasons.back().observed;
                const Real wanted = power == 2 ? ratio * ratio : ratio;
                const Real scale = std::min(wanted, 3.0 / total(b.weights));
                capped += scale < wanted;
                for (Index i = 0; i < m.assets; ++i)
                {
                    EXPECT_NEAR(r.weights[i], b.weights[i] * scale, 1e-12);
                }
            }
            EXPECT_EQ(spy.decided[dayOf(m, history.front().date)], 1);
            for (Index t = 0; t < dayOf(m, history.front().date); ++t)
            {
                EXPECT_EQ(total(spy.held[t]), 0.0) << t;
            }
            (void)capped;
        }
    }

    TEST(RebalanceRealizedScaling, IsRefusedWhereItCannotMeasure)
    {
        RebalancePolicy policy = every_n_days(21);
        policy.realized_scaling = RealizedScaling{0.1, 1, 1, false, 1.0};
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // one return
        policy.realized_scaling->window = 21;
        policy.realized_scaling->power = 3;
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error);
        policy.realized_scaling->power = 2;
        EXPECT_NO_THROW(AllocationStrategy{equalWeight(policy)});
        policy.volatility = window(21);
        policy.volatility_target = VolatilityTarget{0.1, 0.2, 1.0};
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // two scalings
        policy.volatility_target.reset();
        policy.calendar.rule = CalendarRule::None;
        policy.drift = DriftBand{0.05, std::numeric_limits<Real>::quiet_NaN(), DriftAction::ToTarget};
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // no calendar
        AllocationConfig levered = equalWeight(every_n_days(21));
        levered.rebalancing.realized_scaling = RealizedScaling{0.1, 21, 1, false, 2.0};
        EXPECT_THROW(check_against(levered, backtest()), Error);
        EXPECT_NE(AllocationStrategy{levered}.describe().find("Barroso and Santa-Clara 2015"), std::string::npos);
    }

    // ---- Validation ----

    TEST(RebalancePolicy, IncompletePoliciesAreRefused)
    {
        RebalancePolicy policy;
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // never rebalanced
        policy.volatility_target = VolatilityTarget{0.1, 0.2, 1.0};
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // no estimator
        policy.volatility = window(100);
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // window above the lookback
        policy.volatility = VolatilityModel{VolatilityEstimator::Ewma, 40, 1.0};
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // decay of one
        policy.volatility->decay = 0.94;
        EXPECT_NO_THROW(AllocationStrategy{equalWeight(policy)});
        policy.drift = DriftBand{};
        EXPECT_THROW(AllocationStrategy{equalWeight(policy)}, Error); // a band without width
        policy.drift.reset();
        policy.risk_contribution_cap = RiskContributionCap{0.3, 0.0, CapAction::ToCash};
        AllocationConfig shorts = equalWeight(policy);
        shorts.min_weight = -0.5;
        EXPECT_THROW(AllocationStrategy{shorts}, Error);
        EXPECT_NE(AllocationStrategy{equalWeight(policy)}.describe().find("Maillard"), std::string::npos);
    }

    // ---- The decision at one date ----

    // On every day, the decision taken on the data up to that day is the one
    // the backtest takes that day: same rebalancing, same weights bit for
    // bit, same book. The data after the day are not read.
    static void decideAtIsTheBacktest(const testing::SyntheticMarket &m, const AllocationConfig &config);

    TEST(DecideAt, IsTheBacktestOnEveryDay)
    {
        testing::SyntheticMarket m = testing::makeMarket(220, 5, 62);
        volatilityJump(m, 1, 120, 3.0);
        AllocationConfig config = equalWeight(every_n_days(40));
        config.method = AllocationMethod::MinimumVariance;
        config.rebalancing.calendar.anchor = m.dates[70];
        config.rebalancing.drift = DriftBand{0.04, std::numeric_limits<Real>::quiet_NaN(), DriftAction::ToBandEdge};
        config.rebalancing.volatility = VolatilityModel{VolatilityEstimator::Ewma, 30, 0.94};
        config.rebalancing.volatility_cap = VolatilityCap{0.35, 0.1, CapAction::Redistribute};
        config.rebalancing.volatility_target = VolatilityTarget{0.12, 0.25, 1.0};
        config.rebalancing.min_trade = 0.005;
        // And the same with a scaling by the realized volatility, whose
        // unscaled portfolio depends on the whole path.
        AllocationConfig realized = config;
        realized.rebalancing.volatility_target.reset();
        realized.rebalancing.realized_scaling = RealizedScaling{0.12, 30, 1, false, 1.0};
        for (const AllocationConfig &c : {config, realized})
        {
            decideAtIsTheBacktest(m, c);
        }
    }

    static void decideAtIsTheBacktest(const testing::SyntheticMarket &m, const AllocationConfig &config)
    {
        Spy spy(config);
        run_backtest(m.data(), spy, backtest());
        const std::vector<AllocationRecord> &history = spy.inner.history();
        ASSERT_GE(history.size(), 4u);

        Index rebalancings = 0;
        for (Index day = 55; day < m.days; ++day)
        {
            testing::SyntheticMarket cut = through(m, day + 1);
            // Whatever comes after the day is not read.
            testing::SyntheticMarket future = m;
            for (Index t = day + 1; t < m.days; ++t)
            {
                for (std::vector<Real> *table : {&future.open, &future.high, &future.low, &future.close})
                {
                    for (Index i = 0; i < m.assets; ++i)
                    {
                        (*table)[future.at(t, i)] *= 1.7;
                    }
                }
            }
            const DecisionAt d = decide_at(cut.data(), config, backtest());
            EXPECT_EQ(d.as_of, m.dates[day]);
            const auto found = std::find_if(history.begin(), history.end(), [&](const AllocationRecord &r)
                                            { return r.date == m.dates[day]; });
            ASSERT_EQ(d.rebalances, found != history.end()) << format_date(m.dates[day]);
            EXPECT_EQ(d.held, spy.held[day]);
            if (d.rebalances)
            {
                ++rebalancings;
                // NaN compares unequal: compare the bits.
                ASSERT_EQ(d.record->weights.size(), found->weights.size());
                EXPECT_EQ(std::memcmp(d.record->weights.data(), found->weights.data(), sizeof(Real) * m.assets), 0);
                EXPECT_EQ(d.record->reasons.size(), found->reasons.size());
            }
            if (day % 37 == 0)
            {
                Spy longer(config);
                run_backtest(future.data(), longer, backtest());
                EXPECT_EQ(longer.held[day], d.held);
            }
        }
        EXPECT_EQ(rebalancings, history.size() - std::count_if(history.begin(), history.end(),
                                                               [&](const AllocationRecord &r)
                                                               { return r.date < m.dates[55]; }));
    }

} // namespace quantBacktest
