// The interpreter of strategy scripts (B11): property tests. A script that
// says what a built-in allocation does runs it bit for bit; no operator reads
// after the day it is evaluated on; the selection picks what its signal says.
#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/futures_roots.hpp"
#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/construction/signal_portfolio.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/script/interpreter.hpp"
#include "quantBacktest/script/operators.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include "support/synthetic_market.hpp"

#include <chrono>
#include <cmath>
#include <numeric>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace quantBacktest::script
{

    namespace
    {

        Program compiled(const std::string &text, const CheckOptions &options = {})
        {
            const CheckResult r = compile(text, options);
            if (!r.program)
            {
                std::string message;
                for (const Diagnostic &d : r.errors)
                {
                    message += format(d) + "\n";
                }
                ADD_FAILURE() << message << text;
                return {};
            }
            return *r.program;
        }

        BacktestConfig backtest(const CostModel *costs)
        {
            BacktestConfig c;
            c.initial_capital = 1e6;
            c.costs = costs;
            return c;
        }

        // Same doubles, NaN included.
        bool identical(const std::vector<Real> &a, const std::vector<Real> &b)
        {
            return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)) == 0);
        }

        // The tables a script reads beyond prices, owned by the test.
        struct Tables
        {
            std::vector<Real> factor;
            std::vector<Real> factor2;
            std::vector<Index> fundamentalAsset;
            std::vector<Date> fundamentalFiled;
            std::vector<Real> fundamentalValue;
            // Another figure filed with the same filings.
            std::vector<Real> fundamentalValue2;
            std::vector<std::int64_t> sector;
            // Not empty: the groups change over time, one row per date, and
            // this table is given in place of `sector` (issue #69).
            std::vector<std::int64_t> sectorByDate;
            std::vector<std::uint8_t> half;
            // Not empty: the factors are given with the date each value became
            // available (issue #68), one row per date of `factorDates`.
            std::vector<Date> factorDates;
            std::vector<Date> factorAvailable;

            ScriptData data() const
            {
                ScriptData d;
                d.factors = {{"mkt_rf", factor, factorDates, factorAvailable}, {"smb", factor2, factorDates, factorAvailable}};
                d.fundamentals = {{"book_equity", fundamentalAsset, fundamentalFiled, fundamentalValue},
                                  {"shares_outstanding", fundamentalAsset, fundamentalFiled, fundamentalValue2},
                                  {"gross_profit", fundamentalAsset, fundamentalFiled, fundamentalValue},
                                  {"total_assets", fundamentalAsset, fundamentalFiled, fundamentalValue2}};
                d.groups = {sectorByDate.empty() ? GroupTable{"sector", sector} : GroupTable{"sector", sectorByDate, true}};
                d.universes = {{"half", half}};
                return d;
            }
        };

        Tables makeTables(const testing::SyntheticMarket &m, std::uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::normal_distribution<Real> normal(0.0, 0.01);
            std::uniform_int_distribution<int> lag(20, 80);
            Tables t;
            for (Index d = 0; d < m.days; ++d)
            {
                t.factor.push_back(normal(rng));
                t.factor2.push_back(normal(rng));
            }
            for (Index i = 0; i < m.assets; ++i)
            {
                for (Index q = 0; q * 63 + 63 <= m.days; ++q)
                {
                    t.fundamentalAsset.push_back(i);
                    t.fundamentalFiled.push_back(m.dates[q * 63 + static_cast<Index>(lag(rng)) % 63]);
                    t.fundamentalValue.push_back(1e3 * (1.0 + normal(rng)));
                    t.fundamentalValue2.push_back(5e2 * (1.0 + 10.0 * normal(rng)));
                }
                t.sector.push_back(static_cast<std::int64_t>(i % 3));
            }
            for (Index d = 0; d < m.days; ++d)
            {
                for (Index i = 0; i < m.assets; ++i)
                {
                    t.half.push_back((d / 50 + i) % 2 == 0 ? 1 : 0);
                }
            }
            return t;
        }

        // A classification that moves: every 40 days each asset changes group,
        // and some are in none for a while.
        Tables withMovingSectors(Tables t, Index days, Index assets)
        {
            for (Index d = 0; d < days; ++d)
            {
                for (Index i = 0; i < assets; ++i)
                {
                    const Index k = d / 40 + i;
                    t.sectorByDate.push_back(k % 11 == 10 ? -1 : static_cast<std::int64_t>((k + k / 5) % 3));
                }
            }
            return t;
        }

        // The factors published in batches, as Kenneth French's library is: the
        // values of `batch` days come out together, `lag` days after the last.
        Tables withPublishedFactors(Tables t, const testing::SyntheticMarket &m, Index batch, Index lag)
        {
            t.factorDates = m.dates;
            t.factorAvailable.clear();
            for (Index d = 0; d < m.days; ++d)
            {
                const Index out = (d / batch + 1) * batch - 1 + lag;
                t.factorAvailable.push_back(out < m.days ? m.dates[out] : m.dates.back() + static_cast<Date>(out));
            }
            return t;
        }

        const std::vector<std::string> &regressions()
        {
            static const std::vector<std::string> all{
                "beta(to=factor(\"mkt_rf\"), window=40d)",
                "beta(to=factor(\"mkt_rf\") + factor(\"smb\"), window=40d)",
                "residual_volatility([\"mkt_rf\", \"smb\"], 40d)",
                "low_idiosyncratic_volatility([\"mkt_rf\", \"smb\"], 30d)",
                "shrunk_beta(factor(\"mkt_rf\"), volatility=30d, correlation=40d, shrink=0.6)",
            };
            return all;
        }

        // Every value of the market and of the tables after day t changed,
        // and filings made after day t added or changed.
        void scrambleAfter(testing::SyntheticMarket &m, Tables &t, Index day, std::uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<Real> u(0.5, 1.5);
            for (Index d = day + 1; d < m.days; ++d)
            {
                for (Index i = 0; i < m.assets; ++i)
                {
                    for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close, &m.volume})
                    {
                        (*table)[m.at(d, i)] *= u(rng);
                    }
                    t.half[d * m.assets + i] ^= 1;
                    if (!t.sectorByDate.empty())
                    {
                        std::int64_t &g = t.sectorByDate[d * m.assets + i];
                        g = (g + 2) % 3;
                    }
                }
                t.factor[d] = u(rng) - 1.0;
                t.factor2[d] = u(rng) - 1.0;
            }
            for (Dividend &dividend : m.dividends)
            {
                if (dividend.ex_date > m.dates[day])
                {
                    dividend.amount *= u(rng);
                }
            }
            for (Index k = 0; k < t.fundamentalFiled.size(); ++k)
            {
                if (t.fundamentalFiled[k] > m.dates[day])
                {
                    t.fundamentalValue[k] *= u(rng);
                    t.fundamentalValue2[k] *= u(rng);
                }
            }
            for (Index i = 0; i < m.assets; ++i)
            {
                t.fundamentalAsset.push_back(i);
                t.fundamentalFiled.push_back(m.dates.back() + 1000);
                t.fundamentalValue.push_back(u(rng));
                t.fundamentalValue2.push_back(u(rng));
            }
        }

        // A market whose daily total returns are planted: `ret(t, i)`, the
        // closes compounding them, no dividend, open, high and low at the
        // close.
        template <class Return>
        testing::SyntheticMarket plantedMarket(Index days, Index assets, Return ret)
        {
            testing::MarketOptions options;
            options.dividends = false;
            testing::SyntheticMarket m = testing::makeMarket(days, assets, 1, options);
            for (Index i = 0; i < assets; ++i)
            {
                Real price = 100.0;
                for (Index t = 0; t < days; ++t)
                {
                    price *= t == 0 ? 1.0 : 1.0 + ret(t, i);
                    for (std::vector<Real> *table : {&m.open, &m.high, &m.low, &m.close})
                    {
                        (*table)[m.at(t, i)] = price;
                    }
                }
            }
            return m;
        }

        // One use of each operator that runs in B11, as the signal `a`, and
        // what type it has.
        struct Use
        {
            const char *expression;
            Type type;
        };

        const std::map<std::string, Use> &uses()
        {
            static const std::map<std::string, Use> table{
                {"price", {"price()", Type::Cross}},
                {"total_return", {"total_return()", Type::Cross}},
                {"volume", {"volume()", Type::Cross}},
                {"dollar_volume", {"dollar_volume()", Type::Cross}},
                {"fundamental", {"fundamental(\"book_equity\")", Type::Cross}},
                {"factor", {"factor(\"mkt_rf\")", Type::Series}},
                {"membership", {"membership(\"half\")", Type::Mask}},
                {"return", {"return(1m)", Type::Cross}},
                {"momentum", {"momentum(3m, 5d)", Type::Cross}},
                {"reversal", {"reversal(1m)", Type::Cross}},
                {"low_volatility", {"low_volatility(21d)", Type::Cross}},
                {"market_equity", {"market_equity(lag=1m)", Type::Cross}},
                {"value", {"value(5d)", Type::Cross}},
                {"grinold_alpha", {"grinold_alpha(return(1m), ic=0.05, horizon=21d, volatility=residual_volatility([\"mkt_rf\"], 40d))", Type::Cross}},
                {"profitability", {"profitability()", Type::Cross}},
                {"carry", {"carry()", Type::Cross}},
                {"low_idiosyncratic_volatility", {"low_idiosyncratic_volatility([\"mkt_rf\", \"smb\"], 30d)", Type::Cross}},
                {"volatility", {"volatility(21d)", Type::Cross}},
                {"ewma_volatility", {"ewma_volatility(10d, 40d)", Type::Cross}},
                {"beta", {"beta(to=factor(\"mkt_rf\"), window=40d)", Type::Cross}},
                {"residual_volatility", {"residual_volatility([\"mkt_rf\", \"smb\"], 40d)", Type::Cross}},
                {"shrunk_beta", {"shrunk_beta(factor(\"mkt_rf\"), volatility=30d, correlation=40d, shrink=0.6)", Type::Cross}},
                {"moving_average", {"moving_average(total_return(), 1m)", Type::Cross}},
                {"lag", {"lag(price(), 5d) / price()", Type::Cross}},
                {"rank", {"rank(total_return()) within sector", Type::Cross}},
                {"zscore", {"zscore(volume())", Type::Cross}},
                {"winsorize", {"winsorize(total_return(), 10%)", Type::Cross}},
                {"demean", {"demean(price(), within=sector)", Type::Cross}},
                {"neutralize", {"neutralize(total_return(), by=lag(total_return(), 1d))", Type::Cross}},
                {"top", {"top(total_return(), 30%)", Type::Mask}},
                {"bottom", {"bottom(volume(), 3, within=sector)", Type::Mask}},
                {"quantile", {"quantile(price(), 2, of=4)", Type::Mask}},
                {"where", {"where(price(), membership(\"half\"))", Type::Cross}},
                {"min_price", {"min_price(100)", Type::Mask}},
                {"min_dollar_volume", {"min_dollar_volume(5e7, 10d)", Type::Mask}},
            };
            return table;
        }

        std::string scriptFor(const Use &use)
        {
            std::string portfolio;
            switch (use.type)
            {
                case Type::Mask:
                    portfolio = "equal_weight(where=a, window=21d)";
                    break;
                case Type::Series:
                    portfolio = "long_short(price() * a, long=top 50%, window=21d)";
                    break;
                default:
                    portfolio = "long_short(a, long=top 50%, window=21d)";
            }
            return "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal a = " + std::string(use.expression) + "\nportfolio " + portfolio + "\n";
        }

        std::vector<Real> valuesAt(const Program &p, const testing::SyntheticMarket &m, const Tables &t, Index day, Type type)
        {
            MarketData data = m.data();
            // A curve for carry(), read from the closes of its own row: the
            // next contract of an asset is the close of its neighbour.
            std::vector<CurvePoint> curve(m.days * m.assets);
            for (Index s = 0; s < m.days; ++s)
            {
                for (Index i = 0; i < m.assets; ++i)
                {
                    curve[s * m.assets + i] = {m.close[m.at(s, i)], m.close[m.at(s, (i + 1) % m.assets)], m.dates[s] + 30, m.dates[s] + 120};
                }
            }
            data.curve = curve;
            const EventIndex events(data);
            const MarketView view(data, events, day);
            const ScriptData tables = t.data();
            if (type == Type::Series)
            {
                return {evaluate_series(p, "a", view, tables, 252.0)};
            }
            return evaluate(p, "a", view, tables, 252.0);
        }

    } // namespace

    TEST(ScriptInterpreter, EveryOperatorReadsNothingAfterItsDay)
    {
        // A new operator cannot be merged without its use here.
        for (const OperatorSpec &o : operators())
        {
            if (o.context == Context::Expression && o.available())
            {
                EXPECT_EQ(uses().count(o.name), 1u) << o.name << " has no no-future test";
            }
        }
        const testing::SyntheticMarket market = testing::makeMarket(260, 9, 7);
        const Tables tables = makeTables(market, 8);
        for (const auto &[name, use] : uses())
        {
            const Program p = compiled(scriptFor(use));
            for (const Index day : {Index{120}, Index{199}, Index{258}})
            {
                const std::vector<Real> before = valuesAt(p, market, tables, day, use.type);
                testing::SyntheticMarket other = market;
                Tables otherTables = tables;
                scrambleAfter(other, otherTables, day, day);
                EXPECT_TRUE(identical(before, valuesAt(p, other, otherTables, day, use.type))) << name << " on day " << day;
                // And it says something: not every value is undefined.
                bool defined = false;
                for (const Real x : before)
                {
                    defined = defined || !std::isnan(x);
                }
                EXPECT_TRUE(defined) << name << " on day " << day;
            }
        }
    }

    // Issue #69: a reclassification dated after the day cannot move what is
    // read on it, for every operator taken within groups.
    TEST(ScriptInterpreter, GroupsByDateAreReadOnTheirDay)
    {
        const testing::SyntheticMarket market = testing::makeMarket(260, 12, 7);
        const Tables tables = withMovingSectors(makeTables(market, 8), market.days, market.assets);
        const std::vector<Use> within{
            {"rank(total_return()) within sector", Type::Cross},
            {"zscore(volume(), within=sector)", Type::Cross},
            {"winsorize(total_return(), 30%, within=sector)", Type::Cross},
            {"demean(price(), within=sector)", Type::Cross},
            {"neutralize(total_return(), by=sector)", Type::Cross},
            {"top(total_return(), 30%, within=sector)", Type::Mask},
            {"bottom(volume(), 1, within=sector)", Type::Mask},
            {"quantile(price(), 2, of=2, within=sector)", Type::Mask},
            {"lag(rank(price(), within=sector), 1m)", Type::Cross},
            {"moving_average(demean(price(), within=sector), 60d)", Type::Cross},
        };
        for (const Use &use : within)
        {
            const Program p = compiled(scriptFor(use));
            for (const Index day : {Index{120}, Index{199}, Index{258}})
            {
                const std::vector<Real> before = valuesAt(p, market, tables, day, use.type);
                testing::SyntheticMarket other = market;
                Tables otherTables = tables;
                scrambleAfter(other, otherTables, day, day);
                EXPECT_TRUE(identical(before, valuesAt(p, other, otherTables, day, use.type))) << use.expression << " on day " << day;
            }
        }
        // The row of the day is the one read: the group means are zero within
        // the classification in force that day, not within another day's.
        const Program demeaned = compiled(scriptFor({"demean(price(), within=sector)", Type::Cross}));
        for (const Index day : {Index{39}, Index{40}, Index{200}})
        {
            const std::vector<Real> x = valuesAt(demeaned, market, tables, day, Type::Cross);
            const std::span<const std::int64_t> today = std::span<const std::int64_t>(tables.sectorByDate).subspan(day * market.assets, market.assets);
            std::map<std::int64_t, Real> sums;
            std::map<std::int64_t, Real> levels;
            for (Index i = 0; i < market.assets; ++i)
            {
                ASSERT_EQ(std::isnan(x[i]), today[i] < 0);
                if (today[i] >= 0)
                {
                    sums[today[i]] += x[i];
                    levels[today[i]] += market.close[market.at(day, i)];
                }
            }
            ASSERT_GT(sums.size(), 1u);
            for (const auto &[group, sum] : sums)
            {
                // Rounding of the sum of at most 12 prices.
                EXPECT_LE(std::abs(sum), 12.0 * std::numeric_limits<Real>::epsilon() * levels[group]);
            }
        }
    }

    // Issue #68: a factor value whose availability date is after the day
    // cannot move what is read on it, even when its own date is before.
    TEST(ScriptInterpreter, AFactorIsReadFromTheDateItBecameAvailable)
    {
        const testing::SyntheticMarket market = testing::makeMarket(260, 9, 7);
        const Tables tables = withPublishedFactors(makeTables(market, 8), market, 20, 25);
        std::vector<std::string> expressions = regressions();
        expressions.push_back("lag(beta(factor(\"mkt_rf\"), 40d), 10d)");
        expressions.push_back("moving_average(beta(factor(\"mkt_rf\"), 40d), 10d)");
        expressions.push_back("beta(to=moving_average(lag(factor(\"mkt_rf\"), 2d), 3d), window=40d)");
        expressions.push_back("price() * lag(factor(\"mkt_rf\"), 60d)");
        for (const std::string &expression : expressions)
        {
            const Program p = compiled(scriptFor({expression.c_str(), Type::Cross}));
            for (const Index day : {Index{150}, Index{199}, Index{258}})
            {
                const std::vector<Real> before = valuesAt(p, market, tables, day, Type::Cross);
                EXPECT_FALSE(std::any_of(before.begin(), before.end(), [](Real x)
                                         { return std::isnan(x); }))
                    << expression << " on day " << day;
                testing::SyntheticMarket other = market;
                Tables unpublished = tables;
                scrambleAfter(other, unpublished, day, day);
                Index past = 0;
                for (Index d = 0; d <= day; ++d)
                {
                    if (tables.factorAvailable[d] > market.dates[day])
                    {
                        unpublished.factor[d] = 0.5;
                        unpublished.factor2[d] = -0.5;
                        ++past;
                    }
                }
                ASSERT_GE(past, 25u); // values of days before the decision
                EXPECT_TRUE(identical(before, valuesAt(p, other, unpublished, day, Type::Cross))) << expression << " on day " << day;
            }
        }
        // A lagged beta is the one computed on its own day, with what had been
        // published then: not with the values published since.
        const Program beta = compiled(scriptFor({"beta(factor(\"mkt_rf\"), 40d)", Type::Cross}));
        const Program lagged = compiled(scriptFor({"lag(beta(factor(\"mkt_rf\"), 40d), 10d)", Type::Cross}));
        for (Index day = 150; day < 190; ++day)
        {
            EXPECT_TRUE(identical(valuesAt(lagged, market, tables, day, Type::Cross), valuesAt(beta, market, tables, day - 10, Type::Cross))) << day;
        }
        // The value of the day itself is not known on it.
        const Program today = compiled(scriptFor({"factor(\"mkt_rf\")", Type::Series}));
        EXPECT_TRUE(std::isnan(valuesAt(today, market, tables, 200, Type::Series).front()));
    }

    // The regression reads the returns of the assets on the days of the
    // factor: published `lag` days late, it is the regression of `lag` days
    // earlier, bit for bit; published on its day, it is the plain form.
    TEST(ScriptInterpreter, APublicationLagMovesTheWholeWindow)
    {
        const testing::SyntheticMarket market = testing::makeMarket(260, 9, 7);
        const Tables plain = makeTables(market, 8);
        const Index lag = 30;
        Tables late = plain;
        late.factorDates = market.dates;
        for (Index d = 0; d < market.days; ++d)
        {
            late.factorAvailable.push_back(d + lag < market.days ? market.dates[d + lag] : market.dates.back() + 1);
        }
        Tables sameDay = plain;
        sameDay.factorDates = market.dates;
        sameDay.factorAvailable = market.dates;
        // A value of a day given twice is a revision, read from its own date.
        Tables revised = sameDay;
        for (Index d = 0; d < market.days; ++d)
        {
            revised.factor.push_back(revised.factor[d] + 0.001 * static_cast<Real>(d % 3));
            revised.factor2.push_back(revised.factor2[d]);
            revised.factorDates.push_back(market.dates[d]);
            revised.factorAvailable.push_back(market.dates[200]);
        }
        for (Index d = 200; d < market.days; ++d)
        {
            revised.factorAvailable[market.days + d] = market.dates[d] + 400;
        }
        const ScriptData data = late.data();
        for (const std::string &expression : regressions())
        {
            const Program p = compiled(scriptFor({expression.c_str(), Type::Cross}));
            for (const Index day : {Index{100}, Index{199}, Index{258}})
            {
                EXPECT_TRUE(identical(valuesAt(p, market, late, day, Type::Cross), valuesAt(p, market, plain, day - lag, Type::Cross))) << expression;
                EXPECT_TRUE(identical(valuesAt(p, market, sameDay, day, Type::Cross), valuesAt(p, market, plain, day, Type::Cross))) << expression;
            }
            EXPECT_TRUE(identical(valuesAt(p, market, revised, 199, Type::Cross), valuesAt(p, market, plain, 199, Type::Cross))) << expression;
            EXPECT_FALSE(identical(valuesAt(p, market, revised, 200, Type::Cross), valuesAt(p, market, plain, 200, Type::Cross))) << expression;
            // The earliest day read moves with the window, and the warm-up
            // waits for enough published days.
            const MarketData m = market.data();
            const EventIndex events(m);
            const MarketView view(m, events, 150);
            const MarketView earlier(m, events, 150 - lag);
            EXPECT_EQ(reach(p, "a", view, data), reach(p, "a", earlier, plain.data())) << expression;
            EXPECT_LT(reach(p, "a", MarketView(m, events, 50), data), 0) << expression;
        }
    }

    // A day without a value (a hole, or a NaN) is left out of the window, for
    // the factor and for the assets: the planted slope is recovered exactly.
    TEST(ScriptInterpreter, ADayWithoutAFactorValueIsLeftOutOfTheWindow)
    {
        const Index days = 200;
        Tables t = makeTables(testing::makeMarket(days, 4, 3), 5);
        const std::vector<Real> factor = t.factor;
        const testing::SyntheticMarket market =
            plantedMarket(days, 4, [&](Index d, Index i)
                          { return (0.5 + 0.5 * static_cast<Real>(i)) * factor[d]; });
        t.factor.clear();
        t.factor2.clear();
        for (Index d = 0; d < days; ++d)
        {
            if (d % 7 == 3)
            {
                continue;
            }
            t.factor.push_back(d % 7 == 5 ? std::numeric_limits<Real>::quiet_NaN() : factor[d]);
            t.factor2.push_back(factor[d]);
            t.factorDates.push_back(market.dates[d]);
            t.factorAvailable.push_back(market.dates[d] + 45);
        }
        const Program p = compiled(scriptFor({"beta(factor(\"mkt_rf\"), 40d)", Type::Cross}));
        MarketData data = market.data();
        data.cash_rate = {};
        const EventIndex events(data);
        const std::vector<Real> beta = evaluate(p, "a", MarketView(data, events, 180), t.data(), 252.0);
        for (Index i = 0; i < 4; ++i)
        {
            // Each return carries the rounding of a ratio of prices, 1e-16 on
            // a factor of 1e-2: 1e-14 relative.
            EXPECT_NEAR(beta[i], 0.5 + 0.5 * static_cast<Real>(i), 1e-13);
        }
    }

    TEST(ScriptInterpreter, ANamedSignalIsItsExpansion)
    {
        // A named signal (B12) is written with the operators of B11: it gives,
        // bit for bit, the same values as its construction written by hand, on
        // every day, and the same warm-up.
        const testing::SyntheticMarket m = testing::makeMarket(200, 6, 11);
        const Tables t = makeTables(m, 12);
        const std::vector<std::pair<std::string, std::string>> pairs{
            {"reversal(1m)", "-return(1m)"},
            {"reversal(5d)", "-return(5d)"},
            {"low_volatility(21d)", "-volatility(21d)"},
            {"low_idiosyncratic_volatility([\"mkt_rf\", \"smb\"], 21d)", "-residual_volatility([\"mkt_rf\", \"smb\"], 21d)"},
        };
        for (const auto &[named, written] : pairs)
        {
            const Program a = compiled(scriptFor({named.c_str(), Type::Cross}));
            const Program b = compiled(scriptFor({written.c_str(), Type::Cross}));
            EXPECT_EQ(describe(a.warm_up), describe(b.warm_up)) << named;
            for (const Index day : {Index{0}, Index{20}, Index{21}, Index{22}, Index{150}, Index{199}})
            {
                EXPECT_TRUE(identical(valuesAt(a, m, t, day, Type::Cross), valuesAt(b, m, t, day, Type::Cross))) << named << " on day " << day;
            }
            // The canonical form keeps the name: the fingerprint says which
            // construction was asked for.
            EXPECT_NE(canonical(a), canonical(b)) << named;
        }
    }

    TEST(ScriptInterpreter, NestedAndSharedExpressionsAreReadOncePerDay)
    {
        const testing::SyntheticMarket m = testing::makeMarket(200, 6, 11);
        const Tables t = makeTables(m, 12);
        const std::string head = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\n";
        const std::string tail = "portfolio long_short(a, long=top 50%, window=21d)\n";

        // An average of averages is, bit for bit, the one written level by
        // level, and costs one window per day and level: read once per path,
        // this one would take 20^6 evaluations.
        constexpr int kLevels = 6;
        std::string nested = "total_return()";
        std::string named = head + "signal s0 = total_return()\n";
        for (int k = 1; k <= kLevels; ++k)
        {
            nested = "moving_average(" + nested + ", 20d)";
            named += "signal " + (k == kLevels ? std::string("a") : "s" + std::to_string(k)) + " = moving_average(s" + std::to_string(k - 1) + ", 20d)\n";
        }
        const std::vector<Real> values = valuesAt(compiled(scriptFor({nested.c_str(), Type::Cross})), m, t, 199, Type::Cross);
        EXPECT_FALSE(std::isnan(values[0]));
        EXPECT_TRUE(identical(values, valuesAt(compiled(named + tail), m, t, 199, Type::Cross)));

        // Signals that each read the one before it twice: 2^60 paths, 61
        // declarations. The value is 2^60 times the first, and the earliest day
        // read is the same as with one path.
        std::string doubled = head + "signal s0 = total_return()\n";
        for (int k = 1; k <= 60; ++k)
        {
            const std::string before = "s" + std::to_string(k - 1);
            doubled += "signal " + (k == 60 ? std::string("a") : "s" + std::to_string(k)) + " = lag(" + before + ", 1d) + lag(" + before + ", 1d)\n";
        }
        const Program p = compiled(doubled + tail);
        const std::vector<Real> first = valuesAt(compiled(scriptFor({"lag(total_return(), 60d)", Type::Cross})), m, t, 199, Type::Cross);
        const std::vector<Real> last = valuesAt(p, m, t, 199, Type::Cross);
        for (Index i = 0; i < m.assets; ++i)
        {
            EXPECT_EQ(last[i], std::ldexp(first[i], 60));
        }
        const MarketData data = m.data();
        const EventIndex events(data);
        EXPECT_EQ(reach(p, "a", MarketView(data, events, 199), t.data()), 199 - 61);
    }

    TEST(ScriptInterpreter, FundamentalsAreReadAsOfTheirFilingDate)
    {
        testing::SyntheticMarket m = testing::makeMarket(30, 2, 1);
        Tables t = makeTables(m, 2);
        t.fundamentalAsset = {0, 0, 1};
        t.fundamentalFiled = {m.dates[5], m.dates[10], m.dates[20]};
        t.fundamentalValue = {1.0, 2.0, 3.0};
        t.fundamentalValue2 = {1.0, 1.0, 1.0};
        const Program p = compiled(scriptFor({"fundamental(\"book_equity\")", Type::Cross}));
        const auto at = [&](Index day)
        { return valuesAt(p, m, t, day, Type::Cross); };
        EXPECT_TRUE(std::isnan(at(4)[0]));
        EXPECT_EQ(at(5)[0], 1.0); // filed that day: known after its close
        EXPECT_EQ(at(9)[0], 1.0);
        EXPECT_EQ(at(10)[0], 2.0);
        EXPECT_TRUE(std::isnan(at(19)[1]));
        EXPECT_EQ(at(20)[1], 3.0);
        // Two values filed the same day for the same asset: refused.
        t.fundamentalFiled = {m.dates[5], m.dates[5], m.dates[20]};
        EXPECT_THROW(at(25), Error);
    }

    // One asset whose shares outstanding are filed on day 10 (and once before
    // the data), the others with none.
    Tables sharesFiledOnDay10(const testing::SyntheticMarket &m)
    {
        Tables t = makeTables(m, 3);
        t.fundamentalAsset = {0, 0, 1};
        t.fundamentalFiled = {m.dates[10], m.dates[25], m.dates[0] - 3};
        t.fundamentalValue = {-50.0, 4e3, 9e3};
        t.fundamentalValue2 = {1e3, 1.25e3, 2e3};
        return t;
    }

    TEST(ScriptInterpreter, TheMarketEquityIsInvariantToSplits)
    {
        // Splitting a share changes the close and the count, not what the
        // company is worth: on the day of the filing (the count of a cover
        // page predates it), between filings, and across a lag.
        const testing::SyntheticMarket m = testing::makeMarket(60, 2, 5);
        const Tables t = sharesFiledOnDay10(m);
        for (const char *expression : {"market_equity()", "market_equity(lag=5d)", "market_equity(lag=1m)"})
        {
            const Program p = compiled(scriptFor({expression, Type::Cross}));
            testing::SyntheticMarket split = m;
            split.addSplit(0, 10, 2.0);
            split.addSplit(0, 18, 4.0);
            split.addSplit(0, 40, 0.5);
            // The filing of day 25 counts the shares after the two splits.
            Tables splitTables = t;
            splitTables.fundamentalValue2[1] *= 8.0;
            for (Index day = 0; day < m.days; ++day)
            {
                EXPECT_TRUE(identical(valuesAt(p, m, t, day, Type::Cross), valuesAt(p, split, splitTables, day, Type::Cross))) << expression << " on day " << day;
            }
        }
        // Without split: shares times close, from the filing on; nothing
        // before it, and nothing from a filing older than the data.
        const Program p = compiled(scriptFor({"market_equity()", Type::Cross}));
        EXPECT_TRUE(std::isnan(valuesAt(p, m, t, 9, Type::Cross)[0]));
        EXPECT_EQ(valuesAt(p, m, t, 10, Type::Cross)[0], 1e3 * m.close[m.at(10, 0)]);
        EXPECT_EQ(valuesAt(p, m, t, 30, Type::Cross)[0], 1.25e3 * m.close[m.at(30, 0)]);
        EXPECT_TRUE(std::isnan(valuesAt(p, m, t, 30, Type::Cross)[1]));
    }

    TEST(ScriptInterpreter, ValueAndProfitabilityFollowTheirPapers)
    {
        const testing::SyntheticMarket m = testing::makeMarket(60, 2, 5);
        const Tables t = sharesFiledOnDay10(m);
        // Book over market equity measured `price_lag` earlier; a negative
        // book equity is left out (Fama and French 1993).
        const Program value = compiled(scriptFor({"value(5d)", Type::Cross}));
        EXPECT_TRUE(std::isnan(valuesAt(value, m, t, 20, Type::Cross)[0]));
        EXPECT_EQ(valuesAt(value, m, t, 30, Type::Cross)[0], 4e3 / (1.25e3 * m.close[m.at(25, 0)]));
        EXPECT_EQ(valuesAt(value, m, t, 31, Type::Cross)[0], 4e3 / (1.25e3 * m.close[m.at(26, 0)]));
        // The shares of the filing known on the day of the price.
        EXPECT_EQ(valuesAt(value, m, t, 27, Type::Cross)[0], 4e3 / (1e3 * m.close[m.at(22, 0)]));
        // Gross profits over total assets, as of the latest filing.
        const Program profitability = compiled(scriptFor({"profitability()", Type::Cross}));
        EXPECT_EQ(valuesAt(profitability, m, t, 26, Type::Cross)[0], 4e3 / 1.25e3);
        EXPECT_EQ(valuesAt(profitability, m, t, 26, Type::Cross)[1], 9e3 / 2e3);
    }

    TEST(ScriptInterpreter, MonthsFollowTheCalendarOfTheData)
    {
        const testing::SyntheticMarket m = testing::makeMarket(200, 3, 4);
        const Tables t = makeTables(m, 5);
        const Program lagged = compiled(scriptFor({"lag(price(), 1m)", Type::Cross}));
        const Index day = 150;
        // The last trading day on or before the same day a month earlier.
        const std::chrono::year_month_day today{std::chrono::sys_days{std::chrono::days{m.dates[day]}}};
        const Date target = static_cast<Date>(std::chrono::sys_days{today - std::chrono::months{1}}.time_since_epoch().count());
        Index expected = 0;
        while (expected + 1 < m.days && m.dates[expected + 1] <= target)
        {
            ++expected;
        }
        const std::vector<Real> values = valuesAt(lagged, m, t, day, Type::Cross);
        for (Index i = 0; i < m.assets; ++i)
        {
            EXPECT_EQ(values[i], m.close[m.at(expected, i)]);
        }
        // The momentum skips calendar months: from 3 months ago to 5 days ago.
        const Program momentum = compiled(scriptFor({"momentum(3m, 5d)", Type::Cross}));
        const Program pieces = compiled(scriptFor({"lag(price(), 5d) / lag(price(), 3m)", Type::Cross}));
        const std::vector<Real> a = valuesAt(momentum, m, t, day, Type::Cross);
        const std::vector<Real> b = valuesAt(pieces, m, t, day, Type::Cross);
        testing::SyntheticMarket noDividends = m;
        noDividends.dividends.clear();
        const std::vector<Real> c = valuesAt(momentum, noDividends, t, day, Type::Cross);
        for (Index i = 0; i < m.assets; ++i)
        {
            // Without dividends, the total return is the ratio of the closes.
            EXPECT_NEAR(c[i], b[i] - 1.0, 1e-12);
            EXPECT_GE(a[i], c[i] - 1e-12);
        }
    }

    TEST(ScriptInterpreter, TheBuiltInMethodsRunBitForBit)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 6, 11);
        const MarketData data = market.data();
        const ProportionalCost cost(0.0005);
        const struct
        {
            const char *portfolio;
            AllocationMethod method;
            CovarianceEstimator covariance;
            Real max_weight;
        } cases[] = {
            {"equal_weight(window=60d)", AllocationMethod::EqualWeight, CovarianceEstimator::LedoitWolf, 1.0},
            {"minimum_variance(window=60d, covariance=sample, max_weight=40%)", AllocationMethod::MinimumVariance, CovarianceEstimator::Sample, 0.4},
            {"maximum_sharpe(window=60d, max_weight=50%)", AllocationMethod::MaximumSharpe, CovarianceEstimator::LedoitWolf, 0.5},
            {"risk_parity(window=60d)", AllocationMethod::RiskParity, CovarianceEstimator::LedoitWolf, 1.0},
        };
        for (const auto &c : cases)
        {
            const std::string text = std::string("strategy \"t\"\nuniverse all\n") +
                                     "schedule rebalance every(20d), cooldown 3d, min_trade 1%, drift(absolute=5%, action=to_band_edge)\n" + "portfolio " +
                                     c.portfolio + "\n" + "overlay target_volatility(12%, estimator=ewma(0.94, 40d), band=20%)\n" + "costs proportional(5bp)\n";
            const Program program = compiled(text);
            const ScriptPlan plan = script::plan(program, {}, data.assets, data.dates, 252.0);

            AllocationConfig built;
            built.method = c.method;
            built.covariance = c.covariance;
            built.lookback = 60;
            built.max_weight = c.max_weight;
            built.rebalancing = every_n_days(20);
            built.rebalancing.cooldown = 3;
            built.rebalancing.min_trade = 0.01;
            built.rebalancing.drift = DriftBand{0.05, std::numeric_limits<Real>::quiet_NaN(), DriftAction::ToBandEdge};
            built.rebalancing.volatility_target = VolatilityTarget{0.12, 0.2, 1.0};
            built.rebalancing.volatility = VolatilityModel{VolatilityEstimator::Ewma, 40, 0.94};

            EXPECT_EQ(plan.proportional_cost, 0.0005);
            EXPECT_EQ(plan.allocation.selection, nullptr);
            const ComparedRuns scripted = run_with_comparisons(data, plan.allocation, backtest(&cost));
            const ComparedRuns reference = run_with_comparisons(data, built, backtest(&cost));
            EXPECT_TRUE(identical(scripted.strategy.value, reference.strategy.value)) << c.portfolio;
            EXPECT_TRUE(identical(scripted.strategy.shares, reference.strategy.shares)) << c.portfolio;
            EXPECT_EQ(scripted.allocations.size(), reference.allocations.size()) << c.portfolio;
        }
    }

    TEST(ScriptInterpreter, TheRealizedScalingsRunTheEngineRuleBitForBit)
    {
        // volatility_managed and risk_managed are the scaling by the realized
        // volatility of the engine (B12), and their warm-up holds the window.
        const testing::SyntheticMarket market = testing::makeMarket(400, 6, 13);
        const MarketData data = market.data();
        const ProportionalCost cost(0.0005);
        for (const auto &[overlay, power] : {std::pair{"volatility_managed(10%, 21d, max_gross=100%)", 2}, std::pair{"risk_managed(12%, 126d, 100%)", 1}})
        {
            const std::string text = std::string("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio minimum_variance(window=60d)\noverlay ") +
                                     overlay + "\n";
            const Program program = compiled(text);
            EXPECT_EQ(describe(program.warm_up), power == 2 ? "81 trading days" : "186 trading days");
            const ScriptPlan plan = script::plan(program, {}, data.assets, data.dates, 252.0);
            AllocationConfig built;
            built.method = AllocationMethod::MinimumVariance;
            built.lookback = 60;
            built.rebalancing.calendar.rule = CalendarRule::FirstDayOfMonth;
            built.rebalancing.realized_scaling = RealizedScaling{power == 2 ? 0.1 : 0.12, power == 2 ? Index{21} : Index{126}, power, power == 2, 1.0};
            const ComparedRuns scripted = run_with_comparisons(data, plan.allocation, backtest(&cost));
            const ComparedRuns reference = run_with_comparisons(data, built, backtest(&cost));
            EXPECT_TRUE(identical(scripted.strategy.value, reference.strategy.value)) << overlay;
            ASSERT_FALSE(scripted.allocations.empty()) << overlay;
            EXPECT_EQ(scripted.allocations.size(), reference.allocations.size()) << overlay;
            EXPECT_EQ(scripted.allocations.front().reasons.back().cause, RebalanceCause::PortfolioVolatility) << overlay;
        }
    }

    // ADR-022: the script of the pairs runs the allocation of the engine, bit
    // for bit, and its first decision waits for its formation period.
    TEST(ScriptInterpreter, ThePairsRunTheEngineRuleBitForBit)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 12, 17);
        const std::vector<Real> borrow(market.days, 0.01 / 252.0);
        MarketData data = market.data();
        data.borrow_rate = borrow;
        const ProportionalCost cost(0.0005);
        BacktestConfig config = backtest(&cost);
        config.allow_short = true;
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string anchor = format_date(market.dates[70]);
        const struct
        {
            std::string schedule;
            std::string parameters;
            CalendarSchedule calendar;
            PairsConfig pairs;
            std::string warm_up;
        } cases[] = {
            {"monthly", "formation=3m, trading=4, pairs=3, open_at=1.5, normalized=formation", {CalendarRule::FirstDayOfMonth, 0, std::nullopt}, {{3, true}, 4, 3, 1.5, PairNormalization::Formation}, "3 months"},
            {"every(15d, anchor=\"" + anchor + "\")", "formation=60d, trading=2, pairs=4, open_at=1, normalized=trading", {CalendarRule::EveryNDays, 15, market.dates[70]}, {{60, false}, 2, 4, 1.0, PairNormalization::Trading}, "60 trading days"},
        };
        for (const auto &c : cases)
        {
            const Program program = compiled("strategy \"t\"\nuniverse all\nschedule rebalance " + c.schedule + "\nportfolio pairs_distance(" + c.parameters +
                                                 ", end=next_rebalancing, first=fixed_share, outside=close, shared=reset)\non_undefined hold\n",
                                             shorts);
            EXPECT_EQ(describe(program.warm_up), c.warm_up);
            const ScriptPlan plan = script::plan(program, {}, data.assets, data.dates, 252.0);
            AllocationConfig built;
            built.method = AllocationMethod::PairsDistance;
            built.pairs = c.pairs;
            built.rebalancing = RebalancePolicy{};
            built.rebalancing.calendar = c.calendar;
            built.on_undefined = OnUndefined::Hold;
            const ComparedRuns scripted = run_with_comparisons(data, plan.allocation, config);
            const ComparedRuns reference = run_with_comparisons(data, built, config);
            EXPECT_TRUE(identical(scripted.strategy.value, reference.strategy.value)) << c.schedule;
            EXPECT_TRUE(identical(scripted.strategy.shares, reference.strategy.shares)) << c.schedule;
            EXPECT_TRUE(identical(scripted.equal_weight.value, reference.equal_weight.value)) << c.schedule;
            EXPECT_EQ(scripted.description, reference.description) << c.schedule;
            ASSERT_EQ(scripted.pairs.size(), reference.pairs.size()) << c.schedule;
            ASSERT_FALSE(scripted.pairs.empty()) << c.schedule;
            EXPECT_GT(std::count_if(scripted.pairs.begin(), scripted.pairs.end(), [](const PairRecord &p)
                                    { return !p.openings.empty(); }),
                      5)
                << c.schedule;

            // The first formation has its whole period behind it.
            const Index first = static_cast<Index>(std::find(market.dates.begin(), market.dates.end(), scripted.pairs.front().formed) - market.dates.begin());
            EXPECT_NE(period_base(data.dates, first, c.pairs.formation), npos);
            for (Index t = 0; t < first; ++t)
            {
                EXPECT_FALSE(calendar_fires(c.calendar, data.dates, t) && period_base(data.dates, t, c.pairs.formation) != npos) << t;
            }
        }
        // Data that end before the first formation, and an absurd period.
        const Program long_period = compiled("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio pairs_distance(formation=24m, trading=4, pairs=3, "
                                             "open_at=2, normalized=formation, end=next_rebalancing, first=fixed_share, outside=close, shared=reset)\n",
                                             shorts);
        EXPECT_THROW(script::plan(long_period, {}, data.assets, data.dates, 252.0), Error);
        const Program absurd = compiled("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio pairs_distance(formation=500000m, trading=4, pairs=3, "
                                        "open_at=2, normalized=formation, end=next_rebalancing, first=fixed_share, outside=close, shared=reset)\n",
                                        shorts);
        EXPECT_THROW(script::plan(absurd, {}, data.assets, data.dates, 252.0), Error);
    }

    // ADR-026: the script of the residuals runs the allocation of the engine,
    // bit for bit, its two tables given once or by date.
    TEST(ScriptInterpreter, TheResidualsRunTheEngineRuleBitForBit)
    {
        const testing::SyntheticMarket market = testing::makeMarket(300, 14, 17);
        const std::vector<Real> borrow(market.days, 0.01 / 252.0);
        MarketData data = market.data();
        data.borrow_rate = borrow;
        const ProportionalCost cost(0.0005);
        BacktestConfig config = backtest(&cost);
        config.allow_short = true;
        CheckOptions shorts;
        shorts.allow_short = true;
        std::vector<std::int64_t> sector, etf, sectorByDate;
        for (std::int64_t i = 0; i < 14; ++i)
        {
            sector.push_back(i < 2 ? -1 : i % 2);
            etf.push_back(i < 2 ? i : -1);
        }
        for (Index t = 0; t < market.days; ++t)
        {
            sectorByDate.insert(sectorByDate.end(), sector.begin(), sector.end());
            // The third stock changes sector on the way.
            sectorByDate[t * 14 + 2] = t < 150 ? 0 : 1;
        }
        const Program program = compiled("strategy \"t\"\nuniverse all\nschedule rebalance none\nportfolio stat_arb_residual(sectors=sector, hedges=etf, "
                                         "window=40d, reversion=20d, open_long=1, close_long=0.4, open_short=1.1, close_short=0.6, mean=own, hedge=opening, "
                                         "size=3%)\n",
                                         shorts);
        EXPECT_EQ(describe(program.warm_up), "40 trading days");
        for (const bool byDate : {false, true})
        {
            ScriptData tables;
            tables.groups = {byDate ? GroupTable{"sector", sectorByDate, true} : GroupTable{"sector", sector}, {"etf", etf}};
            const ScriptPlan plan = script::plan(program, tables, data.assets, data.dates, 252.0);
            AllocationConfig built;
            built.method = AllocationMethod::StatArbResidual;
            built.rebalancing = RebalancePolicy{};
            built.residuals = ResidualConfig{40, 20.0, 1.0, 1.1, 0.4, 0.6, false, 0.03, byDate ? sectorByDate : sector, byDate, etf, false};
            const ComparedRuns scripted = run_with_comparisons(data, plan.allocation, config);
            const ComparedRuns reference = run_with_comparisons(data, built, config);
            EXPECT_TRUE(identical(scripted.strategy.value, reference.strategy.value));
            EXPECT_TRUE(identical(scripted.strategy.shares, reference.strategy.shares));
            EXPECT_TRUE(identical(scripted.equal_weight.value, reference.equal_weight.value));
            EXPECT_EQ(scripted.description, reference.description);
            EXPECT_GT(scripted.residuals.size(), 20u);
            EXPECT_GE(scripted.allocations.front().date, market.dates[40]);
            EXPECT_EQ(std::any_of(scripted.residuals.begin(), scripted.residuals.end(), [](const ResidualRecord &p)
                                  { return p.stock == 2 && p.hedge == 1; }),
                      byDate);
        }
        // On principal components, with a hedge set every day.
        {
            const Program components = compiled("strategy \"t\"\nuniverse all\nschedule rebalance none\nportfolio stat_arb_pca(hedges=etf, correlation=50d, "
                                                "components=3, window=40d, reversion=20d, open_long=1, close_long=0.4, open_short=1.1, close_short=0.6, "
                                                "mean=centered, hedge=daily, size=3%)\n",
                                                shorts);
            EXPECT_EQ(describe(components.warm_up), "50 trading days");
            std::vector<std::int64_t> market_etf(14, -1);
            market_etf[1] = 0;
            ScriptData tables;
            tables.groups = {{"etf", market_etf}};
            EXPECT_THROW(script::plan(components, tables, data.assets, data.dates.first(50), 252.0), Error);
            EXPECT_NO_THROW(script::plan(components, tables, data.assets, data.dates.first(51), 252.0));
            const ScriptPlan plan = script::plan(components, tables, data.assets, data.dates, 252.0);
            AllocationConfig built;
            built.method = AllocationMethod::StatArbResidual;
            built.rebalancing = RebalancePolicy{};
            built.residuals = ResidualConfig{40, 20.0, 1.0, 1.1, 0.4, 0.6, true, 0.03, {}, false, market_etf, false, true, 3, 50};
            const ComparedRuns scripted = run_with_comparisons(data, plan.allocation, config);
            const ComparedRuns reference = run_with_comparisons(data, built, config);
            EXPECT_TRUE(identical(scripted.strategy.value, reference.strategy.value));
            EXPECT_TRUE(identical(scripted.equal_weight.value, reference.equal_weight.value));
            EXPECT_EQ(scripted.description, reference.description);
            EXPECT_GT(scripted.residuals.size(), 20u);
            EXPECT_GE(scripted.allocations.front().date, market.dates[50]);
        }
        // A table that is not given, and data shorter than the window.
        ScriptData missing;
        missing.groups = {{"sector", sector}};
        EXPECT_THROW(script::plan(program, missing, data.assets, data.dates, 252.0), Error);
        missing.groups.push_back({"etf", etf});
        EXPECT_THROW(script::plan(program, missing, data.assets, data.dates.first(40), 252.0), Error);
        EXPECT_NO_THROW(script::plan(program, missing, data.assets, data.dates.first(41), 252.0));
    }

    TEST(ScriptInterpreter, TheLongLegHoldsWhatTheScoreSelects)
    {
        const testing::SyntheticMarket market = testing::makeMarket(300, 10, 3);
        const MarketData data = market.data();
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                 "portfolio long_short(mom, long=top 30%, window=21d)\n";
        const Program program = compiled(text);
        const ScriptPlan plan = script::plan(program, {}, data.assets, data.dates, 252.0);
        ASSERT_NE(plan.allocation.selection, nullptr);
        AllocationStrategy strategy(plan.allocation);
        run_backtest(data, strategy, backtest(nullptr));
        const EventIndex events(data);
        ASSERT_FALSE(strategy.history().empty());
        for (const AllocationRecord &r : strategy.history())
        {
            const Index day = static_cast<Index>(std::find(market.dates.begin(), market.dates.end(), r.date) - market.dates.begin());
            const MarketView view(data, events, day);
            const std::vector<Real> mom = evaluate(program, "mom", view, {}, 252.0);
            // Three of the ten assets, the three highest momenta, equal weights.
            std::vector<Index> order(market.assets);
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                             { return mom[a] > mom[b]; });
            EXPECT_EQ(r.eligible, 3u);
            for (Index j = 0; j < market.assets; ++j)
            {
                EXPECT_NEAR(r.weights[order[j]], j < 3 ? 1.0 / 3.0 : 0.0, 1e-15);
            }
        }
        // The first decision waits for the warm-up: three months of data.
        const Index first = static_cast<Index>(std::find(market.dates.begin(), market.dates.end(), strategy.history().front().date) - market.dates.begin());
        const std::chrono::year_month_day firstDay{std::chrono::sys_days{std::chrono::days{market.dates[first]}}};
        EXPECT_GE(std::chrono::sys_days{firstDay - std::chrono::months{3}}, std::chrono::sys_days{std::chrono::days{market.dates[0]}});
    }

    namespace
    {

        // Runs a script that sells short, on a market with a borrow rate.
        struct ShortRun
        {
            Program program;
            std::vector<AllocationRecord> history;
        };

        ShortRun runShort(const testing::SyntheticMarket &market, const Tables &tables, const std::string &text)
        {
            CheckOptions options;
            options.allow_short = true;
            options.allow_borrowing = true;
            ShortRun out;
            out.program = compiled(text, options);
            MarketData data = market.data();
            static const std::vector<Real> borrow(2000, 0.01 / 252.0);
            data.borrow_rate = std::span<const Real>(borrow).first(market.days);
            const ScriptPlan plan = script::plan(out.program, tables.data(), data.assets, data.dates, 252.0);
            AllocationStrategy strategy(plan.allocation);
            BacktestConfig config = backtest(nullptr);
            config.allow_short = true;
            config.allow_borrowing = true;
            run_backtest(data, strategy, config);
            out.history = strategy.history();
            return out;
        }

        Index dayOf(const testing::SyntheticMarket &market, Date date)
        {
            return static_cast<Index>(std::find(market.dates.begin(), market.dates.end(), date) - market.dates.begin());
        }

    } // namespace

    // Acceptance criterion of B13: a quantile long-short portfolio on a
    // signal sums to zero, at the gross exposure of its two legs, long the
    // highest scores and short the lowest.
    TEST(ScriptInterpreter, AQuantileLongShortIsDollarNeutralAtItsGross)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 20, 31);
        const Tables tables = makeTables(market, 32);
        for (const char *weights : {"equal", "rank", "proportional"})
        {
            const ShortRun run = runShort(market, tables,
                                          std::string("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                                      "portfolio long_short(mom, long=top 20%, short=bottom 20%, weights=") +
                                              weights + ", window=21d)\n");
            ASSERT_GT(run.history.size(), 5u) << weights;
            const MarketData data = market.data();
            const EventIndex events(data);
            for (const AllocationRecord &r : run.history)
            {
                const MarketView view(data, events, dayOf(market, r.date));
                const std::vector<Real> mom = evaluate(run.program, "mom", view, {}, 252.0);
                std::vector<Index> order(market.assets);
                std::iota(order.begin(), order.end(), Index{0});
                std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                                 { return mom[a] > mom[b]; });
                Real net = 0.0;
                Real gross = 0.0;
                for (Index j = 0; j < market.assets; ++j)
                {
                    const Real w = r.weights[order[j]];
                    net += w;
                    gross += std::abs(w);
                    // Four long, four short, nothing between.
                    if (j < 4)
                    {
                        ASSERT_GE(w, 0.0) << weights;
                    }
                    else if (j >= 16)
                    {
                        ASSERT_LE(w, 0.0) << weights;
                    }
                    else
                    {
                        ASSERT_EQ(w, 0.0) << weights;
                    }
                    if (std::string(weights) == "equal")
                    {
                        ASSERT_EQ(std::abs(w), j < 4 || j >= 16 ? 0.25 : 0.0);
                    }
                    else if (j > 0 && j < 4)
                    {
                        // The more extreme, the heavier.
                        ASSERT_LE(w, r.weights[order[j - 1]]) << weights;
                    }
                }
                EXPECT_NEAR(net, 0.0, 1e-15) << weights;
                EXPECT_NEAR(gross, 2.0, 1e-15) << weights;
            }
        }
    }

    // Acceptance criterion of B13: a neutral portfolio has no exposure left,
    // to solver precision, on every rebalancing, keeps its legs and its
    // gross exposure, and stays within the largest weight.
    TEST(ScriptInterpreter, TheNeutralitiesHoldOnEveryRebalancing)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 24, 41);
        const Tables tables = makeTables(market, 42);
        const ShortRun run = runShort(market, tables,
                                      "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                      "signal b = beta(factor(\"mkt_rf\"), 63d)\n"
                                      "portfolio rank_weights(mom, window=21d)\n"
                                      "overlay neutral(beta, by=b), neutral(dollar), neutral(sector, by=sector), max_weight(20%)\n");
        ASSERT_GT(run.history.size(), 5u);
        const MarketData data = market.data();
        const EventIndex events(data);
        // The rank weights alone are not neutral: the overlay did the work.
        Real before = 0.0;
        for (const AllocationRecord &r : run.history)
        {
            const MarketView view(data, events, dayOf(market, r.date));
            const std::vector<Real> beta = evaluate(run.program, "b", view, tables.data(), 252.0);
            const std::vector<Real> mom = evaluate(run.program, "mom", view, tables.data(), 252.0);
            const std::vector<Real> plain = rank_weights(mom);
            Real plainExposure = 0.0;
            for (Index i = 0; i < market.assets; ++i)
            {
                plainExposure += beta[i] * plain[i];
            }
            before = std::max(before, std::abs(plainExposure));
            Real net = 0.0;
            Real exposure = 0.0;
            Real gross = 0.0;
            std::vector<Real> sectors(3, 0.0);
            for (Index i = 0; i < market.assets; ++i)
            {
                const Real w = r.weights[i];
                net += w;
                gross += std::abs(w);
                exposure += w == 0.0 ? 0.0 : beta[i] * w;
                sectors[i % 3] += w;
                ASSERT_LE(std::abs(w), 0.2);
                ASSERT_GE(w * plain[i], 0.0); // on its side of the signal
            }
            EXPECT_LE(std::abs(net), 1e-13);
            EXPECT_LE(std::abs(exposure), 1e-13);
            for (const Real sector : sectors)
            {
                EXPECT_LE(std::abs(sector), 1e-13);
            }
            EXPECT_NEAR(gross, 2.0, 1e-13);
        }
        EXPECT_GT(before, 0.05);
    }

    // Issue #69: with a classification by date, a portfolio is neutral to the
    // sectors of each decision day; and a table that never moves gives, bit
    // for bit, the run of the one-per-asset form.
    TEST(ScriptInterpreter, SectorNeutralityFollowsTheClassificationOfTheDay)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 24, 41);
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = rank(momentum(3m, 5d)) within sector\n"
                                 "portfolio rank_weights(mom, window=21d)\noverlay neutral(sector, by=sector), max_weight(30%)\n";
        const Tables fixed = makeTables(market, 42);
        const Tables moving = withMovingSectors(fixed, market.days, market.assets);
        const ShortRun run = runShort(market, moving, text);
        ASSERT_GT(run.history.size(), 5u);
        Real withFirstRow = 0.0;
        for (const AllocationRecord &r : run.history)
        {
            const Index day = dayOf(market, r.date);
            std::map<std::int64_t, Real> net;
            std::map<std::int64_t, Real> stale;
            for (Index i = 0; i < market.assets; ++i)
            {
                const std::int64_t g = moving.sectorByDate[day * market.assets + i];
                if (g >= 0)
                {
                    net[g] += r.weights[i];
                }
                stale[moving.sectorByDate[i]] += r.weights[i];
            }
            ASSERT_EQ(net.size(), 3u);
            for (const auto &[group, weight] : net)
            {
                EXPECT_LE(std::abs(weight), 1e-13); // as TheNeutralitiesHoldOnEveryRebalancing
            }
            for (const auto &[group, weight] : stale)
            {
                withFirstRow = std::max(withFirstRow, std::abs(weight));
            }
        }
        EXPECT_GT(withFirstRow, 0.01);

        Tables repeated = fixed;
        for (Index d = 0; d < market.days; ++d)
        {
            repeated.sectorByDate.insert(repeated.sectorByDate.end(), fixed.sector.begin(), fixed.sector.end());
        }
        const ShortRun once = runShort(market, fixed, text);
        const ShortRun table = runShort(market, repeated, text);
        ASSERT_EQ(once.history.size(), table.history.size());
        for (Index k = 0; k < once.history.size(); ++k)
        {
            EXPECT_TRUE(identical(once.history[k].weights, table.history[k].weights));
        }
        Tables wrong = fixed;
        wrong.sectorByDate.assign(market.assets, 0);
        EXPECT_THROW(script::plan(run.program, wrong.data(), market.assets, market.dates, 252.0), Error);
    }

    // B21: Grinold's alpha is IC x volatility x z-score over one horizon, here
    // annualised.
    TEST(ScriptInterpreter, GrinoldAlphaByHand)
    {
        const testing::SyntheticMarket market = testing::makeMarket(200, 9, 61);
        const Tables tables = makeTables(market, 62);
        const Program p = compiled("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal r = return(1m)\nsignal v = volatility(63d)\n"
                                   "signal a = grinold_alpha(r, ic=0.04, horizon=21d, volatility=v)\nportfolio mean_variance(a, risk_aversion=3, window=63d)\n");
        const MarketData data = market.data();
        const EventIndex events(data);
        const MarketView view(data, events, 150);
        const std::vector<Real> r = evaluate(p, "r", view, tables.data(), 252.0);
        const std::vector<Real> v = evaluate(p, "v", view, tables.data(), 252.0);
        const std::vector<Real> a = evaluate(p, "a", view, tables.data(), 252.0);
        Real mean = 0.0;
        Real squares = 0.0;
        for (const Real x : r)
        {
            mean += x / 9.0;
        }
        for (const Real x : r)
        {
            squares += (x - mean) * (x - mean);
        }
        for (Index i = 0; i < 9; ++i)
        {
            EXPECT_NEAR(a[i], 0.04 * v[i] * (r[i] - mean) / std::sqrt(squares / 8.0) * std::sqrt(12.0), 1e-15);
        }
    }

    // B21: without a view, and without a limit that binds, the Black-Litterman
    // portfolio is the market portfolio; with views, it leaves it for the
    // assets of positive alpha.
    TEST(ScriptInterpreter, BlackLittermanWithoutViewsHoldsTheMarket)
    {
        const testing::SyntheticMarket market = testing::makeMarket(300, 12, 71);
        const Tables tables = makeTables(market, 72);
        const std::string head = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal m = market_equity()\n";
        const std::string tail = ", market=m, risk_aversion=2.5, confidence=50%, window=63d)\n";
        const ShortRun none = runShort(market, tables, head + "signal a = where(price(), min_price(1e9))\nportfolio black_litterman(a" + tail);
        const ShortRun views = runShort(market, tables,
                                        head + "signal a = grinold_alpha(return(1m), ic=0.05, horizon=21d, volatility=volatility(63d))\n"
                                               "portfolio black_litterman(a" +
                                            tail);
        ASSERT_GT(none.history.size(), 5u);
        ASSERT_EQ(none.history.size(), views.history.size());
        const MarketData data = market.data();
        const EventIndex events(data);
        for (Index k = 0; k < none.history.size(); ++k)
        {
            const MarketView view(data, events, dayOf(market, none.history[k].date));
            const std::vector<Real> m = evaluate(none.program, "m", view, tables.data(), 252.0);
            const std::vector<Real> a = evaluate(views.program, "a", view, tables.data(), 252.0);
            Real total = 0.0;
            for (const Real x : m)
            {
                total += std::isnan(x) ? 0.0 : x;
            }
            Real tilt = 0.0;
            for (Index i = 0; i < market.assets; ++i)
            {
                const Real weight = std::isnan(m[i]) ? 0.0 : m[i] / total;
                EXPECT_NEAR(none.history[k].weights[i], weight, 1e-10);
                tilt += std::isnan(a[i]) || std::isnan(m[i]) ? 0.0 : a[i] * (views.history[k].weights[i] - weight);
            }
            EXPECT_GT(tilt, 0.0);
        }
    }

    // B21: at every rebalancing of a run, each sector is within its limits and
    // the trades from what is held at the close are within theirs, for each
    // optimised portfolio, with sectors that move.
    TEST(ScriptInterpreter, TheLimitsHoldAtEveryRebalancing)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 12, 81);
        const Tables tables = withMovingSectors(makeTables(market, 82), market.days, market.assets);
        const std::string alpha = "signal a = grinold_alpha(return(1m), ic=0.1, horizon=5d, volatility=volatility(63d))\n";
        for (const std::string &portfolio :
             {std::string("portfolio minimum_variance(window=63d)\n"), std::string("portfolio maximum_sharpe(window=63d)\n"),
              alpha + "portfolio mean_variance(a, risk_aversion=5, window=63d)\n",
              alpha + "portfolio black_litterman(a, market=market_equity(), risk_aversion=2.5, confidence=80%, window=63d)\n"})
        {
            const std::string script = "strategy \"t\"\nuniverse all\nschedule rebalance weekly\n" + portfolio;
            const std::string limits = "overlay sector_limits(sector, minimum=10%, maximum=50%), max_turnover(15%)\non_undefined hold\n";
            const auto run = [&](const std::string &text)
            {
                CheckOptions options;
                const Program program = compiled(text, options);
                const MarketData data = market.data();
                const ScriptPlan plan = script::plan(program, tables.data(), data.assets, data.dates, 252.0);
                AllocationStrategy strategy(plan.allocation);
                const BacktestResult result = run_backtest(data, strategy, backtest(nullptr));
                return std::make_pair(strategy.history(), result);
            };
            const auto [history, result] = run(script + limits);
            ASSERT_GT(history.size(), 40u) << portfolio;
            Index capped = 0;
            Index slowed = 0;
            for (Index k = 0; k < history.size(); ++k)
            {
                const Index day = dayOf(market, history[k].date);
                std::vector<Real> sector(3, 0.0);
                Real traded = 0.0;
                for (Index i = 0; i < market.assets; ++i)
                {
                    const Real w = history[k].weights[i];
                    const std::int64_t g = tables.sectorByDate[day * market.assets + i];
                    if (g >= 0)
                    {
                        sector[static_cast<std::size_t>(g)] += w;
                    }
                    traded += 0.5 * std::abs(w - result.shares[day * market.assets + i] * market.close[day * market.assets + i] / result.value[day]);
                }
                for (const Real s : sector)
                {
                    EXPECT_GE(s, 0.1 - 1e-12) << portfolio;
                    EXPECT_LE(s, 0.5 + 1e-12) << portfolio;
                    capped += s > 0.5 - 1e-9 ? 1 : 0;
                }
                if (k > 0)
                {
                    EXPECT_LE(traded, 0.15 + 1e-12) << portfolio << format_date(history[k].date);
                    slowed += traded > 0.15 - 1e-9 ? 1 : 0;
                }
            }
            EXPECT_GT(capped, 0u) << portfolio;
            if (portfolio.find("maximum_sharpe") != std::string::npos)
            {
                EXPECT_GT(slowed, 0u);
            }
        }
    }

    // A minimum-variance portfolio takes a beta of zero as a constraint, and
    // max_gross scales a portfolio down to its limit.
    TEST(ScriptInterpreter, BetaNeutralMinimumVarianceAndMaximumGross)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 12, 51);
        const Tables tables = makeTables(market, 52);
        const ShortRun mv = runShort(market, tables,
                                     "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal b = beta(factor(\"mkt_rf\"), 63d)\n"
                                     "portfolio minimum_variance(window=63d, min_weight=-50%, max_weight=50%)\noverlay neutral(beta, by=b)\n");
        ASSERT_GT(mv.history.size(), 5u);
        const MarketData data = market.data();
        const EventIndex events(data);
        for (const AllocationRecord &r : mv.history)
        {
            const MarketView view(data, events, dayOf(market, r.date));
            const std::vector<Real> beta = evaluate(mv.program, "b", view, tables.data(), 252.0);
            Real net = 0.0;
            Real exposure = 0.0;
            for (Index i = 0; i < market.assets; ++i)
            {
                net += r.weights[i];
                exposure += r.weights[i] == 0.0 ? 0.0 : beta[i] * r.weights[i];
            }
            EXPECT_NEAR(net, 1.0, 1e-13);
            EXPECT_LE(std::abs(exposure), 1e-13);
        }
        const ShortRun capped = runShort(market, tables,
                                         "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                         "portfolio proportional(mom, window=21d)\noverlay max_gross(120%)\n");
        ASSERT_GT(capped.history.size(), 5u);
        for (const AllocationRecord &r : capped.history)
        {
            Real gross = 0.0;
            bool longLeg = false;
            bool shortLeg = false;
            for (const Real w : r.weights)
            {
                gross += std::abs(w);
                longLeg = longLeg || w > 0.0;
                shortLeg = shortLeg || w < 0.0;
            }
            EXPECT_NEAR(gross, longLeg && shortLeg ? 1.2 : 1.0, 1e-14);
        }
    }

    // Jegadeesh and Titman (1993): with overlapping holding periods, the
    // portfolio held after each rebalancing is the mean of the portfolios
    // formed on it and on the K - 1 before.
    TEST(ScriptInterpreter, OverlappingPortfoliosAreTheMeanOfTheLastOnesFormed)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 20, 61);
        const Tables tables = makeTables(market, 62);
        const std::string base = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                 "portfolio long_short(mom, long=top 30%, short=bottom 30%, window=21d)\n";
        const ShortRun single = runShort(market, tables, base);
        const ShortRun overlapping = runShort(market, tables, base + "overlay overlapping(holding=3)\n");
        ASSERT_GT(single.history.size(), 8u);
        ASSERT_EQ(single.history.size(), overlapping.history.size());
        bool differs = false;
        for (Index k = 0; k < single.history.size(); ++k)
        {
            EXPECT_EQ(single.history[k].date, overlapping.history[k].date);
            const Index first = k < 2 ? 0 : k - 2;
            for (Index i = 0; i < market.assets; ++i)
            {
                Real mean = 0.0;
                for (Index c = first; c <= k; ++c)
                {
                    mean += single.history[c].weights[i];
                }
                mean /= static_cast<Real>(k - first + 1);
                EXPECT_NEAR(overlapping.history[k].weights[i], mean, 1e-15);
                differs = differs || std::abs(mean - single.history[k].weights[i]) > 0.01;
            }
        }
        EXPECT_TRUE(differs);
    }

    // B16, section 3: a band whose hold fraction is the buy fraction is the
    // portfolio without it, bit for bit.
    TEST(ScriptInterpreter, ABuyHoldBandWithoutSpreadChangesNothing)
    {
        const testing::SyntheticMarket market = testing::makeMarket(400, 20, 71);
        const Tables tables = makeTables(market, 72);
        for (const std::string legs : {"long=top 20%, short=bottom 20%, weights=rank", "long=top 20%, short=bottom 20%", "long=top 20%"})
        {
            const std::string base = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                     "portfolio long_short(mom, " +
                                     legs + ", window=21d)\n";
            const ShortRun plain = runShort(market, tables, base);
            const ShortRun banded = runShort(market, tables, base + "overlay buy_hold_band(20%, 20%)\n");
            ASSERT_GT(plain.history.size(), 8u);
            ASSERT_EQ(plain.history.size(), banded.history.size()) << legs;
            for (Index k = 0; k < plain.history.size(); ++k)
            {
                EXPECT_TRUE(identical(plain.history[k].weights, banded.history[k].weights)) << legs << ", rebalancing " << k;
            }
        }
    }

    // Novy-Marx and Velikov (2016, section 5.1): an asset is bought when it
    // enters the buy range and sold only when it leaves the hold range, which
    // cuts the turnover.
    TEST(ScriptInterpreter, ABuyHoldBandBuysInItsBuyRangeAndSellsOutsideItsHoldRange)
    {
        const testing::SyntheticMarket market = testing::makeMarket(500, 20, 73);
        const Tables tables = makeTables(market, 74);
        const std::string base = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal mom = momentum(3m, 5d)\n"
                                 "portfolio long_short(mom, long=top 20%, short=bottom 20%, window=21d)\n";
        const ShortRun plain = runShort(market, tables, base);
        const ShortRun banded = runShort(market, tables, base + "overlay buy_hold_band(20%, 40%)\n");
        ASSERT_GT(banded.history.size(), 15u);
        const MarketData data = market.data();
        const EventIndex events(data);
        bool kept = false;
        for (Index k = 1; k < banded.history.size(); ++k)
        {
            const AllocationRecord &r = banded.history[k];
            const std::vector<Real> &before = banded.history[k - 1].weights;
            const MarketView view(data, events, dayOf(market, r.date));
            const std::vector<Real> mom = evaluate(banded.program, "mom", view, {}, 252.0);
            std::vector<Index> order(market.assets);
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                             { return mom[a] > mom[b]; });
            for (Index j = 0; j < market.assets; ++j)
            {
                const Index i = order[j];
                const Real now = r.weights[i];
                // Four assets in each buy range, eight in each hold range.
                if (now > 0.0)
                {
                    EXPECT_LT(j, before[i] > 0.0 ? 8u : 4u) << "long " << i << " at rebalancing " << k;
                    kept = kept || (before[i] > 0.0 && j >= 4);
                }
                if (now < 0.0)
                {
                    EXPECT_GE(j, before[i] < 0.0 ? 12u : 16u) << "short " << i << " at rebalancing " << k;
                }
                if (now == 0.0 && before[i] > 0.0)
                {
                    EXPECT_GE(j, 8u) << "sold " << i << " at rebalancing " << k;
                }
                if (now == 0.0 && before[i] < 0.0)
                {
                    EXPECT_LT(j, 12u) << "covered " << i << " at rebalancing " << k;
                }
            }
        }
        EXPECT_TRUE(kept);
        const auto turnover = [](const ShortRun &run)
        {
            Real total = 0.0;
            for (Index k = 1; k < run.history.size(); ++k)
            {
                for (Index i = 0; i < run.history[k].weights.size(); ++i)
                {
                    total += std::abs(run.history[k].weights[i] - run.history[k - 1].weights[i]);
                }
            }
            return total;
        };
        EXPECT_LT(turnover(banded), 0.8 * turnover(plain));
    }

    // Acceptance criterion of B12: on a market with planted betas, betting
    // against beta is long the low betas and short the high ones, each leg at
    // a beta of one, so the portfolio has none: with the betas it estimates
    // exactly, and with the planted ones within the estimation error.
    TEST(ScriptInterpreter, BettingAgainstBetaHasLegsAtABetaOfOne)
    {
        const Index assets = 20;
        std::mt19937_64 rng(71);
        std::normal_distribution<Real> normal(0.0, 1.0);
        const Index days = 700;
        std::vector<Real> marketReturn(days);
        for (Real &x : marketReturn)
        {
            x = 0.0003 + 0.01 * normal(rng);
        }
        const auto planted = [&](Index i)
        { return 0.4 + 1.2 * static_cast<Real>(i) / static_cast<Real>(assets - 1); };
        std::vector<Real> noise(days * assets);
        for (Real &x : noise)
        {
            x = 0.003 * normal(rng);
        }
        const testing::SyntheticMarket market = plantedMarket(days, assets, [&](Index t, Index i)
                                                              { return planted(i) * marketReturn[t] + noise[t * assets + i]; });
        Tables tables = makeTables(market, 72);
        tables.factor = marketReturn;
        const ShortRun bab = runShort(market, tables,
                                      "strategy \"t\"\nuniverse all\nschedule rebalance monthly\n"
                                      "signal b = shrunk_beta(factor(\"mkt_rf\"), volatility=126d, correlation=250d, shrink=1)\n"
                                      "portfolio betting_against_beta(b, window=21d)\n");
        ASSERT_GT(bab.history.size(), 10u);
        const MarketData data = market.data();
        const EventIndex events(data);
        for (const AllocationRecord &r : bab.history)
        {
            const MarketView view(data, events, dayOf(market, r.date));
            const std::vector<Real> beta = evaluate(bab.program, "b", view, tables.data(), 252.0);
            Real longBeta = 0.0;
            Real shortBeta = 0.0;
            Real longPlanted = 0.0;
            Real shortPlanted = 0.0;
            for (Index i = 0; i < assets; ++i)
            {
                const Real w = r.weights[i];
                (w > 0.0 ? longBeta : shortBeta) += std::abs(w) * beta[i];
                (w > 0.0 ? longPlanted : shortPlanted) += std::abs(w) * planted(i);
                // Long the low betas, short the high ones; near the median,
                // the estimation error can swap two neighbours.
                if (i + 3 < assets / 2)
                {
                    EXPECT_GT(w, 0.0) << i;
                }
                if (i >= assets / 2 + 3)
                {
                    EXPECT_LT(w, 0.0) << i;
                }
            }
            EXPECT_NEAR(longBeta, 1.0, 1e-12);
            EXPECT_NEAR(shortBeta, 1.0, 1e-12);
            EXPECT_NEAR(longPlanted, 1.0, 0.05);
            EXPECT_NEAR(shortPlanted, 1.0, 0.05);
        }
    }

    // Acceptance criterion of B12: on planted trends, time-series momentum is
    // long the rising assets and short the falling ones, each sized at the
    // target over its own planted volatility, divided by the number of assets.
    TEST(ScriptInterpreter, TimeSeriesMomentumFollowsAPlantedTrend)
    {
        const Index assets = 6;
        const auto drift = [](Index i)
        { return i % 2 == 0 ? 0.004 : -0.004; };
        const auto sigma = [](Index i)
        { return 0.006 * (1.0 + 0.2 * static_cast<Real>(i)); };
        std::mt19937_64 rng(81);
        std::normal_distribution<Real> normal(0.0, 1.0);
        const Index days = 600;
        std::vector<Real> shocks(days * assets);
        for (Real &x : shocks)
        {
            x = normal(rng);
        }
        const testing::SyntheticMarket market = plantedMarket(days, assets, [&](Index t, Index i)
                                                              { return drift(i) + sigma(i) * shocks[t * assets + i]; });
        const Tables tables = makeTables(market, 82);
        const ShortRun tsmom = runShort(market, tables,
                                        "strategy \"t\"\nuniverse all\nschedule rebalance monthly\n"
                                        "portfolio ts_momentum(lookback=12m, target=40%, center_of_mass=60d, window=252d)\n");
        ASSERT_GT(tsmom.history.size(), 10u);
        for (const AllocationRecord &r : tsmom.history)
        {
            for (Index i = 0; i < assets; ++i)
            {
                const Real w = r.weights[i];
                EXPECT_EQ(w > 0.0, drift(i) > 0.0) << i;
                // The planted volatility, annualised with 261 days as in the
                // paper, against the one estimated.
                const Real ratio = std::abs(w) * static_cast<Real>(assets) * sigma(i) * std::sqrt(261.0) / 0.40;
                EXPECT_NEAR(ratio, 1.0, 0.2) << i;
            }
        }
    }

    // Koijen, Moskowitz, Pedersen and Vrugt (2018): the carry of a product is
    // read on the curve of the day, its active contract and the next one; a
    // product in contango has a negative carry, one in backwardation a
    // positive one, an equity none; and a day reads no later day.
    TEST(ScriptInterpreter, CarryReadsTheTwoNearestContractsOfTheDay)
    {
        testing::MarketOptions options;
        options.dividends = false;
        const testing::SyntheticMarket spot = testing::makeMarket(200, 1, 3, options);
        const Index days = spot.days;
        const Index assets = 9;
        const std::vector<Date> expiries{spot.dates[50], spot.dates[100], spot.dates[150], spot.dates.back() + 60};
        std::vector<InstrumentSpec> specs(assets);
        for (Index c = 1; c < assets; ++c)
        {
            specs[c].kind = InstrumentKind::Future;
            specs[c].multiplier = 10.0;
            specs[c].expiry = expiries[(c - 1) % 4];
            specs[c].final_settlement = 100.0;
            specs[c].initial_margin = 0.1;
            specs[c].maintenance_margin = 0.08;
        }
        std::vector<Real> close(days * assets, std::numeric_limits<Real>::quiet_NaN());
        for (Index t = 0; t < days; ++t)
        {
            close[t * assets] = spot.close[spot.at(t, 0)];
            for (Index k = 0; k < 4; ++k)
            {
                if (spot.dates[t] < expiries[k])
                {
                    const Real level = 100.0 * (1.0 + 0.001 * static_cast<Real>(t));
                    close[t * assets + 1 + k] = level * std::pow(1.01, static_cast<Real>(k));
                    close[t * assets + 5 + k] = level * std::pow(0.98, static_cast<Real>(k));
                }
            }
        }
        const FuturesBook book{{{"A", {1, 2, 3, 4}}, {"B", {5, 6, 7, 8}}}, 8};
        const Program p = compiled("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal a = carry()\n"
                                   "portfolio long_short(a, long=top 50%, window=21d)\n");
        const auto carryOn = [&](Index rows, Index day)
        {
            MarketData data;
            data.dates = std::span<const Date>(spot.dates).first(rows);
            data.assets = assets;
            data.close = {close.data(), rows, assets};
            data.cash_rate = std::span<const Real>(spot.cashRate).first(rows);
            data.instruments = specs;
            const RootMarket roots(data, book);
            const MarketView view(roots.data(), roots.events(), day);
            return evaluate(p, "a", view, ScriptData{}, 252.0);
        };
        for (const Index day : {Index{10}, Index{60}, Index{120}})
        {
            const std::vector<Real> c = carryOn(days, day);
            ASSERT_EQ(c.size(), 3u);
            EXPECT_TRUE(std::isnan(c[0]));
            // The active contract: the first whose expiry is more than eight
            // days away.
            Index k = 0;
            while (expiries[k] - spot.dates[day] <= 8)
            {
                ++k;
            }
            const Real month = (365.25 / 12.0) / static_cast<Real>(expiries[k + 1] - expiries[k]);
            EXPECT_NEAR(c[1], std::pow(1.0 / 1.01, month) - 1.0, 1e-15) << day;
            EXPECT_NEAR(c[2], std::pow(1.0 / 0.98, month) - 1.0, 1e-15) << day;
            EXPECT_LT(c[1], 0.0);
            EXPECT_GT(c[2], 0.0);
            EXPECT_TRUE(identical(c, carryOn(day + 1, day))) << day;
        }
    }

    TEST(ScriptInterpreter, TheDecisionAtADateIgnoresTheDaysAfterIt)
    {
        // A long leg on a mask, on 8 assets; and both legs made neutral
        // (B13), whose betas read the factor, on 24.
        const std::vector<std::string> texts = {
            "strategy \"t\"\nuniverse half\nschedule rebalance weekly\nsignal v = volatility(21d)\n"
            "signal liquid = min_price(50) and membership(\"half\")\n"
            "score s = -zscore(v, within=sector)\n"
            "portfolio long_short(s, long=top 50%, where=liquid, window=30d)\n",
            "strategy \"t\"\nuniverse all\nschedule rebalance weekly\nsignal v = volatility(21d)\n"
            "signal b = beta(factor(\"mkt_rf\"), 42d)\n"
            "portfolio long_short(v, long=bottom 40%, short=top 40%, weights=rank, window=30d)\n"
            "overlay neutral(beta, by=b), neutral(dollar), max_gross(150%)\n",
            // Betting against beta and time-series momentum (B12), whose
            // betas and sizes read the factor and the cash rate, held in
            // overlapping portfolios.
            "strategy \"t\"\nuniverse all\nschedule rebalance weekly\n"
            "signal b = shrunk_beta(factor(\"mkt_rf\"), volatility=30d, correlation=40d, shrink=0.3)\n"
            "portfolio betting_against_beta(b, window=30d)\n"
            "overlay overlapping(holding=3)\n",
            "strategy \"t\"\nuniverse all\nschedule rebalance weekly\n"
            "portfolio ts_momentum(lookback=2m, target=40%, center_of_mass=20d, window=60d)\n"
            "overlay overlapping(3)\n",
            // The buy/hold band (B16), which reads the book.
            "strategy \"t\"\nuniverse all\nschedule rebalance weekly\nsignal v = volatility(21d)\n"
            "portfolio long_short(v, long=bottom 20%, short=top 20%, weights=rank, window=30d)\n"
            "overlay buy_hold_band(20%, 40%)\n",
            // Alphas around the market portfolio, with limits on the sectors
            // and on the turnover, which reads the book (B21).
            "strategy \"t\"\nuniverse all\nschedule rebalance weekly\n"
            "signal a = grinold_alpha(return(1m), ic=0.05, horizon=5d, volatility=volatility(30d))\n"
            "portfolio black_litterman(a, market=market_equity(), risk_aversion=2.5, confidence=50%, window=40d)\n"
            "overlay sector_limits(by=sector, maximum=45%), max_turnover(15%)\non_undefined hold\n",
            // Factors published 25 days after the end of each batch of 20
            // (issue #68).
            "strategy \"late\"\nuniverse all\nschedule rebalance weekly\nsignal v = volatility(21d)\n"
            "signal b = beta(factor(\"mkt_rf\"), 42d)\n"
            "portfolio long_short(v, long=bottom 40%, short=top 40%, weights=rank, window=30d)\n"
            "overlay neutral(beta, by=b)\n",
            // A classification that moves (issue #69), in a score and in a
            // neutrality.
            "strategy \"t\"\nuniverse all\nschedule rebalance weekly\nsignal v = rank(volatility(21d)) within sector\n"
            "portfolio rank_weights(v, window=30d)\noverlay neutral(sector, by=sector), max_weight(30%)\n",
            // Pairs (ADR-022), three sets of them alive.
            "strategy \"t\"\nuniverse half\nschedule rebalance monthly\n"
            "portfolio pairs_distance(formation=3m, trading=3, pairs=2, open_at=1, normalized=trading, end=next_rebalancing, first=fixed_share, "
            "outside=close, shared=reset)\n",
        };
        for (const std::string &text : texts)
        {
            const testing::SyntheticMarket market = testing::makeMarket(300, text.find("half") != std::string::npos ? 8 : 24, 21);
            Tables tables = makeTables(market, 22);
            if (text.find("by=sector") != std::string::npos)
            {
                tables = withMovingSectors(std::move(tables), market.days, market.assets);
            }
            const bool late = text.find("\"late\"") != std::string::npos;
            if (late)
            {
                tables = withPublishedFactors(std::move(tables), market, 20, 25);
            }
            const std::vector<Real> borrow(market.days, 0.01 / 252.0);
            CheckOptions options;
            options.allow_short = true;
            options.allow_borrowing = true;
            const Program program = compiled(text, options);
            const Index day = 230;
            const auto decide = [&](const testing::SyntheticMarket &m, const Tables &t)
            {
                const ScriptData d = t.data();
                const MarketData data = m.data();
                ScriptPlan plan = script::plan(program, d, data.assets, data.dates, 252.0);
                MarketData cut = data;
                cut.dates = data.dates.first(day + 1);
                cut.close = data.close.first_rows(day + 1);
                cut.open = data.open.first_rows(day + 1);
                cut.high = data.high.first_rows(day + 1);
                cut.low = data.low.first_rows(day + 1);
                cut.volume = data.volume.first_rows(day + 1);
                cut.cash_rate = data.cash_rate.first(day + 1);
                cut.borrow_rate = std::span<const Real>(borrow).first(day + 1);
                if (plan.universe == "half")
                {
                    cut.universe = std::span<const std::uint8_t>(t.half).first((day + 1) * data.assets);
                }
                BacktestConfig config = backtest(nullptr);
                config.allow_short = true;
                config.allow_borrowing = true;
                return decide_at(cut, plan.allocation, config);
            };
            const DecisionAt before = decide(market, tables);
            testing::SyntheticMarket other = market;
            Tables otherTables = tables;
            scrambleAfter(other, otherTables, day, 99);
            for (Index d = 0; late && d <= day; ++d)
            {
                // Values of past days, published after the decision.
                if (tables.factorAvailable[d] > market.dates[day])
                {
                    otherTables.factor[d] = 0.5;
                }
            }
            const DecisionAt after = decide(other, otherTables);
            EXPECT_TRUE(identical(before.held, after.held)) << text;
            EXPECT_EQ(before.rebalances, after.rebalances);
            EXPECT_TRUE(identical(before.run.value, after.run.value)) << text;
            EXPECT_FALSE(before.run.value.empty());
        }
    }

    // Issue #68: a run that goes past the last factor date completes on the
    // last window available, and its convention says from when.
    TEST(ScriptInterpreter, ARunPastTheLastFactorDateReusesTheLastWindow)
    {
        const testing::SyntheticMarket market = testing::makeMarket(300, 24, 31);
        Tables t = makeTables(market, 32);
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance weekly\nsignal x = low_idiosyncratic_volatility([\"mkt_rf\", \"smb\"], 60d)\n"
                                 "portfolio long_short(x, long=top 25%, window=21d)\n";
        const Index last = 200;
        const Index out = 230;
        t.factorDates.assign(market.dates.begin(), market.dates.begin() + last + 1);
        t.factor.resize(last + 1);
        t.factor2.resize(last + 1);
        for (Index d = 0; d <= last; ++d)
        {
            t.factorAvailable.push_back(market.dates[d + out - last]);
        }
        const ShortRun run = runShort(market, t, text);
        ASSERT_FALSE(run.history.empty());
        // The first decision waits for 60 published days and the close before.
        EXPECT_GE(dayOf(market, run.history.front().date), 60 + out - last);
        EXPECT_GT(dayOf(market, run.history.back().date), 290u);
        std::vector<Real> held;
        for (const AllocationRecord &r : run.history)
        {
            if (dayOf(market, r.date) >= out)
            {
                EXPECT_TRUE(held.empty() || identical(held, r.weights)) << format_date(r.date);
                held = r.weights;
            }
        }
        const ScriptPlan plan = script::plan(run.program, t.data(), market.assets, market.dates, 252.0);
        EXPECT_NE(plan.factor_convention.find("\"mkt_rf\": the last value is of " + format_date(market.dates[last]) + ", available from " +
                                              format_date(market.dates[out]) + ": from " + format_date(market.dates[out + 1]) + " on the regressions are stale"),
                  std::string::npos)
            << plan.factor_convention;
        Tables plain = makeTables(market, 32);
        EXPECT_TRUE(script::plan(run.program, plain.data(), market.assets, market.dates, 252.0).factor_convention.empty());

        // What the tables cannot say is an error.
        const auto refused = [&](const Tables &tables, const std::string &why)
        {
            try
            {
                script::plan(run.program, tables.data(), market.assets, market.dates, 252.0);
                ADD_FAILURE() << "accepted: " << why;
            }
            catch (const Error &e)
            {
                EXPECT_NE(std::string(e.what()).find(why), std::string::npos) << e.what();
            }
        };
        Tables bad = t;
        bad.factorAvailable[5] = bad.factorDates[5] - 1;
        refused(bad, "before its own day");
        bad = t;
        bad.factorDates[6] = bad.factorDates[5];
        bad.factorAvailable[6] = bad.factorAvailable[5];
        refused(bad, "holds two values");
        bad = t;
        const auto gap = std::adjacent_find(market.dates.begin(), market.dates.end(), [](Date a, Date b)
                                            { return b > a + 1; });
        bad.factorDates[static_cast<Index>(gap - market.dates.begin())] += 1;
        refused(bad, "not a date of the market");
        bad = t;
        bad.factorAvailable.pop_back();
        refused(bad, "as many dates");
        bad = t;
        std::fill(bad.factorAvailable.begin() + 50, bad.factorAvailable.end(), market.dates.back() + 1);
        refused(bad, "line 4, column 12: residual_volatility needs 60 days whose factor values are available");
    }

    TEST(ScriptInterpreter, ThePlanChecksTheDataItReads)
    {
        const testing::SyntheticMarket market = testing::makeMarket(100, 3, 1);
        const MarketData data = market.data();
        const Program factor = compiled(scriptFor({"factor(\"hml\")", Type::Series}));
        try
        {
            script::plan(factor, {}, data.assets, data.dates, 252.0);
            FAIL();
        }
        catch (const Error &e)
        {
            EXPECT_STREQ(e.what(), "line 4, column 19: the data hold no factor \"hml\" (given: none)");
        }
        // A named signal reads the tables its paper needs, named where it is
        // called.
        const Program value = compiled(scriptFor({"value(6m)", Type::Cross}));
        try
        {
            script::plan(value, {}, data.assets, data.dates, 252.0);
            FAIL();
        }
        catch (const Error &e)
        {
            EXPECT_STREQ(e.what(), "line 4, column 12: the data hold no fundamentals \"book_equity\" (given: none)");
        }
        const Program longWarmUp = compiled(scriptFor({"momentum(12m, 1m)", Type::Cross}));
        EXPECT_THROW(script::plan(longWarmUp, {}, data.assets, data.dates, 252.0), Error);
        const Program universe = compiled("strategy \"t\"\nuniverse sp500\nschedule rebalance monthly\nportfolio equal_weight(window=21d)\n");
        try
        {
            script::plan(universe, {}, data.assets, data.dates, 252.0);
            FAIL();
        }
        catch (const Error &e)
        {
            EXPECT_STREQ(e.what(), "line 2, column 10: the data hold no universe \"sp500\" (given: none)");
        }
    }

    TEST(ScriptInterpreter, TheCostsAndTheExecutionComeFromTheScript)
    {
        const testing::SyntheticMarket market = testing::makeMarket(100, 3, 1);
        const MarketData data = market.data();
        const Program p = compiled("strategy \"t\"\nuniverse all\nschedule rebalance every(5d, anchor=\"2000-01-10\"), execute next_open, lag 1d\n"
                                   "portfolio equal_weight(window=21d)\ncosts spread(abdi_ranaldo, window=15d, min_pairs=5), impact(sqrt, coefficient=0.2, window=30d), "
                                   "proportional(2bp)\n");
        const ScriptPlan plan = script::plan(p, {}, data.assets, data.dates, 252.0);
        EXPECT_EQ(plan.timing, ExecutionTiming::NextOpen);
        EXPECT_EQ(plan.extra_lag_days, 1u);
        EXPECT_EQ(plan.proportional_cost, 0.0002);
        EXPECT_EQ(plan.spread, SpreadEstimator::AbdiRanaldo);
        EXPECT_EQ(plan.spread_window, 15u);
        EXPECT_EQ(plan.spread_min_pairs, 5u);
        EXPECT_EQ(plan.impact_coefficient, 0.2);
        EXPECT_EQ(plan.impact_window, 30u);
        EXPECT_EQ(plan.allocation.rebalancing.calendar.rule, CalendarRule::EveryNDays);
        EXPECT_EQ(plan.allocation.rebalancing.calendar.anchor, parse_date("2000-01-10"));
    }

} // namespace quantBacktest::script
