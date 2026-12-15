// The interpreter of strategy scripts (B11): property tests. A script that
// says what a built-in allocation does runs it bit for bit; no operator reads
// after the day it is evaluated on; the selection picks what its signal says.
#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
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
            std::vector<std::uint8_t> half;

            ScriptData data() const
            {
                ScriptData d;
                d.factors = {{"mkt_rf", factor}, {"smb", factor2}};
                d.fundamentals = {{"book_equity", fundamentalAsset, fundamentalFiled, fundamentalValue},
                                  {"shares_outstanding", fundamentalAsset, fundamentalFiled, fundamentalValue2},
                                  {"gross_profit", fundamentalAsset, fundamentalFiled, fundamentalValue},
                                  {"total_assets", fundamentalAsset, fundamentalFiled, fundamentalValue2}};
                d.groups = {{"sector", sector}};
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
                {"profitability", {"profitability()", Type::Cross}},
                {"low_idiosyncratic_volatility", {"low_idiosyncratic_volatility([\"mkt_rf\", \"smb\"], 30d)", Type::Cross}},
                {"volatility", {"volatility(21d)", Type::Cross}},
                {"ewma_volatility", {"ewma_volatility(10d, 40d)", Type::Cross}},
                {"beta", {"beta(to=factor(\"mkt_rf\"), window=40d)", Type::Cross}},
                {"residual_volatility", {"residual_volatility([\"mkt_rf\", \"smb\"], 40d)", Type::Cross}},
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
            const MarketData data = m.data();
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

    TEST(ScriptInterpreter, TheDecisionAtADateIgnoresTheDaysAfterIt)
    {
        const testing::SyntheticMarket market = testing::makeMarket(300, 8, 21);
        const Tables tables = makeTables(market, 22);
        const std::string text = "strategy \"t\"\nuniverse half\nschedule rebalance weekly\nsignal v = volatility(21d)\n"
                                 "signal liquid = min_price(50) and membership(\"half\")\n"
                                 "score s = -zscore(v, within=sector)\n"
                                 "portfolio long_short(s, long=top 50%, where=liquid, window=30d)\n";
        const Program program = compiled(text);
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
            cut.universe = std::span<const std::uint8_t>(t.half).first((day + 1) * data.assets);
            return decide_at(cut, plan.allocation, backtest(nullptr));
        };
        const DecisionAt before = decide(market, tables);
        testing::SyntheticMarket other = market;
        Tables otherTables = tables;
        scrambleAfter(other, otherTables, day, 99);
        const DecisionAt after = decide(other, otherTables);
        EXPECT_TRUE(identical(before.held, after.held));
        EXPECT_EQ(before.rebalances, after.rebalances);
        EXPECT_TRUE(identical(before.run.value, after.run.value));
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
