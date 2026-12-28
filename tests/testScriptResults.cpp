// The results of the scripts of the corpus, pinned to the bit: a work package
// that adds to the language or to the engine moves no existing run (ADR-022,
// "what the consumers see"). A change of one of these digests is a change of
// results, to be explained in its pull request.
#include <gtest/gtest.h>

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/core/fingerprint.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/script/interpreter.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include <bit>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace quantBacktest::script
{

    namespace
    {

        // A market built with additions, products and divisions only, which
        // round the same way on every machine: no draw of <random>, no
        // exponential.
        struct ExactMarket
        {
            static constexpr Index Days = 1700;
            static constexpr Index Assets = 24;

            std::vector<Date> dates;
            std::vector<Real> open;
            std::vector<Real> high;
            std::vector<Real> low;
            std::vector<Real> close;
            std::vector<Real> volume;
            std::vector<Real> cash;
            std::vector<Real> borrow;
            std::vector<std::uint8_t> members;
            std::vector<std::vector<Real>> factors;
            std::vector<std::int64_t> sector;
            std::vector<Index> filedAsset;
            std::vector<Date> filedOn;
            std::vector<Real> figure;
            std::vector<Real> otherFigure;
            std::vector<Dividend> dividends;
            std::vector<Split> splits;

            ExactMarket()
                : factors(3)
            {
                Date date = 10959;
                std::vector<Real> last(Assets);
                for (Index i = 0; i < Assets; ++i)
                {
                    last[i] = 40.0 + 5.0 * static_cast<Real>(i);
                    sector.push_back(static_cast<std::int64_t>(i % 3));
                }
                for (Index t = 0; t < Days; ++t)
                {
                    dates.push_back(date);
                    date += (date - 10959) % 7 == 4 ? 3 : 1;
                    const Real common = 0.016 * (draw() - 0.49);
                    for (std::vector<Real> &f : factors)
                    {
                        f.push_back(common + 0.004 * (draw() - 0.5));
                    }
                    cash.push_back(t == 0 ? 0.0 : 0.0001);
                    borrow.push_back(t == 0 ? 0.0 : 0.00002);
                    for (Index i = 0; i < Assets; ++i)
                    {
                        const Real beta = 0.4 + 0.06 * static_cast<Real>(i);
                        const Real width = 0.01 + 0.0015 * static_cast<Real>((7 * i) % Assets);
                        const Real price = last[i] * (1.0 + beta * common + width * (draw() - 0.495));
                        const bool splits2 = t == 400 + 10 * i;
                        const Real quoted = splits2 ? price / 2.0 : price;
                        if (splits2)
                        {
                            splits.push_back({i, dates.back(), 2.0});
                        }
                        if (t > 0 && (t + 5 * i) % 63 == 0)
                        {
                            dividends.push_back({i, dates.back(), 0.004 * quoted});
                        }
                        if ((t + 11 * i) % 63 == 5)
                        {
                            filedAsset.push_back(i);
                            filedOn.push_back(dates.back());
                            figure.push_back(1000.0 + 500.0 * draw());
                            otherFigure.push_back(300.0 + 200.0 * draw());
                        }
                        open.push_back(quoted * (1.0 + 0.004 * (draw() - 0.5)));
                        close.push_back(quoted);
                        high.push_back((open.back() > quoted ? open.back() : quoted) * (1.0 + 0.003 * draw()));
                        low.push_back((open.back() < quoted ? open.back() : quoted) * (1.0 - 0.003 * draw()));
                        volume.push_back(1e5 + 9e5 * draw());
                        members.push_back((t / 200 + i) % 6 == 0 ? 0 : 1);
                        last[i] = quoted;
                    }
                }
            }

            MarketData data() const
            {
                MarketData m;
                m.dates = dates;
                m.assets = Assets;
                m.close = {close.data(), Days, Assets};
                m.open = {open.data(), Days, Assets};
                m.high = {high.data(), Days, Assets};
                m.low = {low.data(), Days, Assets};
                m.volume = {volume.data(), Days, Assets};
                m.cash_rate = cash;
                m.borrow_rate = borrow;
                m.dividends = dividends;
                m.splits = splits;
                return m;
            }

            ScriptData tables() const
            {
                ScriptData d;
                d.factors = {{"mkt_rf", factors[0]}, {"smb", factors[1]}, {"hml", factors[2]}};
                for (const char *name : {"book_equity", "gross_profit"})
                {
                    d.fundamentals.push_back({name, filedAsset, filedOn, figure});
                }
                for (const char *name : {"shares_outstanding", "total_assets"})
                {
                    d.fundamentals.push_back({name, filedAsset, filedOn, otherFigure});
                }
                d.groups = {{"sector", sector}};
                d.universes = {{"sp500_members", members}};
                return d;
            }

          private:
            // A linear congruential generator (Numerical Recipes, 3rd
            // edition, section 7.1.4), its 32 highest bits as a fraction.
            Real draw()
            {
                state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
                return static_cast<Real>(state_ >> 32) / 4294967296.0;
            }

            std::uint64_t state_ = 20261223;
        };

        class Digest
        {
          public:
            void add(Real x) { hash_.update(std::bit_cast<std::uint64_t>(x)); }
            void add(const std::vector<Real> &xs)
            {
                for (const Real x : xs)
                {
                    add(x);
                }
            }
            void add(const BacktestResult &r)
            {
                for (const std::vector<Real> *series : {&r.value, &r.cash, &r.dividends, &r.interest, &r.costs, &r.borrow_cost, &r.turnover, &r.shares})
                {
                    add(*series);
                }
                for (const OrderRecord &o : r.journal)
                {
                    hash_.update(static_cast<std::uint64_t>(o.execution_date) * 64 + o.asset);
                    hash_.update(static_cast<std::uint64_t>(o.status));
                    add(o.quantity);
                }
            }
            void add(const std::vector<AllocationRecord> &history)
            {
                for (const AllocationRecord &a : history)
                {
                    hash_.update(static_cast<std::uint64_t>(a.date));
                    add(a.weights);
                    for (const RebalanceReason &reason : a.reasons)
                    {
                        hash_.update(std::string_view(cause_name(reason.cause)).data(), std::string_view(cause_name(reason.cause)).size());
                        add(reason.observed);
                    }
                }
            }
            std::string hex() { return hash_.hex().substr(0, 16); }

          private:
            Fingerprint hash_;
        };

        std::string title(const std::string &script)
        {
            const std::size_t from = script.find('"') + 1;
            return script.substr(from, script.find('"', from) - from);
        }

    } // namespace

    TEST(ScriptResults, TheCorpusRunsAsItDidToTheBit)
    {
        // Computed at commit b119018, before ADR-022 was implemented.
        const std::map<std::string, std::string> pinned{
            {"Momentum 12-1, top decile, volatility target", "ce3693c4f732dd4a"},
            {"Risk-managed momentum", "6d1fab2a9d7c8980"},
            {"Minimum variance", "6ffcef1e3a25f702"},
            {"Risk parity at 8% volatility", "c1f0769aa8b95c83"},
            {"Equal weight with a drift band", "1cc5c888e828f14b"},
            {"Low volatility", "9172d8ded48ae522"},
            {"Short-term reversal", "4400a736075c31f4"},
            {"Maximum Sharpe with a volatility cap", "e1cf96622c79e655"},
            {"Low beta", "1cc5c888e828f14b"},
            {"Value within sectors", "0eb812ab857dc632"},
            {"Gross profitability", "fae3c23c9f11dea7"},
            {"Low idiosyncratic volatility", "a135f09537bd2c3b"},
            {"Trend filter", "d629f8921a2b1449"},
            {"Momentum 12-1, long-short deciles", "ac350f3cd87f075f"},
            {"Rank-weighted momentum, beta and sector neutral", "5fb2755996713ac1"},
            {"Winners minus losers, 6-1w-6", "cc49723e6590995f"},
            {"Betting against beta", "50c1a6806e7e4d5a"},
            {"Time-series momentum", "cf8569cecaaf9783"},
            {"Momentum with a buy/hold spread", "2e61268d126d22cf"},
            {"Value around the market", "3d1853b4356c7d31"}, // came with ADR-027
        };
        const ExactMarket market;
        const ScriptData tables = market.tables();
        const ProportionalCost cost(0.0005);
        for (const CorpusEntry &e : corpus())
        {
            const std::string name = title(e.script);
            if (name == "Carry across futures")
            {
                continue; // needs the curve of a futures product: testFutures.cpp
            }
            if (name == "Pairs, Gatev, Goetzmann and Rouwenhorst")
            {
                continue; // came with ADR-022, and its 20 pairs need 40 assets: testPairs.cpp
            }
            if (name == "Residuals on sector ETFs, Avellaneda and Lee" || name == "Residuals on principal components, Avellaneda and Lee")
            {
                continue; // came with ADR-026 and ADR-029, and need their hedges: testResiduals.cpp
            }
            CheckOptions options;
            options.allow_short = e.allow_short;
            options.allow_borrowing = e.allow_borrowing;
            const CheckResult checked = compile(e.script, options);
            ASSERT_TRUE(checked.program) << name;
            MarketData data = market.data();
            const ScriptPlan plan = script::plan(*checked.program, tables, data.assets, data.dates, 252.0);
            if (plan.universe != "all")
            {
                data.universe = market.members;
            }
            BacktestConfig config;
            config.initial_capital = 1e6;
            config.timing = plan.timing;
            config.costs = &cost;
            config.allow_short = e.allow_short;
            config.allow_borrowing = e.allow_borrowing;
            Digest digest;
            if (plan.allocation.band)
            {
                // Its comparison runs throw today (issue #88).
                AllocationStrategy strategy(plan.allocation);
                digest.add(run_backtest(data, strategy, config));
                digest.add(strategy.history());
            }
            else
            {
                const ComparedRuns runs = run_with_comparisons(data, plan.allocation, config);
                digest.add(runs.strategy);
                digest.add(runs.allocations);
                digest.add(runs.equal_weight);
                digest.add(*runs.buy_and_hold);
                digest.add(*runs.gross);
            }
            const auto expected = pinned.find(name);
            EXPECT_TRUE(expected != pinned.end() && expected->second == digest.hex()) << "{\"" << name << "\", \"" << digest.hex() << "\"},";
        }
    }

} // namespace quantBacktest::script
