#ifndef QUANTBACKTEST_TESTS_SUPPORT_SCRIPT_FUZZ_HPP
#define QUANTBACKTEST_TESTS_SUPPORT_SCRIPT_FUZZ_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace quantBacktest::testing
{

    /// Random strategy scripts for the fuzzing of the language: some follow
    /// the grammar (with names drawn from the catalogue and from nowhere),
    /// others are valid scripts with random bytes changed. The draws are
    /// seeded: a failure is reproduced by its seed.
    class ScriptFuzzer
    {
      public:
        explicit ScriptFuzzer(std::uint64_t seed)
            : rng_(seed) {}

        /// A script drawn from the grammar.
        std::string grammatical()
        {
            std::string s = "strategy \"" + word() + "\"\n";
            s += "universe " + pick({"all", "sp500", "and", "x"}) + "\n";
            s += "schedule " + scheduleItem();
            for (int k = 0, n = below(3); k < n; ++k)
            {
                s += ", " + scheduleItem();
            }
            s += "\n";
            for (int k = 0, n = below(4); k < n; ++k)
            {
                s += "signal " + name() + " = " + expression(0) + "\n";
            }
            for (int k = 0, n = below(3); k < n; ++k)
            {
                s += "score " + name() + " = " + expression(0) + "\n";
            }
            s += "portfolio " + call(pick(kPortfolios), 0) + "\n";
            for (int k = 0, n = below(3); k < n; ++k)
            {
                s += "overlay " + call(pick(kOverlays), 0) + "\n";
            }
            if (below(2) == 0)
            {
                s += "costs " + call(pick(kCosts), 0) + "\n";
            }
            if (below(3) == 0)
            {
                s += "on_undefined " + pick({"fail", "hold", "cash", "never"}) + "\n";
            }
            if (below(5) == 0)
            {
                shuffleLines(s);
            }
            return s;
        }

        /// `script` with one to four random edits: a byte deleted, inserted
        /// or replaced, or a span duplicated.
        std::string mutated(std::string script)
        {
            static const std::string bytes = "()[],=+-*/<>%\"#\n 0123456789.abdemyz_\t\x01\xff";
            for (int k = 0, n = 1 + below(4); k < n; ++k)
            {
                if (script.empty())
                {
                    script = "(";
                }
                const std::size_t at = static_cast<std::size_t>(below(static_cast<int>(script.size())));
                switch (below(4))
                {
                    case 0:
                        script.erase(at, 1);
                        break;
                    case 1:
                        script.insert(script.begin() + static_cast<std::ptrdiff_t>(at), bytes[static_cast<std::size_t>(below(static_cast<int>(bytes.size())))]);
                        break;
                    case 2:
                        script[at] = bytes[static_cast<std::size_t>(below(static_cast<int>(bytes.size())))];
                        break;
                    default:
                    {
                        const std::size_t length = static_cast<std::size_t>(below(16));
                        script.insert(at, script.substr(at, length));
                        break;
                    }
                }
            }
            return script;
        }

      private:
        inline static const std::vector<std::string> kPortfolios{"equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity", "long_short",
                                                                 "rank_weights", "proportional", "pairs_distance", "stat_arb_residual", "stat_arb_pca", "mean_variance", "black_litterman", "nonsense"};
        inline static const std::vector<std::string> kOverlays{"target_volatility", "volatility_cap", "risk_contribution_cap", "max_weight",
                                                               "neutral", "max_gross", "buy_hold_band", "sector_limits", "max_turnover", "nonsense"};
        inline static const std::vector<std::string> kCosts{"proportional", "spread", "impact", "nonsense"};
        inline static const std::vector<std::string> kFunctions{
            "price", "total_return", "volume", "dollar_volume", "fundamental", "factor", "membership", "return", "momentum", "volatility",
            "ewma_volatility", "beta", "residual_volatility", "moving_average", "lag", "rank", "zscore", "winsorize", "demean", "neutralize",
            "top", "bottom", "quantile", "where", "min_price", "min_dollar_volume", "realized", "ewma", "every", "f"};
        inline static const std::vector<std::string> kKeywords{"equal", "none", "monthly", "weekly", "next_close", "ledoit_wolf", "sample",
                                                               "universe", "sector", "true", "false", "sqrt", "corwin_schultz", "to_cash"};
        inline static const std::vector<std::string> kParameters{"lookback", "skip", "window", "within", "long", "short", "weights", "by", "to",
                                                                 "estimator", "band", "maximum", "where", "covariance", "factors", "p", "k", "of", "x"};

        int below(int n) { return n <= 0 ? 0 : std::uniform_int_distribution<int>(0, n - 1)(rng_); }

        std::string pick(const std::vector<std::string> &from) { return from[static_cast<std::size_t>(below(static_cast<int>(from.size())))]; }

        std::string word() { return pick({"a", "momentum", "x y", "", "Low vol"}); }

        std::string name() { return pick({"a", "b", "mom", "s", "vol", "liquid"}); }

        std::string quantity()
        {
            static const std::vector<std::string> numbers{"0", "1", "2", "5", "10", "12", "21", "63", "126", "252", "0.1", "0.94", "1e6", "1000000"};
            static const std::vector<std::string> units{"", "", "%", "bp", "d", "m", "y"};
            return pick(numbers) + pick(units);
        }

        std::string scheduleItem()
        {
            switch (below(7))
            {
                case 0:
                    return "rebalance " + pick({"monthly", "weekly", "quarterly", "none", "every(21d)", "every(5)"});
                case 1:
                    return "execute " + pick({"next_close", "next_open", "same_close", "later"});
                case 2:
                    return "cooldown " + quantity();
                case 3:
                    return "min_trade " + quantity();
                case 4:
                    return "lag " + quantity();
                case 5:
                    return "rebalance every(21d, anchor=\"" + pick({"2020-01-02", "2020-13-40", "x"}) + "\")";
                default:
                    return "drift(absolute=" + quantity() + ", action=" + pick({"to_target", "to_band_edge", "reestimate", "x"}) + ")";
            }
        }

        std::string call(const std::string &function, int depth)
        {
            std::string s = function + "(";
            for (int k = 0, n = below(4); k < n; ++k)
            {
                if (k > 0)
                {
                    s += ", ";
                }
                if (below(2) == 0)
                {
                    s += pick(kParameters) + "=";
                }
                s += expression(depth + 1);
            }
            return s + ")";
        }

        std::string expression(int depth)
        {
            const int choice = depth > 3 ? below(4) : below(11);
            switch (choice)
            {
                case 0:
                    return quantity();
                case 1:
                    return name();
                case 2:
                    return pick(kKeywords);
                case 3:
                    return "\"" + pick({"mkt_rf", "book_equity", "sector", "sp500"}) + "\"";
                case 4:
                case 5:
                case 6:
                    return call(pick(kFunctions), depth);
                case 7:
                    return expression(depth + 1) + " " + pick({"+", "-", "*", "/", "<", ">", ">=", "and", "or"}) + " " + expression(depth + 1);
                case 8:
                    return pick({"-", "not ", "("}) + expression(depth + 1) + (below(2) == 0 ? ")" : "");
                case 9:
                    return pick({"top ", "bottom "}) + quantity();
                default:
                    return call(pick(kFunctions), depth) + " within " + pick({"universe", "sector", "x"});
            }
        }

        void shuffleLines(std::string &s)
        {
            std::vector<std::string> lines;
            std::size_t start = 0;
            while (start < s.size())
            {
                const std::size_t end = s.find('\n', start);
                lines.push_back(s.substr(start, end - start + 1));
                start = end + 1;
            }
            std::shuffle(lines.begin(), lines.end(), rng_);
            s.clear();
            for (const std::string &line : lines)
            {
                s += line;
            }
        }

        std::mt19937_64 rng_;
    };

    /// The scripts the fuzzer mutates: valid ones, which exercise every
    /// declaration.
    inline const std::vector<std::string> &seed_scripts()
    {
        static const std::vector<std::string> scripts{
            "strategy \"Momentum 12-1, top decile, volatility target\"\n"
            "universe  sp500_members\n"
            "schedule  rebalance monthly, execute next_close\n"
            "signal    mom   = momentum(lookback=12m, skip=1m)\n"
            "score     s     = rank(mom) within universe\n"
            "portfolio long_short(s, long=top 10%, short=none, weights=equal)\n"
            "overlay   target_volatility(10%, estimator=realized(126d))\n"
            "costs     proportional(5bp), impact(sqrt, coefficient=0.1)\n"
            "on_undefined fail\n",
            "strategy \"Minimum variance\"\n"
            "universe all\n"
            "schedule rebalance every(21d), cooldown 5d, min_trade 1%\n"
            "portfolio minimum_variance(window=252d, covariance=ledoit_wolf, max_weight=30%)\n"
            "overlay volatility_cap(maximum=40%, band=10%, action=redistribute, estimator=ewma(decay=0.94, window=126d))\n",
            "strategy \"Low volatility among liquid stocks\"\n"
            "universe all\n"
            "schedule rebalance quarterly, execute next_open, lag 1d\n"
            "signal vol = volatility(window=63d)\n"
            "signal liquid = min_price(5) and min_dollar_volume(1000000, window=21d)\n"
            "score s = -zscore(winsorize(vol, p=1%), within=universe)\n"
            "portfolio long_short(s, long=top 20%, where=liquid, window=63d)\n"
            "costs spread(corwin_schultz, window=21d, min_pairs=10)\n",
        };
        return scripts;
    }

} // namespace quantBacktest::testing

#endif
