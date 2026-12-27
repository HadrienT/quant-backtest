#include <gtest/gtest.h>

#include "quantBacktest/script/program.hpp"
#include "quantBacktest/script/syntax.hpp"

#include "support/script_fuzz.hpp"

#include <algorithm>
#include <string>

namespace quantBacktest::script
{

    namespace
    {

        // Every error has a position inside the text (or just after its last
        // line) and a message.
        void expectLocated(const std::string &text, const ParseResult &r)
        {
            const std::size_t lines = static_cast<std::size_t>(std::count(text.begin(), text.end(), '\n')) + 1;
            for (const Diagnostic &d : r.errors)
            {
                ASSERT_GE(d.at.line, 1u) << text;
                ASSERT_LE(d.at.line, lines) << text;
                ASSERT_GE(d.at.column, 1u) << text;
                ASSERT_FALSE(d.message.empty()) << text;
            }
        }

        void check(const std::string &text, const CheckOptions &options = {})
        {
            const ParseResult first = parse(text);
            expectLocated(text, first);
            // Parsing is a function of the text.
            const ParseResult second = parse(text);
            ASSERT_EQ(dump(first.script), dump(second.script));
            ASSERT_EQ(first.errors.size(), second.errors.size());

            // The checks never throw either, and a script either passes them
            // or fails with located errors, never both.
            const CheckResult checked = compile(text, options);
            ASSERT_NE(checked.program.has_value(), !checked.errors.empty()) << text;
            for (const Diagnostic &d : checked.errors)
            {
                ASSERT_GE(d.at.line, 1u) << text;
                ASSERT_GE(d.at.column, 1u) << text;
                ASSERT_FALSE(d.message.empty()) << text;
            }
            if (checked.program)
            {
                ASSERT_EQ(to_json(checked.program->portfolio), to_json(compile(text, options).program->portfolio));
            }
        }

    } // namespace

    TEST(ScriptFuzz, TheSeedScriptsParse)
    {
        for (const std::string &text : testing::seed_scripts())
        {
            const ParseResult r = parse(text);
            EXPECT_TRUE(r.errors.empty()) << (r.errors.empty() ? "" : format(r.errors.front())) << "\n"
                                          << text;
        }
    }

    TEST(ScriptFuzz, GrammaticalScriptsCheckOrFailWithLocatedErrors)
    {
        testing::ScriptFuzzer fuzzer(20261215);
        for (int k = 0; k < 4000; ++k)
        {
            check(fuzzer.grammatical());
        }
    }

    TEST(ScriptFuzz, MutatedScriptsCheckOrFailWithLocatedErrors)
    {
        testing::ScriptFuzzer fuzzer(42);
        for (int k = 0; k < 4000; ++k)
        {
            for (const std::string &text : testing::seed_scripts())
            {
                check(fuzzer.mutated(text));
            }
        }
    }

    // The scripts above never sell short: the pairs need the run to allow it.
    TEST(ScriptFuzz, MutatedPairsCheckOrFailWithLocatedErrors)
    {
        testing::ScriptFuzzer fuzzer(61);
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string pairs = "strategy \"Pairs\"\nuniverse all\nschedule rebalance every(21d, anchor=\"2015-01-02\"), lag 1d\n"
                                  "portfolio pairs_distance(formation=12m, trading=6, pairs=20, open_at=2, normalized=trading,\n"
                                  "    end=next_rebalancing, first=fixed_share, outside=close, shared=reset)\non_undefined hold\n";
        ASSERT_TRUE(compile(pairs, shorts).program);
        const std::string residuals = "strategy \"Residuals\"\nuniverse all\nschedule rebalance none, lag 1d\n"
                                      "portfolio stat_arb_residual(sectors=sector, hedges=etf, window=60d, reversion=30d, open_long=1.25, close_long=0.5, "
                                      "open_short=1.25, close_short=0.75, mean=centered, hedge=opening, size=2%)\n";
        ASSERT_TRUE(compile(residuals, shorts).program);
        const std::string components = "strategy \"Components\"\nuniverse all\nschedule rebalance none, lag 1d\n"
                                       "portfolio stat_arb_pca(hedges=spy, correlation=252d, components=15, window=60d, reversion=30d, open_long=1.25, "
                                       "close_long=0.5, open_short=1.25, close_short=0.75, mean=centered, hedge=daily, size=2%)\n";
        ASSERT_TRUE(compile(components, shorts).program);
        for (int k = 0; k < 4000; ++k)
        {
            check(fuzzer.mutated(pairs), shorts);
            check(fuzzer.mutated(residuals), shorts);
            check(fuzzer.mutated(components), shorts);
        }
    }

} // namespace quantBacktest::script
