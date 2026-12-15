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

        void check(const std::string &text)
        {
            const ParseResult first = parse(text);
            expectLocated(text, first);
            // Parsing is a function of the text.
            const ParseResult second = parse(text);
            ASSERT_EQ(dump(first.script), dump(second.script));
            ASSERT_EQ(first.errors.size(), second.errors.size());

            // The checks never throw either, and a script either passes them
            // or fails with located errors, never both.
            const CheckResult checked = compile(text);
            ASSERT_NE(checked.program.has_value(), !checked.errors.empty()) << text;
            for (const Diagnostic &d : checked.errors)
            {
                ASSERT_GE(d.at.line, 1u) << text;
                ASSERT_GE(d.at.column, 1u) << text;
                ASSERT_FALSE(d.message.empty()) << text;
            }
            if (checked.program)
            {
                ASSERT_EQ(to_json(checked.program->portfolio), to_json(compile(text).program->portfolio));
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

} // namespace quantBacktest::script
