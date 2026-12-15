#include <gtest/gtest.h>

#include "quantBacktest/script/syntax.hpp"

#include <string>

namespace quantBacktest::script
{

    namespace
    {

        const char *const kMomentum = R"(strategy "Momentum 12-1, top decile, volatility target"
universe  sp500_members                      # point-in-time membership
schedule  rebalance monthly, execute next_close
signal    mom   = momentum(lookback=12m, skip=1m)       # Jegadeesh & Titman (1993)
score     s     = rank(mom) within universe
portfolio long_short(s, long=top 10%, short=none, weights=equal)
overlay   target_volatility(10%, estimator=realized(126d))  # Barroso & Santa-Clara (2015)
costs     proportional(5bp), impact(sqrt, coefficient=0.1)
on_undefined fail
)";

        std::string errorsOf(const std::string &text)
        {
            const ParseResult r = parse(text);
            std::string out;
            for (const Diagnostic &d : r.errors)
            {
                out += format(d) + "\n";
            }
            return out;
        }

        // The smallest valid script with `body` as its portfolio line.
        std::string withPortfolio(const std::string &portfolio)
        {
            return "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio " + portfolio + "\n";
        }

    } // namespace

    TEST(ScriptSyntax, ParsesTheExampleOfTheSpecification)
    {
        const ParseResult r = parse(kMomentum);
        ASSERT_TRUE(r.errors.empty()) << errorsOf(kMomentum);
        EXPECT_EQ(dump(r.script), "(strategy \"Momentum 12-1, top decile, volatility target\")\n"
                                  "(universe sp500_members)\n"
                                  "(schedule (rebalance monthly) (execute next_close))\n"
                                  "(signal mom (momentum lookback=12m skip=1m))\n"
                                  "(score s (within (rank mom) universe))\n"
                                  "(portfolio (long_short s long=(top 10%) short=none weights=equal))\n"
                                  "(overlay (target_volatility 10% estimator=(realized 126d)))\n"
                                  "(costs (proportional 5bp) (impact sqrt coefficient=0.1))\n"
                                  "(on_undefined fail)");
    }

    TEST(ScriptSyntax, KeepsThePositionOfEveryNode)
    {
        const ParseResult r = parse(kMomentum);
        const Declaration &signal = r.script.declarations[2];
        EXPECT_EQ(signal.at.line, 4u);
        EXPECT_EQ(signal.at.column, 1u);
        EXPECT_EQ(signal.name_at.column, 11u);
        const Expr &call = *signal.items[0];
        EXPECT_EQ(call.at.line, 4u);
        EXPECT_EQ(call.at.column, 19u);
        EXPECT_EQ(call.arguments[1].name_at.column, 42u);
        EXPECT_EQ(call.arguments[1].value->at.column, 47u);
    }

    TEST(ScriptSyntax, GivesOperatorsTheirUsualPrecedence)
    {
        const ParseResult r = parse("strategy \"t\"\nuniverse all\nschedule rebalance monthly\n"
                                    "signal a = 1 + 2 * -x / 3 - y\n"
                                    "signal b = not a > 1 and b <= 2 or c\n"
                                    "signal c = (1 + 2) * 3\n"
                                    "portfolio equal_weight()\n");
        ASSERT_TRUE(r.errors.empty());
        EXPECT_EQ(dump(*r.script.declarations[2].items[0]), "(- (+ 1 (/ (* 2 (- x)) 3)) y)");
        EXPECT_EQ(dump(*r.script.declarations[3].items[0]), "(or (and (not (> a 1)) (<= b 2)) c)");
        EXPECT_EQ(dump(*r.script.declarations[4].items[0]), "(* (+ 1 2) 3)");
    }

    TEST(ScriptSyntax, ReadsNumbersWithTheirUnits)
    {
        const ParseResult r = parse(withPortfolio("f(1, 2.5, 10%, 5bp, 63d, 12m, 1y, 1e6, 2.5e-3)"));
        ASSERT_TRUE(r.errors.empty()) << errorsOf(withPortfolio("f(1, 2.5, 10%, 5bp, 63d, 12m, 1y, 1e6, 2.5e-3)"));
        EXPECT_EQ(dump(*r.script.declarations[2].items[0]), "(f 1 2.5 10% 5bp 63d 12m 1y 1e6 2.5e-3)");
    }

    TEST(ScriptSyntax, BreaksLinesInsideParenthesesAndAfterCommas)
    {
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance monthly,\n    execute next_close\n"
                                 "signal a = momentum(\n    lookback=12m,\n    skip=1m\n)\nportfolio equal_weight()\n"
                                 "costs proportional(5bp),\n      impact(sqrt, coefficient=0.1)\n";
        const ParseResult r = parse(text);
        ASSERT_TRUE(r.errors.empty()) << errorsOf(text);
        EXPECT_EQ(r.script.declarations[1].items.size(), 2u);
        EXPECT_EQ(r.script.declarations[4].items.size(), 2u);
    }

    TEST(ScriptSyntax, ReadsListsStringsAndScheduleCalls)
    {
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance every(21d), anchor \"2020-01-02\", cooldown 5d\n"
                                 "signal r = residual_volatility(factors=[\"mkt_rf\", \"smb\"], window=252d)\nportfolio equal_weight()\n";
        const ParseResult r = parse(text);
        ASSERT_TRUE(r.errors.empty()) << errorsOf(text);
        EXPECT_EQ(dump(*r.script.declarations[1].items[0]), "(rebalance (every 21d))");
        EXPECT_EQ(dump(*r.script.declarations[1].items[1]), "(anchor \"2020-01-02\")");
        EXPECT_EQ(dump(*r.script.declarations[2].items[0]), "(residual_volatility factors=[\"mkt_rf\" \"smb\"] window=252d)");
    }

    TEST(ScriptSyntax, LocatesAnUnknownUnit)
    {
        EXPECT_EQ(errorsOf(withPortfolio("f(12w)")), "line 4, column 13: unknown unit 'w' after the number 12: write % or bp for a fraction, "
                                                     "d (trading days), m (months) or y (years) for a duration\n");
    }

    TEST(ScriptSyntax, LocatesAMissingParenthesis)
    {
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal a = momentum(lookback=12m\n"
                                 "portfolio equal_weight()\n";
        EXPECT_EQ(errorsOf(text), "line 4, column 20: this parenthesis or bracket is not closed\n"
                                  "line 6, column 1: the script has no 'portfolio' declaration\n");
    }

    TEST(ScriptSyntax, ReportsEveryBrokenLineInOnePass)
    {
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\n"
                                 "signal a = 1 +\n"
                                 "signal b == 2\n"
                                 "signal c = f(x y)\n"
                                 "portfolio equal_weight()\n";
        EXPECT_EQ(errorsOf(text), "line 4, column 15: expected a value, a name or a call, found the end of the line\n"
                                  "line 5, column 11: expected a value, a name or a call, found '='\n"
                                  "line 6, column 16: expected ',' or ')', found 'y'\n");
    }

    TEST(ScriptSyntax, EnforcesTheOrderOfTheDeclarations)
    {
        const std::string text = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio equal_weight()\n"
                                 "signal a = momentum()\nuniverse other\n";
        EXPECT_EQ(errorsOf(text), "line 5, column 1: 'signal' comes after 'portfolio': the declarations follow the order universe, schedule, "
                                  "signal, score, portfolio, overlay, costs, on_undefined\n"
                                  "line 6, column 1: a script has one 'universe' declaration\n");
    }

    TEST(ScriptSyntax, RequiresTheHeaderAndTheMandatoryDeclarations)
    {
        EXPECT_EQ(errorsOf("universe all\n"), "line 1, column 1: a script starts with: strategy \"its name\"\n"
                                              "line 2, column 1: the script has no 'schedule' declaration\n"
                                              "line 2, column 1: the script has no 'portfolio' declaration\n");
        EXPECT_EQ(errorsOf(""), "line 1, column 1: a script starts with: strategy \"its name\"\n"
                                "line 1, column 1: the script has no 'universe' declaration\n"
                                "line 1, column 1: the script has no 'schedule' declaration\n"
                                "line 1, column 1: the script has no 'portfolio' declaration\n");
    }

    TEST(ScriptSyntax, RefusesReservedWordsAsNames)
    {
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal and = 1\nportfolio equal_weight()\n"),
                  "line 4, column 8: 'and' is a reserved word: it cannot be the name of the signal\n");
    }

    TEST(ScriptSyntax, RefusesChainedComparisonsAndUnclosedStrings)
    {
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal a = 1 < x < 2\nportfolio equal_weight()\n"),
                  "line 4, column 18: comparisons do not chain: write a < b and b < c\n");
        EXPECT_EQ(errorsOf("strategy \"t\nuniverse all\n"), "line 1, column 10: the string is not closed: a string ends with \" on the same line\n"
                                                            "line 3, column 1: the script has no 'schedule' declaration\n"
                                                            "line 3, column 1: the script has no 'portfolio' declaration\n");
    }

    TEST(ScriptSyntax, RefusesWhatIsTooLongOrTooDeep)
    {
        EXPECT_EQ(errorsOf(std::string(kMaxScriptBytes + 1, ' ')), "line 1, column 1: the script is longer than 65536 bytes\n");
        const std::string deep = std::string(200, '(') + "1" + std::string(200, ')');
        const ParseResult r = parse("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal a = " + deep + "\nportfolio equal_weight()\n");
        ASSERT_EQ(r.errors.size(), 1u);
        EXPECT_EQ(r.errors[0].message, "the expression is nested too deeply");
    }

} // namespace quantBacktest::script
