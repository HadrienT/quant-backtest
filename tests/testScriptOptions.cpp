// The lines of a script over listed options (B18, lot 2;
// blueprint/wp/B18-option-strategies.md, section 5.6): parsed and checked
// here, run by run_option_strategy in hedging/.

#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/script/interpreter.hpp"
#include "quantBacktest/script/program.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include <string>

namespace quantBacktest::script
{

    namespace
    {

        const std::string kPutWrite = "strategy \"Put-write\"\n"
                                      "underlying SPX\n"
                                      "schedule roll at_expiry\n"
                                      "options short put(expiry=first_after, days=0, strike=atm_below)\n"
                                      "size collateral(100%)\n"
                                      "costs fill(half_spread=50%)\n";

        std::string errorsOf(const std::string &text)
        {
            std::string out;
            for (const Diagnostic &d : compile(text).errors)
            {
                out += format(d) + "\n";
            }
            return out;
        }

        // The put-write with one line replaced.
        std::string with(const std::string &from, const std::string &to)
        {
            std::string text = kPutWrite;
            const std::size_t at = text.find(from);
            EXPECT_NE(at, std::string::npos) << from;
            return text.replace(at, from.size(), to);
        }

        void expectError(const std::string &text, const std::string &part)
        {
            const std::string errors = errorsOf(text);
            EXPECT_NE(errors.find(part), std::string::npos) << "expected \"" << part << "\" in:\n"
                                                            << errors << "for:\n"
                                                            << text;
        }

    } // namespace

    TEST(ScriptOptions, APutWriteChecksIntoOptionLines)
    {
        const CheckResult r = compile(kPutWrite);
        ASSERT_TRUE(r.program) << errorsOf(kPutWrite);
        ASSERT_TRUE(r.program->options);
        const OptionLines &o = *r.program->options;
        EXPECT_EQ(o.underlying, "SPX");
        EXPECT_EQ(o.side, "short");
        EXPECT_EQ(o.contract.text, "put");
        EXPECT_EQ(o.contract.argument("strike").text, "atm_below");
        EXPECT_TRUE(o.contract.argument("value").is_none());
        EXPECT_EQ(o.size.text, "collateral");
        EXPECT_DOUBLE_EQ(o.size.argument("share").number, 1.0);
        EXPECT_EQ(o.schedule.argument("roll").text, "at_expiry");
        EXPECT_EQ(o.schedule.argument("execute").text, "same_close");
        EXPECT_TRUE(o.hedge.is_none());
        ASSERT_EQ(r.program->costs.size(), 1u);
        EXPECT_DOUBLE_EQ(r.program->costs[0].argument("half_spread").number, 0.5);
    }

    TEST(ScriptOptions, TheCanonicalFormHasItsOwnKeysAndIgnoresTheWriting)
    {
        const Validation a = validate(kPutWrite);
        ASSERT_TRUE(a.ok) << errorsOf(kPutWrite);
        EXPECT_NE(a.canonical.find("\"underlying\":\"SPX\""), std::string::npos) << a.canonical;
        EXPECT_NE(a.canonical.find("\"side\":\"short\""), std::string::npos) << a.canonical;
        EXPECT_EQ(a.canonical.find("\"universe\""), std::string::npos) << a.canonical;

        // Spacing, comments and the order of named arguments do not change it.
        const std::string other = "strategy \"Another title\"\n"
                                  "underlying SPX   # the index\n"
                                  "schedule roll at_expiry, execute same_close\n"
                                  "options short put(strike=atm_below, days=0, expiry=first_after, value=none)\n"
                                  "size collateral(share=100%)\n"
                                  "costs fill(50%)\n";
        const Validation b = validate(other);
        ASSERT_TRUE(b.ok) << errorsOf(other);
        EXPECT_EQ(a.fingerprint, b.fingerprint);

        const Validation c = validate(with("collateral(100%)", "collateral(50%)"));
        ASSERT_TRUE(c.ok);
        EXPECT_NE(a.fingerprint, c.fingerprint);
    }

    TEST(ScriptOptions, TheReadBackSaysEveryRule)
    {
        const Validation v = validate(kPutWrite);
        ASSERT_TRUE(v.ok);
        for (const char *part : {"root \"SPX\"", "Sell a put at the first listed expiry later than 0 calendar days ahead",
                                 "the highest strike at most the close", "at most 100% of equity", "held to expiry",
                                 "the mid plus 50% of the quoted half-spread", "No hedge"})
        {
            EXPECT_NE(v.read_back.find(part), std::string::npos) << part << "\n"
                                                                 << v.read_back;
        }
        const Validation delta = validate(with("strike=atm_below", "strike=delta, value=-0.25, within=0.05"));
        ASSERT_TRUE(delta.ok) << delta.read_back;
        EXPECT_NE(delta.read_back.find("delta is nearest to -0.25"), std::string::npos) << delta.read_back;
        const Validation roll = validate(with("roll at_expiry", "roll every(10d)"));
        ASSERT_TRUE(roll.ok);
        EXPECT_NE(roll.read_back.find("renewed every 10 trading days"), std::string::npos) << roll.read_back;
    }

    TEST(ScriptOptions, AScriptIsOverAssetsOrOverOptionsNotBoth)
    {
        expectError("strategy \"t\"\nuniverse all\nunderlying SPX\nschedule rebalance monthly\nportfolio equal_weight()\n",
                    "'underlying' belongs to a script over options");
        expectError(with("size collateral(100%)\n", "size collateral(100%)\nportfolio equal_weight()\n"),
                    "a script over options (it names its 'underlying') has no 'portfolio'");
        expectError(with("size collateral(100%)\n", ""), "the script has no 'size' declaration");
        expectError("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio equal_weight()\ncosts fill(50%)\n",
                    "fill is the cost of a script over options");
        expectError(with("schedule roll at_expiry", "schedule rebalance monthly"), "unknown schedule item 'rebalance'");
    }

    TEST(ScriptOptions, TheFillHasNoDefault)
    {
        expectError(with("costs fill(half_spread=50%)\n", ""), "a script over options declares its fill");
        expectError(with("fill(half_spread=50%)", "proportional(5bp)"), "'proportional' is a cost of a script over assets");
        expectError(with("fill(half_spread=50%)", "fill()"), "half_spread");
        expectError(with("half_spread=50%", "half_spread=150%"), "half_spread");
    }

    TEST(ScriptOptions, TheStrikeRulesTakeTheirValues)
    {
        expectError(with("strike=atm_below", "strike=moneyness"), "strike=moneyness takes the moneyness as a positive fraction");
        expectError(with("strike=atm_below", "strike=moneyness, value=0.95"), "strike=moneyness takes the moneyness as a positive fraction");
        EXPECT_EQ(errorsOf(with("strike=atm_below", "strike=moneyness, value=95%")), "");
        expectError(with("strike=atm_below", "strike=delta, value=-0.25"), "within=0.05");
        expectError(with("strike=atm_below", "strike=delta, value=0.25, within=0.05"), "the delta of a put lies in (-1, 0)");
        expectError(with("strike=atm_below", "strike=atm, value=95%"), "strike=atm takes no value");
        expectError(with("strike=atm_below", "strike=atm, within=0.05"), "within is for strike=delta");
        expectError(with("expiry=first_after", "expiry=soonest"), "soonest");
        expectError(with("days=0", "days=1.5"), "days");
    }

    TEST(ScriptOptions, WhatThisVersionDoesNotRunIsRefusedByName)
    {
        expectError(with("options short put", "options sell put"), "options takes long or short");
        expectError(with("options short put(", "options short call("), "collateral sizes short puts only; use covered(...)");
        expectError(with("options short put(", "options long straddle("), "straddle is not available yet: it comes with B18, lot 4");
        expectError(with("size collateral(100%)\n", "size collateral(100%)\nhedge delta(daily)\n"), "delta is not available yet");
        expectError(with("options short put(", "options long put("), "collateral sizes short puts only");
        expectError(with("roll at_expiry", "roll every(10d, anchor=\"2024-01-02\")"), "every() takes no anchor here");
        std::string longCall = with("options short put(", "options long call(");
        longCall.replace(longCall.find("collateral(100%)"), 16, "notional(100%)");
        EXPECT_EQ(errorsOf(longCall), "") << "a long call sized by notional is valid";
    }

    TEST(ScriptOptions, AShortCallIsCoveredByTheUnderlying)
    {
        const std::string buyWrite = "strategy \"Buy-write\"\n"
                                     "underlying SPX\n"
                                     "schedule roll at_expiry\n"
                                     "options short call(expiry=first_after, days=0, strike=atm_above)\n"
                                     "size covered(100%)\n"
                                     "costs fill(half_spread=0%)\n";
        const Validation v = validate(buyWrite);
        ASSERT_TRUE(v.ok) << errorsOf(buyWrite);
        EXPECT_NE(v.read_back.find("covered by the units of the underlying"), std::string::npos) << v.read_back;

        std::string bare = buyWrite;
        bare.replace(bare.find("covered(100%)"), 13, "notional(100%)");
        expectError(bare, "a short call is covered by the underlying: size covered(100%)");
        expectError(with("collateral(100%)", "covered(100%)"), "covered sizes short calls only");
        std::string leveraged = buyWrite;
        leveraged.replace(leveraged.find("covered(100%)"), 13, "covered(150%)");
        expectError(leveraged, "share");
    }

    TEST(ScriptOptions, ThePremiumMayBackThePuts)
    {
        const std::string text = with("collateral(100%)", "collateral_with_premium(100%)");
        const Validation v = validate(text);
        ASSERT_TRUE(v.ok) << errorsOf(text);
        EXPECT_NE(v.read_back.find("the premium received"), std::string::npos) << v.read_back;
        EXPECT_NE(v.fingerprint, validate(kPutWrite).fingerprint);
        std::string call = text;
        call.replace(call.find("options short put("), 18, "options long call(");
        expectError(call, "collateral_with_premium sizes short puts only");
    }

    TEST(ScriptOptions, TheEngineOfAssetsRefusesAScriptOverOptions)
    {
        const CheckResult r = compile(kPutWrite);
        ASSERT_TRUE(r.program);
        EXPECT_THROW(plan(*r.program, ScriptData{}, 1, {}, 252.0), Error);
    }

} // namespace quantBacktest::script
