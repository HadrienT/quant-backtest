#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>

#include "quantBacktest/script/operators.hpp"
#include "quantBacktest/script/program.hpp"

#include "support/script_fuzz.hpp"

#include <string>
#include <utility>
#include <vector>

namespace quantBacktest::script
{

    namespace
    {

        const std::string kHead = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\n";

        std::string errorsOf(const std::string &text, const CheckOptions &options = {})
        {
            const CheckResult r = compile(text, options);
            std::string out;
            for (const Diagnostic &d : r.errors)
            {
                out += format(d) + "\n";
            }
            return out;
        }

        Program programOf(const std::string &text)
        {
            const CheckResult r = compile(text);
            EXPECT_TRUE(r.program.has_value()) << errorsOf(text);
            return r.program ? *r.program : Program{};
        }

        // The canonical text of the first signal of `head + signal line +
        // equal_weight over it`.
        std::string signalJson(const std::string &expression)
        {
            const std::string text = kHead + "signal a = " + expression + "\nportfolio equal_weight(where=top(a, 10%))\n";
            const Program p = programOf(text);
            return p.signals.empty() ? "" : to_json(p.signals[0].expression);
        }

    } // namespace

    TEST(ScriptChecker, AcceptsTheSeedScripts)
    {
        for (const std::string &text : testing::seed_scripts())
        {
            EXPECT_EQ(errorsOf(text), "") << text;
        }
    }

    TEST(ScriptChecker, WritesTheDefaultsOut)
    {
        EXPECT_EQ(signalJson("momentum(12m, 1m)"), "{\"args\":{\"lookback\":{\"months\":12},\"skip\":{\"months\":1}},\"call\":\"momentum\"}");
        EXPECT_EQ(signalJson("rank(price())"), "{\"args\":{\"within\":{\"group\":\"universe\"},\"x\":{\"args\":{},\"call\":\"price\"}},\"call\":\"rank\"}");
        const Program p = programOf(kHead + "portfolio minimum_variance()\n");
        EXPECT_EQ(to_json(p.portfolio), "{\"args\":{\"covariance\":{\"keyword\":\"ledoit_wolf\"},\"expanding\":{\"keyword\":\"false\"},"
                                        "\"max_weight\":{\"fraction\":1},\"min_weight\":{\"fraction\":0},\"where\":{\"keyword\":\"none\"},"
                                        "\"window\":{\"days\":252}},\"call\":\"minimum_variance\"}");
        EXPECT_EQ(to_json(p.schedule), "{\"args\":{\"cooldown\":{\"days\":0},\"drift\":{\"keyword\":\"none\"},"
                                       "\"execute\":{\"keyword\":\"next_close\"},\"lag\":{\"days\":0},\"min_trade\":{\"fraction\":0},"
                                       "\"rebalance\":{\"keyword\":\"monthly\"}},\"call\":\"schedule\"}");
    }

    TEST(ScriptChecker, GivesEquivalentWritingsOneCanonicalForm)
    {
        // Positional or named, in any order.
        EXPECT_EQ(signalJson("momentum(12m, 1m)"), signalJson("momentum(skip=1m, lookback=12m)"));
        // A year is twelve months; a fraction is its value, whatever its unit.
        EXPECT_EQ(signalJson("momentum(1y, 1m)"), signalJson("momentum(12m, 1m)"));
        EXPECT_EQ(signalJson("winsorize(price(), 0.05%)"), signalJson("winsorize(price(), p=5bp)"));
        // `within` after the call or as an argument.
        EXPECT_EQ(signalJson("rank(price()) within sector"), signalJson("rank(price(), within=sector)"));
        // Commutative operands, nested or not.
        EXPECT_EQ(signalJson("price() + volume() + 1"), signalJson("1 + (volume() + price())"));
        EXPECT_EQ(signalJson("2 * price()"), signalJson("price() * 2"));
        // Not commutative.
        EXPECT_NE(signalJson("price() - volume()"), signalJson("volume() - price()"));
        EXPECT_NE(signalJson("momentum(12m, 1m)"), signalJson("momentum(252d, 1m)"));
    }

    TEST(ScriptChecker, AsksForUnitsRatherThanGuessing)
    {
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay target_volatility(0.1)\n"),
                  "line 5, column 27: 'target' of target_volatility expects a fraction (10% or 5bp); this is a plain number: "
                  "write a fraction with its unit, 10% rather than 0.1\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight(window=12m)\n"),
                  "line 4, column 31: 'window' of equal_weight expects a number of trading days (63d); this is a number of months (12m): "
                  "this window counts trading days, write it in d\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = momentum(12, 1m)\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 21: 'lookback' of momentum expects a number of trading days (63d) or a number of months (12m); "
                  "this is a plain number: a duration carries its unit, d (trading days) or m (months)\n");
    }

    TEST(ScriptChecker, ANamedSignalAsksForWhatItsPaperChose)
    {
        // ADR-013: what the paper fixed has no default; the message says what
        // the paper chose.
        const std::string errors = errorsOf(kHead + "signal a = momentum()\nportfolio equal_weight(where=top(a, 10%))\n");
        EXPECT_NE(errors.find("line 4, column 12: momentum needs 'lookback': when the return starts: the formation period J (Jegadeesh and Titman form on 3, "
                              "6, 9 or 12 months; the Fama-French UMD factor on 12 months): momentum(lookback, skip)\n"),
                  std::string::npos)
            << errors;
        EXPECT_NE(errors.find("momentum needs 'skip'"), std::string::npos) << errors;
        EXPECT_NE(errorsOf(kHead + "signal a = reversal()\nportfolio equal_weight(where=top(a, 10%))\n").find("Lehmann (1990): 1 week (5d)"), std::string::npos);
        // Every parameter without default of an operator built as its paper
        // builds it (B12, the pairs of B19, the alphas of B21) says what the paper chose.
        for (const OperatorSpec &o : operators())
        {
            const bool named = (o.runs_in == "B12" || o.runs_in == "B19" || o.runs_in == "B21") && !o.reference.empty();
            for (const Parameter &p : o.parameters)
            {
                if (named && !p.default_value)
                {
                    EXPECT_FALSE(p.paper.empty()) << o.name << "." << p.name;
                }
                EXPECT_TRUE(named || p.paper.empty()) << o.name << "." << p.name;
            }
            EXPECT_TRUE(o.family != "signal" || !o.reference.empty()) << o.name;
        }
    }

    // B21: the limits are constraints of an optimised portfolio, and nothing
    // may move its weights after them.
    TEST(ScriptChecker, ChecksTheLimitsOfAnOptimisedPortfolio)
    {
        const std::string mv = "portfolio minimum_variance()\n";
        const std::string alpha = "signal a = grinold_alpha(momentum(12m, 1m), ic=0.03, horizon=21d, volatility=volatility(252d))\n";
        for (const std::string &portfolio :
             {mv, std::string("portfolio maximum_sharpe()\n"), alpha + "portfolio mean_variance(a, risk_aversion=2.5, max_weight=10%)\n",
              alpha + "portfolio black_litterman(a, market=market_equity(), risk_aversion=2.5, confidence=50%)\n"})
        {
            EXPECT_EQ(errorsOf(kHead + portfolio + "overlay sector_limits(gics, maximum=30%), max_turnover(20%)\n"), "");
            EXPECT_EQ(errorsOf(kHead + portfolio + "overlay sector_limits(gics, minimum=2%), target_volatility(10%)\n"), "");
        }
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay max_turnover(20%)\n"),
                  "line 5, column 9: max_turnover is a constraint of an optimisation: it applies to minimum_variance, maximum_sharpe, mean_variance and "
                  "black_litterman, not to equal_weight\n");
        EXPECT_EQ(errorsOf(kHead + mv + "overlay sector_limits(gics)\n"), "line 5, column 9: sector_limits needs a limit: a maximum, a minimum or both\n");
        EXPECT_EQ(errorsOf(kHead + mv + "overlay sector_limits(universe, maximum=30%)\n"),
                  "line 5, column 23: sector_limits needs the table of 'groups' of the sectors: sector_limits(by=gics, maximum=30%)\n");
        EXPECT_NE(errorsOf(kHead + mv + "overlay sector_limits(gics, maximum=10%, minimum=20%)\n").find("the minimum weight of a sector is above the maximum"),
                  std::string::npos);
        EXPECT_EQ(errorsOf(kHead + mv + "overlay max_turnover(20%), target_volatility(10%)\n"),
                  "line 5, column 9: max_turnover does not go with target_volatility, which changes what is traded after the optimisation\n");
        EXPECT_EQ(errorsOf(kHead + mv + "overlay sector_limits(gics, maximum=30%), volatility_cap(40%)\n"),
                  "line 5, column 9: sector_limits does not go with volatility_cap, which moves weight between the sectors after the optimisation\n");
        EXPECT_EQ(errorsOf(kHead + mv + "overlay sector_limits(gics, maximum=30%), volatility_cap(40%, action=to_cash)\n"), "");
        const std::string drift = "strategy \"t\"\nuniverse all\nschedule rebalance monthly, drift(absolute=5%";
        EXPECT_NE(errorsOf(drift + ")\n" + mv + "overlay max_turnover(20%)\n").find("write action=reestimate"), std::string::npos);
        EXPECT_EQ(errorsOf(drift + ", action=reestimate)\n" + mv + "overlay max_turnover(20%)\n"), "");
        EXPECT_NE(errorsOf(kHead + "portfolio mean_variance(price())\n").find("He and Litterman (1999): 2.5"), std::string::npos);
        // The window of the volatility counts in the warm-up.
        EXPECT_EQ(errorsOf(kHead + alpha + "portfolio mean_variance(a, risk_aversion=2.5)\noverlay neutral(dollar)\n"),
                  "line 6, column 9: a mean-variance portfolio invests 100%: it can be beta neutral, not dollar neutral\n");
    }

    TEST(ScriptChecker, TheExposureIsScaledOnce)
    {
        const std::string head = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio equal_weight()\n";
        EXPECT_EQ(errorsOf(head + "overlay target_volatility(10%)\noverlay risk_managed(12%, 126d, 100%)\n"),
                  "line 5, column 9: the exposure is set once: risk_managed and target_volatility both scale the portfolio\n");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance none, drift(absolute=5%)\nportfolio equal_weight()\n"
                           "overlay volatility_managed(10%, 21d, 100%)\n"),
                  "line 5, column 9: volatility_managed measures the unscaled portfolio between its rebalancings: it needs a rebalancing calendar\n");
        EXPECT_EQ(errorsOf(head + "overlay risk_managed(12%, 126d, 200%)\n"),
                  "line 5, column 33: a gross exposure above 100% borrows: the run must allow borrowing (allow_borrowing)\n");
        EXPECT_EQ(errorsOf(head + "overlay risk_managed(12%, 126d, 200%)\n", CheckOptions{false, true}), "");
    }

    TEST(ScriptChecker, SuggestsTheNearestName)
    {
        EXPECT_EQ(errorsOf(kHead + "signal a = momentun(12m, 1m)\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 12: unknown expression 'momentun' (did you mean momentum?)\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = momentum(lookbak=12m)\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 21: momentum has no argument 'lookbak' (did you mean lookback?): momentum(lookback, skip)\n");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance montly\nportfolio equal_weight()\n"),
                  "line 3, column 20: unknown name 'montly' (did you mean monthly?): 'rebalance' of schedule takes weekly, monthly, quarterly or none, "
                  "or a calendar\n");
    }

    TEST(ScriptChecker, SaysWhereAnOperatorBelongs)
    {
        EXPECT_EQ(errorsOf(kHead + "signal a = equal_weight()\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 12: 'equal_weight' is a portfolio, it cannot stand here, where an expression is expected\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio rank(price())\n"),
                  "line 4, column 11: 'rank' is an expression, it cannot stand here, where a portfolio is expected\n");
    }

    TEST(ScriptChecker, ChecksTypes)
    {
        EXPECT_EQ(errorsOf(kHead + "score s = price() > 5\nportfolio long_short(s, long=top 10%)\n"),
                  "line 4, column 19: a score is a cross-section (one value per asset); this is a mask (a condition on each asset)\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = rank(factor(\"mkt_rf\"))\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 17: 'x' of rank expects a cross-section (one value per asset); this is a series (one value per date)\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = price() > 5 and 3\nportfolio equal_weight(where=a)\n"),
                  "line 4, column 28: 'and' joins masks; this is a plain number\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = factor(\"mkt_rf\") > 0\nportfolio equal_weight(where=a)\n"),
                  "line 4, column 29: a comparison gives a mask: it needs a cross-section on one side\n");
    }

    TEST(ScriptChecker, ChecksBoundsInTheUnitOfTheParameter)
    {
        EXPECT_EQ(errorsOf(kHead + "signal a = winsorize(price(), 60%)\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 31: 'p' of winsorize must be above 0% and below 50%\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay target_volatility(10%, estimator=ewma(1.5))\n"),
                  "line 5, column 47: 'decay' of ewma must be above 0 and below 1\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = momentum(12m, 12m)\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 26: the skipped period must be shorter than the lookback\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio long_short(price(), long=top 150%)\n"), "line 4, column 40: a share of the assets is at most 100%\n");
    }

    // Issue #102: a window that every run refuses is refused here, with its
    // position. The runs themselves are in tests/python/test_corpus.py.
    TEST(ScriptChecker, RefusesTheWindowsEveryRunRefuses)
    {
        const CheckOptions allowed{true, true};
        const std::string score = "signal s = price()\n";
        for (const std::string portfolio : {"equal_weight(", "minimum_variance(", "maximum_sharpe(", "risk_parity(", "long_short(s, long=top 10%, ",
                                            "rank_weights(s, ", "proportional(s, ", "betting_against_beta(s, ",
                                            "ts_momentum(lookback=12m, target=40%, center_of_mass=60d, "})
        {
            const std::string text = kHead + (portfolio.find("(s,") != std::string::npos ? score : "") + "portfolio " + portfolio;
            const std::string name = portfolio.substr(0, portfolio.find('('));
            const std::string errors = errorsOf(text + "window=1d)\n", allowed);
            EXPECT_NE(errors.find("'window' of " + name + " must be at least 2d\n"), std::string::npos) << errors;
            EXPECT_EQ(errorsOf(text + "window=2d)\n", allowed), "");
        }

        const std::string costs = kHead + "portfolio equal_weight()\ncosts ";
        EXPECT_EQ(errorsOf(costs + "impact(sqrt, 0.1, window=1d)\n"), "line 5, column 32: 'window' of impact must be at least 2d\n");
        EXPECT_EQ(errorsOf(costs + "impact(sqrt, 0.1, window=2d)\n"), "");
        EXPECT_EQ(errorsOf(costs + "spread(abdi_ranaldo, window=1d, min_pairs=1)\n"), "line 5, column 35: 'window' of spread must be at least 2d\n");
        EXPECT_EQ(errorsOf(costs + "spread(abdi_ranaldo, window=2d, min_pairs=1)\n"), "");
        // Ten days hold nine pairs of days; the default asks for ten.
        EXPECT_EQ(errorsOf(costs + "spread(abdi_ranaldo, window=10d)\n"),
                  "line 5, column 35: a window of 10 days holds 9 pairs of days, and min_pairs asks for 10\n");
        EXPECT_EQ(errorsOf(costs + "spread(abdi_ranaldo, window=11d)\n"), "");

        // A regression on a constant and K factors leaves no residual under
        // K + 2 days: the operator then has no value on any day, which is no
        // error. A comparison with it is false, and `not (v > 1%)` holds.
        for (const std::string op : {"residual_volatility", "low_idiosyncratic_volatility"})
        {
            const auto script = [&](const std::string &window)
            { return kHead + "signal v = " + op + "([\"a\", \"b\", \"c\"], window=" + window + ")\nportfolio long_short(v, long=top 10%)\n"; };
            EXPECT_EQ(errorsOf(script("4d")), "");
        }
        // One day is a window where a mean is all it takes.
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight(where=min_dollar_volume(1e6, window=1d))\n"), "");
    }

    // Issue #92: a run casts a whole number to an index. One that does not fit
    // became 0, and the message said the opposite of the script.
    TEST(ScriptChecker, RefusesAWholeNumberThatIsTooLarge)
    {
        const CheckOptions allowed{true, true};
        const std::string legs = kHead + "signal s = price()\nportfolio long_short(s, long=";
        const std::string overlap = legs + "top 10%)\noverlay overlapping(";
        EXPECT_EQ(errorsOf(overlap + "1e30)\n"), "line 6, column 21: 'holding' of overlapping must be at least 2 and at most 1e+06\n");
        EXPECT_NE(errorsOf(overlap + "1000001)\n"), "");
        EXPECT_EQ(errorsOf(overlap + "1e6)\n"), "");

        EXPECT_EQ(errorsOf(legs + "top 1e30)\n"), "line 5, column 34: a number of assets is at most 1e+06\n");
        EXPECT_NE(errorsOf(legs + "top 1000001)\n"), "");
        EXPECT_EQ(errorsOf(legs + "top 1e6)\n"), "");
        EXPECT_EQ(errorsOf(legs + "top 10%, short=bottom 1e30)\n", allowed), "line 5, column 52: a number of assets is at most 1e+06\n");
        for (const std::string op : {"top", "bottom"})
        {
            EXPECT_EQ(errorsOf(kHead + "signal s = price()\nportfolio equal_weight(where=" + op + "(s, 1e30))\n"),
                      "line 5, column " + std::to_string(34 + op.size()) + ": a number of assets is at most 1e+06\n");
        }

        // An operation on numbers was read as zero, with the same message, or
        // with none for a threshold.
        EXPECT_EQ(errorsOf(overlap + "2 * 3)\n"), "line 6, column 23: 'holding' of overlapping takes a number, not a calculation: write its result\n");
        EXPECT_EQ(errorsOf(kHead + "signal s = price()\nportfolio equal_weight(where=top(s, 2 * 3))\n"),
                  "line 5, column 39: 'size' of top takes a number, not a calculation: write its result\n");
        EXPECT_NE(errorsOf(kHead + "portfolio equal_weight(where=min_dollar_volume(2 * 1e6))\n"), "");
        // An operation on fractions too: the message asked for "0% rather than 0".
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay max_gross(2 * 25%)\n"),
                  "line 5, column 21: 'maximum' of max_gross takes a fraction (10% or 5bp), not a calculation: write its result\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight(where=price() > 2 * 3)\n"), "");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight(where=top(lag(2 * price(), 1d), 10%))\n"), "");

        // Every other whole number of the language takes the limit from the
        // registry, and says so in the grammar.
        std::size_t counts = 0;
        for (const OperatorSpec &o : operators())
        {
            for (const Parameter &p : o.parameters)
            {
                if (p.integer && (p.accepts & static_cast<TypeSet>(Type::Number)) != 0)
                {
                    ++counts;
                    EXPECT_LE(p.high, kMaxWhole) << o.name << " " << p.name;
                }
            }
        }
        EXPECT_GE(counts, 8u);
    }

    // Issue #104: weights that add up to 100 % cannot each be at or below
    // zero, nor each above 100 %, whatever the data.
    TEST(ScriptChecker, RefusesTheBoundsNoPortfolioSatisfies)
    {
        const CheckOptions shorts{true, false};
        for (const std::string name : {"minimum_variance", "maximum_sharpe"})
        {
            const std::string text = kHead + "portfolio " + name + "(window=21d, ";
            const auto at = [&](std::size_t before)
            { return "line 4, column " + std::to_string(text.size() - kHead.size() + before + 1) + ": "; };
            const std::string high = "'max_weight' of " + name + " must be above 0% and at most 200%\n";
            EXPECT_EQ(errorsOf(text + "min_weight=-100%, max_weight=0%)\n", shorts), at(29) + high);
            EXPECT_EQ(errorsOf(text + "min_weight=-100%, max_weight=-5%)\n", shorts), at(29) + high);
            EXPECT_EQ(errorsOf(text + "min_weight=-100%, max_weight=1%)\n", shorts), "");
            EXPECT_EQ(errorsOf(text + "min_weight=101%, max_weight=200%)\n", shorts),
                      at(11) + "'min_weight' of " + name + " must be at least -100% and at most 100%\n");
            EXPECT_EQ(errorsOf(text + "min_weight=100%, max_weight=200%)\n", shorts), "");
            // The upper bound may come from the overlay.
            EXPECT_EQ(errorsOf(text + "min_weight=30%)\noverlay max_weight(10%)\n"),
                      "line 5, column 20: the maximum weight is below the minimum weight of the portfolio\n");
            EXPECT_EQ(errorsOf(text + "min_weight=10%)\noverlay max_weight(10%)\n"), "");
        }
    }

    TEST(ScriptChecker, ReportsUnusedAndUnknownDeclarations)
    {
        EXPECT_EQ(errorsOf(kHead + "signal a = momentum(12m, 1m)\nsignal b = volatility()\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 5, column 8: the signal 'b' is not used: neither the portfolio, an overlay nor another declaration refers to it\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight(where=liquid)\n"),
                  "line 4, column 30: unknown name 'liquid': 'where' of equal_weight takes none, or a mask (a condition on each asset)\n");
        EXPECT_EQ(errorsOf(kHead + "signal a = b\nsignal b = price()\nportfolio equal_weight(where=top(a, 10%))\n"),
                  "line 4, column 12: unknown name 'b': declare it with signal b = ... on a line before this one\n"
                  "line 5, column 8: the signal 'b' is not used: neither the portfolio, an overlay nor another declaration refers to it\n");
        EXPECT_EQ(errorsOf(kHead + "signal universe = price()\nportfolio equal_weight()\n"),
                  "line 4, column 8: 'universe' is a name of the language: choose another name for the signal\n");
    }

    TEST(ScriptChecker, RefusesWhatComesInALaterWorkPackage)
    {
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\non_undefined hold\n"), "");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\non_undefined cash\n"), "");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\non_undefined skip\n"), "line 5, column 14: on_undefined takes fail, hold or cash\n");
    }

    // B16: the buy/hold band widens the legs of long_short, given as
    // fractions of the ranking.
    TEST(ScriptChecker, ChecksTheBuyHoldBand)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string ls = "portfolio long_short(price(), long=top 10%, short=bottom 10%)\n";
        EXPECT_EQ(errorsOf(kHead + ls + "overlay buy_hold_band(10%, 20%)\n", shorts), "");
        EXPECT_EQ(errorsOf(kHead + "portfolio long_short(price(), long=top 10%)\noverlay buy_hold_band(buy=10%, hold=10%)\n"), "");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay buy_hold_band(20%, 40%)\n"),
                  "line 5, column 9: buy_hold_band applies to the legs of long_short: equal_weight has no leg chosen on a ranking\n");
        EXPECT_EQ(errorsOf(kHead + ls + "overlay buy_hold_band(20%, 40%)\n", shorts),
                  "line 5, column 23: the buy fraction is the fraction of each leg: 10% here, not 20%\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio long_short(price(), long=top 5)\noverlay buy_hold_band(10%, 20%)\n"),
                  "line 4, column 40: buy_hold_band needs the legs as fractions of the ranking (top 10%), not as a count\n");
        EXPECT_EQ(errorsOf(kHead + ls + "overlay buy_hold_band(10%, 5%)\n", shorts),
                  "line 5, column 28: the hold fraction must be at least the buy fraction: an asset leaves a leg later than it enters it\n");
        EXPECT_EQ(errorsOf(kHead + ls + "overlay buy_hold_band(10%, 95%)\n", shorts),
                  "line 5, column 28: with a short leg, buy and hold together take at most 100% of the ranking: otherwise an asset held in one "
                  "leg could be bought into the other\n");
    }

    // Acceptance test 16 of ADR-022: every parameter of the pairs is written,
    // and what could hold back or resize a pair is refused where it is written.
    TEST(ScriptChecker, ChecksThePairsPortfolio)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::vector<std::pair<std::string, std::string>> parameters{
            {"formation", "12m"}, {"trading", "6"}, {"pairs", "20"}, {"open_at", "2"}, {"normalized", "formation"}, {"end", "next_rebalancing"}, {"first", "fixed_share"}, {"outside", "close"}, {"shared", "reset"}};
        const auto portfolio = [&](const std::string &name, const std::string &value)
        {
            std::string text;
            for (const auto &[parameter, written] : parameters)
            {
                const std::string &v = parameter == name ? value : written;
                if (!v.empty())
                {
                    text += (text.empty() ? "" : ", ") + parameter + "=" + v;
                }
            }
            return "portfolio pairs_distance(" + text + ")\n";
        };
        const std::string paper = portfolio("", "");
        EXPECT_EQ(errorsOf(kHead + paper, shorts), "");
        EXPECT_EQ(errorsOf(kHead + portfolio("normalized", "trading"), shorts), "");
        EXPECT_EQ(errorsOf(kHead + paper), "line 4, column 11: pairs_distance holds a short leg: the run must allow short selling (allow_short)\n");
        // None has a default: the message says what the paper took.
        for (const auto &[name, value] : parameters)
        {
            const std::string errors = errorsOf(kHead + portfolio(name, ""), shorts);
            EXPECT_EQ(errors.find("line 4, column 11: "), 0u) << name << ": " << errors;
            EXPECT_NE(errors.find("'" + name + "'"), std::string::npos) << errors;
            EXPECT_NE(errors.find("Gatev, Goetzmann and Rouwenhorst"), std::string::npos) << errors;
            EXPECT_EQ(std::count(errors.begin(), errors.end(), '\n'), 1) << errors;
        }
        for (const auto &[name, value] : std::vector<std::pair<std::string, std::string>>{{"trading", "0"}, {"trading", "1.5"}, {"trading", "1e30"}, {"pairs", "0"}, {"pairs", "2.5"}, {"pairs", "1e30"}, {"open_at", "0"}, {"open_at", "-2"}, {"formation", "1d"}, {"formation", "0m"}, {"formation", "12"}, {"normalized", "start"}, {"end", "last_day"}, {"first", "average"}, {"outside", "keep"}, {"shared", "keep"}})
        {
            const std::string errors = errorsOf(kHead + portfolio(name, value), shorts);
            EXPECT_EQ(errors.find("line 4, column "), 0u) << name << "=" << value << ": " << errors;
        }

        // A count has the range of a duration.
        for (const std::string name : {"trading", "pairs"})
        {
            EXPECT_EQ(errorsOf(kHead + portfolio(name, "1e6"), shorts), "");
            EXPECT_NE(errorsOf(kHead + portfolio(name, "1000001"), shorts).find("'" + name + "' of pairs_distance must be at least 1 and at most 1e+06"),
                      std::string::npos)
                << errorsOf(kHead + portfolio(name, "1000001"), shorts);
        }

        // Point 7 of the ADR, each at its own place.
        const auto schedule = [&](const std::string &items)
        { return "strategy \"t\"\nuniverse all\nschedule " + items + "\n" + paper; };
        EXPECT_EQ(errorsOf(schedule("rebalance every(21d, anchor=\"2015-01-02\"), execute next_open, lag 1d"), shorts), "");
        EXPECT_EQ(errorsOf(schedule("rebalance every(21d)"), shorts),
                  "line 3, column 20: pairs_distance needs the anchor of every(...), the first formation date: every(21d, anchor=\"2015-01-02\"); without "
                  "one the pairs would depend on the first date of the data\n");
        EXPECT_EQ(errorsOf(schedule("rebalance monthly, cooldown 5d"), shorts),
                  "line 3, column 38: cooldown does not apply to pairs_distance: it could hold back the closing of a pair\n");
        EXPECT_EQ(errorsOf(schedule("rebalance monthly, min_trade 1%"), shorts),
                  "line 3, column 39: min_trade does not apply to pairs_distance: it could hold back the closing of a pair\n");
        EXPECT_EQ(errorsOf(schedule("rebalance monthly, drift(absolute=5%)"), shorts),
                  "line 3, column 29: drift does not apply to pairs_distance: a leg grows with its own return until its pair closes\n");
        EXPECT_NE(errorsOf(schedule("rebalance none"), shorts).find("line 3, column "), std::string::npos);
        for (const std::string overlay : {"max_weight(5%)", "max_gross(100%)", "target_volatility(10%)", "neutral(dollar)"})
        {
            EXPECT_EQ(errorsOf(kHead + paper + "overlay " + overlay + "\n", shorts),
                      "line 5, column 9: " + overlay.substr(0, overlay.find('(')) +
                          " does not apply to pairs_distance: the size of a leg is fixed when its pair opens, and nothing may hold back its closing\n");
        }
    }

    // ADR-026: every parameter of the residuals is written, and what could hold
    // back or resize a position is refused where it is written.
    TEST(ScriptChecker, ChecksTheResidualPortfolio)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::vector<std::pair<std::string, std::string>> parameters{
            {"sectors", "sector"}, {"hedges", "etf"}, {"window", "60d"}, {"reversion", "30d"}, {"open_long", "1.25"}, {"close_long", "0.5"}, {"open_short", "1.25"}, {"close_short", "0.75"}, {"mean", "centered"}, {"hedge", "opening"}, {"size", "2%"}};
        const auto portfolio = [&](const std::string &name, const std::string &value)
        {
            std::string text;
            for (const auto &[parameter, written] : parameters)
            {
                const std::string &v = parameter == name ? value : written;
                if (!v.empty())
                {
                    text += (text.empty() ? "" : ", ") + parameter + "=" + v;
                }
            }
            return "portfolio stat_arb_residual(" + text + ")\n";
        };
        const auto schedule = [](const std::string &items)
        { return "strategy \"t\"\nuniverse all\nschedule " + items + "\n"; };
        const std::string head = schedule("rebalance none");
        const std::string paper = portfolio("", "");
        EXPECT_EQ(errorsOf(head + paper, shorts), "");
        EXPECT_EQ(errorsOf(head + portfolio("mean", "own"), shorts), "");
        EXPECT_EQ(errorsOf(head + portfolio("hedge", "daily"), shorts), "");
        EXPECT_EQ(errorsOf(schedule("rebalance none, execute same_close, lag 1d") + paper, shorts), "");
        EXPECT_EQ(errorsOf(head + paper), "line 4, column 11: stat_arb_residual holds a short leg: the run must allow short selling (allow_short)\n");
        for (const auto &[name, value] : parameters)
        {
            const std::string errors = errorsOf(head + portfolio(name, ""), shorts);
            EXPECT_EQ(errors.find("line 4, column 11: "), 0u) << name << ": " << errors;
            EXPECT_NE(errors.find("'" + name + "'"), std::string::npos) << errors;
            EXPECT_NE(errors.find("Avellaneda and Lee"), std::string::npos) << errors;
            EXPECT_EQ(std::count(errors.begin(), errors.end(), '\n'), 1) << errors;
        }
        for (const auto &[name, value] : std::vector<std::pair<std::string, std::string>>{
                 {"sectors", "universe"}, {"sectors", "etf"}, {"sectors", "12"}, {"hedges", "universe"}, {"window", "4d"}, {"window", "3m"}, {"reversion", "0d"}, {"open_long", "0"}, {"open_long", "0.5"}, {"open_short", "-1"}, {"close_long", "1.25"}, {"close_long", "-0.1"}, {"close_short", "2"}, {"mean", "zero"}, {"hedge", "weekly"}, {"size", "0%"}, {"size", "101%"}, {"size", "2"}})
        {
            const std::string errors = errorsOf(head + portfolio(name, value), shorts);
            EXPECT_EQ(errors.find("line 4, column "), 0u) << name << "=" << value << ": " << errors;
            EXPECT_EQ(std::count(errors.begin(), errors.end(), '\n'), 1) << errors;
        }
        EXPECT_NE(errorsOf(schedule("rebalance monthly") + paper, shorts).find("line 3, column 20: stat_arb_residual reads its residuals after every close"),
                  std::string::npos);
        EXPECT_EQ(errorsOf(schedule("rebalance none, cooldown 5d") + paper, shorts),
                  "line 3, column 35: cooldown does not apply to stat_arb_residual: it could hold back the closing of a position\n");
        EXPECT_EQ(errorsOf(schedule("rebalance none, min_trade 1%") + paper, shorts),
                  "line 3, column 36: min_trade does not apply to stat_arb_residual: it could hold back the closing of a position\n");
        EXPECT_EQ(errorsOf(schedule("rebalance none, drift(absolute=5%)") + paper, shorts),
                  "line 3, column 26: drift does not apply to stat_arb_residual: a leg grows with its own return until its position closes\n");
        for (const std::string overlay : {"max_weight(5%)", "max_gross(100%)", "target_volatility(10%)", "neutral(dollar)"})
        {
            EXPECT_EQ(errorsOf(head + paper + "overlay " + overlay + "\n", shorts),
                      "line 5, column 9: " + overlay.substr(0, overlay.find('(')) +
                          " does not apply to stat_arb_residual: the size of a position is fixed when it opens, and nothing may hold back its closing\n");
        }
    }

    // ADR-029: the same portfolio on principal components.
    TEST(ScriptChecker, ChecksTheResidualsOnComponents)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::vector<std::pair<std::string, std::string>> parameters{
            {"hedges", "spy"}, {"correlation", "252d"}, {"components", "15"}, {"window", "60d"}, {"reversion", "30d"}, {"open_long", "1.25"}, {"close_long", "0.5"}, {"open_short", "1.25"}, {"close_short", "0.75"}, {"mean", "centered"}, {"hedge", "daily"}, {"size", "2%"}};
        const auto script = [&](const std::string &name, const std::string &value, const std::string &schedule = "rebalance none")
        {
            std::string text;
            for (const auto &[parameter, written] : parameters)
            {
                const std::string &v = parameter == name ? value : written;
                if (!v.empty())
                {
                    text += (text.empty() ? "" : ", ") + parameter + "=" + v;
                }
            }
            return "strategy \"t\"\nuniverse all\nschedule " + schedule + "\nportfolio stat_arb_pca(" + text + ")\n";
        };
        EXPECT_EQ(errorsOf(script("", ""), shorts), "");
        EXPECT_EQ(errorsOf(script("hedge", "opening"), shorts), "");
        EXPECT_EQ(errorsOf(script("components", "56"), shorts), "");
        EXPECT_EQ(errorsOf(script("correlation", "60d"), shorts), "");
        EXPECT_EQ(errorsOf(script("", "")), "line 4, column 11: stat_arb_pca holds a short leg: the run must allow short selling (allow_short)\n");
        for (const auto &[name, value] : parameters)
        {
            const std::string errors = errorsOf(script(name, ""), shorts);
            EXPECT_NE(errors.find("'" + name + "'"), std::string::npos) << errors;
            EXPECT_NE(errors.find("Avellaneda and Lee"), std::string::npos) << errors;
            EXPECT_EQ(std::count(errors.begin(), errors.end(), '\n'), 1) << errors;
        }
        for (const auto &[name, value] : std::vector<std::pair<std::string, std::string>>{
                 {"hedges", "universe"}, {"correlation", "59d"}, {"correlation", "1y"}, {"components", "0"}, {"components", "57"}, {"components", "1.5"}, {"window", "18d"}, {"hedge", "weekly"}, {"close_short", "2"}})
        {
            const std::string errors = errorsOf(script(name, value), shorts);
            EXPECT_EQ(errors.find("line 4, column "), 0u) << name << "=" << value << ": " << errors;
            EXPECT_EQ(std::count(errors.begin(), errors.end(), '\n'), 1) << errors;
        }
        EXPECT_EQ(errorsOf(script("", "", "rebalance none, cooldown 5d"), shorts),
                  "line 3, column 35: cooldown does not apply to stat_arb_pca: it could hold back the closing of a position\n");
        EXPECT_NE(errorsOf(script("", "", "rebalance monthly"), shorts).find("stat_arb_pca reads its residuals after every close"), std::string::npos);
    }

    TEST(ScriptChecker, ChecksTheSignalPortfolios)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string ls = "portfolio long_short(price(), long=top 10%, short=bottom 10%)\n";
        EXPECT_EQ(errorsOf(kHead + ls), "line 4, column 51: a short leg sells short: the run must allow short selling (allow_short)\n");
        EXPECT_EQ(errorsOf(kHead + ls, shorts), "");
        EXPECT_EQ(errorsOf(kHead + "portfolio rank_weights(price())\n"),
                  "line 4, column 11: rank_weights holds a short leg: the run must allow short selling (allow_short)\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio long_short(price(), long=top 10%, short=top 10%)\n", shorts),
                  "line 4, column 51: the legs are chosen at opposite ends of the score: with long=top, write short=bottom\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio long_short(price(), long=top 60%, short=bottom 50%)\n", shorts),
                  "line 4, column 51: the legs overlap: together they take more than 100% of the assets\n");
        // Each neutrality with what it needs, on a portfolio that can take it.
        EXPECT_EQ(errorsOf(kHead + ls + "overlay neutral(dollar, by=gics)\n", shorts), "line 5, column 28: neutral(dollar) takes no 'by': the net weight is the sum of the weights\n");
        EXPECT_EQ(errorsOf(kHead + ls + "overlay neutral(beta)\n", shorts),
                  "line 5, column 9: neutral(beta) needs the betas: neutral(beta, by=beta(factor(\"market\"), 252d))\n");
        EXPECT_EQ(errorsOf(kHead + ls + "overlay neutral(sector, by=universe)\n", shorts),
                  "line 5, column 28: neutral(sector) needs the table of 'groups' of the sectors: neutral(sector, by=gics)\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio long_short(price(), long=top 10%)\noverlay neutral(dollar)\n", shorts),
                  "line 5, column 9: a long leg alone cannot be neutral at its gross exposure: add a short leg\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio minimum_variance(min_weight=-20%)\noverlay neutral(dollar)\n", shorts),
                  "line 5, column 9: a minimum-variance portfolio invests 100%: it can be beta neutral, not dollar neutral\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay neutral(dollar)\n", shorts),
                  "line 5, column 9: equal_weight cannot be made neutral: only long_short with a short leg, rank_weights, proportional, or minimum_variance "
                  "and mean_variance for the beta\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio rank_weights(price())\noverlay neutral(dollar), neutral(dollar)\n", shorts),
                  "line 5, column 26: 'neutral(dollar)' is given twice\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio rank_weights(price())\noverlay neutral(beta, by=beta(factor(\"mkt\"), 252d)), neutral(dollar), "
                                   "neutral(sector, by=gics), max_gross(150%)\n",
                           shorts),
                  "");
        EXPECT_EQ(errorsOf(kHead + "portfolio rank_weights(price())\noverlay risk_contribution_cap(20%)\n", shorts),
                  "line 5, column 9: the risk-contribution cap and the redistribution of a capped weight apply to long portfolios only\n");
    }

    // B12, PR 4: betting against beta levers its legs, time-series momentum
    // sizes its positions on their volatility, and the overlapping portfolios
    // are formed on a calendar.
    TEST(ScriptChecker, ChecksTheReferencePortfolios)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        CheckOptions both = shorts;
        both.allow_borrowing = true;
        const std::string bab = "portfolio betting_against_beta(shrunk_beta(factor(\"mkt\"), volatility=252d, correlation=1260d, shrink=0.6))\n";
        EXPECT_EQ(errorsOf(kHead + bab),
                  "line 4, column 11: betting_against_beta holds a short leg: the run must allow short selling (allow_short)\n"
                  "line 4, column 11: betting_against_beta levers its legs to a beta of one: the run must allow borrowing (allow_borrowing)\n");
        EXPECT_EQ(errorsOf(kHead + bab, both), "");
        EXPECT_EQ(errorsOf(kHead + bab + "overlay neutral(dollar)\n", both),
                  "line 5, column 9: neutral does not apply to betting_against_beta: its legs at a beta of one already make it beta neutral, and "
                  "levering them moves every weight\n");
        const std::string ts = "portfolio ts_momentum(lookback=12m, target=40%, center_of_mass=60d)\n";
        EXPECT_EQ(errorsOf(kHead + ts, shorts), "line 4, column 11: ts_momentum sizes each position on its volatility and can hold more than its capital: "
                                                "the run must allow borrowing (allow_borrowing), or the script cap the gross exposure with max_gross(100%)\n");
        EXPECT_EQ(errorsOf(kHead + ts + "overlay max_gross(100%)\n", shorts), "");
        EXPECT_EQ(errorsOf(kHead + ts, both), "");
        EXPECT_EQ(errorsOf(kHead + ts + "overlay max_weight(10%)\n", both),
                  "line 5, column 9: max_weight does not apply to ts_momentum: each position is sized on its own volatility\n");
        EXPECT_NE(errorsOf(kHead + "portfolio ts_momentum(lookback=12m, target=40%)\n", both).find("(Moskowitz, Ooi and Pedersen: 60 days (60d))"),
                  std::string::npos);
        const std::string ls = "portfolio long_short(momentum(6m, 5d), long=top 10%, short=bottom 10%)\n";
        EXPECT_EQ(errorsOf(kHead + ls + "overlay overlapping(holding=6)\n", shorts), "");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance none, drift(absolute=5%)\n" + ls + "overlay overlapping(6)\n", shorts),
                  "line 5, column 9: overlapping portfolios are formed on a calendar: it needs a rebalancing calendar\n");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance monthly, drift(absolute=5%, action=reestimate)\n" + ls +
                               "overlay overlapping(6)\n",
                           shorts),
                  "line 5, column 9: overlapping portfolios are formed on the calendar only: a drift band cannot form a new one (action reestimate)\n");
        EXPECT_EQ(errorsOf(kHead + ls + "overlay overlapping(1)\n", shorts), "line 5, column 21: 'holding' of overlapping must be at least 2 and at most 1e+06\n");
    }

    TEST(ScriptChecker, ChecksWhatTheRunAllows)
    {
        const std::string text = kHead + "portfolio minimum_variance(min_weight=-10%)\noverlay target_volatility(10%, max_gross=150%)\n";
        EXPECT_EQ(errorsOf(text), "line 4, column 39: a negative minimum weight is a short position: the run must allow short selling (allow_short)\n"
                                  "line 5, column 42: a gross exposure above 100% borrows: the run must allow borrowing (allow_borrowing)\n");
        CheckOptions allowed;
        allowed.allow_short = true;
        allowed.allow_borrowing = true;
        EXPECT_EQ(errorsOf(text, allowed), "");
    }

    TEST(ScriptChecker, ChecksTheRulesThatSpanDeclarations)
    {
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight(window=63d)\noverlay target_volatility(10%, estimator=realized(126d))\n"),
                  "line 5, column 42: the window of the estimator is longer than the estimation window of the portfolio (63d)\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio equal_weight()\noverlay target_volatility(10%), volatility_cap(40%, estimator=ewma())\n"),
                  "line 5, column 63: the risk overlays share one volatility estimator: give them the same\n");
        EXPECT_EQ(errorsOf(kHead + "portfolio risk_parity()\noverlay max_weight(20%)\n"),
                  "line 5, column 9: risk parity takes no bounds: a bounded portfolio does not have equal risk contributions\n");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance none\nportfolio equal_weight()\n"),
                  "line 3, column 20: a portfolio without a rebalancing calendar needs a trigger (drift or a risk overlay), or it is never rebalanced\n");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule rebalance every(21d, anchor=\"2020-02-30\")\nportfolio equal_weight()\n"),
                  "line 3, column 38: the anchor \"2020-02-30\" is not a date: write it \"YYYY-MM-DD\"\n");
        EXPECT_EQ(errorsOf("strategy \"t\"\nuniverse all\nschedule execute next_open\nportfolio equal_weight()\n"),
                  "line 3, column 1: the schedule says when to rebalance: add rebalance monthly (or weekly, quarterly, every(21d), none)\n");
    }

    TEST(ScriptChecker, ComputesTheWarmUp)
    {
        // The signal reads 12 months back, the portfolio estimates over 252
        // days: both are needed, neither after the other.
        EXPECT_EQ(describe(programOf(testing::seed_scripts()[0]).warm_up), "12 months and 252 trading days");
        // A time series of an expression adds up.
        const Program p = programOf(kHead + "signal a = moving_average(lag(volatility(63d), by=1m), 21d)\nportfolio equal_weight(where=top(a, 10%), window=21d)\n");
        EXPECT_EQ(describe(lookback_of(p.signals[0].expression, p)), "1 month and 83 trading days");
        EXPECT_EQ(describe(p.warm_up), "1 month and 83 trading days");
        EXPECT_EQ(describe(p.warm_up_paths), "1 month and 83 trading days");
        // Each path on its own (issue #101): the sum along it, and those that
        // another one covers left out.
        const auto paths = [](const std::string &rest)
        { return describe(programOf(kHead + rest).warm_up_paths); };
        EXPECT_EQ(paths("signal r = return(12m)\nportfolio equal_weight(where=r > 0, window=20d)\n"), "12 months, or 20 trading days, whichever is longer");
        EXPECT_EQ(paths("signal r = lag(return(12m), 5d)\nsignal v = volatility(63d)\nportfolio long_short(r / v, long=top 10%, window=21d)\n"),
                  "12 months and 5 trading days, or 63 trading days, whichever is longer");
        EXPECT_EQ(paths("signal r = momentum(6m, 5d)\nportfolio long_short(r, long=top 10%, window=63d)\noverlay risk_managed(12%, 126d, 100%)\n"),
                  "6 months and 126 trading days, or 189 trading days, whichever is longer");
        EXPECT_EQ(paths("portfolio equal_weight(window=20d)\n"), "20 trading days");
        // The betas of a neutrality come before the window of the scaling,
        // like the portfolio itself.
        const std::string scaled = "portfolio minimum_variance(window=21d)\noverlay neutral(beta, by=beta(factor(\"m\"), 60d)), volatility_managed(10%, 20d, 100%)\n";
        EXPECT_EQ(paths(scaled), "80 trading days");
        EXPECT_EQ(describe(programOf(kHead + scaled).warm_up), "80 trading days");
        // A regression over 60 days reads 60 returns, so 61 closes, and 60
        // values of its series: a lag of 5 days reaches 64 days back.
        EXPECT_EQ(paths("signal b = beta(lag(factor(\"m\"), 5d), 60d)\nportfolio long_short(b, long=top 10%, window=21d)\n"), "64 trading days");
        EXPECT_EQ(paths("signal b = beta(lag(factor(\"m\"), 1d), 60d)\nportfolio long_short(b, long=top 10%, window=21d)\n"), "60 trading days");
        // A shrunk beta reads max(20, 60 + 2) returns.
        EXPECT_EQ(paths("signal b = shrunk_beta(lag(factor(\"m\"), 5d), 20d, 60d, 0.6)\nportfolio long_short(b, long=top 10%, window=21d)\n"), "66 trading days");
        // In a sentence.
        EXPECT_EQ(describe_need({{12, 0}, {0, 252}}), "12 months, or 252 trading days, whichever is longer, of data");
        EXPECT_EQ(describe_need({{12, 5}}), "12 months and 5 trading days of data");
    }

    TEST(ScriptChecker, WalksEachDeclarationOnce)
    {
        // Every signal reads the one before it twice: the work grows with the
        // number of declarations, not with the number of paths through them.
        std::string text = kHead + "signal s0 = total_return()\n";
        for (int k = 1; k <= 100; ++k)
        {
            const std::string before = "s" + std::to_string(k - 1);
            text += "signal s" + std::to_string(k) + " = lag(" + before + ", 1d) + lag(" + before + ", 1d)\n";
        }
        const Program p = programOf(text + "portfolio equal_weight(where=top(s100, 10%), window=21d)\n");
        ASSERT_EQ(p.signals.size(), 101u);
        EXPECT_EQ(describe(lookback_of(p.signals.back().expression, p)), "101 trading days");
        EXPECT_EQ(describe(p.warm_up), "101 trading days");
    }

    TEST(ScriptChecker, RefusesAChainOfSignalsThatIsTooDeep)
    {
        std::string text = kHead + "signal s0 = total_return()\n";
        for (int k = 1; k <= 1000; ++k)
        {
            text += "signal s" + std::to_string(k) + " = -s" + std::to_string(k - 1) + "\n";
        }
        const std::string errors = errorsOf(text + "portfolio equal_weight(where=top(s1000, 10%), window=21d)\n");
        EXPECT_NE(errors.find("goes through too many other signals"), std::string::npos) << errors;
        // Reported where the limit is met, not again by what refers to it.
        EXPECT_EQ(errors.find("goes through"), errors.rfind("goes through")) << errors;
    }

    TEST(ScriptChecker, EveryOperatorHasDefaultsThatCheck)
    {
        // Each default of the catalogue is written in the language and goes
        // through the checker like any argument.
        for (const OperatorSpec &o : operators())
        {
            for (const Parameter &p : o.parameters)
            {
                if (p.default_value)
                {
                    EXPECT_NE(parse_expression(*p.default_value), nullptr) << o.name << "." << p.name;
                }
                EXPECT_FALSE(p.description.empty()) << o.name << "." << p.name;
            }
            EXPECT_FALSE(o.summary.empty()) << o.name;
        }
    }

} // namespace quantBacktest::script
