#include <gtest/gtest.h>

#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/construction/residuals.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include "support/script_fuzz.hpp"

#include <string>
#include <vector>

namespace quantBacktest::script
{

    namespace
    {

        std::string fingerprintOf(const std::string &text)
        {
            const Validation v = validate(text);
            EXPECT_TRUE(v.ok) << (v.errors.empty() ? "" : format(v.errors.front())) << "\n"
                              << text;
            return v.fingerprint;
        }

        const std::string kMomentum = "strategy \"Momentum\"\n"
                                      "universe sp500\n"
                                      "schedule rebalance monthly, execute next_close\n"
                                      "signal mom = momentum(lookback=12m, skip=1m)\n"
                                      "signal vol = volatility(63d)\n"
                                      "score s = rank(mom) within universe\n"
                                      "portfolio long_short(s, long=top 10%, where=vol < 40% and price() > 5)\n"
                                      "overlay target_volatility(10%, estimator=realized(126d)), max_weight(5%)\n"
                                      "costs proportional(5bp), impact(sqrt, coefficient=0.1)\n";

        // Every value of the canonical tree, as the read-back must write it.
        void collect(const Node &node, const std::string &op, const std::string &parameter, std::vector<std::string> &out)
        {
            switch (node.kind)
            {
                case Node::Kind::Number:
                case Node::Kind::String:
                case Node::Kind::Group:
                case Node::Kind::Keyword:
                    out.push_back(words(node, op, parameter));
                    return;
                case Node::Kind::Reference:
                    out.push_back(node.text);
                    return;
                case Node::Kind::Call:
                    for (const auto &[name, value] : node.arguments)
                    {
                        collect(value, node.text, name, out);
                    }
                    return;
                case Node::Kind::Operator:
                case Node::Kind::List:
                    for (const Node &item : node.items)
                    {
                        collect(item, op, parameter, out);
                    }
                    return;
            }
        }

    } // namespace

    TEST(ScriptCanonical, TheCorpusValidatesWithItsPinnedFingerprints)
    {
        ASSERT_GE(corpus().size(), 10u);
        for (const CorpusEntry &e : corpus())
        {
            EXPECT_FALSE(e.sentence.empty());
            CheckOptions options;
            options.allow_short = e.allow_short;
            options.allow_borrowing = e.allow_borrowing;
            const Validation v = validate(e.script, options);
            EXPECT_TRUE(v.ok) << (v.errors.empty() ? "" : format(v.errors.front())) << "\n"
                              << e.script;
            EXPECT_EQ(v.fingerprint, e.fingerprint) << e.script;
        }
    }

    // Two neutralities are one set: their order in the script does not change
    // the canonical form, and each kind changes it.
    TEST(ScriptCanonical, TheOrderOfTheNeutralitiesDoesNotMatter)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string head = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio rank_weights(price())\n";
        const auto print = [&](const std::string &overlays)
        {
            const Validation v = validate(head + overlays, shorts);
            EXPECT_TRUE(v.ok) << overlays;
            return v.fingerprint;
        };
        const std::string a = print("overlay neutral(dollar), neutral(sector, by=gics), neutral(beta, by=beta(factor(\"mkt\"), 252d))\n");
        EXPECT_EQ(a, print("overlay neutral(beta, by=beta(factor(\"mkt\"), 252d)), neutral(sector, by=gics), neutral(dollar)\n"));
        EXPECT_EQ(a, print("overlay neutral(sector, by=gics)\noverlay neutral(dollar), neutral(beta, by=beta(factor(\"mkt\"), 252d))\n"));
        EXPECT_NE(a, print("overlay neutral(dollar), neutral(sector, by=gics)\n"));
        EXPECT_NE(a, print("overlay neutral(dollar), neutral(sector, by=gics), neutral(beta, by=beta(factor(\"mkt\"), 126d))\n"));
    }

    TEST(ScriptCanonical, IgnoresWhatDoesNotChangeTheMeaning)
    {
        const std::string reference = fingerprintOf(kMomentum);
        const std::vector<std::string> same{
            // Spacing, comments, line breaks inside parentheses and after
            // commas, blank lines.
            "# a comment\nstrategy \"Momentum\"\n\nuniverse   sp500  # point in time\n"
            "schedule rebalance monthly,\n    execute next_close\n"
            "signal mom = momentum(\n  lookback = 12m,\n  skip = 1m\n)\n"
            "signal vol = volatility(63d)\n"
            "score s = rank(mom) within universe\n"
            "portfolio long_short(s, long=top 10%, where=vol < 40% and price() > 5)\n"
            "overlay target_volatility(10%, estimator=realized(126d)), max_weight(5%)\n"
            "costs proportional(5bp), impact(sqrt, coefficient=0.1)\n",
            // The title, the order of named arguments, positional against
            // named, `within` as an argument, the defaults written out, the
            // order of the schedule items, of the overlays, of the costs, of
            // the operands of `and`, of independent signals; a year for 12
            // months, 0.05% for 5bp.
            "strategy \"Another title\"\n"
            "universe sp500\n"
            "schedule execute next_close, rebalance monthly, lag 0d\n"
            "signal vol = volatility(window=63d)\n"
            "signal mom = momentum(skip=1m, lookback=1y)\n"
            "score s = rank(x=mom, within=universe)\n"
            "portfolio long_short(s, long=top 10%, short=none, weights=equal, where=price() > 5 and vol < 40%)\n"
            "overlay max_weight(5%)\n"
            "overlay target_volatility(estimator=realized(126d), target=10%, band=10%)\n"
            "costs impact(sqrt, coefficient=0.1), proportional(0.05%)\n"
            "on_undefined fail\n",
        };
        for (const std::string &text : same)
        {
            EXPECT_EQ(fingerprintOf(text), reference) << text;
        }
    }

    TEST(ScriptCanonical, ChangesWithAnySemanticChange)
    {
        const std::string reference = fingerprintOf(kMomentum);
        const std::vector<std::pair<std::string, std::string>> changes{
            {"lookback=12m", "lookback=11m"},
            {"top 10%", "top 20%"},
            {"monthly", "weekly"},
            {"proportional(5bp)", "proportional(6bp)"},
            {"universe sp500", "universe sp400"},
            {"vol < 40%", "vol < 45%"},
            {"next_close", "next_open"},
            {"coefficient=0.1", "coefficient=0.2"},
            {"max_weight(5%)", "max_weight(6%)"},
            {"rank(mom)", "zscore(mom)"},
            {"within universe", "within sector"},
            {"price() > 5", "5 > price()"},
        };
        for (const auto &[from, to] : changes)
        {
            std::string text = kMomentum;
            text.replace(text.find(from), from.size(), to);
            EXPECT_NE(fingerprintOf(text), reference) << from << " -> " << to;
        }
    }

    TEST(ScriptCanonical, TheReadBackNamesEveryParameter)
    {
        std::vector<std::string> scripts = testing::seed_scripts();
        scripts.push_back(kMomentum);
        for (const CorpusEntry &e : corpus())
        {
            scripts.push_back(e.script);
        }
        CheckOptions options;
        options.allow_short = true;
        options.allow_borrowing = true;
        for (const std::string &text : scripts)
        {
            const Validation v = validate(text, options);
            ASSERT_TRUE(v.ok) << text;
            const Program &p = *v.program;
            std::vector<std::string> expected{p.universe == "all" ? "every asset of the data" : p.universe};
            collect(p.schedule, "schedule", "", expected);
            collect(p.portfolio, "", "", expected);
            for (const Declared &d : p.signals)
            {
                expected.push_back("Signal " + d.name + ":");
                collect(d.expression, "", "", expected);
            }
            for (const Declared &d : p.scores)
            {
                expected.push_back("Score " + d.name + ":");
                collect(d.expression, "", "", expected);
            }
            for (const std::vector<Node> *list : {&p.overlays, &p.costs})
            {
                for (const Node &n : *list)
                {
                    collect(n, "", "", expected);
                }
            }
            for (const std::string &piece : expected)
            {
                EXPECT_NE(v.read_back.find(piece), std::string::npos) << "'" << piece << "' is missing from the read-back of\n"
                                                                      << text << "\n"
                                                                      << v.read_back;
            }
        }
    }

    // ADR-022, point 7: the read-back says where the pairs depart from the
    // paper and what the paper leaves open, and each parameter changes the
    // fingerprint.
    TEST(ScriptCanonical, TheReadBackOfThePairsSaysEveryRule)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string script = "strategy \"t\"\nuniverse all\nschedule rebalance monthly\n"
                                   "portfolio pairs_distance(formation=12m, trading=6, pairs=20, open_at=2, normalized=formation,\n"
                                   "    end=next_rebalancing, first=fixed_share, outside=close, shared=reset)\non_undefined hold\n";
        const Validation v = validate(script, shorts);
        ASSERT_TRUE(v.ok) << format(v.errors.front());
        EXPECT_EQ(v.canonical,
                  "{\"costs\":[],\"language\":2,\"on_undefined\":\"hold\",\"overlays\":[],"
                  "\"portfolio\":{\"args\":{\"end\":{\"keyword\":\"next_rebalancing\"},\"first\":{\"keyword\":\"fixed_share\"},\"formation\":{\"months\":12},"
                  "\"normalized\":{\"keyword\":\"formation\"},\"open_at\":{\"number\":2},\"outside\":{\"keyword\":\"close\"},\"pairs\":{\"number\":20},"
                  "\"shared\":{\"keyword\":\"reset\"},\"trading\":{\"number\":6}},\"call\":\"pairs_distance\"},"
                  "\"schedule\":{\"args\":{\"cooldown\":{\"days\":0},\"drift\":{\"keyword\":\"none\"},"
                  "\"execute\":{\"keyword\":\"next_close\"},\"lag\":{\"days\":0},\"min_trade\":{\"fraction\":0},\"rebalance\":{\"keyword\":\"monthly\"}},"
                  "\"call\":\"schedule\"},\"scores\":[],\"signals\":[],\"title\":\"t\",\"universe\":\"all\"}");
        for (const std::string &piece : std::vector<std::string>{
                 "the 20 closest pairs are kept",
                 "by more than 2 standard deviations",
                 "if the short leg can be borrowed that day",
                 "The sides are read after every close, whatever orders wait; a day when one of the two has no quote changes nothing.",
                 "the indices compared while trading start at the start of the formation period",
                 "is closed on the first day of the next period, where the paper closes it on the last day of its own",
                 "1/(20 x 6) of the value of the portfolio that day, from the first set on, the rest staying in cash",
                 "a pair whose leg leaves the universe is closed",
                 "all the open legs of its two assets go back to that size",
                 kPairBrokenRule,
                 kPairReversalRule,
                 kPairResentRule,
                 "the set of that day is empty and the others go on",
                 "The first decision needs 12 months of data before it."})
        {
            EXPECT_NE(v.read_back.find(piece), std::string::npos) << "'" << piece << "' is missing from\n"
                                                                  << v.read_back;
        }
        for (const auto &[from, to] : std::vector<std::pair<std::string, std::string>>{
                 {"formation=12m", "formation=6m"}, {"formation=12m", "formation=252d"}, {"trading=6", "trading=5"}, {"pairs=20", "pairs=5"}, {"open_at=2", "open_at=1.5"}, {"normalized=formation", "normalized=trading"}})
        {
            std::string text = script;
            text.replace(text.find(from), from.size(), to);
            const Validation changed = validate(text, shorts);
            ASSERT_TRUE(changed.ok) << text;
            EXPECT_NE(changed.fingerprint, v.fingerprint) << to;
        }
    }

    // ADR-026: the same for the residuals.
    TEST(ScriptCanonical, TheReadBackOfTheResidualsSaysEveryRule)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string script = "strategy \"t\"\nuniverse all\nschedule rebalance none\n"
                                   "portfolio stat_arb_residual(sectors=sector, hedges=etf, window=60d, reversion=30d, open_long=1.25, close_long=0.5, "
                                   "open_short=1.25, close_short=0.75, mean=centered, hedge=opening, size=2%)\n";
        const Validation v = validate(script, shorts);
        ASSERT_TRUE(v.ok) << format(v.errors.front());
        for (const std::string &piece : std::vector<std::string>{
                 "Avellaneda and Lee 2010",
                 "over the last 60 trading days are regressed, with a constant, on those of its hedge",
                 "the sectors of the stocks are each group of \"sector\"",
                 "the hedge of a sector is the asset that each group of \"etf\" gives it",
                 "kept if it reverts in fewer than 30 trading days",
                 "around the mean of those of all the stocks whose model is kept that day",
                 "bought when its s-score is under -1.25 and sold when it is above -0.5; it is sold short above 1.25 and bought back under 0.75",
                 "The stock leg opens at 2% of the value",
                 "of the day the position opened, where the paper hedges every day",
                 "nor is the gross exposure",
                 kResidualBrokenRule,
                 kResidualGapRule,
                 kResidualResentRule,
                 "the portfolio is read after every close",
                 "The first decision needs 60 trading days of data before it."})
        {
            EXPECT_NE(v.read_back.find(piece), std::string::npos) << "'" << piece << "' is missing from\n"
                                                                  << v.read_back;
        }
        EXPECT_EQ(v.read_back.find("built once"), std::string::npos);
        for (const auto &[from, to] : std::vector<std::pair<std::string, std::string>>{
                 {"sectors=sector", "sectors=gics"}, {"hedges=etf", "hedges=funds"}, {"window=60d", "window=61d"}, {"reversion=30d", "reversion=20d"}, {"open_long=1.25", "open_long=1.5"}, {"close_long=0.5", "close_long=0.4"}, {"open_short=1.25", "open_short=1.5"}, {"close_short=0.75", "close_short=0.5"}, {"mean=centered", "mean=own"}, {"size=2%", "size=1%"}})
        {
            std::string text = script;
            text.replace(text.find(from), from.size(), to);
            const Validation changed = validate(text, shorts);
            ASSERT_TRUE(changed.ok) << text;
            EXPECT_NE(changed.fingerprint, v.fingerprint) << to;
        }
    }

    // ADR-029: with principal components, and with a hedge set every day.
    TEST(ScriptCanonical, TheReadBackOfTheComponentsSaysEveryRule)
    {
        CheckOptions shorts;
        shorts.allow_short = true;
        const std::string script = "strategy \"t\"\nuniverse all\nschedule rebalance none\n"
                                   "portfolio stat_arb_pca(hedges=spy, correlation=252d, components=15, window=60d, reversion=30d, open_long=1.25, "
                                   "close_long=0.5, open_short=1.25, close_short=0.75, mean=centered, hedge=daily, size=2%)\n";
        const Validation v = validate(script, shorts);
        ASSERT_TRUE(v.ok) << format(v.errors.front());
        for (const std::string &piece : std::vector<std::string>{
                 "Avellaneda and Lee 2010",
                 "the correlation matrix of the daily total returns over the last 252 trading days",
                 "gives its 15 first eigenportfolios",
                 "over the last 60 trading days are regressed, with a constant, on those of these portfolios",
                 "The hedge of every stock is the one asset in a group, each group of \"spy\" counting as the market",
                 "kept if it reverts in fewer than 30 trading days",
                 "the beta being that of the day on the hedge alone, over the days of the regression",
                 "after every close, the hedge is set to minus the sum of that beta times the value held in each stock of its open positions",
                 "nor is the gross exposure",
                 kComponentsBrokenRule,
                 kComponentsGapRule,
                 kResidualResentRule,
                 "the portfolio is read after every close",
                 "The first decision needs 252 trading days of data before it."})
        {
            EXPECT_NE(v.read_back.find(piece), std::string::npos) << "'" << piece << "' is missing from\n"
                                                                  << v.read_back;
        }
        EXPECT_EQ(v.read_back.find("where the paper hedges every day"), std::string::npos);
        for (const auto &[from, to] : std::vector<std::pair<std::string, std::string>>{
                 {"hedges=spy", "hedges=etf"}, {"correlation=252d", "correlation=253d"}, {"components=15", "components=14"}, {"window=60d", "window=61d"}, {"hedge=daily", "hedge=opening"}})
        {
            std::string text = script;
            text.replace(text.find(from), from.size(), to);
            const Validation changed = validate(text, shorts);
            ASSERT_TRUE(changed.ok) << text;
            EXPECT_NE(changed.fingerprint, v.fingerprint) << to;
            EXPECT_NE(changed.read_back, v.read_back) << to;
        }
    }

    TEST(ScriptCanonical, WritesTheCanonicalForm)
    {
        const Validation v = validate("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nsignal a = 2 * price()\nportfolio equal_weight(where=a > 10)\n");
        ASSERT_TRUE(v.ok);
        EXPECT_EQ(v.canonical,
                  "{\"costs\":[],\"language\":2,\"on_undefined\":\"fail\",\"overlays\":[],"
                  "\"portfolio\":{\"args\":{\"where\":{\"op\":\">\",\"operands\":[{\"ref\":\"a\"},{\"number\":10}]},\"window\":{\"days\":252}},\"call\":\"equal_weight\"},"
                  "\"schedule\":{\"args\":{\"cooldown\":{\"days\":0},\"drift\":{\"keyword\":\"none\"},"
                  "\"execute\":{\"keyword\":\"next_close\"},\"lag\":{\"days\":0},\"min_trade\":{\"fraction\":0},\"rebalance\":{\"keyword\":\"monthly\"}},"
                  "\"call\":\"schedule\"},\"scores\":[],"
                  "\"signals\":[{\"expression\":{\"op\":\"*\",\"operands\":[{\"args\":{},\"call\":\"price\"},{\"number\":2}]},\"name\":\"a\"}],"
                  "\"title\":\"t\",\"universe\":\"all\"}");
        EXPECT_EQ(v.fingerprint.size(), 64u);
    }

    TEST(ScriptCanonical, AnInvalidScriptHasNoCanonicalForm)
    {
        const Validation v = validate("strategy \"t\"\nuniverse all\nschedule rebalance monthly\nportfolio nothing()\n");
        EXPECT_FALSE(v.ok);
        EXPECT_FALSE(v.errors.empty());
        EXPECT_TRUE(v.canonical.empty());
        EXPECT_TRUE(v.fingerprint.empty());
        EXPECT_TRUE(v.read_back.empty());
    }

    TEST(ScriptCanonical, TheGrammarNamesEveryDeclaration)
    {
        for (const char *word : {"strategy", "universe", "schedule", "signal", "score", "portfolio", "overlay", "costs", "on_undefined", "within", "top",
                                 "bottom", "underlying", "options", "long", "short", "size", "hedge"})
        {
            EXPECT_NE(grammar_ebnf().find(std::string("\"") + word + "\""), std::string::npos) << word;
        }
    }

} // namespace quantBacktest::script
