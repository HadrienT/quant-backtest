#include "quantBacktest/script/operators.hpp"
#include "quantBacktest/construction/pairs.hpp"
#include "quantBacktest/construction/residuals.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <utility>

namespace quantBacktest::script
{

    namespace
    {

        std::string plain(double value)
        {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%.12g", value);
            return buffer;
        }

        std::string count(double value, const char *one, const char *many)
        {
            return plain(value) + " " + (value == 1.0 ? one : many);
        }

        // The words of a keyword, by operator and parameter; a keyword that
        // is not listed is written as it is.
        const std::map<std::string, std::string> &keywordWords()
        {
            static const std::map<std::string, std::string> table{
                {"schedule.rebalance.weekly", "each week"},
                {"schedule.rebalance.monthly", "each month"},
                {"schedule.rebalance.quarterly", "each quarter"},
                {"schedule.rebalance.none", "no rebalancing calendar"},
                {"every.anchor.none", "from the first date of the data"},
                {"schedule.execute.next_close", "at the next close"},
                {"schedule.execute.next_open", "at the next open"},
                {"schedule.execute.same_close", "at the close of the decision day, by on-close orders"},
                {"schedule.drift.none", "no drift band"},
                {"drift.absolute.none", "no absolute band"},
                {"drift.relative.none", "no relative band"},
                {"drift.action.to_target", "back to the target"},
                {"drift.action.to_band_edge", "back to the edge of its band"},
                {"drift.action.reestimate", "by estimating the portfolio again"},
                {"covariance.ledoit_wolf", "a Ledoit-Wolf (2004) shrunk covariance"},
                {"covariance.sample", "the sample covariance"},
                {"expanding.false", "a sliding window"},
                {"expanding.true", "an expanding window"},
                {"where.none", "no other condition"},
                {"long_short.short.none", "no short leg"},
                {"sector_limits.minimum.none", "no minimum"},
                {"sector_limits.maximum.none", "no maximum"},
                {"long_short.weights.equal", "in equal weights, each leg summing to 100%"},
                {"long_short.weights.rank",
                 "each asset of a leg in proportion to the distance of its rank from the mean rank (Frazzini and Pedersen 2014), each leg summing to 100%"},
                {"long_short.weights.proportional", "each asset of a leg in proportion to the distance of its score from the mean score, each leg summing to 100%"},
                {"action.redistribute", "to the other assets, in proportion to their weights"},
                {"action.to_cash", "to cash"},
                {"fundamental.as_of.filed", "as of its latest filing on or before the day"},
                {"spread.estimator.corwin_schultz", "the Corwin-Schultz (2012) estimator"},
                {"spread.estimator.abdi_ranaldo", "the Abdi-Ranaldo (2017) estimator"},
                {"impact.model.sqrt", "a square-root"},
                {"pairs_distance.normalized.formation", "at the start of the formation period"},
                {"pairs_distance.normalized.trading", "on the formation day"},
                {"pairs_distance.end.next_rebalancing", "on the first day of the next period"},
                {"pairs_distance.first.fixed_share", "from the first set on"},
                {"pairs_distance.outside.close", "is closed"},
                {"pairs_distance.shared.reset", "go back to that size"},
                {"stat_arb_residual.mean.centered", "each mean being taken around the mean of those of all the stocks whose model is kept that day"},
                {"stat_arb_residual.mean.own", "each stock with its own mean"},
                {"stat_arb_residual.hedge.opening", "of the day the position opened"},
                {"stat_arb_residual.hedge.daily", "of the day"},
                {"stat_arb_pca.mean.centered", "each mean being taken around the mean of those of all the stocks whose model is kept that day"},
                {"stat_arb_pca.mean.own", "each stock with its own mean"},
                {"stat_arb_pca.hedge.opening", "of the day the position opened"},
                {"stat_arb_pca.hedge.daily", "of the day"},
                {"neutral.to.dollar", "dollar neutral"},
                {"neutral.to.beta", "beta neutral"},
                {"neutral.to.sector", "neutral within each sector"},
            };
            return table;
        }

        std::string sentenceCase(std::string text)
        {
            if (!text.empty() && text[0] >= 'a' && text[0] <= 'z')
            {
                text[0] = static_cast<char>(text[0] - 'a' + 'A');
            }
            return text;
        }

        class Reader
        {
          public:
            explicit Reader(const Program &program)
                : program_(program) {}

            std::string run()
            {
                std::vector<std::string> lines;
                lines.push_back("Strategy \"" + program_.title + "\".");
                if (program_.options)
                {
                    return join(optionLines(*program_.options, std::move(lines)));
                }
                lines.push_back(program_.universe == "all" ? "Universe: every asset of the data, as the universe table says on each day."
                                                           : "Universe: the members of \"" + program_.universe + "\" on each day.");
                for (const Declared &d : program_.signals)
                {
                    lines.push_back("Signal " + d.name + ": " + phrase(d.expression) + ".");
                }
                for (const Declared &d : program_.scores)
                {
                    lines.push_back("Score " + d.name + ": " + phrase(d.expression) + ".");
                }
                lines.push_back(portfolio(program_.portfolio));
                lines.push_back(schedule(program_.schedule));
                for (const Node &o : program_.overlays)
                {
                    lines.push_back(overlay(o));
                }
                lines.push_back(costs());
                const std::string &rule = program_.on_undefined;
                if (program_.portfolio.text == "pairs_distance")
                {
                    lines.push_back(std::string("If fewer pairs can be formed on a rebalancing day, ") +
                                    (rule == "hold"   ? "the set of that day is empty and the others go on"
                                     : rule == "cash" ? "every set ends and the portfolio sells everything that day"
                                                      : "the run stops with an error") +
                                    " (on_undefined " + rule + ")" + (rule == "fail" ? "." : "; the result lists those days."));
                    lines.push_back("The first decision needs " + describe_need(program_.warm_up_paths) + " before it.");
                    return join(lines);
                }
                if (program_.portfolio.text == "stat_arb_residual" || program_.portfolio.text == "stat_arb_pca")
                {
                    lines.push_back("A day without a stock to trade is a day in cash, not an error: on_undefined " + rule + " has nothing to act on.");
                    lines.push_back("The first decision needs " + describe_need(program_.warm_up_paths) + " before it.");
                    return join(lines);
                }
                lines.push_back(std::string("If no portfolio can be formed on a rebalancing day (no positive expected excess return for the highest Sharpe "
                                            "ratio, no neutral portfolio, an empty leg), ") +
                                (rule == "hold"   ? "the portfolio keeps what it holds and trades nothing that day"
                                 : rule == "cash" ? "the portfolio sells everything that day"
                                                  : "the run stops with an error") +
                                " (on_undefined " + rule + ")" + (rule == "fail" ? "." : "; the result lists those days."));
                lines.push_back("The first decision needs " + describe_need(program_.warm_up_paths) + " before it.");
                return join(lines);
            }

          private:
            static std::string w(const Node &call, const char *parameter) { return words(call.argument(parameter), call.text, parameter); }

            // An operand inside a longer phrase.
            std::string inner(const Node &node)
            {
                const std::string text = phrase(node);
                return node.kind == Node::Kind::Operator ? "(" + text + ")" : text;
            }

            std::string within(const Node &call)
            {
                const Node &group = call.argument("within");
                return group.text == "universe" ? " across " + words(group) : " within " + words(group);
            }

            std::string selection(const Node &call, const std::string &score)
            {
                const Node &size = call.argument("size");
                const bool top = call.text == "top";
                if (size.type == Type::Fraction)
                {
                    return std::string(top ? "the top " : "the bottom ") + words(size) + " of the assets by " + score;
                }
                return "the " + words(size) + " assets with the " + (top ? "highest " : "lowest ") + score;
            }

            std::string phrase(const Node &node)
            {
                switch (node.kind)
                {
                    case Node::Kind::Reference:
                        return node.text;
                    case Node::Kind::Number:
                    case Node::Kind::String:
                    case Node::Kind::Group:
                    case Node::Kind::Keyword:
                        return words(node);
                    case Node::Kind::List:
                    {
                        std::string out;
                        for (std::size_t k = 0; k < node.items.size(); ++k)
                        {
                            out += (k == 0 ? "" : (k + 1 == node.items.size() ? " and " : ", ")) + words(node.items[k]);
                        }
                        return out;
                    }
                    case Node::Kind::Operator:
                        return operation(node);
                    case Node::Kind::Call:
                        return call(node);
                }
                return "";
            }

            std::string operation(const Node &node)
            {
                static const std::map<std::string, std::string> joins{{"+", " plus "}, {"*", " times "}, {"-", " minus "}, {"/", " divided by "}, {"<", " below "}, {"<=", " at most "}, {">", " above "}, {">=", " at least "}, {"and", " and "}, {"or", " or "}};
                if (node.text == "neg")
                {
                    return "minus " + inner(node.items[0]);
                }
                if (node.text == "not")
                {
                    return "not " + inner(node.items[0]);
                }
                std::string out;
                for (std::size_t k = 0; k < node.items.size(); ++k)
                {
                    out += (k == 0 ? "" : joins.at(node.text)) + inner(node.items[k]);
                }
                return out;
            }

            std::string call(const Node &n)
            {
                const std::string &op = n.text;
                if (op == "price")
                {
                    return "the close of the day";
                }
                if (op == "total_return")
                {
                    return "the total return of the day, dividends and splits included";
                }
                if (op == "volume")
                {
                    return "the number of shares traded on the day";
                }
                if (op == "dollar_volume")
                {
                    return "the amount traded on the day (close times volume)";
                }
                if (op == "fundamental")
                {
                    return "the accounting figure " + w(n, "name") + ", " + w(n, "as_of");
                }
                if (op == "market_equity")
                {
                    const Node &lag = n.argument("lag");
                    return std::string("the market equity") + (lag.number == 0.0 ? " of the day" : " " + w(n, "lag") + " before the day") +
                           ": the shares outstanding " + w(n, "shares") + " of the latest filing, multiplied by the splits since, times the close";
                }
                if (op == "value")
                {
                    return "the book-to-market of Fama and French (1993): the book equity of the latest filing over the market equity " +
                           (n.argument("price_lag").number == 0.0 ? std::string("of the day") : w(n, "price_lag") + " before the day") +
                           " (Novy-Marx 2013, section 4.1), where the book equity is positive, the cheapest highest";
                }
                if (op == "profitability")
                {
                    return "the gross profitability of Novy-Marx (2013): the gross profits of the latest annual report over its total assets, the most "
                           "profitable highest";
                }
                if (op == "factor")
                {
                    return "the daily return of the factor " + w(n, "name");
                }
                if (op == "membership")
                {
                    return "membership of " + w(n, "name") + " on the day";
                }
                if (op == "return")
                {
                    return "the total return over the last " + w(n, "window");
                }
                if (op == "momentum")
                {
                    return "the momentum of Jegadeesh and Titman (1993): the total return from " + w(n, "lookback") + " ago to " + w(n, "skip") +
                           " ago, the winners highest";
                }
                if (op == "reversal")
                {
                    return "the short-term reversal of Jegadeesh (1990) and Lehmann (1990): minus the total return over the last " + w(n, "horizon") +
                           ", the losers highest";
                }
                if (op == "grinold_alpha")
                {
                    return "the annualised alpha of Grinold (1994): an information coefficient of " + w(n, "ic") + " over a horizon of " + w(n, "horizon") +
                           ", times " + inner(n.argument("volatility")) + ", times the z-score of " + inner(n.argument("score")) +
                           " across the assets, times the square root of the number of horizons in a year";
                }
                if (op == "low_volatility")
                {
                    return "the low volatility of Ang, Hodrick, Xing and Zhang (2006): minus the annualised volatility of the daily total returns over the last " +
                           w(n, "window") + ", the least volatile highest";
                }
                if (op == "low_idiosyncratic_volatility")
                {
                    return "the low idiosyncratic volatility of Ang, Hodrick, Xing and Zhang (2006): minus the annualised volatility of the residuals of the "
                           "daily excess total returns on the factors " +
                           phrase(n.argument("factors")) + " over the last " + w(n, "window") + ", the least idiosyncratic highest";
                }
                if (op == "volatility")
                {
                    return "the annualised volatility of the daily total returns over the last " + w(n, "window");
                }
                if (op == "ewma_volatility")
                {
                    return "the annualised exponentially weighted volatility of the daily total returns, with a half-life of " + w(n, "halflife") + " over the last " +
                           w(n, "window") + " (RiskMetrics 1996)";
                }
                if (op == "beta")
                {
                    return "the beta of the daily excess total returns to " + inner(n.argument("to")) + " over the last " + w(n, "window");
                }
                if (op == "carry")
                {
                    return "the carry of Koijen, Moskowitz, Pedersen and Vrugt (2018): the return of a futures product over one month if prices stay the "
                           "same, from the curve through its active contract and the next one, the highest carry highest";
                }
                if (op == "shrunk_beta")
                {
                    return "the beta of Frazzini and Pedersen (2014): the correlation of the overlapping three-day log returns with " + inner(n.argument("to")) +
                           " over the last " + w(n, "correlation") + ", times the ratio of the volatilities of the daily log returns over the last " +
                           w(n, "volatility") + ", weighted " + w(n, "shrink") + " and the rest given to a beta of one";
                }
                if (op == "residual_volatility")
                {
                    return "the annualised volatility of the residuals of the daily excess total returns on the factors " + phrase(n.argument("factors")) +
                           " over the last " + w(n, "window") + " (Ang, Hodrick, Xing and Zhang 2006)";
                }
                if (op == "moving_average")
                {
                    return "the average over the last " + w(n, "window") + " of " + inner(n.argument("x"));
                }
                if (op == "lag")
                {
                    return inner(n.argument("x")) + " as it was " + w(n, "by") + " earlier";
                }
                if (op == "rank")
                {
                    return "the rank, from 0 to 1, of " + inner(n.argument("x")) + within(n);
                }
                if (op == "zscore")
                {
                    return "the z-score of " + inner(n.argument("x")) + within(n);
                }
                if (op == "demean")
                {
                    return inner(n.argument("x")) + " minus its mean" + within(n);
                }
                if (op == "winsorize")
                {
                    return inner(n.argument("x")) + " winsorised at " + w(n, "p") + " on each side" + within(n);
                }
                if (op == "neutralize")
                {
                    const Node &by = n.argument("by");
                    return inner(n.argument("x")) + (by.kind == Node::Kind::Group ? " minus its mean within " + words(by) : " neutralised to " + inner(by));
                }
                if (op == "top" || op == "bottom")
                {
                    if (n.type == Type::Selection)
                    {
                        return selection(n, "the score");
                    }
                    return selection(n, inner(n.argument("x"))) + within(n);
                }
                if (op == "quantile")
                {
                    return "the assets in quantile " + w(n, "k") + " of " + w(n, "of") + " of " + inner(n.argument("x")) + " (1 holds the lowest)" + within(n);
                }
                if (op == "where")
                {
                    return inner(n.argument("x")) + " where " + inner(n.argument("mask"));
                }
                if (op == "min_price")
                {
                    return "a close of at least " + w(n, "minimum");
                }
                if (op == "min_dollar_volume")
                {
                    return "an average amount traded of at least " + w(n, "minimum") + " over the last " + w(n, "window");
                }
                return op;
            }

            std::string condition(const Node &call)
            {
                const Node &where = call.argument("where");
                return where.is_none() ? words(where, call.text, "where") : "the condition: " + phrase(where);
            }

            std::string bounds(const Node &call)
            {
                return ", each weight between " + w(call, "min_weight") + " and " + w(call, "max_weight");
            }

            std::string estimation(const Node &call)
            {
                return ", estimated with " + w(call, "covariance") + " over the last " + w(call, "window") + " of daily returns, on " + w(call, "expanding");
            }

            // Gatev, Goetzmann and Rouwenhorst (2006), and where ADR-022 departs
            // from them.
            std::string pairs(const Node &p)
            {
                std::string text = "Portfolio: pairs trading (Gatev, Goetzmann and Rouwenhorst 2006). On each rebalancing day, among the assets in the "
                                   "universe that day and quoted on every day of the last " +
                                   w(p, "formation") + ", each asset is matched with the one whose total return index was the closest over that period, by "
                                                       "the sum of the squared differences, and the " +
                                   w(p, "pairs") + " closest pairs are kept.";
                text += " A pair opens when its two indices differ by more than " + w(p, "open_at") +
                        " standard deviations of their difference over the formation period, long the lower and short the higher, if the short leg can be "
                        "borrowed that day, and closes when they cross; the indices compared while trading start " +
                        w(p, "normalized") + ".";
                text += " The sides are read after every close, whatever orders wait; a day when one of the two has no quote changes nothing.";
                text += " A set of pairs is traded for " + w(p, "trading") + " rebalancings; a pair still open then is closed " + w(p, "end") +
                        ", where the paper closes it on the last day of its own.";
                text += " A leg opens at 1/(" + w(p, "pairs") + " x " + w(p, "trading") + ") of the value of the portfolio that day, " + w(p, "first") +
                        ", the rest staying in cash; a pair whose leg leaves the universe " + w(p, "outside") +
                        "; when a pair changes side, all the open legs of its two assets " + w(p, "shared") + ".";
                return text + " Also, " + kPairBrokenRule + "; " + kPairReversalRule + "; " + kPairResentRule + ".";
            }

            // Avellaneda and Lee (2010), and where ADR-026 departs from them.
            std::string residuals(const Node &p)
            {
                const bool components = p.text == "stat_arb_pca";
                std::string text = "Portfolio: residual statistical arbitrage (Avellaneda and Lee 2010). After every close, ";
                if (components)
                {
                    text += "the correlation matrix of the daily total returns over the last " + w(p, "correlation") +
                            " of the stocks in the universe and quoted on every day of them gives its " + w(p, "components") +
                            " first eigenportfolios; the returns of each stock over the last " + w(p, "window") +
                            " are regressed, with a constant, on those of these portfolios. The hedge of every stock is the one asset in a group, " + w(p, "hedges") + " counting as the market; it must be in the universe and quoted on every day of the regression, and it is not traded for its own residual.";
                }
                else
                {
                    text += "the daily total returns of each stock over the last " + w(p, "window") +
                            " are regressed, with a constant, on those of its hedge: the sectors of the stocks are " + w(p, "sectors") +
                            ", and the hedge of a sector is the asset that " + w(p, "hedges") +
                            " gives it. A stock and its hedge must be in the universe and quoted on every day of that window.";
                }
                text += " The cumulated residual is fitted as an Ornstein-Uhlenbeck process, whose model is kept if it reverts in fewer than " +
                        w(p, "reversion") + "; its s-score is its distance from its mean in equilibrium standard deviations, " + w(p, "mean") + ".";
                text += " A stock is bought when its s-score is under -" + w(p, "open_long") + " and sold when it is above -" + w(p, "close_long") +
                        "; it is sold short above " + w(p, "open_short") + " and bought back under " + w(p, "close_short") +
                        "; a position opens only if its short leg can be borrowed that day, and closes when its model is no longer kept.";
                text += " The stock leg opens at " + w(p, "size") + " of the value of the portfolio that day, against beta times that of its hedge, the beta being that " +
                        w(p, "hedge");
                text += components ? " on the hedge alone, over the days of the regression (the paper does not say which beta)" : "";
                if (p.argument("hedge").text == "daily")
                {
                    text += "; after every close, the hedge is set to minus the sum of that beta times the value held in each stock of its open positions.";
                }
                else
                {
                    text += ", where the paper hedges every day; when a position opens or closes, the hedge goes back to the initial sizes of all its open "
                            "positions.";
                }
                text += " The number of positions is not bounded, nor is the gross exposure.";
                return text + " Also, " + (components ? kComponentsBrokenRule : kResidualBrokenRule) + "; " + (components ? kComponentsGapRule : kResidualGapRule) +
                       "; " + kResidualResentRule + ".";
            }

            std::string portfolio(const Node &p)
            {
                if (p.text == "stat_arb_residual" || p.text == "stat_arb_pca")
                {
                    return residuals(p);
                }
                if (p.text == "pairs_distance")
                {
                    return pairs(p);
                }
                std::string text;
                if (p.text == "equal_weight")
                {
                    text = "Portfolio: equal weights in every asset that can be held, with " + condition(p) + ".";
                }
                else if (p.text == "minimum_variance")
                {
                    text = "Portfolio: the minimum-variance portfolio of the assets that can be held, with " + condition(p) + estimation(p) + bounds(p) + ".";
                }
                else if (p.text == "maximum_sharpe")
                {
                    text = "Portfolio: the portfolio of highest Sharpe ratio among the assets that can be held, with " + condition(p) + estimation(p) +
                           ", expected excess returns equal to their mean over the window" + bounds(p) + ".";
                }
                else if (p.text == "mean_variance")
                {
                    text = "Portfolio: the portfolio of highest expected excess return less half of " + w(p, "risk_aversion") +
                           " (the risk aversion) times its variance, among the assets that can be held, with " + condition(p) + estimation(p) +
                           ", the expected returns being " + inner(p.argument("alpha")) + ", an asset without one not being held" + bounds(p) + ".";
                }
                else if (p.text == "black_litterman")
                {
                    text = "Portfolio: the Black-Litterman portfolio (1992) of the assets that can be held, with " + condition(p) + estimation(p) +
                           ". The expected excess returns are those for which the portfolio weighted by " + inner(p.argument("market")) +
                           " is the best one at a risk aversion of " + w(p, "risk_aversion") + ", moved by the views " + inner(p.argument("alpha")) +
                           " (annualised, above the equilibrium return; undefined means no view) with a confidence of " + w(p, "confidence") +
                           ", 50% being a view as uncertain as the equilibrium (He and Litterman 1999). An asset without a market value is not held" +
                           bounds(p) + ".";
                }
                else if (p.text == "risk_parity")
                {
                    text = "Portfolio: the long portfolio whose assets contribute equally to its variance (Maillard, Roncalli and Teiletche 2010), over the assets "
                           "that can be held, with " +
                           condition(p) + estimation(p) + ".";
                }
                else if (p.text == "long_short")
                {
                    const std::string score = p.argument("score").kind == Node::Kind::Reference ? p.argument("score").text : inner(p.argument("score"));
                    const Node &shortLeg = p.argument("short");
                    text = "Portfolio: buy " + selection(p.argument("long"), score) + " among the assets that can be held, " +
                           (shortLeg.is_none() ? w(p, "weights") + ", with " + w(p, "short") : "and sell short " + selection(shortLeg, score) + ", " + w(p, "weights")) +
                           ", and with " + condition(p) + " (Jegadeesh and Titman 1993).";
                }
                else if (p.text == "rank_weights")
                {
                    text = "Portfolio: the rank weights of Frazzini and Pedersen (2014, section 3.2): each asset that can be held weighs the distance of its rank by " +
                           inner(p.argument("score")) + " from the mean rank, long above the mean and short below, each leg summing to 100%, with " +
                           condition(p) + ".";
                }
                else if (p.text == "proportional")
                {
                    text = "Portfolio: long the assets that can be held with a positive " + inner(p.argument("score")) +
                           ", in proportion to it, and short those with a negative one, each leg summing to 100%, with " + condition(p) + ".";
                }
                else if (p.text == "betting_against_beta")
                {
                    text = "Portfolio: betting against beta (Frazzini and Pedersen 2014, section 3.2): long the assets that can be held whose rank by " +
                           inner(p.argument("beta")) +
                           " is below the mean rank and short those above, each weighing the distance of its rank from the mean rank, then each leg "
                           "levered to a beta of one with those betas, so that the portfolio has none; it borrows, and an asset whose beta is not known is "
                           "not held; with " +
                           condition(p) + ".";
                }
                else if (p.text == "ts_momentum")
                {
                    text = "Portfolio: time-series momentum (Moskowitz, Ooi and Pedersen 2012, section 4.1): each asset that can be held is long when its "
                           "total return over the last " +
                           w(p, "lookback") + " is above that of cash, short when below, sized at " + w(p, "target") +
                           " a year over its volatility, and divided by the number of such assets; the volatility weighs the daily returns of the window "
                           "with a centre of mass of " +
                           w(p, "center_of_mass") + ", around their weighted mean, annualised with 261 days; with " + condition(p) + ".";
                }
                else
                {
                    text = "Portfolio: " + p.text + ", with " + condition(p) + ".";
                }
                return text + " An asset can be held when it is in the universe on the day and quoted on each of the last " + w(p, "window") + ".";
            }

            std::string schedule(const Node &s)
            {
                std::string text;
                const Node &rebalance = s.argument("rebalance");
                if (rebalance.kind == Node::Kind::Call)
                {
                    text = "Rebalance every " + w(rebalance, "days") + " of the data, counted " +
                           (rebalance.argument("anchor").is_none() ? w(rebalance, "anchor") : "from the date " + w(rebalance, "anchor")) + ", after the close.";
                }
                else if (rebalance.is_none() && (program_.portfolio.text == "stat_arb_residual" || program_.portfolio.text == "stat_arb_pca"))
                {
                    text = "There is " + w(s, "rebalance") + ": the portfolio is read after every close.";
                }
                else if (rebalance.is_none())
                {
                    text = "There is " + w(s, "rebalance") + ": the portfolio is built once, then changed by its triggers only.";
                }
                else
                {
                    text = "Rebalance " + w(s, "rebalance") + ", after the close of its first trading day.";
                }
                text += " Orders are executed " + w(s, "execute") + ", with " + w(s, "lag") + " of extra delay.";
                const Node &drift = s.argument("drift");
                if (drift.is_none())
                {
                    text += " There is " + w(s, "drift") + ".";
                }
                else
                {
                    std::vector<std::string> parts;
                    const Node &absolute = drift.argument("absolute");
                    const Node &relative = drift.argument("relative");
                    parts.push_back(absolute.is_none() ? w(drift, "absolute") : "further than " + words(absolute) + " in weight");
                    parts.push_back(relative.is_none() ? w(drift, "relative") : "further than " + words(relative) + " of its target");
                    text += " A weight is brought " + w(drift, "action") + " when it drifts from its target (" + parts[0] + "; " + parts[1] +
                            ") (Whalley and Wilmott 1997).";
                }
                text += " No trigger fires within " + w(s, "cooldown") + " of a rebalancing, and a change of weight smaller than " + w(s, "min_trade") + " is not traded.";
                return text;
            }

            std::string estimator(const Node &e)
            {
                if (e.text == "ewma")
                {
                    return "an exponentially weighted covariance with decay " + w(e, "decay") + " over the last " + w(e, "window") + " of daily returns (RiskMetrics 1996)";
                }
                return "the sample covariance of the last " + w(e, "window") + " of daily returns";
            }

            std::string overlay(const Node &o)
            {
                if (o.text == "target_volatility")
                {
                    return "Scale the portfolio so that its volatility, estimated by " + estimator(o.argument("estimator")) + ", is " + w(o, "target") +
                           " a year, and rebalance when it moves further than " + w(o, "band") + " of the target from it; the sum of the absolute weights stays at or below " +
                           w(o, "max_gross") + ".";
                }
                if (o.text == "volatility_managed")
                {
                    return "Scale each target by the square of " + w(o, "target") +
                           " over the realized volatility of the portfolio's own unscaled daily returns, around their mean, over the last " + w(o, "window") +
                           " (Moreira and Muir 2017); the sum of the absolute weights stays at or below " + w(o, "max_gross") +
                           ". Nothing is held before the unscaled portfolio has that many returns.";
                }
                if (o.text == "risk_managed")
                {
                    return "Scale each target by " + w(o, "target") + " a year over the realized volatility of the portfolio's own unscaled daily returns, "
                                                                      "around zero, over the last " +
                           w(o, "window") + " (Barroso and Santa-Clara 2015); the sum of the absolute weights stays at or below " + w(o, "max_gross") +
                           ". Nothing is held before the unscaled portfolio has that many returns.";
                }
                if (o.text == "volatility_cap")
                {
                    return "Scale down the weight of an asset whose volatility, estimated by " + estimator(o.argument("estimator")) + ", is above " + w(o, "maximum") +
                           " a year, the weight taken away going " + w(o, "action") + "; this triggers when a volatility goes " + w(o, "band") +
                           " above the cap and above its level when the weight was sized (Moskowitz, Ooi and Pedersen 2012).";
                }
                if (o.text == "risk_contribution_cap")
                {
                    return "No asset carries more than " + w(o, "maximum") + " of the portfolio variance, estimated by " + estimator(o.argument("estimator")) +
                           ", the weight taken away going " + w(o, "action") + "; this triggers when a share goes " + w(o, "band") + " above the cap.";
                }
                if (o.text == "max_weight")
                {
                    return "No asset weighs more than " + w(o, "maximum") + ".";
                }
                if (o.text == "neutral")
                {
                    const std::string &to = o.argument("to").text;
                    const std::string how = is_optimised(program_.portfolio.text)
                                                ? " as a constraint of the optimisation (ADR-015)"
                                                : ", by taking the nearest portfolio with the same legs, signs and gross exposure (ADR-015)";
                    if (to == "dollar")
                    {
                        return "Make the portfolio dollar neutral, its weights summing to zero" + how + ".";
                    }
                    if (to == "beta")
                    {
                        return "Make the portfolio beta neutral, its weights times " + inner(o.argument("by")) + " summing to zero" + how +
                               "; an asset whose beta is not known is not held.";
                    }
                    return "Make the portfolio neutral within each sector of " + w(o, "by") + ", its weights summing to zero in each" + how + ".";
                }
                if (o.text == "sector_limits")
                {
                    const Node &low = o.argument("minimum");
                    const Node &high = o.argument("maximum");
                    return "Each sector of " + words(o.argument("by")) + " has " + (low.is_none() ? w(o, "minimum") : "a minimum of " + words(low)) +
                           " and " + (high.is_none() ? w(o, "maximum") : "a maximum of " + words(high)) + " for its total weight, as a constraint of the optimisation (ADR-027); an asset without a sector is in no limit.";
                }
                if (o.text == "max_turnover")
                {
                    return "A rebalancing trades at most " + w(o, "maximum") +
                           " of the portfolio one way (half the sum of the absolute changes of weight, from what is held at the close of the decision), as a "
                           "constraint of the optimisation (ADR-027); the sale of an asset that can no longer be held counts, and the limit does not apply "
                           "while nothing is held.";
                }
                if (o.text == "max_gross")
                {
                    return "Scale the portfolio down when the sum of its absolute weights is above " + w(o, "maximum") + ".";
                }
                if (o.text == "buy_hold_band")
                {
                    return "Buy an asset into a leg when it ranks in the " + w(o, "buy") + " of the score at that leg's end, and keep it while it ranks in "
                                                                                           "the " +
                           w(o, "hold") + " (the buy/hold spread of Novy-Marx and Velikov 2016), which cuts the trading.";
                }
                if (o.text == "overlapping")
                {
                    return "Hold the mean of the last " + w(o, "holding") +
                           " portfolios formed on the calendar, each kept that many rebalancings (the overlapping portfolios of Jegadeesh and Titman 1993); "
                           "an asset of an earlier portfolio that can no longer be held is sold.";
                }
                std::string text = sentenceCase(o.text) + ":";
                for (const auto &[name, value] : o.arguments)
                {
                    text += " " + name + " " + words(value, o.text, name);
                }
                return text + ".";
            }

            std::string costs()
            {
                if (program_.costs.empty())
                {
                    return "No transaction cost is charged.";
                }
                std::string text = "Costs: ";
                for (std::size_t k = 0; k < program_.costs.size(); ++k)
                {
                    const Node &c = program_.costs[k];
                    text += k == 0 ? "" : "; plus ";
                    if (c.text == "proportional")
                    {
                        text += w(c, "rate") + " of the amount traded";
                    }
                    else if (c.text == "spread")
                    {
                        text += "half the bid-ask spread estimated by " + w(c, "estimator") + " over the " + w(c, "window") + " before the execution, with at least " +
                                w(c, "min_pairs") + " valid pairs of days";
                    }
                    else if (c.text == "impact")
                    {
                        text += w(c, "model") + " market impact with coefficient " + w(c, "coefficient") + ", volatility and volume estimated over the last " +
                                w(c, "window") + " (Almgren et al. 2005)";
                    }
                }
                return text + ".";
            }

            static std::string join(const std::vector<std::string> &lines)
            {
                std::string out;
                for (const std::string &line : lines)
                {
                    out += line + "\n";
                }
                return out;
            }

            // A script over listed options (B18).
            std::vector<std::string> optionLines(const OptionLines &o, std::vector<std::string> lines)
            {
                lines.push_back("Underlying: the listed options of the root \"" + o.underlying +
                                "\", held in whole contracts; the run says how they are exercised and settled.");
                const Node &c = o.contract;
                const std::string contract = c.text == "straddle" ? "a straddle (a put and a call of the same expiry and strike)" : "a " + c.text;
                const std::string days = plain(c.argument("days").number) + " calendar day" + (c.argument("days").number == 1.0 ? "" : "s");
                const std::string expiry = c.argument("expiry").text == "nearest" ? "the listed expiry nearest to " + days + " ahead (ties to the later)"
                                                                                  : "the first listed expiry later than " + days + " ahead";
                const std::string &rule = c.argument("strike").text;
                std::string strike;
                if (rule == "atm")
                {
                    strike = "the strike nearest to the close of the underlying (ties to the lower)";
                }
                else if (rule == "atm_below")
                {
                    strike = "the highest strike at most the close of the underlying";
                }
                else if (rule == "atm_above")
                {
                    strike = "the lowest strike at least the close of the underlying";
                }
                else if (rule == "moneyness")
                {
                    strike = "the strike nearest to " + words(c.argument("value")) + " of the close of the underlying (ties to the lower)";
                }
                else
                {
                    strike = "the strike whose delta is nearest to " + words(c.argument("value")) + " (ties to the lower strike), within " +
                             words(c.argument("within")) + ", or no trade";
                }
                lines.push_back(std::string(o.side == "short" ? "Sell " : "Buy ") + contract + " at " + expiry + " and " + strike +
                                ", among the contracts with a usable quote.");
                const Node &z = o.size;
                if (z.text == "collateral")
                {
                    lines.push_back("Size: as many puts as keep strike x multiplier x contracts at most " + words(z.argument("share")) +
                                    " of equity, rounded down; that amount stays in cash as collateral.");
                }
                else if (z.text == "collateral_with_premium")
                {
                    lines.push_back("Size: as many puts as " + words(z.argument("share")) +
                                    " of equity and the premium received cover at their strike discounted to the expiry, rounded down.");
                }
                else if (z.text == "covered")
                {
                    lines.push_back("Size: each call is covered by the units of the underlying it is written on, bought at the close at no cost; as many "
                                    "as keep (close - premium) x multiplier x contracts at most " +
                                    words(z.argument("share")) + " of equity, rounded down. Dividends are paid in cash and reinvested at the next renewal.");
                }
                else if (z.text == "notional")
                {
                    lines.push_back("Size: as many contracts as keep the close of the underlying x multiplier x contracts at most " +
                                    words(z.argument("share")) + " of equity, rounded down.");
                }
                else
                {
                    lines.push_back("Size: " + words(z.argument("count")) + " contracts.");
                }
                const Node &roll = o.schedule.argument("roll");
                lines.push_back(roll.kind == Node::Kind::Call
                                    ? "The position is renewed every " + w(roll, "days") + ", the contract held being sold back first, at the close."
                                    : "The position is held to expiry and renewed at the close of the day it settles.");
                lines.push_back(o.hedge.is_none() ? "No hedge: the options are held alone."
                                                  : "The delta of the options is hedged in the underlying at its close, " + o.hedge.argument("frequency").text + ".");
                for (const Node &cost : program_.costs)
                {
                    if (cost.text == "fill")
                    {
                        // Always in percent: "50 bp of the half-spread" reads as a cost of 50 bp.
                        lines.push_back("Fills at the close: the mid plus " + plain(100.0 * cost.argument("half_spread").number) + "%" +
                                        " of the quoted half-spread on a purchase, minus it on a sale; no fill without a usable quote.");
                    }
                }
                lines.push_back("Marks: the mid of a usable quote, otherwise the model at the contract's last implied volatility.");
                return lines;
            }

            const Program &program_;
        };

    } // namespace

    std::string words(const Node &value, std::string_view op, std::string_view parameter)
    {
        switch (value.kind)
        {
            case Node::Kind::Number:
                switch (value.type)
                {
                    case Type::Fraction:
                        if (value.number != 0.0 && std::abs(value.number) < 0.01)
                        {
                            return plain(value.number * 1e4) + " bp";
                        }
                        return plain(value.number * 100.0) + "%";
                    case Type::Days:
                        return count(value.number, "trading day", "trading days");
                    case Type::Months:
                        return count(value.number, "month", "months");
                    default:
                        return plain(value.number);
                }
            case Node::Kind::String:
                return "\"" + value.text + "\"";
            case Node::Kind::Group:
                return value.text == "universe" ? "the universe" : "each group of \"" + value.text + "\"";
            case Node::Kind::Keyword:
            {
                const std::map<std::string, std::string> &table = keywordWords();
                for (const std::string &key : {std::string(op) + "." + std::string(parameter) + "." + value.text, std::string(parameter) + "." + value.text})
                {
                    const auto found = table.find(key);
                    if (found != table.end())
                    {
                        return found->second;
                    }
                }
                return value.text;
            }
            default:
                return "";
        }
    }

    std::string read_back(const Program &program)
    {
        return Reader(program).run();
    }

} // namespace quantBacktest::script
