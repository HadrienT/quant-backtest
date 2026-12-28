#include "quantBacktest/script/operators.hpp"

#include <algorithm>
#include <cmath>

namespace quantBacktest::script
{

    const char *context_name(Context context) noexcept
    {
        switch (context)
        {
            case Context::Expression:
                return "expression";
            case Context::Portfolio:
                return "portfolio";
            case Context::Overlay:
                return "overlay";
            case Context::Cost:
                return "cost";
            case Context::Estimator:
                return "estimator";
            case Context::Calendar:
                return "calendar";
            case Context::Drift:
                return "drift";
            case Context::Schedule:
                return "schedule";
            case Context::Options:
                return "option contract";
            case Context::Size:
                return "size";
            case Context::Hedge:
                return "hedge";
        }
        return "";
    }

    const Parameter *OperatorSpec::parameter(std::string_view wanted) const
    {
        for (const Parameter &p : parameters)
        {
            if (p.name == wanted)
            {
                return &p;
            }
        }
        return nullptr;
    }

    namespace
    {

        constexpr double kInf = std::numeric_limits<double>::infinity();

        // A parameter, built by chained calls.
        struct P
        {
            Parameter p;

            P(std::string name, TypeSet accepts, std::string description)
            {
                p.name = std::move(name);
                p.accepts = accepts;
                p.description = std::move(description);
            }
            P(std::string name, Type accepts, std::string description)
                : P(std::move(name), static_cast<TypeSet>(accepts), std::move(description)) {}

            P &&otherwise(std::string value) &&
            {
                p.default_value = std::move(value);
                return std::move(*this);
            }
            P &&choices(std::vector<std::string> values) &&
            {
                p.accepts |= static_cast<TypeSet>(Type::Keyword);
                p.choices = std::move(values);
                return std::move(*this);
            }
            P &&above(double low) &&
            {
                p.low = low;
                p.low_open = true;
                return std::move(*this);
            }
            P &&atLeast(double low) &&
            {
                p.low = low;
                return std::move(*this);
            }
            P &&below(double high) &&
            {
                p.high = high;
                p.high_open = true;
                return std::move(*this);
            }
            P &&atMost(double high) &&
            {
                p.high = high;
                return std::move(*this);
            }
            P &&whole() &&
            {
                p.integer = true;
                // A duration has its own limit, where its number is read.
                if ((p.accepts & static_cast<TypeSet>(Type::Number)) != 0 && std::isinf(p.high))
                {
                    p.high = kMaxWhole;
                }
                return std::move(*this);
            }
            P &&paper(std::string text) &&
            {
                p.paper = std::move(text);
                return std::move(*this);
            }
            operator Parameter() && { return std::move(p); }
        };

        struct O
        {
            OperatorSpec o;

            O(std::string name, Context context, std::string family, Type result, std::string summary)
            {
                o.name = std::move(name);
                o.context = context;
                o.family = std::move(family);
                o.result = result;
                o.summary = std::move(summary);
            }
            O &&with(std::vector<Parameter> parameters) &&
            {
                o.parameters = std::move(parameters);
                return std::move(*this);
            }
            O &&reference(std::string text) &&
            {
                o.reference = std::move(text);
                return std::move(*this);
            }
            O &&later(std::string package, std::string issue) &&
            {
                o.runs_in = std::move(package);
                o.issue = std::move(issue);
                return std::move(*this);
            }
            O &&delivered(std::string package) &&
            {
                o.runs_in = std::move(package);
                return std::move(*this);
            }
            O &&followsX() &&
            {
                o.result_follows_x = true;
                return std::move(*this);
            }
            operator OperatorSpec() && { return std::move(o); }
        };

        std::vector<Parameter> params(std::initializer_list<P> list)
        {
            std::vector<Parameter> out;
            for (const P &p : list)
            {
                out.push_back(p.p);
            }
            return out;
        }

        // Parameters shared by several operators.
        P within()
        {
            return std::move(P("within", Type::Group, "the groups inside which the cross-section is taken: universe, or a table of 'groups'").otherwise("universe"));
        }

        P where()
        {
            return std::move(P("where", Type::Mask, "the assets that may be held, besides the universe; none for all").otherwise("none").choices({"none"}));
        }

        // A put, a call or a straddle: which expiry and which strike.
        O optionContract(const char *name, const char *summary)
        {
            return std::move(O(name, Context::Options, "options", Type::Number, summary)
                                 .with(params({std::move(P("expiry", 0, "nearest: the listed expiry nearest to `days` calendar days ahead (ties to the later); "
                                                                        "first_after: the first one later than `days`")
                                                             .choices({"nearest", "first_after"})),
                                               std::move(P("days", Type::Number, "calendar days ahead").atLeast(0).whole()),
                                               std::move(P("strike", 0, "atm, atm_below, atm_above (against the underlying close), moneyness or delta")
                                                             .choices({"atm", "atm_below", "atm_above", "moneyness", "delta"})),
                                               std::move(P("value", Type::Number | Type::Fraction, "the moneyness (95%) or the delta (-0.25) of the strike rule")
                                                             .choices({"none"})
                                                             .otherwise("none")),
                                               std::move(P("within", Type::Number, "for strike=delta: the largest gap to the target delta").choices({"none"}).otherwise("none").above(0.0))})));
        }

        // `least`: the shortest window the run can use. The return, the pair of
        // days and the standard deviation of the engine need two days.
        P window(const char *otherwise, const char *description, double least = 2)
        {
            return std::move(P("window", Type::Days, description).otherwise(otherwise).atLeast(least).whole());
        }

        P estimation()
        {
            return window("252d", "the daily returns the estimates use, ending on the decision day; an asset must be quoted on every one of them to be held");
        }

        P covariance()
        {
            return std::move(P("covariance", 0, "the covariance estimator").choices({"ledoit_wolf", "sample"}).otherwise("ledoit_wolf"));
        }

        P expanding()
        {
            return std::move(P("expanding", 0, "true: the window grows from the first day of the data, its length being the history required first").choices({"false", "true"}).otherwise("false"));
        }

        // The weights of these portfolios add up to 100 %: a lower bound above
        // it, or an upper bound at zero or below, leaves no portfolio whatever
        // the data.
        P minWeight()
        {
            return std::move(P("min_weight", Type::Fraction, "the lowest weight of an asset; below zero, a short position").otherwise("0%").atLeast(-1.0).atMost(1.0));
        }

        P maxWeight()
        {
            return std::move(P("max_weight", Type::Fraction, "the highest weight of an asset").otherwise("100%").above(0.0).atMost(2.0));
        }

        P estimator()
        {
            return std::move(P("estimator", Type::Estimator, "how the ex-ante volatility is estimated").otherwise("realized(63d)"));
        }

        P band(const char *otherwise, const char *description)
        {
            return std::move(P("band", Type::Fraction, description).otherwise(otherwise).atLeast(0.0));
        }

        P capAction()
        {
            return std::move(P("action", 0, "where the weight taken away goes: to the other assets in proportion, or to cash").choices({"redistribute", "to_cash"}).otherwise("redistribute"));
        }

        P duration(const char *name, const char *description)
        {
            return std::move(P(name, Type::Days | Type::Months, description).above(0.0).whole());
        }

        std::vector<OperatorSpec> build()
        {
            const TypeSet scalar = Type::Number | Type::Fraction;
            std::vector<OperatorSpec> all{
                // ---- Data ----
                O("price", Context::Expression, "data", Type::Cross, "the close of the day, as quoted (not adjusted)"),
                O("total_return", Context::Expression, "data", Type::Cross, "the total return of the day: close to close, with the dividend detached and the split"),
                O("volume", Context::Expression, "data", Type::Cross, "the number of shares traded on the day"),
                O("dollar_volume", Context::Expression, "data", Type::Cross, "the amount traded on the day: close times volume"),
                O("fundamental", Context::Expression, "data", Type::Cross, "an accounting figure, as of the latest filing made on or before the decision date")
                    .with(params({P("name", Type::String, "the name of the figure in the 'fundamentals' tables"),
                                  P("as_of", 0, "the date a figure becomes known: its filing date").choices({"filed"}).otherwise("filed")})),
                O("market_equity", Context::Expression, "data", Type::Cross,
                  "the market value of the common equity on the date `lag` before the day: the shares outstanding of the latest filing made on or "
                  "before that date, multiplied by the splits since the filing, times the close of that date")
                    .with(params({std::move(P("lag", Type::Days | Type::Months, "how long before the day the market equity is measured").otherwise("0d").atLeast(0.0).whole()),
                                  std::move(P("shares", Type::String, "the name of the shares outstanding in the 'fundamentals' tables").otherwise("\"shares_outstanding\""))}))
                    .delivered("B12"),
                O("factor", Context::Expression, "data", Type::Series, "the daily return of a factor, from the 'factors' tables")
                    .with(params({P("name", Type::String, "the name of the factor")})),
                O("membership", Context::Expression, "data", Type::Mask, "membership of a universe of the 'universes' tables on the day")
                    .with(params({P("name", Type::String, "the name of the universe")})),

                // ---- Time series ----
                O("return", Context::Expression, "time series", Type::Cross, "the total return over the window that ends on the day")
                    .with(params({duration("window", "how far back the return starts")})),
                O("volatility", Context::Expression, "time series", Type::Cross, "the annualised standard deviation of the daily total returns over the window")
                    .with(params({std::move(P("window", Type::Days, "the daily returns used").otherwise("63d").atLeast(2).whole())})),
                O("ewma_volatility", Context::Expression, "time series", Type::Cross,
                  "the annualised exponentially weighted volatility of the daily total returns, zero mean, weights normalised over the window")
                    .with(params({std::move(P("halflife", Type::Days, "the half-life of the weights").above(0.0).whole()),
                                  std::move(P("window", Type::Days, "the daily returns used").otherwise("126d").atLeast(2).whole())}))
                    .reference("J.P. Morgan and Reuters, RiskMetrics Technical Document (1996)"),
                O("beta", Context::Expression, "time series", Type::Cross,
                  "the slope of the daily excess total returns of the asset on the series, by least squares over the window")
                    .with(params({P("to", Type::Series, "the daily returns regressed on, such as factor(\"mkt_rf\")"),
                                  std::move(P("window", Type::Days, "the daily returns used").otherwise("252d").atLeast(3).whole())})),
                O("shrunk_beta", Context::Expression, "time series", Type::Cross,
                  "the beta of Frazzini and Pedersen: the correlation of the overlapping three-day log returns of the asset and the series over "
                  "`correlation`, times the ratio of the volatilities of their daily log returns over `volatility`, shrunk toward one by `shrink`")
                    .with(params({std::move(P("to", Type::Series, "the daily returns of the market, such as factor(\"mkt_rf\")")
                                                .paper("Frazzini and Pedersen: the value-weighted market of CRSP for US stocks")),
                                  std::move(P("volatility", Type::Days, "the daily log returns of the volatilities")
                                                .atLeast(2)
                                                .whole()
                                                .paper("Frazzini and Pedersen: one year (252d)")),
                                  std::move(P("correlation", Type::Days, "the overlapping three-day log returns of the correlation")
                                                .atLeast(3)
                                                .whole()
                                                .paper("Frazzini and Pedersen: five years (1260d)")),
                                  std::move(P("shrink", Type::Number, "the weight of the time-series beta, the rest going to one")
                                                .above(0.0)
                                                .atMost(1.0)
                                                .paper("Frazzini and Pedersen: 0.6"))}))
                    .reference("Frazzini and Pedersen (2014), Journal of Financial Economics 111(1), section 3.1, equations 14 and 15")
                    .delivered("B12"),
                O("residual_volatility", Context::Expression, "time series", Type::Cross,
                  "the annualised standard deviation of the residuals of the daily excess total returns regressed on the factors")
                    .with(params({P("factors", Type::StringList, "the names of the factors, such as [\"mkt_rf\", \"smb\", \"hml\"]"),
                                  std::move(P("window", Type::Days, "the daily returns used").otherwise("252d").atLeast(3).whole())}))
                    .reference("Ang, Hodrick, Xing and Zhang (2006), Journal of Finance 61(1)"),
                O("moving_average", Context::Expression, "time series", Type::Cross, "the mean of the values of `x` over the window that ends on the day")
                    .with(params({P("x", Type::Cross | Type::Series, "what is averaged"), duration("window", "the days averaged")}))
                    .followsX(),
                O("lag", Context::Expression, "time series", Type::Cross, "the value of `x` that long before the day")
                    .with(params({P("x", Type::Cross | Type::Series | Type::Mask, "what is read in the past"), duration("by", "how far back")}))
                    .followsX(),

                // ---- Named signals (B12, ADR-013) ----
                // Each follows its paper; what the paper chose has no default.
                // Oriented so that the leg the paper buys has the highest
                // values.
                O("momentum", Context::Expression, "signal", Type::Cross,
                  "the momentum of Jegadeesh and Titman: the compounded total return from `lookback` ago to `skip` ago; the winners have the highest values")
                    .with(params({std::move(duration("lookback", "when the return starts: the formation period J")
                                                .paper("Jegadeesh and Titman form on 3, 6, 9 or 12 months; the Fama-French UMD factor on 12 months")),
                                  std::move(P("skip", Type::Days | Type::Months, "when the return ends: the most recent period, skipped")
                                                .atLeast(0.0)
                                                .whole()
                                                .paper("Jegadeesh and Titman skip nothing or one week (5d); the Fama-French UMD factor skips 1 month"))}))
                    .reference("Jegadeesh and Titman (1993), Journal of Finance 48(1); the (J, S, K) notation of Korajczyk and Sadka (2004), section I")
                    .delivered("B12"),
                O("reversal", Context::Expression, "signal", Type::Cross,
                  "short-term reversal: minus the total return over the horizon; the losers have the highest values")
                    .with(params({std::move(duration("horizon", "the period of the past return").paper("Jegadeesh (1990): 1 month (1m); Lehmann (1990): 1 week (5d)"))}))
                    .reference("Jegadeesh (1990), Journal of Finance 45(3); Lehmann (1990), Quarterly Journal of Economics 105(1)")
                    .delivered("B12"),
                O("low_volatility", Context::Expression, "signal", Type::Cross,
                  "minus the annualised volatility of the daily total returns over the window; the least volatile have the highest values")
                    .with(params({std::move(P("window", Type::Days, "the daily returns used")
                                                .atLeast(2)
                                                .whole()
                                                .paper("Ang, Hodrick, Xing and Zhang: the daily returns of the previous month (21d)"))}))
                    .reference("Ang, Hodrick, Xing and Zhang (2006), Journal of Finance 61(1); the variants of Hou, Xue and Zhang (2020), appendix A.6.3")
                    .delivered("B12"),
                O("low_idiosyncratic_volatility", Context::Expression, "signal", Type::Cross,
                  "minus the annualised volatility of the residuals of the daily excess total returns regressed on the factors over the window; the "
                  "least idiosyncratic have the highest values")
                    .with(params({std::move(P("factors", Type::StringList, "the names of the factors of the 'factors' tables")
                                                .paper("Ang, Hodrick, Xing and Zhang: the three factors of Fama and French, [\"mkt_rf\", \"smb\", \"hml\"]")),
                                  std::move(P("window", Type::Days, "the daily returns used")
                                                .atLeast(3)
                                                .whole()
                                                .paper("Ang, Hodrick, Xing and Zhang: the daily returns of the previous month (21d)"))}))
                    .reference("Ang, Hodrick, Xing and Zhang (2006), Journal of Finance 61(1), section II")
                    .delivered("B12"),
                O("value", Context::Expression, "signal", Type::Cross,
                  "book-to-market: the book equity of the latest filing over the market equity `price_lag` before the day, where the book equity is "
                  "positive; the cheapest have the highest values. Reads the fundamentals \"book_equity\" and \"shares_outstanding\"")
                    .with(params({std::move(P("price_lag", Type::Days | Type::Months, "how long before the day the market equity is measured")
                                                .atLeast(0.0)
                                                .whole()
                                                .paper("Novy-Marx (2013), section 4.1: market equity lagged six months (6m), as Fama and French; Asness "
                                                       "and Frazzini (2013): the current price (0d)"))}))
                    .reference("Fama and French (1993), Journal of Financial Economics 33(1); the lag as written by Novy-Marx (2013), Journal of "
                               "Financial Economics 108(1), section 4.1")
                    .delivered("B12"),
                O("profitability", Context::Expression, "signal", Type::Cross,
                  "gross profitability: the gross profits of the latest annual report over its total assets; the most profitable have the highest "
                  "values. Reads the fundamentals \"gross_profit\" and \"total_assets\"")
                    .reference("Novy-Marx (2013), Journal of Financial Economics 108(1)")
                    .delivered("B12"),
                O("carry", Context::Expression, "signal", Type::Cross,
                  "the carry of a futures product: its return over one month if prices stay the same, from the curve through its two nearest "
                  "contracts, (F1 / F2)^(1 month / (T2 - T1)) - 1; the highest carry highest. NaN for an equity, or without a next contract")
                    .reference("Koijen, Moskowitz, Pedersen and Vrugt (2018), Journal of Financial Economics 127(2), section 2 and section 2.3, "
                               "equation 9")
                    .delivered("B12"),

                O("grinold_alpha", Context::Expression, "signal", Type::Cross,
                  "the annualised expected excess return a score stands for: the information coefficient of the score, times the volatility of the "
                  "asset, times the z-score of the score across the assets, times the square root of the number of horizons in a year")
                    .with(params({std::move(P("score", Type::Cross, "the score, standardised here across the assets that have one").paper("Grinold: any forecast, with a mean of zero and a standard deviation of one")),
                                  std::move(P("ic", Type::Number, "the information coefficient: the correlation of the score with the return over the horizon that follows")
                                                .above(0.0)
                                                .atMost(1.0)
                                                .paper("Grinold: measured on the past forecasts of the score, never on the returns of the backtest; a few hundredths "
                                                       "for a good signal")),
                                  std::move(P("horizon", Type::Days, "the horizon of the return the information coefficient was measured on")
                                                .atLeast(1)
                                                .whole()
                                                .paper("Grinold: the period between two forecasts")),
                                  std::move(P("volatility", Type::Cross, "the annualised volatility of what is forecast")
                                                .paper("Grinold: the residual volatility, such as residual_volatility([\"mkt_rf\"], 252d)"))}))
                    .reference("Grinold (1994), Journal of Portfolio Management 20(4), \"Alpha is volatility times IC times score\"")
                    .delivered("B21"),

                // ---- Cross-section ----
                O("rank", Context::Expression, "cross-section", Type::Cross, "the rank of each asset, from 0 (lowest) to 1 (highest), ties at their mean rank")
                    .with(params({P("x", Type::Cross, "what is ranked"), within()})),
                O("zscore", Context::Expression, "cross-section", Type::Cross, "minus the mean, over the standard deviation, of the cross-section")
                    .with(params({P("x", Type::Cross, "what is standardised"), within()})),
                O("winsorize", Context::Expression, "cross-section", Type::Cross, "the values beyond the p and 1 - p quantiles of the cross-section, brought back to them")
                    .with(params({P("x", Type::Cross, "what is winsorised"), std::move(P("p", Type::Fraction, "the share cut on each side").otherwise("1%").above(0.0).below(0.5)), within()})),
                O("demean", Context::Expression, "cross-section", Type::Cross, "minus the mean of the cross-section")
                    .with(params({P("x", Type::Cross, "what is demeaned"), within()})),
                O("neutralize", Context::Expression, "cross-section", Type::Cross,
                  "the residual of `x` regressed, across the assets, on `by`: a group (minus the group mean) or a cross-section (with a constant)")
                    .with(params({P("x", Type::Cross, "what is neutralised"), P("by", Type::Group | Type::Cross, "a group, or a cross-section such as beta")})),

                // ---- Selection ----
                O("top", Context::Expression, "selection", Type::Mask, "the assets with the highest values: a share of those defined (10%) or a number of them (50)")
                    .with(params({P("x", Type::Cross, "the score"), std::move(P("size", scalar, "a fraction or a number of assets").above(0.0)), within()})),
                O("bottom", Context::Expression, "selection", Type::Mask, "the assets with the lowest values: a share of those defined (10%) or a number of them (50)")
                    .with(params({P("x", Type::Cross, "the score"), std::move(P("size", scalar, "a fraction or a number of assets").above(0.0)), within()})),
                O("quantile", Context::Expression, "selection", Type::Mask, "the assets in the k-th of `of` quantiles of `x`, the first holding the lowest values")
                    .with(params({P("x", Type::Cross, "the score"), std::move(P("k", Type::Number, "which quantile, from 1").atLeast(1).whole()),
                                  std::move(P("of", Type::Number, "how many quantiles").atLeast(2).whole()), within()})),
                O("where", Context::Expression, "selection", Type::Cross, "`x` where the mask holds, undefined elsewhere")
                    .with(params({P("x", Type::Cross, "the values kept"), P("mask", Type::Mask, "where they are kept")})),
                O("min_price", Context::Expression, "selection", Type::Mask, "the assets whose close is at least the minimum")
                    .with(params({std::move(P("minimum", Type::Number, "the lowest close").atLeast(0.0))})),
                O("min_dollar_volume", Context::Expression, "selection", Type::Mask, "the assets whose mean daily amount traded over the window is at least the minimum")
                    .with(params({std::move(P("minimum", Type::Number, "the lowest mean amount, in currency").atLeast(0.0)), window("21d", "the days averaged", 1)})),

                // ---- Portfolios ----
                O("equal_weight", Context::Portfolio, "portfolio", Type::Portfolio, "the same weight in every asset that can be held")
                    .with(params({where(), estimation()})),
                O("minimum_variance", Context::Portfolio, "portfolio", Type::Portfolio, "the portfolio of least variance within the bounds")
                    .with(params({where(), estimation(), covariance(), expanding(), minWeight(), maxWeight()})),
                O("maximum_sharpe", Context::Portfolio, "portfolio", Type::Portfolio,
                  "the portfolio of highest Sharpe ratio within the bounds, expected excess returns equal to their mean over the window")
                    .with(params({where(), estimation(), covariance(), expanding(), minWeight(), maxWeight()})),
                O("mean_variance", Context::Portfolio, "portfolio", Type::Portfolio,
                  "the portfolio of highest expected excess return less half the risk aversion times the variance, within the bounds, the expected "
                  "returns being the alphas; an asset without an alpha is not held")
                    .with(params({std::move(P("alpha", Type::Cross, "the annualised expected excess return of each asset, such as grinold_alpha(...)").paper("Markowitz leaves the forecast to the analyst")),
                                  std::move(P("risk_aversion", Type::Number, "the return asked for one unit of variance")
                                                .above(0.0)
                                                .paper("He and Litterman (1999): 2.5, for the average investor of the world")),
                                  where(), estimation(), covariance(), expanding(), minWeight(), maxWeight()}))
                    .reference("Markowitz (1952), Journal of Finance 7(1)")
                    .delivered("B21"),
                O("black_litterman", Context::Portfolio, "portfolio", Type::Portfolio,
                  "the mean-variance portfolio whose expected returns start from those that make the market portfolio the best one, each moved by "
                  "the alphas in proportion to the confidence; without any alpha and any binding limit, it is the market portfolio")
                    .with(params({std::move(P("alpha", Type::Cross, "the views: the annualised expected excess return of an asset above its equilibrium one; no view where undefined").paper("Black and Litterman: views on any portfolio; here one asset each")),
                                  std::move(P("market", Type::Cross, "the market value of each asset; one without is not held")
                                                .paper("Black and Litterman: the market capitalisation, market_equity()")),
                                  std::move(P("risk_aversion", Type::Number, "the return asked for one unit of variance")
                                                .above(0.0)
                                                .paper("He and Litterman (1999): 2.5, for the average investor of the world")),
                                  std::move(P("confidence", Type::Fraction, "the confidence in the views: 100% takes them as certain")
                                                .above(0.0)
                                                .atMost(1.0)
                                                .paper("He and Litterman (1999): a view as uncertain as the prior on the same asset, 50%")),
                                  where(), estimation(), covariance(), expanding(), minWeight(), maxWeight()}))
                    .reference("Black and Litterman (1992), Financial Analysts Journal 48(5); He and Litterman (1999), \"The intuition behind "
                               "Black-Litterman model portfolios\"")
                    .delivered("B21"),
                O("risk_parity", Context::Portfolio, "portfolio", Type::Portfolio, "the long portfolio whose assets contribute equally to its variance")
                    .with(params({where(), estimation(), covariance(), expanding()}))
                    .reference("Maillard, Roncalli and Teiletche (2010), Journal of Portfolio Management 36(4)"),
                O("long_short", Context::Portfolio, "portfolio", Type::Portfolio,
                  "a long leg and, optionally, a short leg chosen on the score among the assets that can be held; each leg sums to 100%")
                    .with(params({P("score", Type::Cross, "the score the legs are chosen on"), P("long", Type::Selection, "the long leg, such as top 10%"),
                                  std::move(P("short", Type::Selection, "the short leg, such as bottom 10%, or none").choices({"none"}).otherwise("none")),
                                  std::move(P("weights", 0,
                                              "how the assets of a leg are weighted: equal; rank, by the distance of their rank from the mean rank; "
                                              "proportional, by the distance of their score from the mean score")
                                                .choices({"equal", "rank", "proportional"})
                                                .otherwise("equal")),
                                  where(), estimation()}))
                    .reference("Jegadeesh and Titman (1993), Journal of Finance 48(1)"),
                O("rank_weights", Context::Portfolio, "portfolio", Type::Portfolio, "weights proportional to the demeaned rank of the score, long and short")
                    .with(params({P("score", Type::Cross, "the score"), where(), estimation()}))
                    .reference("Frazzini and Pedersen (2014), Journal of Financial Economics 111(1), section 3.2")
                    .delivered("B13"),
                O("proportional", Context::Portfolio, "portfolio", Type::Portfolio,
                  "the assets with a positive score long in proportion to it, those with a negative score short; each leg sums to 100%")
                    .with(params({P("score", Type::Cross, "the score"), where(), estimation()}))
                    .delivered("B13"),
                O("betting_against_beta", Context::Portfolio, "portfolio", Type::Portfolio,
                  "long the low betas and short the high betas, in rank weights of the beta, each leg levered to a beta of one: the portfolio "
                  "has no beta and borrows")
                    .with(params({std::move(P("beta", Type::Cross, "the betas of the assets").paper("Frazzini and Pedersen: their shrunk betas, shrunk_beta(...)")), where(), estimation()}))
                    .reference("Frazzini and Pedersen (2014), Journal of Financial Economics 111(1), section 3.2, equations 16 and 17")
                    .delivered("B12"),
                O("ts_momentum", Context::Portfolio, "portfolio", Type::Portfolio,
                  "each asset long if its excess return over the lookback is positive, short if negative, sized at the target over its ex-ante "
                  "volatility, divided by the number of assets; the volatility is exponentially weighted over the window, around its "
                  "exponentially weighted mean, annualised with 261 days")
                    .with(params({std::move(duration("lookback", "the period of the past excess return").paper("Moskowitz, Ooi and Pedersen: 12 months (12m)")),
                                  std::move(P("target", Type::Fraction, "the annualised volatility of each position")
                                                .above(0.0)
                                                .paper("Moskowitz, Ooi and Pedersen: 40%")),
                                  std::move(P("center_of_mass", Type::Days, "the centre of mass of the weights of the volatility, delta / (1 - delta)")
                                                .above(0.0)
                                                .whole()
                                                .paper("Moskowitz, Ooi and Pedersen: 60 days (60d)")),
                                  where(),
                                  window("252d", "the daily returns the volatility weighs, ending on the decision day; an asset must be quoted on every one "
                                                 "of them to be held")}))
                    .reference("Moskowitz, Ooi and Pedersen (2012), Journal of Financial Economics 104(2), section 2.4 and section 4.1, equation 5")
                    .delivered("B12"),
                O("pairs_distance", Context::Portfolio, "portfolio", Type::Portfolio,
                  "pairs trading: on each rebalancing day, the assets whose total return indices were the closest over the formation period are "
                  "matched; a pair opens, long the lower and short the higher, when its indices diverge, and closes when they cross or when its "
                  "set ends")
                    .with(params({std::move(duration("formation", "the period over which the pairs are matched and their standard deviation measured")
                                                .paper("Gatev, Goetzmann and Rouwenhorst: 12 months (12m)")),
                                  std::move(P("trading", Type::Number, "how many rebalancings a set of pairs is traded, and so how many sets are alive at once")
                                                .atLeast(1)
                                                .whole()
                                                .paper("Gatev, Goetzmann and Rouwenhorst: 6 months, with a new set every month (6, with a monthly calendar)")),
                                  std::move(P("pairs", Type::Number, "how many pairs each set holds, the closest first")
                                                .atLeast(1)
                                                .whole()
                                                .paper("Gatev, Goetzmann and Rouwenhorst: the 5 and the 20 closest pairs")),
                                  std::move(P("open_at", Type::Number, "a pair opens when its indices differ by more than that many standard deviations")
                                                .above(0.0)
                                                .paper("Gatev, Goetzmann and Rouwenhorst: 2, two historical standard deviations")),
                                  std::move(P("normalized", 0, "where the indices compared while trading start from: the start of the formation period, or the "
                                                               "formation day")
                                                .choices({"formation", "trading"})
                                                .paper("Gatev, Goetzmann and Rouwenhorst do not say: formation is the only normalisation they describe")),
                                  std::move(P("end", 0, "when a pair still open at the end of its trading period is closed")
                                                .choices({"next_rebalancing"})
                                                .paper("a departure: Gatev, Goetzmann and Rouwenhorst close it on the last trading day of the period, which is "
                                                       "not known on the day; here, on the first day of the next one")),
                                  std::move(P("first", 0, "the capital of the first sets, before `trading` of them are alive")
                                                .choices({"fixed_share"})
                                                .paper("a departure: Gatev, Goetzmann and Rouwenhorst average the strategies alive; here each set has "
                                                       "1/trading of the capital from the start")),
                                  std::move(P("outside", 0, "what a leg that leaves the universe does to its pair")
                                                .choices({"close"})
                                                .paper("a departure: Gatev, Goetzmann and Rouwenhorst keep the pair until its own end; here it is closed")),
                                  std::move(P("shared", 0, "the size of an asset held by several pairs, when one of them changes side")
                                                .choices({"reset"})
                                                .paper("a departure: in Gatev, Goetzmann and Rouwenhorst each leg keeps its own size; here all the open legs "
                                                       "of the asset go back to their initial size"))}))
                    .reference("Gatev, Goetzmann and Rouwenhorst (2006), Review of Financial Studies 19(3), section 2")
                    .delivered("B19"),
                O("stat_arb_residual", Context::Portfolio, "portfolio", Type::Portfolio,
                  "residual statistical arbitrage: each day, the returns of each stock are regressed on those of the hedge of its sector, and the "
                  "cumulated residual is read as a mean-reverting process; a stock far below its mean is bought and one far above is sold short, against "
                  "its hedge, until the residual comes back")
                    .with(params({std::move(P("sectors", Type::Group, "the table of 'groups' that gives the sector of each stock")
                                                .paper("Avellaneda and Lee: the sector of the ETF each stock is assigned to")),
                                  std::move(P("hedges", Type::Group, "the table of 'groups' that gives, in the codes of 'sectors', the sector each hedging asset "
                                                                     "stands for, and a negative number to every other asset; the hedges are in the universe, one "
                                                                     "for each sector")
                                                .paper("Avellaneda and Lee: 15 sector exchange-traded funds")),
                                  std::move(P("window", Type::Days, "the daily returns of the regressions, ending on the day").atLeast(5).whole().paper("Avellaneda and Lee: 60 days (60d)")),
                                  std::move(P("reversion", Type::Days, "the model of a stock is kept if its residual reverts (1 / kappa) in fewer trading days than that")
                                                .above(0.0)
                                                .paper("Avellaneda and Lee: 30 days (30d), half of their window")),
                                  std::move(P("open_long", Type::Number, "a stock is bought when its s-score is under minus that").above(0.0).paper("Avellaneda and Lee: 1.25")),
                                  std::move(P("close_long", Type::Number, "a long is closed when its s-score is above minus that").atLeast(0.0).paper("Avellaneda and Lee: 0.5")),
                                  std::move(P("open_short", Type::Number, "a stock is sold short when its s-score is above that").above(0.0).paper("Avellaneda and Lee: 1.25")),
                                  std::move(P("close_short", Type::Number, "a short is closed when its s-score is under that").atLeast(0.0).paper("Avellaneda and Lee: 0.75")),
                                  std::move(P("mean", 0, "the mean of each residual: its own, or centered around the mean of those of all the stocks with a model")
                                                .choices({"centered", "own"})
                                                .paper("Avellaneda and Lee: centered, which they found to work better")),
                                  std::move(P("hedge", 0, "when the hedge is set: every day, on the value held and the beta of the day, or when a position opens "
                                                          "or closes, on the initial sizes and the beta of the opening day")
                                                .choices({"opening", "daily"})
                                                .paper("Avellaneda and Lee: every day (daily); opening is a departure, with fewer orders")),
                                  std::move(P("size", Type::Fraction, "the stock leg of a position, as a share of the value of the portfolio; the number of positions is not bounded")
                                                .above(0.0)
                                                .atMost(1.0)
                                                .paper("Avellaneda and Lee: 2%, a leverage of 2 + 2 for about 100 longs and 100 shorts"))}))
                    .reference("Avellaneda and Lee (2010), Quantitative Finance 10(7), sections 2.3 and 4 and appendix")
                    .delivered("B19"),
                O("stat_arb_pca", Context::Portfolio, "portfolio", Type::Portfolio,
                  "residual statistical arbitrage on principal components: each day, the returns of each stock are regressed on those of the first "
                  "eigenportfolios of the correlation matrix, and the cumulated residual is read as a mean-reverting process; a stock far below its mean is "
                  "bought and one far above is sold short, against one asset that hedges the market, until the residual comes back")
                    .with(params({std::move(P("hedges", Type::Group, "the table of 'groups' that marks the asset that hedges every stock with a number that is not "
                                                                     "negative, and every other asset with a negative one; it is in the universe, and the only one")
                                                .paper("Avellaneda and Lee: SPY, the tracker of the S&P 500")),
                                  std::move(P("correlation", Type::Days, "the daily returns of the correlation matrix, ending on the day")
                                                .atLeast(5)
                                                .whole()
                                                .paper("Avellaneda and Lee: one year, 252 days (252d)")),
                                  std::move(P("components", Type::Number, "how many eigenportfolios the returns are regressed on, those of the largest eigenvalues")
                                                .atLeast(1)
                                                .whole()
                                                .paper("Avellaneda and Lee: 15")),
                                  std::move(P("window", Type::Days, "the daily returns of the regressions, ending on the day").atLeast(5).whole().paper("Avellaneda and Lee: 60 days (60d)")),
                                  std::move(P("reversion", Type::Days, "the model of a stock is kept if its residual reverts (1 / kappa) in fewer trading days than that")
                                                .above(0.0)
                                                .paper("Avellaneda and Lee: 30 days (30d), half of their window")),
                                  std::move(P("open_long", Type::Number, "a stock is bought when its s-score is under minus that").above(0.0).paper("Avellaneda and Lee: 1.25")),
                                  std::move(P("close_long", Type::Number, "a long is closed when its s-score is above minus that").atLeast(0.0).paper("Avellaneda and Lee: 0.5")),
                                  std::move(P("open_short", Type::Number, "a stock is sold short when its s-score is above that").above(0.0).paper("Avellaneda and Lee: 1.25")),
                                  std::move(P("close_short", Type::Number, "a short is closed when its s-score is under that").atLeast(0.0).paper("Avellaneda and Lee: 0.75")),
                                  std::move(P("mean", 0, "the mean of each residual: its own, or centered around the mean of those of all the stocks with a model")
                                                .choices({"centered", "own"})
                                                .paper("Avellaneda and Lee: centered, which they found to work better")),
                                  std::move(P("hedge", 0, "when the hedge is set: every day, on the value held and the beta of the day, or when a position opens "
                                                          "or closes, on the initial sizes and the beta of the opening day")
                                                .choices({"opening", "daily"})
                                                .paper("Avellaneda and Lee: every day (daily); opening is a departure, with fewer orders")),
                                  std::move(P("size", Type::Fraction, "the stock leg of a position, as a share of the value of the portfolio; the number of positions is not bounded")
                                                .above(0.0)
                                                .atMost(1.0)
                                                .paper("Avellaneda and Lee: 2%, a leverage of 2 + 2 for about 100 longs and 100 shorts"))}))
                    .reference("Avellaneda and Lee (2010), Quantitative Finance 10(7), sections 2.1 and 4 and appendix")
                    .delivered("B19"),

                // ---- Overlays ----
                O("target_volatility", Context::Overlay, "overlay", Type::Overlay,
                  "scales the portfolio so that its ex-ante volatility is the target, within a gross limit; rebalances when it leaves the band")
                    .with(params({std::move(P("target", Type::Fraction, "the annualised volatility aimed at").above(0.0)), estimator(),
                                  std::move(band("10%", "the relative distance from the target that triggers a rebalancing").below(1.0)),
                                  std::move(P("max_gross", Type::Fraction, "the largest sum of absolute weights; above 100 %, the run borrows").otherwise("100%").above(0.0))}))
                    .reference("Harvey et al. (2018), Journal of Portfolio Management 45(1)"),
                O("volatility_managed", Context::Overlay, "overlay", Type::Overlay,
                  "scales each target by the square of the target over the realized volatility of the portfolio's own unscaled daily returns, around "
                  "their mean, over the window; nothing is held before that window is full")
                    .with(params({std::move(P("target", Type::Fraction, "the annualised volatility at which the exposure is one")
                                                .above(0.0)
                                                .paper("Moreira and Muir choose their constant on the whole sample, so that the managed factor has "
                                                       "the volatility of the unmanaged one: not known in advance; the volatility of the factor is "
                                                       "the usual choice")),
                                  std::move(P("window", Type::Days, "the daily returns of the unscaled portfolio measured")
                                                .atLeast(2)
                                                .whole()
                                                .paper("Moreira and Muir: the daily returns of the previous month (21d)")),
                                  std::move(P("max_gross", Type::Fraction, "the largest sum of absolute weights; above 100 %, the run borrows")
                                                .above(0.0)
                                                .paper("Moreira and Muir leave the exposure uncapped in their main results"))}))
                    .reference("Moreira and Muir (2017), Journal of Finance 72(4)")
                    .delivered("B12"),
                O("risk_managed", Context::Overlay, "overlay", Type::Overlay,
                  "scales each target by the target over the realized volatility of the portfolio's own unscaled daily returns, around zero, over the "
                  "window; nothing is held before that window is full")
                    .with(params({std::move(P("target", Type::Fraction, "the annualised volatility aimed at").above(0.0).paper("Barroso and Santa-Clara: 12% a year")),
                                  std::move(P("window", Type::Days, "the daily returns of the unscaled portfolio measured")
                                                .atLeast(2)
                                                .whole()
                                                .paper("Barroso and Santa-Clara: the daily returns of the previous six months (126d)")),
                                  std::move(P("max_gross", Type::Fraction, "the largest sum of absolute weights; above 100 %, the run borrows")
                                                .above(0.0)
                                                .paper("Barroso and Santa-Clara leave the exposure uncapped"))}))
                    .reference("Barroso and Santa-Clara (2015), Journal of Financial Economics 116(1)")
                    .delivered("B12"),
                O("volatility_cap", Context::Overlay, "overlay", Type::Overlay, "scales down the weight of an asset whose ex-ante volatility is above the maximum")
                    .with(params({std::move(P("maximum", Type::Fraction, "the annualised volatility above which a weight is scaled").above(0.0)),
                                  band("10%", "how far above the maximum, and how much higher than when it was sized, a volatility must go to trigger"), capAction(), estimator()}))
                    .reference("Moskowitz, Ooi and Pedersen (2012), Journal of Financial Economics 104(2), section 4.1"),
                O("risk_contribution_cap", Context::Overlay, "overlay", Type::Overlay, "caps the share of the portfolio variance carried by one asset")
                    .with(params({std::move(P("maximum", Type::Fraction, "the largest share of the variance").above(0.0).atMost(1.0)),
                                  band("10%", "how far above the maximum a share must go to trigger"), capAction(), estimator()}))
                    .reference("Maillard, Roncalli and Teiletche (2010), Journal of Portfolio Management 36(4), section 2"),
                O("max_weight", Context::Overlay, "overlay", Type::Overlay, "the highest weight of an asset, held inside the construction")
                    .with(params({std::move(P("maximum", Type::Fraction, "the highest weight").above(0.0).atMost(2.0))})),
                O("neutral", Context::Overlay, "overlay", Type::Overlay,
                  "no net weight (dollar), no beta, or no net weight in each sector: a signal portfolio becomes the nearest one with the same legs "
                  "and gross exposure, a minimum-variance or mean-variance portfolio takes a beta of zero as a constraint")
                    .with(params({P("to", 0, "what the portfolio is neutral to").choices({"dollar", "beta", "sector"}),
                                  std::move(P("by", Type::Group | Type::Cross, "the betas, such as beta(factor(\"market\"), 252d), or the table of 'groups' of the sectors; none for dollar")
                                                .otherwise("none")
                                                .choices({"none"}))}))
                    .reference("Frazzini and Pedersen (2014), Journal of Financial Economics 111(1), section 3.2")
                    .delivered("B13"),
                O("sector_limits", Context::Overlay, "overlay", Type::Overlay,
                  "the least and the most the assets of each sector weigh together, as constraints of an optimised portfolio; an asset without a "
                  "sector is in no limit")
                    .with(params({P("by", Type::Group, "the table of 'groups' of the sectors"),
                                  std::move(P("maximum", Type::Fraction, "the highest weight of a sector, or none").choices({"none"}).otherwise("none").atLeast(-2.0).atMost(2.0)),
                                  std::move(P("minimum", Type::Fraction, "the lowest weight of each sector that has an asset that can be held, or none")
                                                .choices({"none"})
                                                .otherwise("none")
                                                .atLeast(-2.0)
                                                .atMost(1.0))}))
                    .delivered("B21"),
                O("max_turnover", Context::Overlay, "overlay", Type::Overlay,
                  "the most one rebalancing trades, one way (half the sum of the absolute changes of weight), as a constraint of an optimised "
                  "portfolio; the sale of what can no longer be held counts, and the limit does not apply while nothing is held")
                    .with(params({std::move(P("maximum", Type::Fraction, "the largest one-way turnover of a rebalancing").above(0.0).atMost(2.0))}))
                    .delivered("B21"),
                O("max_gross", Context::Overlay, "overlay", Type::Overlay, "the largest sum of absolute weights: a portfolio above it is scaled down to it")
                    .with(params({std::move(P("maximum", Type::Fraction, "the largest gross exposure").above(0.0))}))
                    .delivered("B13"),
                O("overlapping", Context::Overlay, "overlay", Type::Overlay,
                  "the portfolio held is the mean of the last `holding` portfolios formed on the calendar, each kept that many rebalancings; an "
                  "asset of an earlier one that can no longer be held is sold")
                    .with(params({std::move(P("holding", Type::Number, "how many rebalancings a portfolio is held: the holding period K in months "
                                                                       "with a monthly calendar")
                                                .atLeast(2)
                                                .whole()
                                                .paper("Jegadeesh and Titman hold 3, 6, 9 or 12 months (with a monthly calendar: 3, 6, 9 or 12)"))}))
                    .reference("Jegadeesh and Titman (1993), Journal of Finance 48(1), section I")
                    .delivered("B12"),
                O("buy_hold_band", Context::Overlay, "overlay", Type::Overlay,
                  "buys an asset when it enters the buy band and sells it only when it leaves the hold band, which cuts turnover")
                    .with(params({std::move(P("buy", Type::Fraction, "the share of the ranking an asset must enter to be bought").above(0.0).atMost(1.0)),
                                  std::move(P("hold", Type::Fraction, "the share of the ranking an asset must leave to be sold").above(0.0).atMost(1.0))}))
                    .reference("Novy-Marx and Velikov (2016), Review of Financial Studies 29(1), section 5.1")
                    .delivered("B16"),

                // ---- Estimators ----
                O("realized", Context::Estimator, "estimator", Type::Estimator, "the sample covariance of the daily total returns over the window")
                    .with(params({std::move(P("window", Type::Days, "the daily returns used").otherwise("63d").atLeast(2).whole())})),
                O("ewma", Context::Estimator, "estimator", Type::Estimator, "the exponentially weighted covariance of the daily total returns, zero mean")
                    .with(params({std::move(P("decay", Type::Number, "the weight of a day relative to the next").otherwise("0.94").above(0.0).below(1.0)),
                                  std::move(P("window", Type::Days, "the daily returns used").otherwise("126d").atLeast(2).whole())}))
                    .reference("J.P. Morgan and Reuters, RiskMetrics Technical Document (1996)"),

                // ---- Costs ----
                O("proportional", Context::Cost, "costs", Type::Cost, "a share of the amount traded")
                    .with(params({std::move(P("rate", Type::Fraction, "the cost per unit traded").atLeast(0.0).below(1.0))})),
                O("spread", Context::Cost, "costs", Type::Cost, "half the bid-ask spread estimated from daily prices")
                    .with(params({std::move(P("estimator", 0, "the spread estimator").choices({"corwin_schultz", "abdi_ranaldo"})), window("21d", "the days of the estimate, before the execution"),
                                  std::move(P("min_pairs", Type::Number, "the fewest valid pairs of days for an estimate").otherwise("10").atLeast(1).whole())}))
                    .reference("Corwin and Schultz (2012), Journal of Finance 67(2); Abdi and Ranaldo (2017), Review of Financial Studies 30(12)"),
                O("impact", Context::Cost, "costs", Type::Cost, "a square-root market impact: coefficient times volatility times the square root of the share of the daily volume traded")
                    .with(params({std::move(P("model", 0, "the impact law").choices({"sqrt"}).otherwise("sqrt")), std::move(P("coefficient", Type::Number, "the coefficient of the law").atLeast(0.0)),
                                  window("21d", "the days over which volatility and volume are estimated")}))
                    .reference("Almgren et al. (2005), Risk 18(7); Toth et al. (2011), Physical Review X 1(2)"),

                // ---- Schedule ----
                O("every", Context::Calendar, "schedule", Type::Calendar, "every n trading days of the data")
                    .with(params({std::move(P("days", Type::Days, "the number of trading days").atLeast(1).whole()),
                                  std::move(P("anchor", Type::String, "the first rebalancing date, as \"YYYY-MM-DD\"; none for the first date of the data").choices({"none"}).otherwise("none"))})),
                O("drift", Context::Drift, "schedule", Type::Drift, "rebalances when a weight leaves its tolerance band around its target")
                    .with(params({std::move(P("absolute", Type::Fraction, "the band in weight, such as 5%").choices({"none"}).otherwise("none").above(0.0)),
                                  std::move(P("relative", Type::Fraction, "the band as a share of the target, such as 25%").choices({"none"}).otherwise("none").above(0.0)),
                                  std::move(P("action", 0, "what a breach does").choices({"to_target", "to_band_edge", "reestimate"}).otherwise("to_target"))}))
                    .reference("Whalley and Wilmott (1997), Mathematical Finance 7(3), section 3.3"),
                O("schedule", Context::Schedule, "schedule", Type::Schedule, "when the portfolio is rebalanced and how the decisions are executed")
                    .with(params({std::move(P("rebalance", Type::Calendar, "the calendar: weekly, monthly, quarterly, every(21d), or none (triggers only)")
                                                .choices({"weekly", "monthly", "quarterly", "none"})),
                                  std::move(P("execute", 0, "when a decision taken after the close is executed").choices({"next_close", "next_open", "same_close"}).otherwise("next_close")),
                                  std::move(P("lag", Type::Days, "days added to the execution, to check that the strategy does not depend on its instant").otherwise("0d").atLeast(0).whole()),
                                  std::move(P("cooldown", Type::Days, "days after a rebalancing during which no trigger fires").otherwise("0d").atLeast(0).whole()),
                                  std::move(P("min_trade", Type::Fraction, "the smallest change of weight that is traded").otherwise("0%").atLeast(0.0).below(1.0)),
                                  std::move(P("drift", Type::Drift, "a tolerance band, such as drift(absolute=5%)").choices({"none"}).otherwise("none"))})),

                // ---- Listed options (B18; blueprint/wp/B18-option-strategies.md, section 5) ----
                O("option_schedule", Context::Schedule, "options", Type::Schedule, "when the option position is renewed, for a script over options")
                    .with(params({std::move(P("roll", Type::Calendar, "at_expiry (held to expiry, renewed at the close of the day it settles) or every(21d)")
                                                .choices({"at_expiry"})),
                                  std::move(P("execute", 0, "fills at the close of the decision").choices({"same_close"}).otherwise("same_close"))}))
                    .delivered("B18"),
                optionContract("put", "a listed put of the underlying").delivered("B18"),
                optionContract("call", "a listed call of the underlying").delivered("B18"),
                optionContract("straddle", "a put and a call of the same expiry and strike").later("B18, lot 4", "#15"),
                O("collateral", Context::Size, "options", Type::Number, "short puts whose strike x multiplier x contracts is a share of equity, held in cash")
                    .with(params({std::move(P("share", Type::Fraction, "the share of equity held as collateral").above(0.0).atMost(1.0))}))
                    .delivered("B18"),
                O("collateral_with_premium", Context::Size, "options", Type::Number, "short puts whose discounted strike x multiplier x contracts is covered by a share of equity and the premium received")
                    .with(params({std::move(P("share", Type::Fraction, "the share of equity behind the puts, 100% for the Cboe PutWrite rule").above(0.0).atMost(1.0))}))
                    .reference("Cboe S&P 500 PutWrite Indices Methodology, section 3.2")
                    .delivered("B18"),
                O("covered", Context::Size, "options", Type::Number, "short calls, each covered by the units of the underlying it is written on")
                    .with(params({std::move(P("share", Type::Fraction, "the share of equity in the covered position, 100% for the Cboe BuyWrite rule").above(0.0).atMost(1.0))}))
                    .reference("Cboe BuyWrite Indices Methodology, section 3.1")
                    .delivered("B18"),
                O("notional", Context::Size, "options", Type::Number, "contracts whose underlying close x multiplier x contracts is a share of equity")
                    .with(params({std::move(P("share", Type::Fraction, "the share of equity").above(0.0))}))
                    .delivered("B18"),
                O("contracts", Context::Size, "options", Type::Number, "a fixed number of contracts")
                    .with(params({std::move(P("count", Type::Number, "the number of contracts").atLeast(1).whole())}))
                    .delivered("B18"),
                O("delta", Context::Hedge, "options", Type::Number, "the delta of the options held, hedged in the underlying at its close")
                    .with(params({std::move(P("frequency", 0, "how often the hedge is set back to the delta").choices({"daily", "weekly"}))}))
                    .later("B18, lot 4", "#15"),
                O("fill", Context::Cost, "costs", Type::Cost, "options filled at the mid plus a share of the quoted half-spread on a purchase, minus it on a sale")
                    .with(params({std::move(P("half_spread", Type::Fraction, "the share of the quoted half-spread paid: 0% at the mid, 100% at the bid or the ask; no default")
                                                .atLeast(0.0)
                                                .atMost(1.0))}))
                    .delivered("B18"),
            };
            return all;
        }

        std::size_t distance(std::string_view a, std::string_view b)
        {
            std::vector<std::size_t> row(b.size() + 1);
            for (std::size_t j = 0; j <= b.size(); ++j)
            {
                row[j] = j;
            }
            for (std::size_t i = 1; i <= a.size(); ++i)
            {
                std::size_t diagonal = row[0];
                row[0] = i;
                for (std::size_t j = 1; j <= b.size(); ++j)
                {
                    const std::size_t up = row[j];
                    row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1)});
                    diagonal = up;
                }
            }
            return row[b.size()];
        }

    } // namespace

    const std::vector<OperatorSpec> &operators()
    {
        static const std::vector<OperatorSpec> all = build();
        return all;
    }

    const OperatorSpec *find_operator(std::string_view name, Context context)
    {
        for (const OperatorSpec &o : operators())
        {
            if (o.name == name && o.context == context)
            {
                return &o;
            }
        }
        return nullptr;
    }

    bool is_optimised(std::string_view portfolio)
    {
        return portfolio == "minimum_variance" || portfolio == "maximum_sharpe" || portfolio == "mean_variance" || portfolio == "black_litterman";
    }

    std::vector<std::string> closest(std::string_view name, const std::vector<std::string> &candidates)
    {
        std::vector<std::pair<std::size_t, std::string>> scored;
        for (const std::string &c : candidates)
        {
            const std::size_t d = distance(name, c);
            if (d <= 2 && d < std::max<std::size_t>(c.size(), 2))
            {
                scored.emplace_back(d, c);
            }
        }
        std::sort(scored.begin(), scored.end());
        std::vector<std::string> out;
        for (const auto &[d, c] : scored)
        {
            if (out.size() < 3 && std::find(out.begin(), out.end(), c) == out.end())
            {
                out.push_back(c);
            }
        }
        return out;
    }

} // namespace quantBacktest::script
