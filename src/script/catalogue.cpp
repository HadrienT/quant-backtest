#include "quantBacktest/script/strategy_script.hpp"

namespace quantBacktest::script
{

    const std::string &grammar_ebnf()
    {
        static const std::string text = R"ebnf(script     = { NL } , header , universe , schedule , { signal } , { score } , portfolio ,
             { overlay } , [ costs ] , [ undefined ] ;
header     = "strategy" , STRING , NL ;
universe   = "universe" , IDENT , NL ;
schedule   = "schedule" , item , { "," , item } , NL ;
signal     = "signal" , IDENT , "=" , expr , NL ;
score      = "score" , IDENT , "=" , expr , NL ;
portfolio  = "portfolio" , call , NL ;
overlay    = "overlay" , call , { "," , call } , NL ;
costs      = "costs" , call , { "," , call } , NL ;
undefined  = "on_undefined" , IDENT , NL ;

item       = IDENT , [ "(" , [ args ] , ")" | primary ] ;
expr       = conj , { "or" , conj } ;
conj       = neg , { "and" , neg } ;
neg        = [ "not" ] , comparison ;
comparison = sum , [ ( "<" | "<=" | ">" | ">=" ) , sum ] ;
sum        = product , { ( "+" | "-" ) , product } ;
product    = unary , { ( "*" | "/" ) , unary } ;
unary      = [ "-" ] , postfix ;
postfix    = primary , [ "within" , IDENT ] ;
primary    = quantity | STRING | selection | call | IDENT | "(" , expr , ")" | "[" , [ args ] , "]" ;
selection  = ( "top" | "bottom" ) , quantity ;
call       = IDENT , "(" , [ args ] , ")" ;
args       = arg , { "," , arg } ;
arg        = [ IDENT , "=" ] , expr ;
quantity   = NUMBER , [ "%" | "bp" | "d" | "m" | "y" ] ;

(* A newline (NL) ends a declaration, except inside parentheses or brackets
   and after a comma. "#" starts a comment that runs to the end of the line.
   IDENT = letter or "_", then letters, digits or "_". STRING = text between
   double quotes on one line, with \" and \\ as escapes. NUMBER = digits,
   an optional decimal part and an optional exponent (1e6). A unit follows
   its number with no space: % and bp make a fraction, d counts trading
   days, m months, y years (twelve months). *)
)ebnf";
        return text;
    }

    const std::vector<CorpusEntry> &corpus()
    {
        // The fingerprints are pinned: a change of the canonical form of one
        // of these scripts breaks the test that reads them, on purpose.
        static const std::vector<CorpusEntry> entries{
            {"Buy the 10% of S&P 500 stocks with the best 12-month return, skipping the last month. Rebalance monthly, execute at the next "
             "close, target 10% volatility estimated over 126 days, and pay 5 bp per trade.",
             "strategy \"Momentum 12-1, top decile, volatility target\"\n"
             "universe sp500_members\n"
             "schedule rebalance monthly, execute next_close\n"
             "signal mom = momentum(lookback=12m, skip=1m)\n"
             "score s = rank(mom) within universe\n"
             "portfolio long_short(s, long=top 10%, short=none, weights=equal)\n"
             "overlay target_volatility(10%, estimator=realized(126d))\n"
             "costs proportional(5bp)\n",
             "c416caf27a585326e3dc299b31389304e6c3f1d58767afbe00766c9228120683"},
            {"Minimum variance portfolio of my funds, estimated on the last 252 daily returns with a Ledoit-Wolf covariance, no fund above 30%, "
             "rebalanced every 21 trading days.",
             "strategy \"Minimum variance\"\n"
             "universe all\n"
             "schedule rebalance every(21d)\n"
             "portfolio minimum_variance(window=252d, covariance=ledoit_wolf, max_weight=30%)\n",
             "9dd2c43aff46591c116fba9eba5d8d225d4dcde541c9e7a9e10c3d58662cbf4d"},
            {"Risk parity across my asset classes, rebalanced monthly, scaled to 8% volatility with an exponentially weighted estimator (decay "
             "0.94 over 126 days).",
             "strategy \"Risk parity at 8% volatility\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "portfolio risk_parity(window=252d)\n"
             "overlay target_volatility(8%, estimator=ewma(decay=0.94, window=126d))\n",
             "6ada5ee59c3748253a39ec4b508a05ed2839e750dc90033c564e317a09ded265"},
            {"Equal weight in every stock, rebalanced monthly, and in between whenever a weight drifts more than 5 points from its target.",
             "strategy \"Equal weight with a drift band\"\n"
             "universe all\n"
             "schedule rebalance monthly, drift(absolute=5%, action=to_target)\n"
             "portfolio equal_weight()\n",
             "bd4a9d75f66236218faa5ec4544e72d8e8f39dd9c5d5fb12c89e928879015fcd"},
            {"Each quarter, buy in equal weights the 20% least volatile stocks over the last 63 trading days, among those priced at least 5.",
             "strategy \"Low volatility\"\n"
             "universe all\n"
             "schedule rebalance quarterly\n"
             "signal vol = volatility(window=63d)\n"
             "signal liquid = min_price(5)\n"
             "portfolio long_short(vol, long=bottom 20%, where=liquid)\n",
             "509d56df6d1462f54a47abfd6e104d55736cec2a95a755a952b6205a553c3479"},
            {"Short-term reversal: each week, buy the 10% of stocks with the worst return over the last 5 trading days, executed at the next open.",
             "strategy \"Short-term reversal\"\n"
             "universe all\n"
             "schedule rebalance weekly, execute next_open\n"
             "signal r = return(5d)\n"
             "portfolio long_short(r, long=bottom 10%)\n",
             "9f9ed9c2b02b37a6e96e461ed4b5db92167644f27127cafb4118851be16aeaf5"},
            {"Maximum Sharpe ratio portfolio estimated on 504 daily returns, weights between 0 and 25%, rebalanced monthly, and the weight of any "
             "asset whose volatility goes above 40% cut back to the cap, the rest going to cash.",
             "strategy \"Maximum Sharpe with a volatility cap\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "portfolio maximum_sharpe(window=504d, min_weight=0%, max_weight=25%)\n"
             "overlay volatility_cap(maximum=40%, action=to_cash)\n",
             "02265593cf1f016ecfbe3666b62fa16eeff388e0ed5e51193a14f81ac66614e3"},
            {"Buy the 50 stocks with the lowest beta to the market over the last year of daily returns, rebalanced monthly.",
             "strategy \"Low beta\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal b = beta(to=factor(\"mkt_rf\"), window=252d)\n"
             "portfolio long_short(b, long=bottom 50)\n",
             "8de08f17b42325c946f1e0610deb708e66dafe61aa7c5293344ef7f2655996e3"},
            {"Each month, buy the top decile of book-to-market within each sector: book equity from the latest filing over the market value.",
             "strategy \"Value within sectors\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal bm = fundamental(\"book_equity\") / (price() * fundamental(\"shares_outstanding\"))\n"
             "score s = rank(bm) within sector\n"
             "portfolio long_short(s, long=top 10%)\n",
             "e75fc151a23eff48d9e07c1bbc12a218160dc5b35261a685f236a97cba2e12ec"},
            {"Hold in equal weights the stocks whose 50-day moving average of the close is above their 200-day moving average, rebalanced weekly.",
             "strategy \"Trend filter\"\n"
             "universe all\n"
             "schedule rebalance weekly\n"
             "signal trend = moving_average(price(), 50d) > moving_average(price(), 200d)\n"
             "portfolio equal_weight(where=trend)\n",
             "ea76633e7e6719a5e04a8a790981c3716ef9f92afbe8f750cb6f88ff08275f38"},
        };
        return entries;
    }

} // namespace quantBacktest::script
