#include "quantBacktest/script/strategy_script.hpp"

namespace quantBacktest::script
{

    const std::string &grammar_ebnf()
    {
        static const std::string text = R"ebnf(script     = { NL } , header , ( assets | options ) ;
assets     = universe , schedule , { signal } , { score } , portfolio ,
             { overlay } , [ costs ] , [ undefined ] ;
options    = underlying , schedule , contract , size , [ hedge ] , costs ;
header     = "strategy" , STRING , NL ;
universe   = "universe" , IDENT , NL ;
underlying = "underlying" , IDENT , NL ;
contract   = "options" , ( "long" | "short" ) , call , NL ;
size       = "size" , call , NL ;
hedge      = "hedge" , call , NL ;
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
             "9c67dae6afcae23d93247825380226609d6fd9405d20a46292b39222f890d6e7"},
            {"Risk-managed momentum: each month buy the top decile of the 12-1 momentum, scaled so that its own realized volatility over the "
             "last 126 days is 12% a year, without leverage.",
             "strategy \"Risk-managed momentum\"\n"
             "universe sp500_members\n"
             "schedule rebalance monthly\n"
             "signal mom = momentum(12m, 1m)\n"
             "portfolio long_short(mom, long=top 10%)\n"
             "overlay risk_managed(target=12%, window=126d, max_gross=100%)\n",
             "a3480b032da444db195989a06101058f63a38154783761101d2dbf99b4a67ee8"},
            {"Minimum variance portfolio of my funds, estimated on the last 252 daily returns with a Ledoit-Wolf covariance, no fund above 30%, "
             "rebalanced every 21 trading days.",
             "strategy \"Minimum variance\"\n"
             "universe all\n"
             "schedule rebalance every(21d)\n"
             "portfolio minimum_variance(window=252d, covariance=ledoit_wolf, max_weight=30%)\n",
             "187ac88b7cbad7921a4144a91d33fd2f8a55378a942a07653e7c81bed3a26917"},
            {"Risk parity across my asset classes, rebalanced monthly, scaled to 8% volatility with an exponentially weighted estimator (decay "
             "0.94 over 126 days).",
             "strategy \"Risk parity at 8% volatility\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "portfolio risk_parity(window=252d)\n"
             "overlay target_volatility(8%, estimator=ewma(decay=0.94, window=126d))\n",
             "ac4bda754a9c487dfd42dd0b0290ae3abfa304ee64b93ae1a90d24696aabaa16"},
            {"Equal weight in every stock, rebalanced monthly, and in between whenever a weight drifts more than 5 points from its target.",
             "strategy \"Equal weight with a drift band\"\n"
             "universe all\n"
             "schedule rebalance monthly, drift(absolute=5%, action=to_target)\n"
             "portfolio equal_weight()\n",
             "bcfebdc548a225bb9dc674018a4647bf348bdf3730abdec17628b0c17e95c066"},
            {"Each quarter, buy in equal weights the 20% least volatile stocks over the last 63 trading days, among those priced at least 5.",
             "strategy \"Low volatility\"\n"
             "universe all\n"
             "schedule rebalance quarterly\n"
             "signal vol = low_volatility(window=63d)\n"
             "signal liquid = min_price(5)\n"
             "portfolio long_short(vol, long=top 20%, where=liquid)\n",
             "c6abc4560cb41a25605a3b2ebb190a1ec5791f6bcfd88d24b39d6adfe222cc4d"},
            {"Short-term reversal: each week, buy the 10% of stocks with the worst return over the last 5 trading days, executed at the next open.",
             "strategy \"Short-term reversal\"\n"
             "universe all\n"
             "schedule rebalance weekly, execute next_open\n"
             "signal r = reversal(5d)\n"
             "portfolio long_short(r, long=top 10%)\n",
             "f8708b018f65d9c17a75a054ad72732a771790e22caed61c596ebb343c393438"},
            {"Maximum Sharpe ratio portfolio estimated on 504 daily returns, weights between 0 and 25%, rebalanced monthly, and the weight of any "
             "asset whose volatility goes above 40% cut back to the cap, the rest going to cash.",
             "strategy \"Maximum Sharpe with a volatility cap\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "portfolio maximum_sharpe(window=504d, min_weight=0%, max_weight=25%)\n"
             "overlay volatility_cap(maximum=40%, action=to_cash)\n",
             "14884fbbf192b7b0a781d0cede62baa02d8eb4c18467c3763c7f503124bb35c8"},
            {"Buy the 50 stocks with the lowest beta to the market over the last year of daily returns, rebalanced monthly.",
             "strategy \"Low beta\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal b = beta(to=factor(\"mkt_rf\"), window=252d)\n"
             "portfolio long_short(b, long=bottom 50)\n",
             "55015b893e274e23172419ca2b61a8fd4aae0d797e16e3409d5bec7e3c755455"},
            {"Each month, buy the top decile of book-to-market within each sector: book equity from the latest filing over today's market value.",
             "strategy \"Value within sectors\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal bm = value(price_lag=0d)\n"
             "score s = rank(bm) within sector\n"
             "portfolio long_short(s, long=top 10%)\n",
             "8d2f47d882e62ef333f8831ccd19f3dfea28af8094ba141a3dcb02479b9db46d"},
            {"Each month, buy in equal weights the 30% most profitable stocks, profitability being gross profits over total assets.",
             "strategy \"Gross profitability\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal gp = profitability()\n"
             "portfolio long_short(gp, long=top 30%)\n",
             "77f515a5d4b2c3aa27c090fe7f3547899c7e592039a0be6230fecc24776054bf"},
            {"Each month, buy the 20% of stocks with the lowest idiosyncratic volatility to the three Fama-French factors, measured on the daily "
             "returns of the last 21 trading days.",
             "strategy \"Low idiosyncratic volatility\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal ivol = low_idiosyncratic_volatility([\"mkt_rf\", \"smb\", \"hml\"], 21d)\n"
             "portfolio long_short(ivol, long=top 20%)\n",
             "6ddcae503b7542051573514efa9f1500c283968c0dae5d7e472bafb973d43271"},
            {"Hold in equal weights the stocks whose 50-day moving average of the close is above their 200-day moving average, rebalanced weekly.",
             "strategy \"Trend filter\"\n"
             "universe all\n"
             "schedule rebalance weekly\n"
             "signal trend = moving_average(price(), 50d) > moving_average(price(), 200d)\n"
             "portfolio equal_weight(where=trend)\n",
             "e00d1cf7478684d20f5821b2fb3194e83054968b3119b1f4d4152062c4991e79"},
            {"Each month, buy the decile of stocks with the best 12-month return skipping the last month and sell short the worst decile, "
             "in equal weights, a dollar in each leg.",
             "strategy \"Momentum 12-1, long-short deciles\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal mom = momentum(lookback=12m, skip=1m)\n"
             "portfolio long_short(mom, long=top 10%, short=bottom 10%)\n",
             "aac08b5f1d1c121190811117d77204646e647abaf98af67ca4a0afd458314ad2",
             true},
            {"Each month, weight every stock by the rank of its 6-month return minus the mean rank, long the winners and short the losers, "
             "and make the portfolio neutral to its beta to the market over the last year and within each sector.",
             "strategy \"Rank-weighted momentum, beta and sector neutral\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal mom = momentum(lookback=6m, skip=0d)\n"
             "signal b = beta(to=factor(\"mkt_rf\"), window=252d)\n"
             "portfolio rank_weights(mom)\n"
             "overlay neutral(beta, by=b), neutral(sector, by=sector)\n",
             "7a61ae81fbc07606bc01ce53aa0193a1e84f618113fd48886e71cea5e7bb6d3a",
             true},
            {"Jegadeesh and Titman's six-six strategy: each month, buy the decile of stocks with the best return over the last six months "
             "skipping the last week, sell short the worst decile, and hold each month's portfolio for six months, so that six overlapping "
             "portfolios are held at once.",
             "strategy \"Winners minus losers, 6-1w-6\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal mom = momentum(lookback=6m, skip=5d)\n"
             "portfolio long_short(mom, long=top 10%, short=bottom 10%)\n"
             "overlay overlapping(holding=6)\n",
             "0ea99ee46f0c46fcc23400a6ac4c7cc1024b441c12a7515d2eac926083c35163",
             true},
            {"Betting against beta as Frazzini and Pedersen build it: betas from one year of daily volatilities and five years of three-day "
             "correlations with the market, shrunk 0.6 toward one; long the low betas and short the high ones in rank weights, each leg "
             "levered to a beta of one, rebalanced monthly.",
             "strategy \"Betting against beta\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal b = shrunk_beta(to=factor(\"mkt_rf\"), volatility=252d, correlation=1260d, shrink=0.6)\n"
             "portfolio betting_against_beta(b)\n",
             "c8af66fcc629a29abefb1d1bbd23035f4c40f725323b1197c9b0ed310a033dfe",
             true,
             true},
            {"Time-series momentum: each month, long every asset whose excess return over the last twelve months is positive "
             "and short the others, each sized at 40% a year over its ex-ante volatility with a 60-day centre of mass.",
             "strategy \"Time-series momentum\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "portfolio ts_momentum(lookback=12m, target=40%, center_of_mass=60d)\n",
             "291ea9c9696baed41ced2495a764fd5afb96d4265e55e6e7e49f728d2c6507f0",
             true,
             true},
            {"Each month, buy the half of my futures products with the highest carry, read from the two nearest contracts, and sell short the "
             "other half, a dollar in each leg.",
             "strategy \"Carry across futures\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal c = carry()\n"
             "portfolio long_short(c, long=top 50%, short=bottom 50%, window=21d)\n",
             "362e34616bf780fcfc6f85b373bd53947d5113c9b771430c3160343a0267feff",
             true},
            {"Start from the market portfolio and tilt it with value, Black-Litterman style: the book-to-market is worth an information "
             "coefficient of 0.03 on the next month, risk aversion 2.5, half confidence in the views, no sector above 40%, and at most 10% of "
             "the portfolio traded each month.",
             "strategy \"Value around the market\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal a = grinold_alpha(value(price_lag=0d), ic=0.03, horizon=21d, volatility=residual_volatility([\"mkt_rf\"], 252d))\n"
             "portfolio black_litterman(a, market=market_equity(), risk_aversion=2.5, confidence=50%)\n"
             "overlay sector_limits(by=sector, maximum=40%), max_turnover(10%)\n",
             "d514d9e9d0a2879c23a0c016ca45e2af304b2bc3e8b979f96f3f173cfe83e26e"},
            {"Momentum with a buy/hold spread, as Novy-Marx and Velikov build it to cut its costs: each month buy the stocks that enter the "
             "top decile of the 12-1 momentum and keep them until they leave the top quintile, and short the bottom decile the same way, "
             "keeping the shorts until they leave the bottom quintile.",
             "strategy \"Momentum with a buy/hold spread\"\n"
             "universe all\n"
             "schedule rebalance monthly\n"
             "signal mom = momentum(lookback=12m, skip=1m)\n"
             "portfolio long_short(mom, long=top 10%, short=bottom 10%)\n"
             "overlay buy_hold_band(buy=10%, hold=20%)\n",
             "3626169699ad01e795c5a5ab006d1638b4e138e0c53896102deef0b028bea75c",
             true},
            {"Pairs trading as Gatev, Goetzmann and Rouwenhorst test it on the members of the S&P 500: each month match the stocks on their "
             "normalized prices of the last twelve months, trade the 20 closest pairs for the next six months, open a pair when its prices "
             "are two standard deviations apart and close it when they cross.",
             "strategy \"Pairs, Gatev, Goetzmann and Rouwenhorst\"\n"
             "universe sp500_members\n"
             "schedule rebalance monthly, execute next_close\n"
             "portfolio pairs_distance(formation=12m, trading=6, pairs=20, open_at=2, normalized=formation,\n"
             "                         end=next_rebalancing, first=fixed_share, outside=close, shared=reset)\n",
             "45160dac535766452e61e076c07efc83ea704d143ffd4e0a7b01f4349ed60707",
             true},
            {"Residual statistical arbitrage as Avellaneda and Lee test it on sector ETFs: each day, regress the last sixty daily returns of "
             "each stock on those of the ETF of its sector, keep the residuals that revert in less than thirty days, buy a stock whose centered "
             "s-score is under -1.25 until it is above -0.5, short one above 1.25 until it is under 0.75, each at 2% against its ETF.",
             "strategy \"Residuals on sector ETFs, Avellaneda and Lee\"\n"
             "universe all\n"
             "schedule rebalance none, execute next_close\n"
             "portfolio stat_arb_residual(sectors=sector, hedges=sector_etf, window=60d, reversion=30d, open_long=1.25, close_long=0.5,\n"
             "                            open_short=1.25, close_short=0.75, mean=centered, hedge=opening, size=2%)\n",
             "bfa4195bb40bc5f29694562ef1c2b9adc3eb3818df13c68073b52f61c0ff86cf",
             true},
            {"Residual statistical arbitrage as Avellaneda and Lee test it on principal components: each day, take the fifteen first "
             "eigenportfolios of the correlation matrix of one year, regress the last sixty daily returns of each stock on theirs, trade the residuals "
             "that revert in less than thirty days at their thresholds, each at 2%, and keep the beta of the whole to the market ETF at zero every day.",
             "strategy \"Residuals on principal components, Avellaneda and Lee\"\n"
             "universe all\n"
             "schedule rebalance none, execute next_close\n"
             "portfolio stat_arb_pca(hedges=market_etf, correlation=252d, components=15, window=60d, reversion=30d, open_long=1.25,\n"
             "                       close_long=0.5, open_short=1.25, close_short=0.75, mean=centered, hedge=daily, size=2%)\n",
             "4f377c3000c40ab9a0d5386dd0e598ef79b28fdc38a28bb0dbad423407b3c4e6",
             true},
        };
        return entries;
    }

} // namespace quantBacktest::script
