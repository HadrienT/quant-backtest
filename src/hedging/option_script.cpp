#include "quantBacktest/core/error.hpp"
#include "quantBacktest/hedging/option_strategy.hpp"

namespace quantBacktest
{

    OptionStrategySpec option_strategy_spec(const script::Program &program, const OptionStrategySpec &facts)
    {
        if (!program.options)
        {
            throw Error("the script is over a universe of assets, not over options: run it with run_strategy()");
        }
        const script::OptionLines &o = *program.options;
        OptionStrategySpec spec = facts;
        spec.name = program.title;
        spec.side = o.side == "long" ? OptionSide::Long : OptionSide::Short;

        const script::Node &c = o.contract;
        if (c.text != "put" && c.text != "call")
        {
            throw Error("the contract '" + c.text + "' does not run in this version");
        }
        spec.is_call = c.text == "call";
        spec.expiry_rule = c.argument("expiry").text == "nearest" ? ExpiryRule::Nearest : ExpiryRule::FirstAfter;
        spec.expiry_days = c.argument("days").number;
        const std::string &rule = c.argument("strike").text;
        spec.strike_rule = rule == "atm"         ? StrikeRule::Atm
                           : rule == "atm_below" ? StrikeRule::AtmBelow
                           : rule == "atm_above" ? StrikeRule::AtmAbove
                           : rule == "moneyness" ? StrikeRule::Moneyness
                                                 : StrikeRule::Delta;
        spec.strike_value = c.argument("value").is_none() ? 0.0 : c.argument("value").number;
        spec.delta_within = c.argument("within").is_none() ? 0.0 : c.argument("within").number;

        const script::Node &z = o.size;
        if (z.text == "collateral")
        {
            spec.size_rule = SizeRule::Collateral;
            spec.size_value = z.argument("share").number;
        }
        else if (z.text == "collateral_with_premium")
        {
            spec.size_rule = SizeRule::CollateralWithPremium;
            spec.size_value = z.argument("share").number;
        }
        else if (z.text == "covered")
        {
            spec.size_rule = SizeRule::Covered;
            spec.size_value = z.argument("share").number;
        }
        else if (z.text == "notional")
        {
            spec.size_rule = SizeRule::Notional;
            spec.size_value = z.argument("share").number;
        }
        else
        {
            spec.size_rule = SizeRule::Contracts;
            spec.size_value = z.argument("count").number;
        }

        const script::Node &roll = o.schedule.argument("roll");
        if (roll.kind == script::Node::Kind::Call)
        {
            spec.roll_rule = RollRule::EveryTradingDays;
            spec.roll_every = static_cast<Index>(roll.argument("days").number);
        }
        else
        {
            spec.roll_rule = RollRule::AtExpiry;
        }

        if (!o.hedge.is_none())
        {
            throw Error("the hedge '" + o.hedge.text + "' does not run in this version");
        }
        spec.half_spread_fraction = std::numeric_limits<Real>::quiet_NaN();
        for (const script::Node &cost : program.costs)
        {
            if (cost.text == "fill")
            {
                spec.half_spread_fraction = cost.argument("half_spread").number;
            }
        }
        return spec;
    }

} // namespace quantBacktest
