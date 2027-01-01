#ifndef QUANTBACKTEST_HEDGING_OPTION_STRATEGY_HPP
#define QUANTBACKTEST_HEDGING_OPTION_STRATEGY_HPP

#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/script/program.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace quantBacktest
{

    // A strategy on listed options over historical chains (B18, lot 1;
    // blueprint/wp/B18-option-strategies.md, sections 5 and 6, and ADR-017).
    // One root of European, cash-settled index options, or of American options
    // on a stock or an ETF (calls written on shares held; ADR-034), is traded at the close:
    // contracts are chosen by a declared rule, filled at a declared fraction of
    // the quoted half-spread, held in whole contracts times the multiplier,
    // marked every day and settled in cash at expiry. Only this module
    // computes implied volatilities and deltas, with the quantModeling
    // library; the interface is plain data.

    /// How an expiry pays: from the final settlement value of the expiry
    /// (the special opening quotation, SET, of the AM-settled SPX monthlies),
    /// or from the close of the underlying on the expiry date (PM-settled).
    /// `Physical`: American options on a stock or an ETF, settled by delivery of
    /// the shares (ADR-034). A call in the money at the close of its expiry is
    /// exercised, and one may be exercised on the last close before an ex-date.
    /// Only written calls covered by the shares run.
    enum class OptionSettlement
    {
        CashAm,
        CashPm,
        Physical,
    };

    /// The quotes of one root, columnar, one row per (date, contract), in the
    /// shape of `options.chain_history`. Rows are sorted by date; the order
    /// inside a date does not matter. A missing bid or ask is a NaN.
    struct OptionChain
    {
        std::span<const Date> date;
        std::span<const Date> expiry;
        /// 1 for a call, 0 for a put.
        std::span<const std::uint8_t> is_call;
        std::span<const Real> strike;
        std::span<const Real> bid;
        std::span<const Real> ask;
    };

    /// The forward and the discount factor to the expiry, seen on a date,
    /// from put-call parity (`options.chain_iv_expiries`). One row per
    /// (date, expiry); the forward is that of the underlying in index points.
    struct ExpiryTerms
    {
        std::span<const Date> date;
        std::span<const Date> expiry;
        std::span<const Real> forward;
        std::span<const Real> discount;
        /// American options only, or empty: the forward the quotes of the
        /// expiry imply near the money (`parity_forward` of the same table).
        /// `forward` rests on the close, and the quotes are of another moment
        /// of the day: parity is checked at the spot this one implies. NaN:
        /// at the close.
        std::span<const Real> parity_forward = {};
    };

    /// The final settlement value of each expiry (`refdata.final_settlements`),
    /// for `OptionSettlement::CashAm`.
    struct FinalSettlements
    {
        std::span<const Date> expiry;
        std::span<const Real> value;
    };

    /// The underlying on the calendar of the run: its close and the simple
    /// rate cash earns over the period that ends on each date (as
    /// `MarketData::cash_rate`). An empty rate means cash earns nothing.
    /// `dividend`: the cash dividends of one unit of the underlying that go ex
    /// after the previous date and up to each date, in index points. A covered
    /// call holds the underlying and needs them, zeros included; the other
    /// strategies do not read them.
    struct OptionUnderlying
    {
        std::span<const Date> dates;
        std::span<const Real> close;
        std::span<const Real> cash_rate;
        std::span<const Real> dividend = {};
    };

    enum class OptionSide
    {
        Long,
        Short,
    };

    /// Which listed expiry: the nearest to `days` calendar days ahead (ties to
    /// the later one), or the first one later than `days` calendar days ahead.
    enum class ExpiryRule
    {
        Nearest,
        FirstAfter,
    };

    /// Which listed strike, among those of the chosen expiry and type quoted
    /// that day with a usable quote:
    /// - `Atm`: nearest to the underlying close (ties to the lower strike);
    /// - `AtmBelow` / `AtmAbove`: the highest strike at most / the lowest at
    ///   least the close;
    /// - `Moneyness`: nearest to `value` x the close (ties to the lower);
    /// - `Delta`: nearest by |delta - value| (ties to the lower strike); none
    ///   within `within` is an error, never a widening of the search.
    enum class StrikeRule
    {
        Atm,
        AtmBelow,
        AtmAbove,
        Moneyness,
        Delta,
    };

    /// How many contracts. Quantities are rounded down to whole contracts.
    /// - `Collateral`: a short put whose strike x multiplier x quantity is at
    ///   most `value` x the equity of the day;
    /// - `CollateralWithPremium`: a short put whose strike, discounted to the
    ///   expiry, is covered by `value` x the equity and the premium received:
    ///   quantity x multiplier = value x equity / (K D - P), P the fill price.
    ///   With `value` at 1, the number of puts of the Cboe PutWrite indices
    ///   (Cboe S&P 500 PutWrite Indices Methodology, version 3.1, equations 6
    ///   and 8), D standing for the bill rate to the next roll;
    /// - `Covered`: a short call against as many units of the underlying as it
    ///   is written on, the premium paying for part of them: quantity x
    ///   multiplier = value x equity / (S - P). With `value` at 1, the covered
    ///   portfolio S - C of the Cboe BuyWrite indices (Cboe BuyWrite Indices
    ///   Methodology, section 3.1);
    /// - `Notional`: underlying close x multiplier x quantity at most `value` x
    ///   the equity;
    /// - `Contracts`: `value` contracts, a whole number.
    enum class SizeRule
    {
        Collateral,
        CollateralWithPremium,
        Covered,
        Notional,
        Contracts,
    };

    /// When the position is renewed: once the previous one has expired (a
    /// position is held to expiry), or every `roll_every` trading days, the
    /// held contract being sold back first.
    enum class RollRule
    {
        AtExpiry,
        EveryTradingDays,
    };

    struct OptionStrategySpec
    {
        std::string name;
        OptionSide side = OptionSide::Short;
        bool is_call = false;

        ExpiryRule expiry_rule = ExpiryRule::Nearest;
        Real expiry_days = 30.0;

        StrikeRule strike_rule = StrikeRule::Atm;
        /// The moneyness, or the target delta (dV/dS, negative for a put).
        Real strike_value = 0.0;
        /// For `StrikeRule::Delta`.
        Real delta_within = 0.0;

        SizeRule size_rule = SizeRule::Collateral;
        Real size_value = 1.0;

        RollRule roll_rule = RollRule::AtExpiry;
        Index roll_every = 0;

        /// Fraction of the quoted half-spread paid on every fill: 0 fills at
        /// the mid, 1 at the bid or the ask. It has no default (section
        /// 5.10, decision 2): NaN is refused.
        Real half_spread_fraction = std::numeric_limits<Real>::quiet_NaN();

        Real multiplier = 100.0;
        OptionSettlement settlement = OptionSettlement::CashAm;

        /// Largest age, in trading days, of a mark taken from the model, or
        /// carried, when the quote is not usable (section 5.10, decision 4),
        /// and the most trading days an opening or a renewal waits for
        /// usable data.
        Index max_model_mark_age = 5;

        /// The band the caller kept when it filtered the chain, printed and
        /// checked: a contract chosen at the edge of the band is an error,
        /// since the right one may lie outside. NaN: the chain was not
        /// filtered on that axis.
        Real max_expiry_days = std::numeric_limits<Real>::quiet_NaN();
        Real max_abs_log_moneyness = std::numeric_limits<Real>::quiet_NaN();

        Real initial_equity = 1'000'000.0;
    };

    /// What happened to an order or a position, in the journal.
    enum class OptionEvent
    {
        Opened,
        Closed,
        /// Not filled: the contract had no usable quote at the close.
        RejectedNoQuote,
        /// Expired and settled in cash, or expired worthless.
        Settled,
        /// Units of the underlying bought or sold at its close, to cover calls,
        /// or delivered at the strike of the calls assigned that day.
        UnderlyingTraded,
        /// `OptionSettlement::Physical`: exercised at expiry, the shares delivered
        /// at the strike.
        Assigned,
        /// The same before expiry, on the last close before an ex-date.
        AssignedEarly,
    };

    struct OptionJournalEntry
    {
        Date date = 0;
        /// The contract; meaningless on an `UnderlyingTraded` line, whose
        /// quantity is in units of the underlying and whose price is the close, or the
        /// strike for shares delivered.
        Date expiry = 0;
        bool is_call = false;
        Real strike = 0.0;
        /// Signed contracts traded (or settled); a rejected order keeps the
        /// quantity it asked for.
        Real quantity = 0.0;
        /// Fill price per unit of the underlying, or the settlement payoff.
        Real price = 0.0;
        /// The mid at the fill, and the half-spread cost of it, in currency.
        Real mid = 0.0;
        Real cost = 0.0;
        /// The delta of the contract at the fill (NaN when not computed).
        Real delta = std::numeric_limits<Real>::quiet_NaN();
        OptionEvent event = OptionEvent::Opened;
    };

    /// Where a mark came from.
    enum class MarkSource
    {
        Mid,
        Model,
    };

    /// Why the data of a day cannot be used (section 5.11).
    enum class UnusableReason
    {
        /// No forward and discount for the expiry.
        NoTerms,
        /// No usable quote to choose from, or to mark with.
        NoQuote,
        /// Put-call parity fails beyond the spreads for the contract.
        ParityGap,
        /// It fails on most strikes of the expiry: the forward is the suspect.
        BadForward,
        /// No close of the underlying.
        NoClose,
    };

    /// What the run did that day instead.
    enum class UnusableAction
    {
        /// The mid: there is no forward to check it, or not one to trust.
        MarkedAtMid,
        /// Black-76 at the last implied volatility: no quote, or not used.
        MarkedByModel,
        /// Black-76 at the last implied volatility on a forward that follows the
        /// close of the index: neither a quote nor a forward that day.
        MarkedOnIndex,
        /// The last mark, nothing else being available.
        MarkCarried,
        /// Nothing was opened; tried again on the next close.
        OpeningPostponed,
        /// The held contract was not renewed; both legs are tried again on the
        /// next close.
        ClosingPostponed,
    };

    /// A day that did not go by the rules because of its data. A day may have
    /// two: the mark of what is held and the sale that waited.
    struct UnusableDay
    {
        Date date = 0;
        /// 0 when no expiry is concerned.
        Date expiry = 0;
        UnusableReason reason = UnusableReason::NoTerms;
        UnusableAction action = UnusableAction::MarkedAtMid;
        std::string detail;
    };

    struct OptionStrategyResult
    {
        std::vector<Date> dates;
        std::vector<Real> equity;
        std::vector<Real> cash;
        /// Value of the open options at their marks, signed.
        std::vector<Real> options_value;
        /// Strike x multiplier x contracts of the short puts: held aside in
        /// `cash` with `SizeRule::Collateral`, reached at expiry with the
        /// interest to come with `SizeRule::CollateralWithPremium`.
        std::vector<Real> collateral;
        /// The underlying held against short calls, at its close, and its units.
        std::vector<Real> underlying_value;
        std::vector<Real> underlying_quantity;

        std::vector<OptionJournalEntry> journal;

        /// The parts of equity - initial equity, which they add up to (the
        /// conservation test of the companion, section 16): premiums at the
        /// mid (received positive), settlements, interest, the open value, the
        /// price moves of the underlying held and its dividends, and the
        /// half-spread costs (positive, subtracted).
        Real premiums = 0.0;
        Real settlements = 0.0;
        Real interest = 0.0;
        Real open_value = 0.0;
        Real underlying_moves = 0.0;
        Real dividends = 0.0;
        Real costs = 0.0;

        /// Marks of held contracts by source, over the run, and the oldest
        /// model mark met.
        Index mid_marks = 0;
        Index model_marks = 0;
        Index oldest_model_mark = 0;
        /// Days marked on the close of the index (`UnusableAction::MarkedOnIndex`).
        Index index_marks = 0;
        /// Days the last mark was carried (`UnusableAction::MarkCarried`);
        /// they count in the age of the oldest model mark.
        Index carried_marks = 0;
        /// Put-call parity checks made on the held and chosen strikes.
        Index parity_checks = 0;

        /// Every day whose data could not be used, in order.
        std::vector<UnusableDay> unusable_days;
        /// Quotes of the chain given whose ask is below the bid: not usable.
        Index crossed_quotes = 0;

        std::string conventions;
    };

    /// A day whose data cannot be used does not stop the run: it is listed in
    /// `unusable_days` with what was done, and the contract concerned is not
    /// traded on it (section 5.11). Throws `Error` on an inconsistent input or specification, on a
    /// mark, an opening or a renewal that has waited longer than the limit, on a missing
    /// final settlement value, and `Cancelled` if asked to stop. The run never
    /// repairs a quote.
    OptionStrategyResult run_option_strategy(const OptionUnderlying &underlying, const OptionChain &chain,
                                             const ExpiryTerms &terms, const FinalSettlements &settlements,
                                             const OptionStrategySpec &spec, const RunControl &control = {});

    std::string option_event_name(OptionEvent event);
    std::string unusable_reason_name(UnusableReason reason);
    std::string unusable_action_name(UnusableAction action);

    /// The specification a checked script over options says (B18, lot 2): the
    /// side, the contract, the size, the roll and the fill. What the script
    /// does not say, being a fact of the data and not of the strategy, keeps
    /// the value of `facts`: the multiplier, the settlement, the age limit of a
    /// model mark, the band of the filtered chain and the initial equity.
    /// Throws `Error` for a program that is not over options or that holds an
    /// operator this version does not run.
    OptionStrategySpec option_strategy_spec(const script::Program &program, const OptionStrategySpec &facts = {});

} // namespace quantBacktest

#endif
