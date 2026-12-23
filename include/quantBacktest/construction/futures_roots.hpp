#ifndef QUANTBACKTEST_CONSTRUCTION_FUTURES_ROOTS_HPP
#define QUANTBACKTEST_CONSTRUCTION_FUTURES_ROOTS_HPP

#include "quantBacktest/core/types.hpp"
#include "quantBacktest/data/market_data.hpp"
#include "quantBacktest/engine/strategy.hpp"

#include <memory>
#include <string>
#include <vector>

namespace quantBacktest
{

    /// The contracts of one futures product (ES, NQ...): one column of the
    /// market per expiry, in any order.
    struct FuturesRoot
    {
        std::string name;
        std::vector<Index> contracts;
    };

    /// How a strategy that holds products, not contracts, is turned into
    /// contracts (ADR-019).
    struct FuturesBook
    {
        std::vector<FuturesRoot> roots;
        /// The active contract of a product on a date is the first one, by
        /// expiry, whose expiry is more than `roll_days` calendar days after
        /// that date. Counted in calendar days, which are known in advance,
        /// not in trading days of the data, which are not. The decision to
        /// roll is taken after the close of the first day a contract stops
        /// being active, and executed with the timing of the run: the roll
        /// must leave enough days before the expiry for that execution. Eight
        /// days puts the roll on the Thursday of the week before a
        /// third-Friday expiry, when the equity index futures of the CME
        /// usually roll. Rolling a position forward: Hull, Options, Futures
        /// and Other Derivatives, 11th edition, section 3.6.
        Index roll_days = 0;
    };

    /// One column of what the strategy sees: an equity of the market, or a
    /// product.
    struct StrategyColumn
    {
        /// The column of the market, for an equity; `npos` for a product.
        Index asset = npos;
        std::string root;
    };

    /// The market a strategy over products sees: the equities of the market,
    /// in their order, then one column per product. The close of a product is
    /// a collateralised total-return index, chained day by day on the
    /// contract that was active at the previous close:
    ///
    ///     I[t] = I[s] (1 + F_c[t] / F_c[s] - 1 + prod(1 + r) - 1)
    ///
    /// with s the last day the index was known, c the contract active on s
    /// and r the cash rate of each day in between: the return of a fully
    /// collateralised position, the excess return of the future (which
    /// tracks the cash index in excess of the bill rate, Moskowitz, Ooi and
    /// Pedersen 2012, section 2.1) plus the interest on the cash that backs
    /// it. The contract changes only at a close, so the roll adds no jump. A
    /// row
    /// only reads rows up to its own day. The view holds the closes, the
    /// universe (a product is in it when its active contract is), the cash
    /// rate, the corporate actions and the borrow fees of the equities (zero
    /// for a product: a short future borrows nothing), and the curve of each
    /// product: its active contract and the next one, as closed that day. It
    /// also says which column of the market is behind each of its columns on
    /// each day (`MarketData::source`), for the tables given by column.
    class RootMarket
    {
      public:
        RootMarket(const MarketData &market, const FuturesBook &book);

        RootMarket(const RootMarket &) = delete;
        RootMarket &operator=(const RootMarket &) = delete;

        const MarketData &data() const noexcept { return data_; }
        const EventIndex &events() const noexcept { return *events_; }
        const std::vector<StrategyColumn> &columns() const noexcept { return columns_; }
        Index equities() const noexcept { return equities_.size(); }
        Index equity(Index column) const { return equities_[column]; }
        Index roots() const noexcept { return contracts_.size(); }
        /// The contracts of a product, sorted by expiry.
        const std::vector<Index> &contracts(Index root) const { return contracts_[root]; }
        /// The active contract of a product on day t; `npos` if none.
        Index active(Index root, Index t) const { return active_[t * roots() + root]; }

      private:
        std::vector<StrategyColumn> columns_;
        std::vector<Index> equities_;
        std::vector<std::vector<Index>> contracts_;
        std::vector<Index> active_;
        std::vector<Real> close_;
        std::vector<std::uint8_t> universe_;
        std::vector<CurvePoint> curve_;
        std::vector<Index> source_;
        std::vector<Dividend> dividends_;
        std::vector<Split> splits_;
        std::vector<Delisting> delistings_;
        std::vector<Real> borrow_fee_;
        MarketData data_;
        std::unique_ptr<EventIndex> events_;
    };

    /// Runs a strategy over products on a market of contracts. Each day the
    /// strategy decides on the view of `RootMarket`, with a book where a
    /// product holds the notional of all its contracts; its target weight
    /// for a product goes to the active contract, and the other contracts of
    /// the product are closed. On a day the strategy leaves a product alone,
    /// a position in a contract that is no longer active is rolled: closed,
    /// and the same notional, as a fraction of the value, opened in the
    /// active contract. If that contract is outside the universe that day,
    /// the product has left it and the position is closed instead. The engine
    /// nets and costs both legs. Nothing is rolled while a decision waits for
    /// its execution. The strategy must decide in target weights.
    class FuturesAdapter final : public Strategy
    {
      public:
        FuturesAdapter(Strategy &inner, const RootMarket &roots);

        void decide(const MarketView &market, const BookView &book, Decision &decision) override;

      private:
        Strategy &inner_;
        const RootMarket &roots_;
        std::vector<Real> shares_;
        std::vector<Real> prices_;
        Decision innerDecision_;
    };

} // namespace quantBacktest

#endif
