#ifndef QUANTBACKTEST_DATA_MARKET_DATA_HPP
#define QUANTBACKTEST_DATA_MARKET_DATA_HPP

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/types.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace quantBacktest
{

    /// A cash dividend. `amount` is per share, in the share count of the
    /// ex-date: if a split takes effect the same day, per post-split share.
    struct Dividend
    {
        Index asset = 0;
        Date ex_date = 0;
        Real amount = 0.0;
    };

    /// A stock split. `ratio` is the number of new shares per old share (2 for
    /// a two-for-one split, 0.1 for a one-for-ten reverse split). Raw prices
    /// are quoted in the new share count from `date` on.
    struct Split
    {
        Index asset = 0;
        Date date = 0;
        Real ratio = 1.0;
    };

    /// Why an asset stopped trading, in the categories of the delisting
    /// return rule (Shumway 1997, "The Delisting Bias in CRSP Data", Journal
    /// of Finance 52(1)).
    enum class DelistingKind
    {
        /// Delisted by the exchange for failing its listing standards (low
        /// price, insufficient capital, bankruptcy): the delisting codes 500
        /// and 520 to 584 of CRSP that Shumway studies.
        Performance,
        /// Acquired: the holder receives the deal's terms.
        Merger,
        /// Any other end of trading (voluntary withdrawal, redemption).
        Other,
    };

    /// An asset that stops trading. `date` is the first day it no longer
    /// trades: on that day (or the first date of the calendar after it), a
    /// position still held is closed in cash at the last close times one plus
    /// `delisting_return(kind)`, before any execution. The asset must have no
    /// quote from that day on.
    struct Delisting
    {
        Index asset = 0;
        Date date = 0;
        DelistingKind kind = DelistingKind::Other;
    };

    /// The delisting return of the engine's declared rule: -30 % for a
    /// delisting for performance, the average of the delisting returns CRSP
    /// misses (Shumway 1997, table V), which section IV recommends "replacing
    /// the missing performance delisting returns"; the same rule as Jensen,
    /// Kelly and Pedersen (2023, section C). Zero, the last price, for a merger
    /// or any other end, for want of the deal's terms. The rule is printed in
    /// the conventions of every run.
    Real delisting_return(DelistingKind kind) noexcept;

    enum class InstrumentKind
    {
        /// A share, an ETF: bought for its price, valued at its close.
        Equity,
        /// A futures contract, one column per contract and expiry. Its
        /// 'close' is the daily settlement price, the mark of the variation
        /// margin. Buying one exchanges no cash: the daily change of
        /// quantity x multiplier x settlement is paid or received in cash,
        /// and the position ties up an initial margin, with a maintenance
        /// margin below which the account is called (Hull, Options, Futures
        /// and Other Derivatives, 11th edition, section 2.4; the multiplier
        /// and the expiry are in the contract specifications of the CME).
        Future,
    };

    /// What a column of the tables is. Every field after `kind` is for
    /// futures only.
    struct InstrumentSpec
    {
        InstrumentKind kind = InstrumentKind::Equity;
        /// Currency per point of price: 50 for the E-mini S&P 500, 5 for the
        /// Micro E-mini.
        Real multiplier = 1.0;
        /// The day of the final settlement. The contract cannot be traded on
        /// or after it; a position still open that day is settled in cash at
        /// `final_settlement`, before any execution of the day.
        std::optional<Date> expiry;
        /// The final settlement price (the special opening quotation for the
        /// CME equity index futures). NaN when unknown: a position held at
        /// expiry then stops the run.
        Real final_settlement = std::numeric_limits<Real>::quiet_NaN();
        /// Initial and maintenance margins as fractions of the notional
        /// (quantity x multiplier x settlement): the basic declaration. NaN
        /// means the margin of this column is in the margin tables of
        /// `MarketData` instead; giving both is refused.
        Real initial_margin = std::numeric_limits<Real>::quiet_NaN();
        Real maintenance_margin = std::numeric_limits<Real>::quiet_NaN();
    };

    /// The two nearest contracts of a futures product on one day: the one
    /// held (the active contract) and the next by expiry, with their closes.
    /// NaN closes and zero dates where a contract is missing.
    struct CurvePoint
    {
        Real near = std::numeric_limits<Real>::quiet_NaN();
        Real next = std::numeric_limits<Real>::quiet_NaN();
        Date near_expiry = 0;
        Date next_expiry = 0;
    };

    /// The arrays received from the caller. Nothing is owned and nothing is
    /// read from anywhere else (ADR-007).
    ///
    /// Tables have one row per date and one column per asset. Prices are raw:
    /// as quoted that day, adjusted for nothing (companion, section 3.3).
    struct MarketData
    {
        /// Strictly increasing. The calendar is the one of the data received.
        std::span<const Date> dates;
        Index assets = 0;

        /// Required.
        MatrixView close;
        /// Optional; `open` is required to execute at the open, `high` and
        /// `low` by the spread estimators.
        MatrixView open;
        MatrixView high;
        MatrixView low;
        MatrixView volume;

        /// Optional, row-major like the tables: non-zero where the asset
        /// belongs to the investable universe on that date.
        std::span<const std::uint8_t> universe;

        /// Optional, one value per date: the simple rate earned by a positive
        /// cash balance over the period that ends on that date, as it was
        /// known at the previous date (see `period_rates_from_annualized`).
        /// Without it, cash earns nothing.
        std::span<const Real> cash_rate;
        /// Optional: the same for a negative balance. Without it, a negative
        /// balance pays `cash_rate`.
        std::span<const Real> debit_rate;
        /// Optional, required to sell short: the simple rate paid over each
        /// period on the value of the shares borrowed (the stock borrow fee).
        std::span<const Real> borrow_rate;
        /// Optional, in place of `borrow_rate`: the fee of each asset, one row
        /// per date and one column per asset, with the same convention (B16,
        /// blueprint/wp/B16-costs-capacity.md section 5). NaN means the asset
        /// cannot be borrowed over the period that ends on that date: a short
        /// sale is cut to what borrows nothing, a short held is recalled. The
        /// row of a date must be known before the executions of that date.
        MatrixView borrow_fee;

        std::span<const Dividend> dividends;
        std::span<const Split> splits;
        /// Optional: the assets that stop trading (B17). Without it, a
        /// position in an asset that stops quoting keeps its last price.
        std::span<const Delisting> delistings;

        /// Optional, one per asset; empty means every column is an equity.
        std::span<const InstrumentSpec> instruments;
        /// Optional: the margins of each futures contract per day, in
        /// currency per contract, as the clearing house published them
        /// (historical data). Used for the columns whose spec declares no
        /// margin rate; a missing value while a position is open stops the
        /// run, it is never filled in.
        MatrixView initial_margin;
        MatrixView maintenance_margin;
        /// Optional, row-major like the tables: the curve of each column, set
        /// by `RootMarket` for the products a strategy over futures sees
        /// (B12). Empty for any other market.
        std::span<const CurvePoint> curve;
        /// Optional, row-major like the tables: for each date and column, the
        /// column of the caller's data behind it, or `npos` for none that day.
        /// Set by `RootMarket`, whose columns are not those of the data (an
        /// equity is its own column, a product its active contract), with
        /// `source_assets` the number of columns of the data. Empty: each
        /// column is its own.
        std::span<const Index> source;
        Index source_assets = 0;

        bool is_future(Index asset) const noexcept { return !instruments.empty() && instruments[asset].kind == InstrumentKind::Future; }
        Real multiplier(Index asset) const noexcept { return instruments.empty() ? 1.0 : instruments[asset].multiplier; }
        bool has_futures() const noexcept;
    };

    /// Throws `Error` if the instruments are inconsistent: a spec per asset,
    /// a positive multiplier, an expiry and one margin source per future, a
    /// maintenance margin at most the initial one, no dividend or split on a
    /// future, margin tables of the right shape.
    void validate_instruments(const MarketData &market);

    /// Corporate actions sorted by the day they take effect.
    ///
    /// An event dated between two dates of the calendar takes effect on the
    /// first date that follows it; an event dated outside the calendar is
    /// dropped. Throws if the dates are not strictly increasing or if an event
    /// names an asset that does not exist.
    class EventIndex
    {
      public:
        explicit EventIndex(const MarketData &market);

        std::span<const Dividend> dividends_on(Index day) const noexcept;
        std::span<const Split> splits_on(Index day) const noexcept;
        std::span<const Delisting> delistings_on(Index day) const noexcept;

        /// Everything that took effect on or before `day`.
        std::span<const Dividend> dividends_through(Index day) const noexcept;
        std::span<const Split> splits_through(Index day) const noexcept;

        /// Product of the split ratios of `asset` taking effect on `day`
        /// (1 if none), and sum of its dividends that day (0 if none).
        Real split_ratio(Index day, Index asset) const noexcept;
        Real dividend(Index day, Index asset) const noexcept;

        /// The first day on which `asset` no longer trades; `npos` if none.
        Index delisting_day(Index asset) const noexcept { return delisting_day_[asset]; }

      private:
        std::vector<Dividend> dividends_;
        std::vector<Index> dividend_offsets_;
        std::vector<Split> splits_;
        std::vector<Index> split_offsets_;
        std::vector<Delisting> delistings_;
        std::vector<Index> delisting_offsets_;
        std::vector<Index> delisting_day_;
    };

    /// What was known at the close of one day: every accessor refuses a row
    /// after that day, and the spans it hands out stop there. This is the only
    /// way a strategy or a cost model reads the market (companion, section
    /// 3.2).
    class MarketView
    {
      public:
        MarketView(const MarketData &market, const EventIndex &events, Index day);

        /// Index of the last visible day, and number of assets.
        Index day() const noexcept { return day_; }
        Index assets() const noexcept { return assets_; }

        std::span<const Date> dates() const noexcept { return dates_; }
        Date date(Index s) const { return dates_[checked(s)]; }

        bool has_open() const noexcept { return !open_.empty(); }
        bool has_high_low() const noexcept { return !high_.empty() && !low_.empty(); }
        bool has_volume() const noexcept { return !volume_.empty(); }

        Real close(Index s, Index asset) const { return close_(checked(s), asset); }
        Real open(Index s, Index asset) const { return required(open_, "open")(checked(s), asset); }
        Real high(Index s, Index asset) const { return required(high_, "high")(checked(s), asset); }
        Real low(Index s, Index asset) const { return required(low_, "low")(checked(s), asset); }
        Real volume(Index s, Index asset) const { return required(volume_, "volume")(checked(s), asset); }

        std::span<const Real> close_row(Index s) const { return close_.row(checked(s)); }

        /// True when no universe was given.
        bool in_universe(Index s, Index asset) const;

        /// True from the first day on which the asset no longer trades. An
        /// asset without a `Delisting` is never delisted, quoted or not.
        bool delisted(Index s, Index asset) const { return events_->delisting_day(asset) <= checked(s); }

        /// False when the table of borrow fees has no fee for the asset over
        /// the period that ends on day s: the engine then rejects a short sale
        /// and buys a short position back. True without that table (one rate
        /// for every asset, or none), and for a future, which borrows nothing.
        bool can_be_borrowed(Index s, Index asset) const;

        /// Simple rate of the period that ends on day s; zero when no rate
        /// series was given.
        Real cash_rate(Index s) const;

        /// The curve of a column on day s; a point with NaN closes when the
        /// market has none (an equity, or a market of contracts).
        CurvePoint curve(Index s, Index asset) const;

        /// True when the columns are equities then futures products
        /// (`RootMarket`), and not the assets of the data.
        bool shows_products() const noexcept { return !source_.empty(); }

        /// Number of columns of a table the caller gives beside the prices (a
        /// universe, the groups, the fundamentals): those of the data, which
        /// are not `assets()` when the view shows futures products.
        Index table_assets() const noexcept { return source_.empty() ? assets_ : source_assets_; }
        /// The column of such a table that describes `asset` on day s, `npos`
        /// for none. Every reader of these tables goes through it: an index
        /// of this view is not an index of theirs (issue #77).
        Index table_column(Index s, Index asset) const
        {
            const Index row = checked(s);
            return source_.empty() ? asset : source_[row * assets_ + asset];
        }
        /// What such a table says of each asset of the view on day s, `none`
        /// for an asset without a column that day. The table has one row per
        /// date, or a single one for every date unless `by_date`.
        template <class T>
        std::vector<T> table_row(std::span<const T> table, Index s, T none, bool by_date = true) const
        {
            const Index first = by_date ? checked(s) * table_assets() : 0;
            if (table.size() < first + table_assets())
            {
                throw Error("a table by asset has no row for " + format_date(date(s)));
            }
            std::vector<T> row(assets_, none);
            for (Index i = 0; i < assets_; ++i)
            {
                const Index column = table_column(s, i);
                if (column != npos)
                {
                    row[i] = table[first + column];
                }
            }
            return row;
        }

        std::span<const Dividend> dividends() const noexcept { return events_->dividends_through(day_); }
        std::span<const Split> splits() const noexcept { return events_->splits_through(day_); }
        Real split_ratio(Index s, Index asset) const { return events_->split_ratio(checked(s), asset); }
        Real dividend(Index s, Index asset) const { return events_->dividend(checked(s), asset); }

      private:
        Index checked(Index s) const;
        static const MatrixView &required(const MatrixView &table, const char *name);

        Index day_;
        Index assets_;
        std::span<const Date> dates_;
        MatrixView close_;
        MatrixView open_;
        MatrixView high_;
        MatrixView low_;
        MatrixView volume_;
        MatrixView borrow_fee_;
        std::span<const InstrumentSpec> instruments_;
        std::span<const std::uint8_t> universe_;
        std::span<const Real> cash_rate_;
        std::span<const CurvePoint> curve_;
        std::span<const Index> source_;
        Index source_assets_;
        const EventIndex *events_;
    };

} // namespace quantBacktest

#endif
