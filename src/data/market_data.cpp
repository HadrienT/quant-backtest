#include "quantBacktest/data/market_data.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>

namespace quantBacktest
{

    namespace
    {

        // Stable counting sort of the events by the day they take effect.
        template <typename Event, typename DateOf>
        void indexEvents(std::span<const Event> events, std::span<const Date> dates, DateOf dateOf,
                         std::vector<Event> &sorted, std::vector<Index> &offsets)
        {
            const Index days = dates.size();
            std::vector<Index> dayOf(events.size(), npos);
            offsets.assign(days + 1, 0);
            for (Index k = 0; k < events.size(); ++k)
            {
                const Date date = dateOf(events[k]);
                if (days == 0 || date < dates.front() || date > dates.back())
                {
                    continue;
                }
                const auto it = std::lower_bound(dates.begin(), dates.end(), date);
                dayOf[k] = static_cast<Index>(it - dates.begin());
                ++offsets[dayOf[k] + 1];
            }
            for (Index t = 0; t < days; ++t)
            {
                offsets[t + 1] += offsets[t];
            }
            sorted.resize(offsets[days]);
            std::vector<Index> next(offsets.begin(), offsets.end() - 1);
            for (Index k = 0; k < events.size(); ++k)
            {
                if (dayOf[k] != npos)
                {
                    sorted[next[dayOf[k]]++] = events[k];
                }
            }
        }

    } // namespace

    EventIndex::EventIndex(const MarketData &market)
    {
        if (std::adjacent_find(market.dates.begin(), market.dates.end(), std::greater_equal<>()) != market.dates.end())
        {
            throw Error("dates must be strictly increasing");
        }
        const auto outOfRange = [&](const auto &event)
        { return event.asset >= market.assets; };
        if (std::any_of(market.dividends.begin(), market.dividends.end(), outOfRange) ||
            std::any_of(market.splits.begin(), market.splits.end(), outOfRange) ||
            std::any_of(market.delistings.begin(), market.delistings.end(), outOfRange))
        {
            throw Error("a dividend, a split or a delisting refers to an asset that does not exist");
        }
        indexEvents(
            market.dividends, market.dates, [](const Dividend &d)
            { return d.ex_date; },
            dividends_, dividend_offsets_);
        indexEvents(
            market.splits, market.dates, [](const Split &s)
            { return s.date; },
            splits_, split_offsets_);
        indexEvents(
            market.delistings, market.dates, [](const Delisting &d)
            { return d.date; },
            delistings_, delisting_offsets_);
        delisting_day_.assign(market.assets, npos);
        for (Index t = 0; t < market.dates.size(); ++t)
        {
            for (const Delisting &d : delistings_on(t))
            {
                delisting_day_[d.asset] = std::min(delisting_day_[d.asset], t);
            }
        }
    }

    Real delisting_return(DelistingKind kind) noexcept
    {
        return kind == DelistingKind::Performance ? -0.30 : 0.0;
    }

    std::span<const Delisting> EventIndex::delistings_on(Index day) const noexcept
    {
        return {delistings_.data() + delisting_offsets_[day], delisting_offsets_[day + 1] - delisting_offsets_[day]};
    }

    std::span<const Dividend> EventIndex::dividends_on(Index day) const noexcept
    {
        return {dividends_.data() + dividend_offsets_[day], dividend_offsets_[day + 1] - dividend_offsets_[day]};
    }

    std::span<const Split> EventIndex::splits_on(Index day) const noexcept
    {
        return {splits_.data() + split_offsets_[day], split_offsets_[day + 1] - split_offsets_[day]};
    }

    std::span<const Dividend> EventIndex::dividends_through(Index day) const noexcept
    {
        return {dividends_.data(), dividend_offsets_[day + 1]};
    }

    std::span<const Split> EventIndex::splits_through(Index day) const noexcept
    {
        return {splits_.data(), split_offsets_[day + 1]};
    }

    Real EventIndex::split_ratio(Index day, Index asset) const noexcept
    {
        Real ratio = 1.0;
        for (const Split &split : splits_on(day))
        {
            if (split.asset == asset)
            {
                ratio *= split.ratio;
            }
        }
        return ratio;
    }

    Real EventIndex::dividend(Index day, Index asset) const noexcept
    {
        Real amount = 0.0;
        for (const Dividend &dividend : dividends_on(day))
        {
            if (dividend.asset == asset)
            {
                amount += dividend.amount;
            }
        }
        return amount;
    }

    MarketView::MarketView(const MarketData &market, const EventIndex &events, Index day)
        : day_(day),
          assets_(market.assets),
          dates_(market.dates.first(day + 1)),
          close_(market.close.first_rows(day + 1)),
          open_(market.open.first_rows(day + 1)),
          high_(market.high.first_rows(day + 1)),
          low_(market.low.first_rows(day + 1)),
          volume_(market.volume.first_rows(day + 1)),
          borrow_fee_(market.borrow_fee.first_rows(day + 1)),
          instruments_(market.instruments),
          universe_(market.universe.empty() ? market.universe : market.universe.first((day + 1) * market.assets)),
          cash_rate_(market.cash_rate.empty() ? market.cash_rate : market.cash_rate.first(day + 1)),
          curve_(market.curve.empty() ? market.curve : market.curve.first((day + 1) * market.assets)),
          source_(market.source.empty() ? market.source : market.source.first((day + 1) * market.assets)),
          source_assets_(market.source_assets),
          events_(&events)
    {
    }

    CurvePoint MarketView::curve(Index s, Index asset) const
    {
        const Index row = checked(s);
        return curve_.empty() ? CurvePoint{} : curve_[row * assets_ + asset];
    }

    bool MarketView::in_universe(Index s, Index asset) const
    {
        const Index row = checked(s);
        return universe_.empty() || universe_[row * assets_ + asset] != 0;
    }

    bool MarketView::can_be_borrowed(Index s, Index asset) const
    {
        const Index row = checked(s);
        const bool future = !instruments_.empty() && instruments_[asset].kind == InstrumentKind::Future;
        return borrow_fee_.empty() || future || !is_missing(borrow_fee_(row, asset));
    }

    Real MarketView::cash_rate(Index s) const
    {
        const Index row = checked(s);
        return cash_rate_.empty() ? 0.0 : cash_rate_[row];
    }

    Index MarketView::checked(Index s) const
    {
        if (s > day_)
        {
            throw Error("look-ahead: day " + std::to_string(s) + " was read from a view that ends on day " + std::to_string(day_));
        }
        return s;
    }

    const MatrixView &MarketView::required(const MatrixView &table, const char *name)
    {
        if (table.empty())
        {
            throw Error(std::string("the '") + name + "' table was not given");
        }
        return table;
    }

} // namespace quantBacktest

namespace quantBacktest
{

    bool MarketData::has_futures() const noexcept
    {
        return std::any_of(instruments.begin(), instruments.end(), [](const InstrumentSpec &s)
                           { return s.kind == InstrumentKind::Future; });
    }

    void validate_instruments(const MarketData &market)
    {
        if (market.instruments.empty())
        {
            if (!market.initial_margin.empty() || !market.maintenance_margin.empty())
            {
                throw Error("margin tables were given without instruments: every column is an equity");
            }
            return;
        }
        const Index assets = market.assets;
        const Index days = market.dates.size();
        if (market.instruments.size() != assets)
        {
            throw Error("one instrument spec per asset is needed: " + std::to_string(market.instruments.size()) + " specs for " +
                        std::to_string(assets) + " assets");
        }
        for (const MatrixView *table : {&market.initial_margin, &market.maintenance_margin})
        {
            if (!table->empty() && (table->rows() != days || table->cols() != assets))
            {
                throw Error("a margin table must have one row per date and one column per asset");
            }
        }
        for (Index i = 0; i < assets; ++i)
        {
            const InstrumentSpec &s = market.instruments[i];
            const std::string name = "asset " + std::to_string(i);
            if (s.kind == InstrumentKind::Equity)
            {
                if (s.multiplier != 1.0 || s.expiry)
                {
                    throw Error(name + " is an equity: its multiplier is 1 and it has no expiry");
                }
                continue;
            }
            if (!(std::isfinite(s.multiplier) && s.multiplier > 0.0))
            {
                throw Error(name + " is a future: its multiplier must be a positive number");
            }
            if (!s.expiry)
            {
                throw Error(name + " is a future: it needs its expiry, the day of its final settlement");
            }
            if (!is_missing(s.final_settlement) && !(std::isfinite(s.final_settlement) && s.final_settlement > 0.0))
            {
                throw Error(name + ": the final settlement price must be positive, or NaN when unknown");
            }
            const auto source = [&](Real rate, const MatrixView &table, const char *what)
            {
                bool inTable = false;
                if (!table.empty())
                {
                    for (Index t = 0; t < days && !inTable; ++t)
                    {
                        inTable = !is_missing(table(t, i));
                    }
                }
                if (!is_missing(rate))
                {
                    if (!(std::isfinite(rate) && rate >= 0.0 && rate <= 1.0))
                    {
                        throw Error(name + ": the " + what + " margin rate must be a fraction of the notional, between 0 and 1");
                    }
                    if (inTable)
                    {
                        throw Error(name + " has two " + what + " margins, a rate and a table column: declare one");
                    }
                }
                else if (!inTable)
                {
                    throw Error(name + " is a future without " + what + " margin: declare a rate or give its column in the margin table");
                }
            };
            source(s.initial_margin, market.initial_margin, "initial");
            source(s.maintenance_margin, market.maintenance_margin, "maintenance");
            if (!is_missing(s.initial_margin) && !is_missing(s.maintenance_margin) && s.maintenance_margin > s.initial_margin)
            {
                throw Error(name + ": the maintenance margin cannot be above the initial margin");
            }
        }
        for (const Dividend &d : market.dividends)
        {
            if (d.asset < assets && market.is_future(d.asset))
            {
                throw Error("asset " + std::to_string(d.asset) + " is a future: it pays no dividend");
            }
        }
        for (const Split &sp : market.splits)
        {
            if (sp.asset < assets && market.is_future(sp.asset))
            {
                throw Error("asset " + std::to_string(sp.asset) + " is a future: it has no split");
            }
        }
        for (const Delisting &d : market.delistings)
        {
            if (d.asset < assets && market.is_future(d.asset))
            {
                throw Error("asset " + std::to_string(d.asset) + " is a future: it expires, it is not delisted");
            }
        }
    }

} // namespace quantBacktest
