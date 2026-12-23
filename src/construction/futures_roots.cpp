#include "quantBacktest/construction/futures_roots.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

    } // namespace

    RootMarket::RootMarket(const MarketData &market, const FuturesBook &book)
    {
        validate_instruments(market);
        const Index days = market.dates.size();
        const Index assets = market.assets;
        if (book.roots.empty())
        {
            throw Error("a futures book needs at least one product");
        }

        // Every future belongs to exactly one product.
        std::vector<Index> owner(assets, npos);
        for (Index r = 0; r < book.roots.size(); ++r)
        {
            const FuturesRoot &root = book.roots[r];
            if (root.name.empty() || root.contracts.empty())
            {
                throw Error("a product of the futures book needs a name and at least one contract");
            }
            for (Index k = 0; k < r; ++k)
            {
                if (book.roots[k].name == root.name)
                {
                    throw Error("the product '" + root.name + "' is given twice");
                }
            }
            for (const Index c : root.contracts)
            {
                if (c >= assets || !market.is_future(c))
                {
                    throw Error("column " + std::to_string(c) + " of the product '" + root.name + "' is not a future of the market");
                }
                if (owner[c] != npos)
                {
                    throw Error("column " + std::to_string(c) + " belongs to two products");
                }
                owner[c] = r;
            }
            std::vector<Index> sorted = root.contracts;
            std::sort(sorted.begin(), sorted.end(), [&](Index a, Index b)
                      { return *market.instruments[a].expiry < *market.instruments[b].expiry; });
            for (Index k = 1; k < sorted.size(); ++k)
            {
                if (*market.instruments[sorted[k]].expiry == *market.instruments[sorted[k - 1]].expiry)
                {
                    throw Error("two contracts of the product '" + root.name + "' expire on the same day");
                }
            }
            contracts_.push_back(std::move(sorted));
        }
        for (Index i = 0; i < assets; ++i)
        {
            if (market.is_future(i) && owner[i] == npos)
            {
                throw Error("column " + std::to_string(i) + " is a future of no product: a strategy over products cannot hold it");
            }
            if (!market.is_future(i))
            {
                equities_.push_back(i);
                columns_.push_back({i, ""});
            }
        }
        for (const FuturesRoot &root : book.roots)
        {
            columns_.push_back({npos, root.name});
        }

        // The active contract of each product on each day: from the dates
        // and the expiries only.
        const Index roots = contracts_.size();
        active_.assign(days * roots, npos);
        for (Index t = 0; t < days; ++t)
        {
            for (Index r = 0; r < roots; ++r)
            {
                for (const Index c : contracts_[r])
                {
                    if (static_cast<long>(*market.instruments[c].expiry) - static_cast<long>(market.dates[t]) > static_cast<long>(book.roll_days))
                    {
                        active_[t * roots + r] = c;
                        break;
                    }
                }
            }
        }

        // The column of the market behind each column on each day: the equity,
        // or the active contract. The universe and every table given by column
        // are read through it.
        const Index width = columns_.size();
        const Index equities = equities_.size();
        source_.assign(days * width, npos);
        universe_.assign(days * width, 0);
        for (Index t = 0; t < days; ++t)
        {
            for (Index j = 0; j < width; ++j)
            {
                const Index column = j < equities ? equities_[j] : active(j - equities, t);
                source_[t * width + j] = column;
                universe_[t * width + j] = column != npos && (market.universe.empty() || market.universe[t * assets + column] != 0);
            }
        }

        // The closes the strategy sees.
        close_.assign(days * width, kNaN);
        for (Index t = 0; t < days; ++t)
        {
            for (Index j = 0; j < equities; ++j)
            {
                close_[t * width + j] = market.close(t, equities_[j]);
            }
        }
        for (Index r = 0; r < roots; ++r)
        {
            const Index column = equities + r;
            Index last = npos;
            Real level = kNaN;
            for (Index t = 0; t < days; ++t)
            {
                const Index now = active(r, t);
                if (last == npos)
                {
                    // The index starts at the settlement of its first active
                    // contract.
                    if (now != npos && !is_missing(market.close(t, now)))
                    {
                        level = market.close(t, now);
                        last = t;
                        close_[t * width + column] = level;
                    }
                    continue;
                }
                const Index held = active(r, last);
                if (held == npos)
                {
                    continue;
                }
                const Real before = market.close(last, held);
                const Real after = market.close(t, held);
                if (is_missing(before))
                {
                    throw Error("the contract in column " + std::to_string(held) + " becomes the active contract of '" + book.roots[r].name + "' on " +
                                format_date(market.dates[last]) + " without a settlement price that day: the index of the product cannot be chained");
                }
                if (is_missing(after))
                {
                    continue;
                }
                Real carry = 1.0;
                for (Index s = last + 1; s <= t; ++s)
                {
                    carry *= 1.0 + (market.cash_rate.empty() ? 0.0 : market.cash_rate[s]);
                }
                level *= after / before + carry - 1.0;
                last = t;
                close_[t * width + column] = level;
            }
        }

        for (const Dividend &d : market.dividends)
        {
            const auto j = std::find(equities_.begin(), equities_.end(), d.asset);
            if (j != equities_.end())
            {
                dividends_.push_back({static_cast<Index>(j - equities_.begin()), d.ex_date, d.amount});
            }
        }
        for (const Split &sp : market.splits)
        {
            const auto j = std::find(equities_.begin(), equities_.end(), sp.asset);
            if (j != equities_.end())
            {
                splits_.push_back({static_cast<Index>(j - equities_.begin()), sp.date, sp.ratio});
            }
        }
        for (const Delisting &dl : market.delistings)
        {
            const auto j = std::find(equities_.begin(), equities_.end(), dl.asset);
            if (j != equities_.end())
            {
                delistings_.push_back({static_cast<Index>(j - equities_.begin()), dl.date, dl.kind});
            }
        }
        if (!market.borrow_fee.empty())
        {
            borrow_fee_.assign(days * width, 0.0);
            for (Index t = 0; t < days; ++t)
            {
                for (Index j = 0; j < equities; ++j)
                {
                    borrow_fee_[t * width + j] = market.borrow_fee(t, equities_[j]);
                }
            }
            data_.borrow_fee = {borrow_fee_.data(), days, width};
        }
        // The curve of each product: its active contract and the next one
        // by expiry, as closed that day.
        curve_.assign(days * width, CurvePoint{});
        for (Index r = 0; r < roots; ++r)
        {
            const std::vector<Index> &chain = contracts_[r];
            for (Index t = 0; t < days; ++t)
            {
                const Index now = active(r, t);
                if (now == npos)
                {
                    continue;
                }
                CurvePoint &point = curve_[t * width + equities + r];
                point.near = market.close(t, now);
                point.near_expiry = *market.instruments[now].expiry;
                const auto it = std::find(chain.begin(), chain.end(), now);
                if (it + 1 != chain.end())
                {
                    point.next = market.close(t, *(it + 1));
                    point.next_expiry = *market.instruments[*(it + 1)].expiry;
                }
            }
        }

        data_.dates = market.dates;
        data_.assets = width;
        data_.curve = curve_;
        data_.source = source_;
        data_.source_assets = assets;
        data_.close = {close_.data(), days, width};
        data_.universe = universe_;
        data_.cash_rate = market.cash_rate;
        data_.dividends = dividends_;
        data_.splits = splits_;
        data_.delistings = delistings_;
        events_ = std::make_unique<EventIndex>(data_);
    }

    FuturesAdapter::FuturesAdapter(Strategy &inner, const RootMarket &roots)
        : inner_(inner), roots_(roots)
    {
    }

    void FuturesAdapter::decide(const MarketView &market, const BookView &book, Decision &decision)
    {
        const Index t = market.day();
        const Index equities = roots_.equities();
        const Index roots = roots_.roots();
        const Index width = equities + roots;
        const MatrixView &index = roots_.data().close;

        // The book over products: the notional of all the contracts of a
        // product, in units of its index.
        shares_.assign(width, 0.0);
        prices_.assign(width, kNaN);
        std::vector<Real> exposure(roots, 0.0);
        for (Index j = 0; j < equities; ++j)
        {
            shares_[j] = book.shares[roots_.equity(j)];
            prices_[j] = book.prices[roots_.equity(j)];
        }
        for (Index r = 0; r < roots; ++r)
        {
            for (const Index c : roots_.contracts(r))
            {
                if (book.shares[c] != 0.0)
                {
                    exposure[r] += book.exposure(c);
                }
            }
            for (Index s = t + 1; s-- > 0;)
            {
                if (!is_missing(index(s, equities + r)))
                {
                    prices_[equities + r] = index(s, equities + r);
                    break;
                }
            }
            shares_[equities + r] = exposure[r] == 0.0 ? 0.0 : exposure[r] / prices_[equities + r];
        }
        const MarketView view(roots_.data(), roots_.events(), t);
        // The orders not filled are those of contracts: no strategy over
        // products reads them yet.
        const BookView inner{book.cash, book.value, shares_, prices_, book.pending, {}, {}};
        innerDecision_.kind = DecisionKind::None;
        innerDecision_.values.assign(width, kNaN);
        inner_.decide(view, inner, innerDecision_);
        if (innerDecision_.kind == DecisionKind::Orders)
        {
            throw Error("a strategy over futures products decides in target weights, not in orders");
        }
        const bool decided = innerDecision_.kind == DecisionKind::TargetWeights;
        if (decided && innerDecision_.values.size() != width)
        {
            throw Error("the strategy must return one value per column it sees");
        }

        std::vector<Real> &out = decision.values;
        bool trades = false;
        for (Index j = 0; decided && j < equities; ++j)
        {
            if (!is_missing(innerDecision_.values[j]))
            {
                out[roots_.equity(j)] = innerDecision_.values[j];
                trades = true;
            }
        }
        for (Index r = 0; r < roots; ++r)
        {
            const Index now = roots_.active(r, t);
            const Real weight = decided ? innerDecision_.values[equities + r] : kNaN;
            Real target = weight;
            if (is_missing(weight))
            {
                // Left alone: rolled if a contract held is no longer active.
                bool stale = false;
                for (const Index c : roots_.contracts(r))
                {
                    stale |= c != now && book.shares[c] != 0.0;
                }
                if (!stale || now == npos || book.pending > 0 || !(book.value > 0.0))
                {
                    continue;
                }
                // A product whose next contract is outside the universe has
                // left it: the position is closed, long or short.
                target = market.in_universe(t, now) ? exposure[r] / book.value : 0.0;
            }
            if (now == npos)
            {
                if (target != 0.0)
                {
                    throw Error("no contract of '" + roots_.columns()[equities + r].root + "' can be held on " + format_date(market.date(t)) +
                                ": every one expires within the roll window");
                }
            }
            else
            {
                out[now] = target;
            }
            for (const Index c : roots_.contracts(r))
            {
                if (c != now && book.shares[c] != 0.0)
                {
                    out[c] = 0.0;
                }
            }
            trades = true;
        }
        if (trades)
        {
            decision.kind = DecisionKind::TargetWeights;
        }
    }

} // namespace quantBacktest
