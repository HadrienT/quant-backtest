#include "quantBacktest/engine/backtest.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        // Cash is "not negative" down to this fraction of the portfolio value:
        // the sizing is exact up to rounding.
        constexpr Real kCashTolerance = 1e-10;
        constexpr int kMaxCostIterations = 200;

        // A decision waiting for its execution day.
        struct Pending
        {
            Index decision_day;
            Index due;
            DecisionKind kind;
            std::vector<Real> values;
            // Sized at the decision close: `values` are target shares or
            // contracts, `weights` the target weights they come from.
            bool sized = false;
            std::vector<Real> weights;
        };

        // The engine drops the rest of such an order, and would take it on
        // another day: the strategy may send it again.
        bool notFilledInFull(OrderStatus status)
        {
            switch (status)
            {
                case OrderStatus::PartiallyFilled:
                case OrderStatus::RejectedNoQuote:
                case OrderStatus::RejectedNoCostEstimate:
                case OrderStatus::ReducedForMargin:
                    return true;
                default:
                    return false;
            }
        }

        // An order sized and costed, before it reaches the book.
        struct Trade
        {
            Index asset;
            Real weight;
            Real requested;
            Real quantity;
            Real cost;
            OrderStatus status;
        };

        class Engine
        {
          public:
            Engine(const MarketData &market, Strategy &strategy, const BacktestConfig &config, const RunControl &control)
                : market_(market),
                  strategy_(strategy),
                  config_(config),
                  control_(control),
                  events_(market),
                  days_(market.dates.size()),
                  assets_(market.assets),
                  atOpen_(config.timing == ExecutionTiming::NextOpen),
                  delay_(config.extra_lag_days + (config.timing == ExecutionTiming::SameClose ? 0 : 1)),
                  hasFutures_(market.has_futures()),
                  cash_(config.initial_capital),
                  shares_(market.assets, 0.0),
                  price_(market.assets, kNaN),
                  mult_(market.assets, 1.0),
                  future_(market.assets, 0),
                  expired_(market.assets, 0),
                  dropped_(market.assets, 0),
                  lastDue_(market.assets, 0)
            {
                for (Index i = 0; i < assets_; ++i)
                {
                    mult_[i] = market.multiplier(i);
                    future_[i] = market.is_future(i) ? 1 : 0;
                }
            }

            BacktestResult run()
            {
                const Index start = config_.start_index;
                const Index length = days_ - start;
                reserve(length);
                // Last known closes before the first day, in its share count.
                for (Index t = 0; t < start; ++t)
                {
                    settleExpiries(t);
                    settleDelistings(t);
                    applySplits(t);
                    markToClose(t);
                }
                const Index progressStep = std::max<Index>(1, length / 100);
                for (Index t = start; t < days_; ++t)
                {
                    control_.check_cancelled();
                    day_ = {};
                    if (t > start)
                    {
                        accrueInterest(t);
                        payBorrowFee(t);
                    }
                    settleExpiries(t);
                    settleDelistings(t);
                    applySplits(t);
                    payDividends(t);
                    if (atOpen_)
                    {
                        executeDue(t, market_.open);
                    }
                    markToClose(t);
                    if (!atOpen_)
                    {
                        executeDue(t, market_.close);
                    }
                    checkMargin(t);
                    decide(t);
                    record(t);
                    if ((t - start + 1) % progressStep == 0 || t + 1 == days_)
                    {
                        control_.report(static_cast<double>(t - start + 1) / static_cast<double>(length));
                    }
                }
                return std::move(result_);
            }

          private:
            struct DayTotals
            {
                Real pnl = 0.0;
                Real dividends = 0.0;
                Real interest = 0.0;
                Real costs = 0.0;
                Real borrow = 0.0;
                Real traded = 0.0;
                Real turnover = 0.0;
                Index stale = 0;
            };

            void reserve(Index length)
            {
                result_.assets = assets_;
                result_.multipliers = mult_;
                result_.initial_margin.reserve(length);
                result_.maintenance_margin.reserve(length);
                result_.dates.reserve(length);
                for (std::vector<Real> *series : {&result_.value, &result_.cash, &result_.position_pnl, &result_.dividends,
                                                  &result_.interest, &result_.costs, &result_.borrow_cost, &result_.traded_notional, &result_.turnover})
                {
                    series->reserve(length);
                }
                result_.stale_positions.reserve(length);
                result_.shares.reserve(length * assets_);
                result_.exposure.reserve(length * assets_);
            }

            // Interest over the period that ends on day t, on the balance
            // carried since the previous close.
            void accrueInterest(Index t)
            {
                const std::span<const Real> rates =
                    cash_ < 0.0 && !market_.debit_rate.empty() ? market_.debit_rate : market_.cash_rate;
                if (!rates.empty())
                {
                    day_.interest = cash_ * rates[t];
                    cash_ += day_.interest;
                }
            }

            // Stock borrow fee over the period that ends on day t, on the value
            // of the short positions at the previous close.
            //
            // With a fee by asset, a missing fee means the shares cannot be
            // borrowed over the period: they are recalled today and pay
            // nothing for it, the table giving no rate and the engine
            // inventing none.
            void payBorrowFee(Index t)
            {
                const bool byAsset = !market_.borrow_fee.empty();
                if (market_.borrow_rate.empty() && !byAsset)
                {
                    return;
                }
                Real borrowed = 0.0;
                Real fee = 0.0;
                for (Index i = 0; i < assets_; ++i)
                {
                    // A short future borrows nothing.
                    if (shares_[i] < 0.0 && !future_[i])
                    {
                        borrowed -= shares_[i] * price_[i];
                        if (byAsset && !is_missing(market_.borrow_fee(t, i)))
                        {
                            fee -= shares_[i] * price_[i] * market_.borrow_fee(t, i);
                        }
                    }
                }
                day_.borrow = byAsset ? fee : borrowed * market_.borrow_rate[t];
                cash_ -= day_.borrow;
            }

            bool borrowable(Index asset, Index t) const
            {
                return market_.borrow_fee.empty() || future_[asset] || !is_missing(market_.borrow_fee(t, asset));
            }

            // The shares of a short position the lender recalls today are
            // bought back at the execution price, before any order. Without a
            // price today, the position stays until there is one.
            void recall(Index t, const MatrixView &venue)
            {
                if (market_.borrow_fee.empty())
                {
                    return;
                }
                const std::span<const Real> prices = venue.row(t);
                const MarketView view(market_, events_, t);
                for (Index i = 0; i < assets_; ++i)
                {
                    if (shares_[i] >= 0.0 || borrowable(i, t) || is_missing(prices[i]))
                    {
                        continue;
                    }
                    const Real quantity = -shares_[i];
                    const Real c = costOf(view, t, i, quantity, prices[i]);
                    const Real paid = is_missing(c) ? 0.0 : c;
                    reprice(i, prices[i]);
                    shares_[i] = 0.0;
                    cash_ -= quantity * prices[i] + paid;
                    day_.costs += paid;
                    day_.traded += quantity * prices[i];
                    result_.journal.push_back({market_.dates[t], market_.dates[t], i, quantity, quantity, prices[i], paid, OrderStatus::Recalled});
                }
            }

            // An order that would borrow more shares of an asset that cannot
            // be borrowed today is cut to what borrows nothing: a sale down to
            // zero, or no order at all.
            void fitToBorrow(const MarketView &view, Index t, std::span<const Real> prices)
            {
                if (market_.borrow_fee.empty())
                {
                    return;
                }
                for (Trade &trade : trades_)
                {
                    const Index i = trade.asset;
                    const Real after = shares_[i] + trade.quantity;
                    if (borrowable(i, t) || !(after < 0.0 && after < std::min(shares_[i], 0.0)))
                    {
                        continue;
                    }
                    trade.quantity = std::min(shares_[i], 0.0) - shares_[i];
                    trade.cost = costOf(view, t, i, trade.quantity, prices[i]);
                    if (is_missing(trade.cost))
                    {
                        trade.cost = 0.0;
                    }
                    trade.status = OrderStatus::RejectedNoBorrow;
                }
            }

            void applySplits(Index t)
            {
                for (const Split &split : events_.splits_on(t))
                {
                    shares_[split.asset] *= split.ratio;
                    price_[split.asset] /= split.ratio;
                    // A target sized before the split is in the old count.
                    for (Pending &pending : pending_)
                    {
                        if (pending.sized)
                        {
                            pending.values[split.asset] *= split.ratio;
                        }
                    }
                }
            }

            // Credited on the ex-date to whoever held the shares at the
            // previous close: before any execution of the day.
            void payDividends(Index t)
            {
                for (const Dividend &dividend : events_.dividends_on(t))
                {
                    const Real amount = shares_[dividend.asset] * dividend.amount;
                    cash_ += amount;
                    day_.dividends += amount;
                }
            }

            // Moves one asset's reference price, booking the P&L of the
            // position carried across the move. For a future it is the
            // variation margin, paid into or out of cash at once.
            void reprice(Index asset, Real price)
            {
                if (shares_[asset] != 0.0)
                {
                    const Real pnl = shares_[asset] * mult_[asset] * (price - price_[asset]);
                    day_.pnl += pnl;
                    if (future_[asset])
                    {
                        cash_ += pnl;
                    }
                }
                price_[asset] = price;
            }

            // A futures position still open on its expiry is settled in cash
            // at the final settlement price, before any execution of the day.
            void settleExpiries(Index t)
            {
                if (!hasFutures_)
                {
                    return;
                }
                for (Index i = 0; i < assets_; ++i)
                {
                    if (!future_[i] || expired_[i] || *market_.instruments[i].expiry > market_.dates[t])
                    {
                        continue;
                    }
                    expired_[i] = 1;
                    if (shares_[i] == 0.0)
                    {
                        continue;
                    }
                    const Real final = market_.instruments[i].final_settlement;
                    if (is_missing(final))
                    {
                        throw Error("asset " + std::to_string(i) + " is held at its expiry on " + format_date(market_.dates[t]) +
                                    " and its final settlement price is unknown: give it, or roll the position before");
                    }
                    const Real held = shares_[i];
                    reprice(i, final);
                    shares_[i] = 0.0;
                    result_.journal.push_back({market_.dates[t], market_.dates[t], i, -held, -held, final, 0.0, OrderStatus::Expired});
                }
            }

            // A position still held on its asset's delisting day is closed in
            // cash at the last close times one plus the delisting return,
            // before any execution of the day (B17). Its quotes end the day
            // before, so no order on it can fill afterwards.
            void settleDelistings(Index t)
            {
                for (const Delisting &d : events_.delistings_on(t))
                {
                    const Index i = d.asset;
                    if (shares_[i] == 0.0)
                    {
                        continue;
                    }
                    if (is_missing(price_[i]))
                    {
                        throw Error("asset " + std::to_string(i) + " is held on its delisting day " + format_date(market_.dates[t]) +
                                    " and was never quoted");
                    }
                    const Real held = shares_[i];
                    const Real paid = price_[i] * (1.0 + delisting_return(d.kind));
                    reprice(i, paid);
                    cash_ += held * paid;
                    shares_[i] = 0.0;
                    result_.journal.push_back({market_.dates[t], market_.dates[t], i, -held, -held, paid, 0.0, OrderStatus::Delisted});
                }
            }

            bool tradable(Index asset, Index t) const
            {
                return !future_[asset] || (!expired_[asset] && *market_.instruments[asset].expiry > market_.dates[t]);
            }

            // Margin of `contracts` of a future at `price` on day t, in
            // currency: from its declared rate, or from the margin table.
            Real margin(Index asset, Real contracts, Real price, Index t, bool maintenance) const
            {
                if (contracts == 0.0)
                {
                    return 0.0;
                }
                const InstrumentSpec &spec = market_.instruments[asset];
                const Real rate = maintenance ? spec.maintenance_margin : spec.initial_margin;
                if (!is_missing(rate))
                {
                    return std::abs(contracts) * mult_[asset] * price * rate;
                }
                const Real perContract = (maintenance ? market_.maintenance_margin : market_.initial_margin)(t, asset);
                if (is_missing(perContract))
                {
                    throw Error(std::string("the ") + (maintenance ? "maintenance" : "initial") + " margin of asset " + std::to_string(asset) +
                                " is missing on " + format_date(market_.dates[t]) + " while a position is open: it is never filled in");
                }
                return std::abs(contracts) * perContract;
            }

            Real requirement(Index t, bool maintenance) const
            {
                Real total = 0.0;
                for (Index i = 0; i < assets_; ++i)
                {
                    if (future_[i])
                    {
                        total += margin(i, shares_[i], price_[i], t, maintenance);
                    }
                }
                return total;
            }

            // After the close: below the maintenance margin, the futures are
            // reduced at the next execution, as a broker does.
            void checkMargin(Index t)
            {
                if (!hasFutures_ || liquidation_ != npos)
                {
                    return;
                }
                const Real maintenance = requirement(t, true);
                if (maintenance > 0.0 && valueAt(price_) < maintenance)
                {
                    result_.margin_calls.push_back(market_.dates[t]);
                    if (t + 1 < days_)
                    {
                        liquidation_ = t + 1;
                        callDay_ = t;
                    }
                }
            }

            // Reduces every future that can trade today by the same fraction,
            // in whole contracts rounded up, until the initial margin is no
            // more than the value left after the costs of the reduction.
            void liquidate(Index t, const MatrixView &venue)
            {
                const std::span<const Real> prices = venue.row(t);
                const MarketView view(market_, events_, t);
                const auto at = [&](Index i)
                { return is_missing(prices[i]) ? price_[i] : prices[i]; };
                const Real value = valueAt(prices);
                Real movable = 0.0;
                Real fixed = 0.0;
                for (Index i = 0; i < assets_; ++i)
                {
                    if (future_[i] && shares_[i] != 0.0)
                    {
                        (tradable(i, t) && !is_missing(prices[i]) ? movable : fixed) += margin(i, shares_[i], at(i), t, false);
                    }
                }
                if (movable <= 0.0 || movable + fixed <= value)
                {
                    return;
                }
                std::vector<Real> cut(assets_, 0.0);
                Real cost = 0.0;
                for (int pass = 0; pass < 3; ++pass)
                {
                    const Real fraction = std::clamp(1.0 - (value - cost - fixed) / movable, 0.0, 1.0);
                    cost = 0.0;
                    for (Index i = 0; i < assets_; ++i)
                    {
                        if (future_[i] && shares_[i] != 0.0 && tradable(i, t) && !is_missing(prices[i]))
                        {
                            const Real size = std::abs(shares_[i]);
                            const Real reduce = config_.whole_contracts ? std::min(size, std::ceil(fraction * size - 1e-9)) : fraction * size;
                            cut[i] = -std::copysign(reduce, shares_[i]);
                            const Real c = costOf(view, t, i, cut[i], prices[i]);
                            cost += is_missing(c) ? 0.0 : c;
                        }
                    }
                }
                for (Index i = 0; i < assets_; ++i)
                {
                    if (cut[i] == 0.0)
                    {
                        continue;
                    }
                    const Real c = costOf(view, t, i, cut[i], prices[i]);
                    const Real paid = is_missing(c) ? 0.0 : c;
                    reprice(i, prices[i]);
                    shares_[i] += cut[i];
                    cash_ -= paid;
                    day_.costs += paid;
                    day_.traded += std::abs(cut[i]) * prices[i] * mult_[i];
                    result_.journal.push_back({market_.dates[callDay_], market_.dates[t], i, cut[i], cut[i], prices[i], paid, OrderStatus::Liquidated});
                }
            }

            // A missing close leaves the last known one: never interpolated.
            void markToClose(Index t)
            {
                const std::span<const Real> close = market_.close.row(t);
                for (Index i = 0; i < assets_; ++i)
                {
                    if (!is_missing(close[i]))
                    {
                        reprice(i, close[i]);
                    }
                    else if (shares_[i] != 0.0)
                    {
                        ++day_.stale;
                    }
                }
            }

            // A future adds only the variation margin not yet paid between its
            // last mark and these prices.
            Real valueAt(std::span<const Real> prices) const
            {
                Real value = cash_;
                for (Index i = 0; i < assets_; ++i)
                {
                    if (shares_[i] != 0.0)
                    {
                        const Real price = is_missing(prices[i]) ? price_[i] : prices[i];
                        value += future_[i] ? shares_[i] * mult_[i] * (price - price_[i]) : shares_[i] * price;
                    }
                }
                return value;
            }

            Real costOf(const MarketView &view, Index t, Index asset, Real quantity, Real price) const
            {
                if (config_.costs == nullptr || quantity == 0.0)
                {
                    return 0.0;
                }
                const Real cost = config_.costs->cost(view, Fill{t, asset, quantity, price, mult_[asset]});
                if (cost < 0.0 || std::isinf(cost))
                {
                    throw Error("the cost model returned a negative or infinite cost");
                }
                return cost;
            }

            void decide(Index t)
            {
                const MarketView view(market_, events_, t);
                unfilled_.clear();
                for (Index i = 0; i < assets_; ++i)
                {
                    if (dropped_[i] != 0 && lastDue_[i] <= t)
                    {
                        unfilled_.push_back(i);
                    }
                }
                const BookView book{cash_, valueAt(price_), shares_, price_, pending_.size(),
                                    hasFutures_ ? std::span<const Real>(mult_) : std::span<const Real>(), unfilled_};
                decision_.kind = DecisionKind::None;
                decision_.values.assign(assets_, kNaN);
                strategy_.decide(view, book, decision_);
                if (decision_.kind == DecisionKind::None)
                {
                    return;
                }
                validate(view, t);
                Pending pending{t, t + delay_, decision_.kind, decision_.values, false, {}};
                for (Index i = 0; i < assets_; ++i)
                {
                    if (isOrder(decision_.kind, decision_.values[i]))
                    {
                        // Also when it is due after the last day of the data:
                        // a longer run would hold it, and the decision of a
                        // day does not depend on where the data end.
                        lastDue_[i] = pending.due;
                    }
                }
                if (config_.sizing == Sizing::AtDecisionClose && decision_.kind == DecisionKind::TargetWeights)
                {
                    pending.weights = decision_.values;
                    pending.values = targetsAtClose(view, t, book.value);
                    pending.sized = true;
                    if (t + 1 == days_)
                    {
                        result_.decision_targets = pending.values;
                    }
                }
                if (delay_ == 0)
                {
                    execute(pending, t, market_.close);
                }
                else
                {
                    // Even when it is due after the last day of the data: it
                    // is never executed, and the strategy waits for it as in
                    // a longer run. A decision taken on the data up to a day
                    // is then the one of the backtest on that day.
                    pending_.push_back(std::move(pending));
                }
            }

            // Target weights turned into shares or contracts at the close of
            // the decision day (issue #45): with the value at that close net
            // of the costs of reaching them, a fixed point as at execution,
            // costed on that day's data. A cost the model cannot estimate
            // counts as zero here; the execution prices it, or rejects it.
            std::vector<Real> targetsAtClose(const MarketView &view, Index t, Real value) const
            {
                const std::vector<Real> &weights = decision_.values;
                std::vector<Real> target(assets_, kNaN);
                Real totalCost = 0.0;
                for (int iteration = 0;; ++iteration)
                {
                    Real newCost = 0.0;
                    for (Index i = 0; i < assets_; ++i)
                    {
                        const Real w = weights[i];
                        if (is_missing(w) || (w != 0.0 && is_missing(price_[i])))
                        {
                            continue;
                        }
                        target[i] = w == 0.0 ? 0.0 : w * (value - totalCost) / (price_[i] * mult_[i]);
                        const Real cost = w == 0.0 && shares_[i] == 0.0 ? 0.0 : costOf(view, t, i, target[i] - shares_[i], price_[i]);
                        newCost += is_missing(cost) ? 0.0 : cost;
                    }
                    const bool converged = std::abs(newCost - totalCost) <= 1e-15 * std::abs(value);
                    totalCost = newCost;
                    if (converged)
                    {
                        break;
                    }
                    if (iteration >= kMaxCostIterations)
                    {
                        throw Error("the transaction costs are too large for the target weights to be reached on " + format_date(market_.dates[t]));
                    }
                }
                for (Index i = 0; i < assets_; ++i)
                {
                    if (!is_missing(target[i]) && (future_[i] ? config_.whole_contracts : config_.whole_shares))
                    {
                        target[i] = std::trunc(target[i]);
                    }
                }
                return target;
            }

            static bool isOrder(DecisionKind kind, Real x) { return !is_missing(x) && !(kind == DecisionKind::Orders && x == 0.0); }

            void validate(const MarketView &view, Index t) const
            {
                if (decision_.values.size() != assets_)
                {
                    throw Error("the strategy must return one value per asset");
                }
                const bool weights = decision_.kind == DecisionKind::TargetWeights;
                for (Index i = 0; i < assets_; ++i)
                {
                    const Real x = decision_.values[i];
                    if (is_missing(x))
                    {
                        continue;
                    }
                    const std::string where = " for asset " + std::to_string(i) + " on " + format_date(market_.dates[t]);
                    if (std::isinf(x))
                    {
                        throw Error("the strategy returned an infinite value" + where);
                    }
                    if (weights && x < 0.0 && !config_.allow_short && !future_[i])
                    {
                        throw Error("short positions are not allowed in this run: negative target weight" + where);
                    }
                    if (x > 0.0 && !view.in_universe(t, i))
                    {
                        throw Error("the strategy buys an asset that is outside the universe" + where);
                    }
                }
            }

            void executeDue(Index t, const MatrixView &venue)
            {
                recall(t, venue);
                if (liquidation_ == t)
                {
                    liquidation_ = npos;
                    liquidate(t, venue);
                }
                while (!pending_.empty() && pending_.front().due == t)
                {
                    execute(pending_.front(), t, venue);
                    pending_.pop_front();
                }
            }

            // Every order of the strategy that asks for a trade goes through
            // here, once.
            void journal(const Pending &order, Index t, const Trade &trade, Real price)
            {
                dropped_[trade.asset] = notFilledInFull(trade.status) ? 1 : 0;
                result_.journal.push_back({market_.dates[order.decision_day], market_.dates[t], trade.asset,
                                           trade.requested, trade.quantity, price, trade.cost, trade.status});
            }

            void execute(const Pending &order, Index t, const MatrixView &venue)
            {
                const std::span<const Real> prices = venue.row(t);
                const MarketView view(market_, events_, t);
                const Real value = valueAt(prices);
                trades_.clear();
                for (Index i = 0; i < assets_; ++i)
                {
                    // A new order replaces what was left of the last one. It
                    // is not filled in full only if the journal says so: a
                    // target already held asks for nothing.
                    if (isOrder(order.kind, order.sized ? order.weights[i] : order.values[i]))
                    {
                        dropped_[i] = 0;
                    }
                }

                // Orders on assets without a price today are rejected: the day
                // is not tradable for them.
                for (Index i = 0; i < assets_; ++i)
                {
                    const Real x = order.values[i];
                    if (is_missing(x) || (order.kind == DecisionKind::Orders && x == 0.0))
                    {
                        // A weight that could not be sized at the decision
                        // close: the asset had never been quoted.
                        if (order.sized && !is_missing(order.weights[i]))
                        {
                            journal(order, t, {i, order.weights[i], kNaN, 0.0, 0.0, OrderStatus::RejectedNoQuote}, kNaN);
                        }
                        continue;
                    }
                    const bool open = tradable(i, t);
                    if (open && !is_missing(prices[i]))
                    {
                        trades_.push_back({i, x, x, x, 0.0, OrderStatus::Filled});
                        continue;
                    }
                    Real requested = x;
                    if (order.sized)
                    {
                        requested = x - shares_[i];
                    }
                    else if (order.kind == DecisionKind::TargetWeights)
                    {
                        requested = x == 0.0 ? -shares_[i] : x * value / (price_[i] * mult_[i]) - shares_[i];
                    }
                    if (requested != 0.0)
                    {
                        journal(order, t, {i, x, requested, 0.0, 0.0, open ? OrderStatus::RejectedNoQuote : OrderStatus::RejectedExpired}, kNaN);
                    }
                }

                if (order.sized)
                {
                    costTargets(order, view, t, prices);
                }
                else if (order.kind == DecisionKind::TargetWeights)
                {
                    sizeTargetWeights(order, view, t, prices, value);
                }
                else
                {
                    costOrders(order, view, t, prices);
                }
                if (config_.whole_shares)
                {
                    // Towards zero: an order never grows by being rounded. A
                    // target of zero already sells exactly what is held.
                    for (Trade &trade : trades_)
                    {
                        const bool closes = trade.weight == 0.0 && order.kind == DecisionKind::TargetWeights;
                        if (!closes)
                        {
                            trade.quantity = std::trunc(trade.quantity);
                            trade.cost = costOf(view, t, trade.asset, trade.quantity, prices[trade.asset]);
                        }
                    }
                }
                if (hasFutures_ && config_.whole_contracts)
                {
                    // To the nearest whole position; a close stays exact.
                    for (Trade &trade : trades_)
                    {
                        const bool closes = trade.weight == 0.0 && order.kind == DecisionKind::TargetWeights;
                        if (future_[trade.asset] && !closes)
                        {
                            trade.quantity = std::round(shares_[trade.asset] + trade.quantity) - shares_[trade.asset];
                            trade.cost = costOf(view, t, trade.asset, trade.quantity, prices[trade.asset]);
                        }
                    }
                }
                fitToBorrow(view, t, prices);
                if (hasFutures_)
                {
                    fitToMargin(view, t, prices, value);
                }
                else if (!config_.allow_borrowing)
                {
                    fitToCash(view, t, prices, value);
                }

                for (const Trade &trade : trades_)
                {
                    const Index i = trade.asset;
                    const Real price = prices[i];
                    if (trade.quantity != 0.0)
                    {
                        const bool closes = trade.weight == 0.0 && order.kind == DecisionKind::TargetWeights;
                        Real after = closes ? 0.0 : shares_[i] + trade.quantity;
                        if (!config_.allow_short && after < 0.0 && !future_[i])
                        {
                            if (after < -1e-12 * std::max(1.0, std::abs(shares_[i])))
                            {
                                throw Error("short positions are not allowed in this run: the order sells more than is held, for asset " +
                                            std::to_string(i) + " on " + format_date(market_.dates[t]));
                            }
                            after = 0.0;
                        }
                        reprice(i, price);
                        shares_[i] = after;
                        // A future exchanges no cash but its cost.
                        cash_ -= (future_[i] ? 0.0 : trade.quantity * price) + trade.cost;
                        day_.costs += trade.cost;
                        day_.traded += std::abs(trade.quantity) * price * mult_[i];
                    }
                    if (trade.requested != 0.0)
                    {
                        journal(order, t, trade, price);
                    }
                }
                if (value != 0.0)
                {
                    day_.turnover = 0.5 * day_.traded / std::abs(value);
                }
            }

            // Target weights are fractions of the value left after the costs
            // of reaching them: the cost depends on the trades and the trades
            // on the cost, a fixed point that a few iterations reach.
            void sizeTargetWeights(const Pending &order, const MarketView &view, Index t, std::span<const Real> prices, Real value)
            {
                Real totalCost = 0.0;
                for (int iteration = 0;; ++iteration)
                {
                    Real newCost = 0.0;
                    bool dropped = false;
                    for (Trade &trade : trades_)
                    {
                        const Index i = trade.asset;
                        trade.quantity = trade.weight == 0.0 ? -shares_[i] : trade.weight * (value - totalCost) / (prices[i] * mult_[i]) - shares_[i];
                        trade.requested = trade.quantity;
                        trade.cost = costOf(view, t, i, trade.quantity, prices[i]);
                        if (is_missing(trade.cost))
                        {
                            journal(order, t, {i, trade.weight, trade.requested, 0.0, 0.0, OrderStatus::RejectedNoCostEstimate}, prices[i]);
                            trade.status = OrderStatus::RejectedNoCostEstimate;
                            dropped = true;
                        }
                        else
                        {
                            newCost += trade.cost;
                        }
                    }
                    if (dropped)
                    {
                        std::erase_if(trades_, [](const Trade &trade)
                                      { return trade.status == OrderStatus::RejectedNoCostEstimate; });
                        totalCost = 0.0;
                        iteration = 0;
                        continue;
                    }
                    const bool converged = std::abs(newCost - totalCost) <= 1e-15 * std::abs(value);
                    totalCost = newCost;
                    if (converged)
                    {
                        return;
                    }
                    if (iteration >= kMaxCostIterations)
                    {
                        throw Error("the transaction costs are too large for the target weights to be reached on " + format_date(market_.dates[t]));
                    }
                }
            }

            // Sized at the decision close: the order is the target minus what
            // is held now. `weight` holds the target, zero closes exactly.
            void costTargets(const Pending &order, const MarketView &view, Index t, std::span<const Real> prices)
            {
                for (Trade &trade : trades_)
                {
                    trade.quantity = trade.weight - shares_[trade.asset];
                    trade.requested = trade.quantity;
                }
                costOrders(order, view, t, prices);
            }

            void costOrders(const Pending &order, const MarketView &view, Index t, std::span<const Real> prices)
            {
                for (Trade &trade : trades_)
                {
                    trade.cost = costOf(view, t, trade.asset, trade.quantity, prices[trade.asset]);
                    if (is_missing(trade.cost))
                    {
                        journal(order, t, {trade.asset, trade.weight, trade.requested, 0.0, 0.0, OrderStatus::RejectedNoCostEstimate}, prices[trade.asset]);
                        trade.status = OrderStatus::RejectedNoCostEstimate;
                    }
                }
                std::erase_if(trades_, [](const Trade &trade)
                              { return trade.status == OrderStatus::RejectedNoCostEstimate; });
            }

            // Without borrowing, the purchases are scaled down together until
            // cash stays at zero. It only happens when a sale was rejected or
            // when the strategy asks for more than the book holds.
            void fitToCash(const MarketView &view, Index t, std::span<const Real> prices, Real value)
            {
                const auto cashAfter = [&](Real scale)
                {
                    Real cash = cash_;
                    for (const Trade &trade : trades_)
                    {
                        const Real price = prices[trade.asset];
                        if (trade.quantity > 0.0)
                        {
                            const Real quantity = scale * trade.quantity;
                            cash -= quantity * price + costOf(view, t, trade.asset, quantity, price);
                        }
                        else
                        {
                            cash -= trade.quantity * price + trade.cost;
                        }
                    }
                    return cash;
                };
                if (cashAfter(1.0) >= -kCashTolerance * std::abs(value))
                {
                    return;
                }
                Real low = 0.0;
                Real high = 1.0;
                for (int iteration = 0; iteration < 60; ++iteration)
                {
                    const Real middle = 0.5 * (low + high);
                    (cashAfter(middle) >= 0.0 ? low : high) = middle;
                }
                for (Trade &trade : trades_)
                {
                    if (trade.quantity > 0.0)
                    {
                        trade.quantity = config_.whole_shares ? std::floor(trade.quantity * low) : trade.quantity * low;
                        trade.cost = costOf(view, t, trade.asset, trade.quantity, prices[trade.asset]);
                        trade.status = OrderStatus::PartiallyFilled;
                    }
                }
            }

            // With futures: the trades that add exposure (purchases of
            // equities, futures positions that grow) are scaled down together
            // until the cash left after them covers the initial margin; with
            // borrowing, until the value covers it.
            void fitToMargin(const MarketView &view, Index t, std::span<const Real> prices, Real value)
            {
                const auto grows = [&](const Trade &trade)
                {
                    const Index i = trade.asset;
                    return future_[i] ? std::abs(shares_[i] + trade.quantity) > std::abs(shares_[i]) : trade.quantity > 0.0;
                };
                std::vector<std::uint8_t> traded(assets_, 0);
                for (const Trade &trade : trades_)
                {
                    traded[trade.asset] = 1;
                }
                const auto at = [&](Index i)
                { return is_missing(prices[i]) ? price_[i] : prices[i]; };
                const auto slack = [&](Real scale)
                {
                    // Cash once the variation margin up to these prices is paid.
                    Real cash = cash_;
                    Real equities = 0.0;
                    Real initial = 0.0;
                    for (Index i = 0; i < assets_; ++i)
                    {
                        if (future_[i])
                        {
                            cash += shares_[i] * mult_[i] * (at(i) - price_[i]);
                            if (!traded[i])
                            {
                                initial += margin(i, shares_[i], at(i), t, false);
                            }
                        }
                        else if (!traded[i])
                        {
                            equities += shares_[i] * at(i);
                        }
                    }
                    for (const Trade &trade : trades_)
                    {
                        const Index i = trade.asset;
                        const bool scaled = grows(trade);
                        const Real quantity = scaled ? scale * trade.quantity : trade.quantity;
                        const Real cost = scaled ? costOf(view, t, i, quantity, prices[i]) : trade.cost;
                        if (future_[i])
                        {
                            cash -= cost;
                            initial += margin(i, shares_[i] + quantity, prices[i], t, false);
                        }
                        else
                        {
                            cash -= quantity * prices[i] + cost;
                            equities += (shares_[i] + quantity) * prices[i];
                        }
                    }
                    return config_.allow_borrowing ? cash + equities - initial : cash - initial;
                };
                if (slack(1.0) >= -kCashTolerance * std::abs(value))
                {
                    return;
                }
                Real low = 0.0;
                Real high = 1.0;
                for (int iteration = 0; iteration < 60; ++iteration)
                {
                    const Real middle = 0.5 * (low + high);
                    (slack(middle) >= 0.0 ? low : high) = middle;
                }
                for (Trade &trade : trades_)
                {
                    if (!grows(trade))
                    {
                        continue;
                    }
                    const Index i = trade.asset;
                    Real quantity = trade.quantity * low;
                    if (future_[i] && config_.whole_contracts)
                    {
                        quantity = std::trunc(quantity);
                    }
                    else if (!future_[i] && config_.whole_shares)
                    {
                        quantity = std::floor(quantity);
                    }
                    trade.quantity = quantity;
                    trade.cost = costOf(view, t, i, quantity, prices[i]);
                    trade.status = OrderStatus::ReducedForMargin;
                }
            }

            void record(Index t)
            {
                result_.initial_margin.push_back(hasFutures_ ? requirement(t, false) : 0.0);
                result_.maintenance_margin.push_back(hasFutures_ ? requirement(t, true) : 0.0);
                result_.dates.push_back(market_.dates[t]);
                result_.value.push_back(valueAt(price_));
                result_.cash.push_back(cash_);
                result_.position_pnl.push_back(day_.pnl);
                result_.dividends.push_back(day_.dividends);
                result_.interest.push_back(day_.interest);
                result_.costs.push_back(day_.costs);
                result_.borrow_cost.push_back(day_.borrow);
                result_.traded_notional.push_back(day_.traded);
                result_.turnover.push_back(day_.turnover);
                result_.stale_positions.push_back(day_.stale);
                result_.shares.insert(result_.shares.end(), shares_.begin(), shares_.end());
                for (Index i = 0; i < assets_; ++i)
                {
                    result_.exposure.push_back(shares_[i] == 0.0 ? 0.0 : shares_[i] * price_[i] * mult_[i]);
                }
            }

            const MarketData &market_;
            Strategy &strategy_;
            const BacktestConfig &config_;
            const RunControl &control_;
            EventIndex events_;
            Index days_;
            Index assets_;
            bool atOpen_;
            Index delay_;

            bool hasFutures_;
            Real cash_;
            std::vector<Real> shares_;
            // Last known price per asset, in the current share count; for a
            // future, its last mark.
            std::vector<Real> price_;
            std::vector<Real> mult_;
            std::vector<std::uint8_t> future_;
            std::vector<std::uint8_t> expired_;
            // Per asset: its last order was not filled in full, and the day
            // the last one sent executes.
            std::vector<std::uint8_t> dropped_;
            std::vector<Index> lastDue_;
            std::vector<Index> unfilled_;
            Index liquidation_ = npos;
            Index callDay_ = 0;
            DayTotals day_;
            Decision decision_;
            std::deque<Pending> pending_;
            std::vector<Trade> trades_;
            BacktestResult result_;
        };

        Conventions describe(const MarketData &market, const BacktestConfig &config)
        {
            Conventions c;
            const std::string lag = config.extra_lag_days == 0 ? "" : ", plus " + std::to_string(config.extra_lag_days) + " day(s) of extra delay";
            switch (config.timing)
            {
                case ExecutionTiming::NextOpen:
                    c.execution = "decision after the close of day t with data up to t, execution at the open of t+1" + lag;
                    break;
                case ExecutionTiming::NextClose:
                    c.execution = "decision after the close of day t with data up to t, execution at the close of t+1" + lag;
                    break;
                case ExecutionTiming::SameClose:
                    c.execution = "decision at the close of day t with data up to t, execution at that same close by an on-close order" + lag;
                    break;
            }
            c.execution += "; an order without a price on its execution day is rejected, not carried over";
            c.valuation = "value = cash + shares x last known raw close; a missing close is never interpolated, the position keeps its last price";
            c.costs = config.costs == nullptr ? "no transaction cost" : config.costs->describe() + "; paid in cash, target weights are fractions of the value net of costs";
            c.cash = market.cash_rate.empty()
                         ? "cash earns no interest (no rate series was given)"
                         : "cash earns the simple rate given for each period, applied to the balance of the previous close";
            c.cash += config.allow_borrowing ? "; a negative balance pays the debit rate" : "; no borrowing: purchases are scaled down to the cash available";
            if (config.allow_short)
            {
                c.cash += market.borrow_fee.empty()
                              ? "; short positions pay the borrow rate given for each period, one for every asset, on the value of the shares borrowed at "
                                "the previous close, and the dividends detached"
                              : "; short positions pay the borrow fee of each asset for each period on the value of the shares borrowed at the previous "
                                "close, and the dividends detached; an asset without a fee that day cannot be borrowed: a short sale is cut to what "
                                "borrows nothing (rejected_no_borrow) and a short held is bought back before any order of the day (recalled), paying "
                                "no fee for that period";
            }
            if (config.sizing == Sizing::AtDecisionClose)
            {
                c.execution += "; target weights are sized at the close of the decision day: target = weight x (value at that close - estimated "
                               "costs) / (that close x multiplier), and the order executed is the target minus the position then held";
                c.execution += config.whole_shares ? ", targets rounded towards zero to whole shares" : "";
            }
            else if (config.whole_shares)
            {
                c.execution += "; orders are rounded towards zero to whole shares";
            }
            c.corporate_actions = "splits multiply the shares and dividends are credited in cash, both on their effective date and before any execution of that day";
            c.corporate_actions += market.delistings.empty()
                                       ? "; no delisting given: a position in an asset that stops quoting keeps its last price"
                                       : "; a position held on its delisting day is closed in cash before any execution, at the last close times one plus "
                                         "the delisting return: -30% for a delisting for performance (Shumway 1997), zero for a merger or any other end";
            c.turnover = "half the amount traded over the portfolio value at execution; cash is not counted as an asset";
            if (market.has_futures())
            {
                c.turnover += "; for a future, the amount is contracts x multiplier x price";
                c.futures = "futures are marked to their daily settlement price (the 'close' column); the variation margin is paid in cash each day and "
                            "a futures position counts nothing else in the value; the cash posted as margin earns the cash rate; target weights of a "
                            "future are notionals over the value; positions are opened only if the cash left covers the initial margin";
                c.futures += !config.whole_contracts                    ? ", in fractions of a contract"
                             : config.sizing == Sizing::AtDecisionClose ? ", in whole contracts, the target rounded towards zero at the decision close"
                                                                        : ", in whole contracts rounded to the nearest";
                c.futures += "; an order reduced so that the cash covers the initial margin is journalled as reduced_for_margin";
                c.futures += "; below the maintenance margin at a close, every future that can trade is reduced at the next execution, by the same "
                             "fraction, back to the initial margin; a position open on its expiry is settled at the final settlement price";
            }
            return c;
        }

    } // namespace

    BacktestResult run_backtest(const MarketData &market, Strategy &strategy, const BacktestConfig &config, const RunControl &control)
    {
        QualityReport quality = config.data_already_checked ? check_market_structure(market) : check_market_data(market, config.quality);
        if (!quality.usable())
        {
            throw Error("the data cannot be used:\n" + quality.error_summary());
        }
        if (!(std::isfinite(config.initial_capital) && config.initial_capital > 0.0))
        {
            throw Error("the initial capital must be a positive number");
        }
        if (config.start_index >= market.dates.size())
        {
            throw Error("the first day of the book is after the last date");
        }
        if (config.timing == ExecutionTiming::NextOpen && market.open.empty())
        {
            throw Error("executing at the open needs the 'open' table");
        }
        if (config.timing == ExecutionTiming::SameClose && config.costs == nullptr)
        {
            throw Error("executing at the close the signal was computed on needs an explicit cost model");
        }
        if (config.allow_short && market.borrow_rate.empty() && market.borrow_fee.empty())
        {
            throw Error("selling short needs the borrow fee: the 'borrow_rate' series (one rate for every asset, zero if the shares are free to "
                        "borrow) or the 'borrow_fee' table (one per asset, NaN where the shares cannot be borrowed)");
        }
        if (config.costs != nullptr)
        {
            config.costs->validate(market);
        }
        validate_instruments(market);

        Engine engine(market, strategy, config, control);
        BacktestResult result = engine.run();
        result.quality = std::move(quality);
        result.conventions = describe(market, config);
        return result;
    }

} // namespace quantBacktest
