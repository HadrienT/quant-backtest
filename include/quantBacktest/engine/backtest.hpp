#ifndef QUANTBACKTEST_ENGINE_BACKTEST_HPP
#define QUANTBACKTEST_ENGINE_BACKTEST_HPP

#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/data/market_data.hpp"
#include "quantBacktest/engine/strategy.hpp"
#include "quantBacktest/quality/quality_report.hpp"

#include <string>
#include <vector>

namespace quantBacktest
{

    /// When a decision taken after the close of day t is executed (companion,
    /// section 4.2). The convention is declared in the result.
    enum class ExecutionTiming
    {
        /// At the open of t+1. Needs the 'open' table.
        NextOpen,
        /// At the close of t+1: a full day late, the prudent choice.
        NextClose,
        /// At the close of t itself, by an on-close order. The signal has
        /// then seen the price it trades at: accepted only with a cost model.
        SameClose,
    };

    /// Which close turns a target weight into a number of shares or
    /// contracts (issue #45).
    enum class Sizing
    {
        /// At execution: weight x the value at the execution price, net of
        /// the costs of the execution, over the execution price.
        AtExecution,
        /// At the close of the decision day, the last one the strategy saw:
        /// target = weight x (value at that close - estimated costs) / (that
        /// close x multiplier), rounded towards zero to whole shares or
        /// contracts when they are whole. The order executed is the target
        /// minus the position then held. What a live desk can do: it knows
        /// the target before it trades.
        AtDecisionClose,
    };

    struct BacktestConfig
    {
        /// Cash on the first day.
        Real initial_capital = 0.0;
        ExecutionTiming timing = ExecutionTiming::NextClose;
        /// Days added to the timing above. Rerunning with one more day is the
        /// classic check that a strategy does not depend on its execution
        /// instant.
        Index extra_lag_days = 0;
        /// Index of the first day of the book. Earlier rows are history, for
        /// the strategy and for the cost estimates.
        Index start_index = 0;
        /// If false, purchases are scaled down so that cash never goes
        /// negative. If true, a negative balance pays the debit rate.
        bool allow_borrowing = false;
        /// If true, a position can be negative: the proceeds of the sale go to
        /// cash, the dividends detached are paid, and the value of the shares
        /// borrowed pays `borrow_rate`, which the data must then hold.
        bool allow_short = false;
        /// If true, every order is rounded towards zero to a whole number of
        /// shares; what it does not spend stays in cash. A split can still
        /// leave a fraction of a share.
        bool whole_shares = false;
        /// Futures trade in whole contracts: each order is rounded to the
        /// nearest whole position (a target of 0.6 contract holds one), or
        /// towards zero when sized at the decision close. Off only for
        /// property tests that need fractional contracts.
        bool whole_contracts = true;
        Sizing sizing = Sizing::AtExecution;
        /// Not owned; null means no transaction cost.
        const CostModel *costs = nullptr;
        QualityThresholds quality;
        /// Set it when the same data went through `check_market_data` once
        /// and the run is repeated (a parameter grid, a validation scheme):
        /// only shapes, dates, rates and events are verified again, and the
        /// report of the result holds those controls only.
        bool data_already_checked = false;
    };

    enum class OrderStatus
    {
        Filled,
        /// Purchase scaled down for lack of cash.
        PartiallyFilled,
        /// No price on the execution day: the day is not tradable for this
        /// asset. The order is dropped, not carried over.
        RejectedNoQuote,
        /// The cost model could not estimate the cost of the fill.
        RejectedNoCostEstimate,
        /// The futures contract has reached its expiry: it cannot be traded.
        RejectedExpired,
        /// A futures position still open on its expiry, settled in cash at
        /// the final settlement price. Not an order of the strategy.
        Expired,
        /// Forced reduction after a margin call. Not an order of the
        /// strategy.
        Liquidated,
        /// Order that adds exposure, scaled down so that the cash left covers
        /// the initial margin of the futures (a run that holds futures).
        ReducedForMargin,
        /// An order that would borrow shares of an asset whose borrow fee
        /// is missing that day (not borrowable): the part that borrows is
        /// rejected, the rest (a sale down to zero) executes.
        RejectedNoBorrow,
        /// A short position in an asset whose borrow fee is missing that day:
        /// the lender recalls the shares, bought back at the execution price
        /// before any order of the day. Not an order of the strategy.
        Recalled,
        /// A position in an asset on its delisting day (B17), closed in cash
        /// at the last close times one plus the delisting return of the
        /// declared rule, before any execution. Not an order of the strategy.
        Delisted,
    };

    /// One line of the order journal (companion, section 4.3).
    struct OrderRecord
    {
        Date decision_date = 0;
        Date execution_date = 0;
        Index asset = 0;
        /// Shares or contracts asked for, positive to buy; NaN if it could
        /// not be sized.
        Real requested = 0.0;
        /// Shares executed; zero if rejected.
        Real quantity = 0.0;
        /// Execution price; NaN if rejected for lack of a quote.
        Real price = 0.0;
        /// Transaction cost paid in cash.
        Real cost = 0.0;
        OrderStatus status = OrderStatus::Filled;
    };

    /// What each figure means. In English, ready to be shown.
    struct Conventions
    {
        std::string execution;
        std::string valuation;
        std::string costs;
        std::string cash;
        std::string corporate_actions;
        std::string turnover;
        /// Empty when the data hold no future.
        std::string futures;
    };

    /// Every series has one value per day, from `start_index` to the end.
    /// Each day:
    ///
    ///     value = cash + sum over equities of shares x last known close
    ///     value - previous value = position_pnl + dividends + interest - costs - borrow_cost
    ///
    /// On the first day the previous value is the initial capital. A futures
    /// position counts nothing in the value: its daily change of quantity x
    /// multiplier x settlement, the variation margin, is in `position_pnl`
    /// and has already been paid into cash.
    struct BacktestResult
    {
        std::vector<Date> dates;
        std::vector<Real> value;
        std::vector<Real> cash;
        std::vector<Real> position_pnl;
        std::vector<Real> dividends;
        std::vector<Real> interest;
        std::vector<Real> costs;
        /// Fee paid on the shares borrowed for the short positions.
        std::vector<Real> borrow_cost;
        /// Sum of |quantity| x price over the day's executions.
        std::vector<Real> traded_notional;
        /// Half the traded notional over the portfolio value at execution.
        std::vector<Real> turnover;
        /// Number of positions valued at a close older than the day's.
        std::vector<Index> stale_positions;
        /// Shares (contracts for a future) held at the end of each day: one
        /// row per day, row-major.
        std::vector<Real> shares;
        /// Exposure of each position at the end of each day, in currency:
        /// shares x the price it is marked at x the multiplier. Same layout
        /// as `shares`. Over `value` it is the weight of the asset.
        std::vector<Real> exposure;
        Index assets = 0;
        /// Currency per point of each asset: 1 for an equity.
        std::vector<Real> multipliers;
        /// Initial and maintenance margins required by the futures held at
        /// the end of each day, in currency; zero without futures.
        std::vector<Real> initial_margin;
        std::vector<Real> maintenance_margin;
        /// Days whose close left the value below the maintenance margin. The
        /// futures are then reduced at the next execution, back to the
        /// initial margin (journal status `Liquidated`).
        std::vector<Date> margin_calls;
        /// With `Sizing::AtDecisionClose`, the target shares or contracts of
        /// the target weights decided after the last close of the data, in
        /// the share count of that day: NaN for an asset left untouched or
        /// that could not be sized (never quoted). Empty when no target
        /// weights were decided on that day, or with the other sizing.
        std::vector<Real> decision_targets;

        std::vector<OrderRecord> journal;
        QualityReport quality;
        Conventions conventions;
    };

    /// Runs a strategy over the data: a book in shares and cash, one day at a
    /// time (companion, section 4).
    ///
    /// Throws `Error` if the data fail the quality controls, if the
    /// configuration is inconsistent, or if the strategy asks for something
    /// the engine was not allowed to do (a short position, an asset outside
    /// the universe); `Cancelled` if `control.cancel` is raised.
    BacktestResult run_backtest(const MarketData &market, Strategy &strategy, const BacktestConfig &config, const RunControl &control = {});

} // namespace quantBacktest

#endif
