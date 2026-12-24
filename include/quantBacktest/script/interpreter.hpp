#ifndef QUANTBACKTEST_SCRIPT_INTERPRETER_HPP
#define QUANTBACKTEST_SCRIPT_INTERPRETER_HPP

#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/costs/spread_estimators.hpp"
#include "quantBacktest/engine/backtest.hpp"
#include "quantBacktest/script/program.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace quantBacktest::script
{

    /// The accounting figures of one name, one row per filing: the asset, the
    /// date the figure became public (its filing date), and its value. A
    /// figure is read on a day only if it was filed on or before that day.
    struct FundamentalTable
    {
        std::string name;
        std::span<const Index> asset;
        std::span<const Date> filed;
        std::span<const Real> value;
    };

    /// The daily return of a factor, in one of two forms (issue #68).
    ///
    /// Without `dates` and `available`: one value per date of the market, read
    /// as a close is, on its own day.
    ///
    /// With them: one row per value, its day, the value and the date from
    /// which it was available (its publication). A decision on day s reads a
    /// value only if it was available on s; a day given again with a later
    /// date is a revision, read from that date on. A regression then uses the
    /// last days of its window length whose values were available on s, the
    /// returns of the assets taken on the same days. A NaN is no value. Days
    /// outside the dates of the market are not read; one between them that is
    /// not a date of the market is an error, no return being aligned on it.
    struct FactorSeries
    {
        std::string name;
        std::span<const Real> values;
        std::span<const Date> dates = {};
        std::span<const Date> available = {};
    };

    /// A group of each asset (a sector); a negative group is "no group": the
    /// asset is left out of the cross-sections taken within those groups.
    struct GroupTable
    {
        std::string name;
        /// One per asset for the whole run or, `by_date`, one per date and
        /// asset, row-major: a classification that changes over time. The row
        /// of a day is the classification in force at its close, and only the
        /// rows up to the decision day are read (issue #69).
        std::span<const std::int64_t> group;
        bool by_date = false;
    };

    /// The members of a universe, one flag per date and asset, row-major.
    struct UniverseTable
    {
        std::string name;
        std::span<const std::uint8_t> members;
    };

    /// The data a script reads beyond prices, as plain tables. Not owned: the
    /// arrays must outlive the run.
    struct ScriptData
    {
        std::vector<FundamentalTable> fundamentals;
        std::vector<FactorSeries> factors;
        std::vector<GroupTable> groups;
        std::vector<UniverseTable> universes;
    };

    /// What a script asks of the engine: the allocation (method, calendar,
    /// triggers, caps and selection of assets), the execution and the costs.
    struct ScriptPlan
    {
        AllocationConfig allocation;
        /// "all", or the name of a table of `ScriptData::universes`, which
        /// is then the universe of the run.
        std::string universe = "all";
        ExecutionTiming timing = ExecutionTiming::NextClose;
        Index extra_lag_days = 0;
        Real proportional_cost = 0.0;
        std::optional<SpreadEstimator> spread;
        Index spread_window = 21;
        Index spread_min_pairs = 10;
        std::optional<Real> impact_coefficient;
        Index impact_window = 21;
        /// For the factors given with their availability dates: how they are
        /// read, and from when the regressions reuse their last window. Empty
        /// when the script reads none.
        std::string factor_convention;
    };

    /// Turns a checked program into what the engine runs, against the data it
    /// will read. Throws an `Error`, located in the script, when a name the
    /// script reads is not in the data, or when the data hold fewer days than
    /// the warm-up; when only the run can tell whether it decides sooner, in
    /// `allocation.no_decision_error` instead. `data` must outlive the plan.
    ScriptPlan plan(const Program &program, const ScriptData &data, Index assets, std::span<const Date> dates, Real periods_per_year);

    /// The values of the signal or score `name` on the last day of `market`,
    /// one per asset (NaN where it is not defined, 1 and 0 for a mask). For
    /// tests and reports: the run reads the same evaluator.
    std::vector<Real> evaluate(const Program &program, std::string_view name, const MarketView &market, const ScriptData &data,
                               Real periods_per_year);

    /// The value of the series `name` on the last day of `market`.
    Real evaluate_series(const Program &program, std::string_view name, const MarketView &market, const ScriptData &data, Real periods_per_year);

    /// The index of the earliest day the signal or score `name` reads when it
    /// is evaluated on the last day of `market`; negative when that is before
    /// the first day of the data.
    std::int64_t reach(const Program &program, std::string_view name, const MarketView &market, const ScriptData &data);

} // namespace quantBacktest::script

#endif
