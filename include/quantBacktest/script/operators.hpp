#ifndef QUANTBACKTEST_SCRIPT_OPERATORS_HPP
#define QUANTBACKTEST_SCRIPT_OPERATORS_HPP

#include "quantBacktest/script/program.hpp"

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace quantBacktest::script
{

    /// Where an operator can be called.
    enum class Context
    {
        /// In a signal, a score or an argument that takes a series, a
        /// cross-section or a mask.
        Expression,
        /// The `portfolio` line.
        Portfolio,
        /// An `overlay` line.
        Overlay,
        /// The `costs` line.
        Cost,
        /// The `estimator` argument of an overlay.
        Estimator,
        /// The `rebalance` item of the schedule.
        Calendar,
        /// The `drift` item of the schedule.
        Drift,
        /// The `schedule` line itself, whose items are its arguments.
        Schedule,
        /// The contract of an `options` line (B18).
        Options,
        /// The `size` line of a script over options.
        Size,
        /// The `hedge` line of a script over options.
        Hedge,
    };

    const char *context_name(Context context) noexcept;

    /// The largest duration, in days or months, and the largest whole number
    /// (a count of assets, of portfolios, of contracts) a script may write: a
    /// run casts them to an index, which a number such as 1e30 does not fit.
    inline constexpr double kMaxWhole = 1e6;

    struct Parameter
    {
        std::string name;
        TypeSet accepts = 0;
        /// The keywords it accepts, when `accepts` holds `Keyword`.
        std::vector<std::string> choices;
        /// In the syntax of a script; absent for a required parameter.
        std::optional<std::string> default_value;
        /// Bounds of a number, fraction or duration.
        double low = -std::numeric_limits<double>::infinity();
        double high = std::numeric_limits<double>::infinity();
        bool low_open = false;
        bool high_open = false;
        bool integer = false;
        std::string description;
        /// For a parameter of a named signal that has no default: what the
        /// paper chose, so that whoever writes the script can follow it or
        /// say why not (ADR-013).
        std::string paper;
    };

    /// One operator of the language: its signature, what it returns, what it
    /// means and where it comes from. The type checker, the read-back and the
    /// grammar exported to the assistant all read this one registry.
    struct OperatorSpec
    {
        std::string name;
        Context context = Context::Expression;
        std::string family;
        std::vector<Parameter> parameters;
        Type result = Type::Cross;
        /// The result has the type of the argument `x` (lag, moving average).
        bool result_follows_x = false;
        std::string summary;
        /// The paper the construction follows, when there is one.
        std::string reference;
        /// The work package that makes it run: the one that delivered it, or
        /// a later one whose operators parse and type check now but are
        /// refused by the domain checker until it is delivered.
        std::string runs_in = "B11";
        /// The issue of that later work package; empty when it runs now.
        std::string issue;

        /// True when a script may use it now.
        bool available() const noexcept { return issue.empty(); }

        const Parameter *parameter(std::string_view name) const;
    };

    /// Every operator, in the order of the catalogue.
    const std::vector<OperatorSpec> &operators();

    /// The operator of that name callable in that context, or null.
    const OperatorSpec *find_operator(std::string_view name, Context context);

    /// The portfolios that solve a quadratic program over their weights, and
    /// so take bounds and constraints: minimum_variance, maximum_sharpe,
    /// mean_variance and black_litterman.
    bool is_optimised(std::string_view portfolio);

    /// The expansion of a checked call to a named signal (B12): the same
    /// signal written with the operators it is built from. Null for a signal
    /// that is itself a primitive (momentum) and for any other operator.
    std::shared_ptr<const Node> expand(const Node &call);

    /// The names closest to `name` among `candidates`, for a "did you mean"
    /// (at most two edits away).
    std::vector<std::string> closest(std::string_view name, const std::vector<std::string> &candidates);

} // namespace quantBacktest::script

#endif
