#ifndef QUANTBACKTEST_SCRIPT_PROGRAM_HPP
#define QUANTBACKTEST_SCRIPT_PROGRAM_HPP

#include "quantBacktest/script/syntax.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace quantBacktest::script
{

    /// The type of a value of the language (section 4 of the specification).
    /// A parameter accepts a set of them, as a mask.
    enum class Type : std::uint32_t
    {
        /// A plain number, written without unit.
        Number = 1u << 0,
        /// A share, written with % or bp; held as a number (10% is 0.1).
        Fraction = 1u << 1,
        /// A duration in trading days (`63d`).
        Days = 1u << 2,
        /// A duration in calendar months (`12m`, `1y`).
        Months = 1u << 3,
        String = 1u << 4,
        /// A name from the closed list of the parameter.
        Keyword = 1u << 5,
        /// The name of a group of assets (`universe`, or a table of `groups`).
        Group = 1u << 6,
        /// One value per date.
        Series = 1u << 7,
        /// One value per asset and date.
        Cross = 1u << 8,
        /// One boolean per asset and date.
        Mask = 1u << 9,
        /// `top 10%`: a mask waiting for its score.
        Selection = 1u << 10,
        /// A list of strings.
        StringList = 1u << 11,
        /// `realized(63d)`, `ewma(0.94, 126d)`.
        Estimator = 1u << 12,
        /// `every(21d)`.
        Calendar = 1u << 13,
        /// `drift(absolute=5%)`.
        Drift = 1u << 14,
        Portfolio = 1u << 15,
        Overlay = 1u << 16,
        Cost = 1u << 17,
        Schedule = 1u << 18,
    };

    using TypeSet = std::uint32_t;

    constexpr TypeSet operator|(Type a, Type b) noexcept
    {
        return static_cast<TypeSet>(a) | static_cast<TypeSet>(b);
    }
    constexpr TypeSet operator|(TypeSet a, Type b) noexcept
    {
        return a | static_cast<TypeSet>(b);
    }
    constexpr bool accepts(TypeSet set, Type type) noexcept
    {
        return (set & static_cast<TypeSet>(type)) != 0;
    }

    /// "a cross-section", "a fraction (10%)": how a type is named in a message.
    std::string type_name(Type type);
    /// "a number or a fraction".
    std::string type_names(TypeSet types);

    /// A node of the checked tree. Its shape is the canonical form: every
    /// argument named and present (defaults written out), arguments sorted by
    /// name, years turned into months, fractions held as numbers, the operands
    /// of `+`, `*`, `and`, `or` flattened and sorted.
    struct Node
    {
        enum class Kind
        {
            /// `number` is the value; `type` says Number, Fraction, Days or
            /// Months (a count of days or months).
            Number,
            String,
            Keyword,
            Group,
            /// `text` is the name of a signal or a score.
            Reference,
            /// `text` is the operator; `arguments` its named arguments.
            Call,
            /// `text` is the operator (`+ - * / < <= > >= and or neg not`);
            /// `items` its operands.
            Operator,
            /// `items`.
            List,
        };

        Kind kind = Kind::Number;
        Type type = Type::Number;
        Position at;
        double number = 0.0;
        std::string text;
        std::vector<std::pair<std::string, Node>> arguments;
        std::vector<Node> items;
        /// For a call to a named signal (B12): the same signal written with
        /// the operators it is built from, which the interpreter evaluates.
        /// Not part of the canonical form, which keeps the call.
        std::shared_ptr<const Node> expansion;

        /// The argument of that name; it exists in a checked tree.
        const Node &argument(std::string_view name) const;
        /// True for the keyword `none`.
        bool is_none() const noexcept { return kind == Kind::Keyword && text == "none"; }
    };

    /// How far back in time an expression reads: months first, then trading
    /// days.
    struct Lookback
    {
        std::int64_t months = 0;
        std::int64_t days = 0;
    };

    /// "12 months and 1 trading day".
    std::string describe(const Lookback &lookback);

    /// "12 months, or 252 trading days, whichever is longer": what several
    /// paths need, each on its own.
    std::string describe(const std::vector<Lookback> &paths);

    /// The same, followed by "of data", for a sentence.
    std::string describe_need(const std::vector<Lookback> &paths);

    struct Declared
    {
        std::string name;
        Position at;
        Node expression;
    };

    /// The lines of a script over listed options (B18): the root traded, when
    /// the position is renewed, the contract chosen, its size and its hedge.
    /// The engine that runs them is `run_option_strategy` in `hedging/`.
    struct OptionLines
    {
        std::string underlying;
        Position underlying_at;
        /// The call `option_schedule(roll, execute)`.
        Node schedule;
        /// "long" or "short".
        std::string side;
        /// The call `put(...)`, `call(...)` or `straddle(...)`.
        Node contract;
        /// The call `collateral(...)`, `notional(...)` or `contracts(...)`.
        Node size;
        /// The call of the hedge, or the keyword `none`.
        Node hedge;
    };

    /// A script that parsed and passed the type and domain checks.
    struct Program
    {
        std::string title;
        std::string universe;
        Position universe_at;
        /// The call `schedule(rebalance, execute, lag, cooldown,
        /// min_trade, drift)`.
        Node schedule;
        std::vector<Declared> signals;
        std::vector<Declared> scores;
        Node portfolio;
        /// Sorted by operator: their order in the script does not matter,
        /// the engine applies them in its own (ADR-018).
        std::vector<Node> overlays;
        /// Sorted by operator.
        std::vector<Node> costs;
        std::string on_undefined = "fail";
        /// The largest number of months and the largest number of days over
        /// the paths of the tree: a bound, reached by no path when one is the
        /// longest in months and another in days.
        Lookback warm_up;
        /// The lookback of each path, without those another one covers. The
        /// first decision needs every path inside the data, each on its own
        /// (issue #101).
        std::vector<Lookback> warm_up_paths;
        /// Present for a script over listed options, which has no universe,
        /// signal, score, portfolio or overlay; `costs` then holds its fill.
        std::optional<OptionLines> options;
    };

    /// What the run allows, for the domain checks that depend on it.
    struct CheckOptions
    {
        bool allow_short = false;
        bool allow_borrowing = false;
    };

    struct CheckResult
    {
        /// Present when `errors` is empty.
        std::optional<Program> program;
        /// Sorted by position.
        std::vector<Diagnostic> errors;
    };

    /// Type and domain checks of a parsed script.
    CheckResult check(const Script &script, const CheckOptions &options = {});

    /// Parses and checks. Never throws on any text.
    CheckResult compile(std::string_view text, const CheckOptions &options = {});

    /// The lookback of a checked expression, its children and the
    /// declarations it refers to included.
    Lookback lookback_of(const Node &node, const Program &program);

    /// The node in canonical JSON: keys sorted, no space, numbers in their
    /// shortest round-trip form.
    std::string to_json(const Node &node);

} // namespace quantBacktest::script

#endif
