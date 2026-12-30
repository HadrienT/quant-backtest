#ifndef QUANTBACKTEST_SCRIPT_SYNTAX_HPP
#define QUANTBACKTEST_SCRIPT_SYNTAX_HPP

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace quantBacktest::script
{

    /// Where something is in the text of a script, counted from 1. A column
    /// counts bytes: the language is ASCII outside its strings and comments.
    struct Position
    {
        std::size_t line = 0;
        std::size_t column = 0;
    };

    /// An error found in a script, at its position, in words a reader (or the
    /// language model of the assistant) can act on.
    struct Diagnostic
    {
        Position at;
        std::string message;
    };

    /// "line 3, column 12: message".
    std::string format(const Diagnostic &diagnostic);

    /// The unit written after a number. A year is twelve months.
    enum class Unit
    {
        None,
        Percent,
        BasisPoints,
        Days,
        Months,
        Years,
    };

    enum class ExprKind
    {
        /// `text` holds the digits as written, `unit` the unit.
        Number,
        /// `text` holds the content, without the quotes.
        String,
        /// A name: a signal, a score, a keyword or a group.
        Identifier,
        /// `text` is the name, `arguments` the arguments.
        Call,
        /// `[a, b]`: `arguments`, unnamed.
        List,
        /// `top 10%`, `bottom 50`: `text` is "top" or "bottom", `left` the
        /// quantity.
        Selection,
        /// `text` is "-" or "not", `left` the operand.
        Unary,
        /// `text` is the operator (`+ - * / < <= > >= and or`).
        Binary,
        /// `left within group`: `text` is the group.
        Within,
    };

    struct Expr;

    struct Argument
    {
        /// Empty for a positional argument.
        std::string name;
        Position name_at;
        std::unique_ptr<Expr> value;
    };

    /// A node of the tree the parser returns, with the position of its first
    /// character.
    struct Expr
    {
        ExprKind kind = ExprKind::Number;
        Position at;
        std::string text;
        Unit unit = Unit::None;
        std::vector<Argument> arguments;
        std::unique_ptr<Expr> left;
        std::unique_ptr<Expr> right;
    };

    /// The declarations, in the order a script must give them. A script over
    /// listed options (B18) names its `underlying` instead of a `universe`
    /// and gives `options`, `size` and `hedge` instead of signals, scores,
    /// a portfolio and overlays.
    enum class DeclarationKind
    {
        Universe,
        Underlying,
        Schedule,
        Signal,
        Score,
        Portfolio,
        Options,
        Size,
        Hedge,
        Overlay,
        Costs,
        OnUndefined,
    };

    const char *keyword(DeclarationKind kind) noexcept;

    /// One line of a script. `name` is the universe or the underlying, the
    /// signal or score declared, the side of `options` (long or short), or
    /// the choice of `on_undefined`. `items` holds the
    /// expression of a signal or score, the call of the portfolio, the calls
    /// of the overlays and costs, the contract of `options`, the call of
    /// `size` and of `hedge`, and the items of the schedule, each as a
    /// call (`rebalance monthly` is the call `rebalance(monthly)`).
    struct Declaration
    {
        DeclarationKind kind = DeclarationKind::Universe;
        Position at;
        std::string name;
        Position name_at;
        std::vector<std::unique_ptr<Expr>> items;
    };

    struct Script
    {
        std::string title;
        Position title_at;
        std::vector<Declaration> declarations;
    };

    struct ParseResult
    {
        Script script;
        /// Empty when the text parsed. A syntax error ends its declaration:
        /// the parser starts again at the next line, so that one pass reports
        /// every broken line.
        std::vector<Diagnostic> errors;
    };

    /// The longest script accepted, in bytes, and the deepest nesting of
    /// expressions: what lies beyond is refused with an error, never with a
    /// crash.
    inline constexpr std::size_t kMaxScriptBytes = 1 << 16;
    inline constexpr std::size_t kMaxDepth = 64;

    /// The deepest evaluation of a signal or a score, in nested expressions,
    /// counted through the declarations it refers to: they are evaluated one
    /// inside the other, on the stack.
    inline constexpr std::size_t kMaxEvaluationDepth = 512;

    /// Parses the text of a script (section 3 of
    /// blueprint/wp/B11-strategy-language.md). Never throws on any input.
    ParseResult parse(std::string_view text);

    /// Parses one expression, the whole text; null when it is not one. For
    /// the defaults of the catalogue, which are written in the language.
    std::unique_ptr<Expr> parse_expression(std::string_view text);

    /// The tree as an S-expression, positions left out: for tests.
    std::string dump(const Script &script);
    std::string dump(const Expr &expr);

} // namespace quantBacktest::script

#endif
