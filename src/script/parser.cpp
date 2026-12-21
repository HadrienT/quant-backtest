#include "quantBacktest/script/syntax.hpp"

#include "lexer.hpp"

#include <array>
#include <optional>
#include <span>
#include <utility>

namespace quantBacktest::script
{

    std::string format(const Diagnostic &diagnostic)
    {
        return "line " + std::to_string(diagnostic.at.line) + ", column " + std::to_string(diagnostic.at.column) + ": " + diagnostic.message;
    }

    const char *keyword(DeclarationKind kind) noexcept
    {
        switch (kind)
        {
            case DeclarationKind::Universe:
                return "universe";
            case DeclarationKind::Underlying:
                return "underlying";
            case DeclarationKind::Schedule:
                return "schedule";
            case DeclarationKind::Signal:
                return "signal";
            case DeclarationKind::Score:
                return "score";
            case DeclarationKind::Portfolio:
                return "portfolio";
            case DeclarationKind::Options:
                return "options";
            case DeclarationKind::Size:
                return "size";
            case DeclarationKind::Hedge:
                return "hedge";
            case DeclarationKind::Overlay:
                return "overlay";
            case DeclarationKind::Costs:
                return "costs";
            case DeclarationKind::OnUndefined:
                return "on_undefined";
        }
        return "";
    }

    namespace
    {

        constexpr std::array<DeclarationKind, 12> kOrder{DeclarationKind::Universe, DeclarationKind::Underlying, DeclarationKind::Schedule,
                                                         DeclarationKind::Signal, DeclarationKind::Score, DeclarationKind::Portfolio,
                                                         DeclarationKind::Options, DeclarationKind::Size, DeclarationKind::Hedge,
                                                         DeclarationKind::Overlay, DeclarationKind::Costs, DeclarationKind::OnUndefined};

        const char *const kOrderText = "universe, schedule, signal, score, portfolio, overlay, costs, on_undefined";
        const char *const kOptionOrderText = "underlying, schedule, options, size, hedge, costs";

        // The declarations of a script over listed options (B18), and those of
        // a script over a universe of assets: a script is one or the other.
        bool ofOptions(DeclarationKind kind)
        {
            return kind == DeclarationKind::Underlying || kind == DeclarationKind::Options || kind == DeclarationKind::Size ||
                   kind == DeclarationKind::Hedge;
        }

        bool ofAssets(DeclarationKind kind)
        {
            return kind == DeclarationKind::Universe || kind == DeclarationKind::Signal || kind == DeclarationKind::Score ||
                   kind == DeclarationKind::Portfolio || kind == DeclarationKind::Overlay || kind == DeclarationKind::OnUndefined;
        }

        std::optional<DeclarationKind> declarationOf(const Token &token)
        {
            if (token.kind != TokenKind::Identifier)
            {
                return std::nullopt;
            }
            for (const DeclarationKind kind : kOrder)
            {
                if (token.text == keyword(kind))
                {
                    return kind;
                }
            }
            return std::nullopt;
        }

        bool isReserved(const std::string &name)
        {
            return name == "and" || name == "or" || name == "not" || name == "within" || name == "strategy";
        }

        // Thrown inside the parser to abandon a declaration; never escapes it.
        struct SyntaxError
        {
            Diagnostic diagnostic;
        };

        class Parser
        {
          public:
            explicit Parser(std::vector<Token> tokens)
                : tokens_(std::move(tokens)) {}

            ParseResult run()
            {
                ParseResult result;
                skipNewlines();
                header(result.script);
                std::array<bool, kOrder.size()> seen{};
                std::size_t last = 0;
                while (true)
                {
                    skipNewlines();
                    if (current().kind == TokenKind::End)
                    {
                        break;
                    }
                    try
                    {
                        started_.reset();
                        Declaration d = declaration();
                        const std::size_t rank = static_cast<std::size_t>(d.kind);
                        const bool repeatable = d.kind == DeclarationKind::Signal || d.kind == DeclarationKind::Score || d.kind == DeclarationKind::Overlay;
                        if (!kind_ && (ofOptions(d.kind) || ofAssets(d.kind)))
                        {
                            kind_ = ofOptions(d.kind) ? Kind::Options : Kind::Assets;
                        }
                        if (seen[rank] && !repeatable)
                        {
                            report({d.at, std::string("a script has one '") + keyword(d.kind) + "' declaration"});
                        }
                        else if (kind_ == Kind::Options && ofAssets(d.kind))
                        {
                            report({d.at, std::string("a script over options (it names its 'underlying') has no '") + keyword(d.kind) +
                                              "': its declarations are " + kOptionOrderText});
                        }
                        else if (kind_ == Kind::Assets && ofOptions(d.kind))
                        {
                            report({d.at, std::string("'") + keyword(d.kind) +
                                              "' belongs to a script over options, which names its 'underlying' instead of a 'universe'"});
                        }
                        else if (rank < last)
                        {
                            report({d.at, std::string("'") + keyword(d.kind) + "' comes after '" + keyword(kOrder[last]) +
                                              "': the declarations follow the order " + (kind_ == Kind::Options ? kOptionOrderText : kOrderText)});
                        }
                        else
                        {
                            last = rank;
                            seen[rank] = true;
                            result.script.declarations.push_back(std::move(d));
                        }
                    }
                    catch (const SyntaxError &error)
                    {
                        // A broken declaration is still there: it is not
                        // also reported missing.
                        if (started_)
                        {
                            seen[static_cast<std::size_t>(*started_)] = true;
                            if (!kind_ && (ofOptions(*started_) || ofAssets(*started_)))
                            {
                                kind_ = ofOptions(*started_) ? Kind::Options : Kind::Assets;
                            }
                        }
                        report(error.diagnostic);
                        recover();
                    }
                }
                // Two arrays that outlive the loop: an initializer_list chosen by
                // a conditional would point at temporaries already destroyed.
                static constexpr std::array<DeclarationKind, 4> kOptionRequired{DeclarationKind::Underlying, DeclarationKind::Schedule,
                                                                                DeclarationKind::Options, DeclarationKind::Size};
                static constexpr std::array<DeclarationKind, 3> kAssetRequired{DeclarationKind::Universe, DeclarationKind::Schedule,
                                                                               DeclarationKind::Portfolio};
                const std::span<const DeclarationKind> required =
                    kind_ == Kind::Options ? std::span<const DeclarationKind>(kOptionRequired) : std::span<const DeclarationKind>(kAssetRequired);
                for (const DeclarationKind kind : required)
                {
                    if (!seen[static_cast<std::size_t>(kind)])
                    {
                        report({current().at, std::string("the script has no '") + keyword(kind) + "' declaration"});
                    }
                }
                result.errors = std::move(errors_);
                return result;
            }

            std::unique_ptr<Expr> lone()
            {
                try
                {
                    std::unique_ptr<Expr> e = expression();
                    return current().kind == TokenKind::End ? std::move(e) : nullptr;
                }
                catch (const SyntaxError &)
                {
                    return nullptr;
                }
            }

          private:
            const Token &current() const { return tokens_[index_]; }

            const Token &ahead(std::size_t k) const { return tokens_[std::min(index_ + k, tokens_.size() - 1)]; }

            void report(Diagnostic diagnostic)
            {
                // One message per position: a broken line says what broke it
                // once.
                for (const Diagnostic &d : errors_)
                {
                    if (d.at.line == diagnostic.at.line && d.at.column == diagnostic.at.column && d.message == diagnostic.message)
                    {
                        return;
                    }
                }
                errors_.push_back(std::move(diagnostic));
            }

            [[noreturn]] void fail(const Token &token, std::string message) const
            {
                if (token.kind == TokenKind::Invalid)
                {
                    throw SyntaxError{{token.at, token.text}};
                }
                throw SyntaxError{{token.at, std::move(message)}};
            }

            [[noreturn]] void expected(const std::string &what) const { fail(current(), "expected " + what + ", found " + describe(current())); }

            void skipNewlines()
            {
                while (current().kind == TokenKind::Newline)
                {
                    ++index_;
                }
            }

            // Inside parentheses or brackets a line can be broken anywhere;
            // a declaration keyword at the start of a line then means that
            // one was never closed.
            void skipNewlinesInside()
            {
                if (current().kind != TokenKind::Newline || open_.empty())
                {
                    return;
                }
                skipNewlines();
                if (declarationOf(current()) && ahead(1).kind != TokenKind::LeftParen && ahead(1).kind != TokenKind::Equals)
                {
                    throw SyntaxError{{open_.back(), "this parenthesis or bracket is not closed"}};
                }
            }

            // To the start of the next line, past any parenthesis left open.
            void recover()
            {
                while (current().kind != TokenKind::Newline && current().kind != TokenKind::End)
                {
                    ++index_;
                }
                open_.clear();
                depth_ = 0;
            }

            void endOfLine()
            {
                if (current().kind == TokenKind::Newline || current().kind == TokenKind::End)
                {
                    return;
                }
                expected("the end of the line");
            }

            void header(Script &script)
            {
                const Token &first = current();
                if (first.kind != TokenKind::Identifier || first.text != "strategy")
                {
                    report({first.at, "a script starts with: strategy \"its name\""});
                    if (!declarationOf(first))
                    {
                        recover();
                    }
                    return;
                }
                ++index_;
                if (current().kind == TokenKind::Invalid)
                {
                    report({current().at, current().text});
                    recover();
                    return;
                }
                if (current().kind != TokenKind::String)
                {
                    report({current().at, "expected the name of the strategy, in quotes, found " + describe(current())});
                    recover();
                    return;
                }
                script.title = current().text;
                script.title_at = current().at;
                ++index_;
                if (current().kind != TokenKind::Newline && current().kind != TokenKind::End)
                {
                    report({current().at, "expected the end of the line, found " + describe(current())});
                    recover();
                }
            }

            Declaration declaration()
            {
                const std::optional<DeclarationKind> kind = declarationOf(current());
                if (!kind)
                {
                    if (current().kind == TokenKind::Identifier && current().text == "strategy")
                    {
                        fail(current(), "a script has one 'strategy' line, the first");
                    }
                    fail(current(), "expected a declaration (" + std::string(kOrderText) + "), found " + describe(current()));
                }
                started_ = kind;
                Declaration d;
                d.kind = *kind;
                d.at = current().at;
                ++index_;
                switch (d.kind)
                {
                    case DeclarationKind::Universe:
                    case DeclarationKind::Underlying:
                    case DeclarationKind::OnUndefined:
                        d.name_at = current().at;
                        d.name = identifier(d.kind == DeclarationKind::Universe     ? "the name of the universe"
                                            : d.kind == DeclarationKind::Underlying ? "the root of the options, such as SPX"
                                                                                    : "fail, hold or cash");
                        break;
                    case DeclarationKind::Options:
                        d.name_at = current().at;
                        d.name = identifier("long or short");
                        d.items.push_back(call("a contract, such as put(expiry=nearest, days=30, strike=atm)"));
                        break;
                    case DeclarationKind::Size:
                        d.items.push_back(call("a size, such as collateral(100%)"));
                        break;
                    case DeclarationKind::Hedge:
                        d.items.push_back(call("a hedge, such as delta(daily)"));
                        break;
                    case DeclarationKind::Signal:
                    case DeclarationKind::Score:
                        d.name_at = current().at;
                        d.name = identifier(std::string("the name of the ") + keyword(d.kind));
                        if (current().kind != TokenKind::Equals)
                        {
                            expected("'=' after the name " + d.name);
                        }
                        ++index_;
                        d.items.push_back(expression());
                        break;
                    case DeclarationKind::Portfolio:
                        d.items.push_back(call("a portfolio, such as equal_weight()"));
                        break;
                    case DeclarationKind::Overlay:
                    case DeclarationKind::Costs:
                    case DeclarationKind::Schedule:
                        while (true)
                        {
                            if (d.kind == DeclarationKind::Schedule)
                            {
                                d.items.push_back(scheduleItem());
                            }
                            else
                            {
                                d.items.push_back(call(d.kind == DeclarationKind::Overlay ? "an overlay, such as target_volatility(10%)"
                                                                                          : "a cost, such as proportional(5bp)"));
                            }
                            if (current().kind != TokenKind::Comma)
                            {
                                break;
                            }
                            ++index_;
                            skipNewlines();
                        }
                        break;
                }
                endOfLine();
                return d;
            }

            std::string identifier(const std::string &what)
            {
                if (current().kind != TokenKind::Identifier)
                {
                    expected(what);
                }
                if (isReserved(current().text))
                {
                    fail(current(), "'" + current().text + "' is a reserved word: it cannot be " + what);
                }
                std::string name = current().text;
                ++index_;
                return name;
            }

            std::unique_ptr<Expr> call(const std::string &what)
            {
                if (current().kind != TokenKind::Identifier || ahead(1).kind != TokenKind::LeftParen)
                {
                    expected(what);
                }
                return primary();
            }

            // `rebalance monthly` is the call `rebalance(monthly)`.
            std::unique_ptr<Expr> scheduleItem()
            {
                if (current().kind != TokenKind::Identifier)
                {
                    expected("a schedule item, such as rebalance monthly");
                }
                if (ahead(1).kind == TokenKind::LeftParen)
                {
                    return primary();
                }
                auto item = std::make_unique<Expr>();
                item->kind = ExprKind::Call;
                item->at = current().at;
                item->text = identifier("a schedule item");
                switch (current().kind)
                {
                    case TokenKind::Identifier:
                    case TokenKind::Number:
                    case TokenKind::String:
                    case TokenKind::LeftBracket:
                    case TokenKind::Minus:
                    {
                        Argument argument;
                        argument.value = unary();
                        item->arguments.push_back(std::move(argument));
                        break;
                    }
                    default:
                        break;
                }
                return item;
            }

            struct Depth
            {
                explicit Depth(Parser &parser)
                    : parser_(parser)
                {
                    if (++parser_.depth_ > kMaxDepth)
                    {
                        parser_.fail(parser_.current(), "the expression is nested too deeply");
                    }
                }
                ~Depth() { --parser_.depth_; }
                Depth(const Depth &) = delete;
                Depth &operator=(const Depth &) = delete;
                Parser &parser_;
            };

            static std::unique_ptr<Expr> binary(std::string op, Position at, std::unique_ptr<Expr> left, std::unique_ptr<Expr> right)
            {
                auto node = std::make_unique<Expr>();
                node->kind = ExprKind::Binary;
                node->text = std::move(op);
                node->at = at;
                node->left = std::move(left);
                node->right = std::move(right);
                return node;
            }

            bool atWord(const char *word) const { return current().kind == TokenKind::Identifier && current().text == word; }

            std::unique_ptr<Expr> expression()
            {
                const Depth guard(*this);
                std::unique_ptr<Expr> left = conjunction();
                while (atWord("or"))
                {
                    const Position at = current().at;
                    ++index_;
                    skipNewlinesInside();
                    left = binary("or", at, std::move(left), conjunction());
                }
                return left;
            }

            std::unique_ptr<Expr> conjunction()
            {
                std::unique_ptr<Expr> left = negation();
                while (atWord("and"))
                {
                    const Position at = current().at;
                    ++index_;
                    skipNewlinesInside();
                    left = binary("and", at, std::move(left), negation());
                }
                return left;
            }

            std::unique_ptr<Expr> negation()
            {
                if (atWord("not"))
                {
                    const Depth guard(*this);
                    auto node = std::make_unique<Expr>();
                    node->kind = ExprKind::Unary;
                    node->text = "not";
                    node->at = current().at;
                    ++index_;
                    node->left = negation();
                    return node;
                }
                return comparison();
            }

            std::unique_ptr<Expr> comparison()
            {
                std::unique_ptr<Expr> left = sum();
                const char *op = nullptr;
                switch (current().kind)
                {
                    case TokenKind::Less:
                        op = "<";
                        break;
                    case TokenKind::LessEqual:
                        op = "<=";
                        break;
                    case TokenKind::Greater:
                        op = ">";
                        break;
                    case TokenKind::GreaterEqual:
                        op = ">=";
                        break;
                    default:
                        return left;
                }
                const Position at = current().at;
                ++index_;
                skipNewlinesInside();
                std::unique_ptr<Expr> node = binary(op, at, std::move(left), sum());
                switch (current().kind)
                {
                    case TokenKind::Less:
                    case TokenKind::LessEqual:
                    case TokenKind::Greater:
                    case TokenKind::GreaterEqual:
                        fail(current(), "comparisons do not chain: write a < b and b < c");
                    default:
                        break;
                }
                return node;
            }

            std::unique_ptr<Expr> sum()
            {
                std::unique_ptr<Expr> left = product();
                while (current().kind == TokenKind::Plus || current().kind == TokenKind::Minus)
                {
                    const Position at = current().at;
                    const char *op = current().kind == TokenKind::Plus ? "+" : "-";
                    ++index_;
                    skipNewlinesInside();
                    left = binary(op, at, std::move(left), product());
                }
                return left;
            }

            std::unique_ptr<Expr> product()
            {
                std::unique_ptr<Expr> left = unary();
                while (current().kind == TokenKind::Star || current().kind == TokenKind::Slash)
                {
                    const Position at = current().at;
                    const char *op = current().kind == TokenKind::Star ? "*" : "/";
                    ++index_;
                    skipNewlinesInside();
                    left = binary(op, at, std::move(left), unary());
                }
                return left;
            }

            std::unique_ptr<Expr> unary()
            {
                if (current().kind == TokenKind::Minus)
                {
                    const Depth guard(*this);
                    auto node = std::make_unique<Expr>();
                    node->kind = ExprKind::Unary;
                    node->text = "-";
                    node->at = current().at;
                    ++index_;
                    node->left = unary();
                    return node;
                }
                std::unique_ptr<Expr> node = primary();
                if (atWord("within"))
                {
                    auto within = std::make_unique<Expr>();
                    within->kind = ExprKind::Within;
                    within->at = current().at;
                    ++index_;
                    within->text = identifier("the name of a group, or universe");
                    within->left = std::move(node);
                    return within;
                }
                return node;
            }

            void arguments(std::vector<Argument> &out, TokenKind close)
            {
                skipNewlinesInside();
                if (current().kind == close)
                {
                    ++index_;
                    return;
                }
                while (true)
                {
                    Argument argument;
                    if (current().kind == TokenKind::Identifier && ahead(1).kind == TokenKind::Equals)
                    {
                        // `within=` is an argument name, not the operator.
                        argument.name_at = current().at;
                        argument.name = current().text;
                        index_ += 2;
                        skipNewlinesInside();
                    }
                    argument.value = expression();
                    out.push_back(std::move(argument));
                    skipNewlinesInside();
                    if (current().kind == close)
                    {
                        ++index_;
                        return;
                    }
                    if (current().kind != TokenKind::Comma)
                    {
                        expected(std::string(close == TokenKind::RightParen ? "',' or ')'" : "',' or ']'"));
                    }
                    ++index_;
                    skipNewlinesInside();
                }
            }

            std::unique_ptr<Expr> primary()
            {
                const Depth guard(*this);
                const Token &token = current();
                auto node = std::make_unique<Expr>();
                node->at = token.at;
                switch (token.kind)
                {
                    case TokenKind::Number:
                        node->kind = ExprKind::Number;
                        node->text = token.text;
                        node->unit = token.unit;
                        ++index_;
                        return node;
                    case TokenKind::String:
                        node->kind = ExprKind::String;
                        node->text = token.text;
                        ++index_;
                        return node;
                    case TokenKind::LeftParen:
                    {
                        open_.push_back(token.at);
                        ++index_;
                        skipNewlinesInside();
                        std::unique_ptr<Expr> inner = expression();
                        skipNewlinesInside();
                        if (current().kind != TokenKind::RightParen)
                        {
                            expected("')'");
                        }
                        ++index_;
                        open_.pop_back();
                        return inner;
                    }
                    case TokenKind::LeftBracket:
                        node->kind = ExprKind::List;
                        open_.push_back(token.at);
                        ++index_;
                        arguments(node->arguments, TokenKind::RightBracket);
                        open_.pop_back();
                        for (const Argument &a : node->arguments)
                        {
                            if (!a.name.empty())
                            {
                                throw SyntaxError{{a.name_at, "a list holds values, not named arguments"}};
                            }
                        }
                        return node;
                    case TokenKind::Identifier:
                        break;
                    default:
                        expected("a value, a name or a call");
                }
                if ((token.text == "top" || token.text == "bottom") && ahead(1).kind == TokenKind::Number)
                {
                    node->kind = ExprKind::Selection;
                    node->text = token.text;
                    ++index_;
                    node->left = primary();
                    return node;
                }
                if (isReserved(token.text))
                {
                    fail(token, "'" + token.text + "' is a reserved word: it cannot stand here");
                }
                node->text = token.text;
                ++index_;
                if (current().kind != TokenKind::LeftParen)
                {
                    node->kind = ExprKind::Identifier;
                    return node;
                }
                node->kind = ExprKind::Call;
                open_.push_back(current().at);
                ++index_;
                arguments(node->arguments, TokenKind::RightParen);
                open_.pop_back();
                return node;
            }

            std::vector<Token> tokens_;
            std::size_t index_ = 0;
            std::size_t depth_ = 0;
            std::vector<Position> open_;
            std::vector<Diagnostic> errors_;
            std::optional<DeclarationKind> started_;
            // Whether the script is over a universe of assets or over options,
            // from its first declaration that says it.
            enum class Kind
            {
                Assets,
                Options,
            };
            std::optional<Kind> kind_;
        };

        const char *unitText(Unit unit)
        {
            switch (unit)
            {
                case Unit::None:
                    return "";
                case Unit::Percent:
                    return "%";
                case Unit::BasisPoints:
                    return "bp";
                case Unit::Days:
                    return "d";
                case Unit::Months:
                    return "m";
                case Unit::Years:
                    return "y";
            }
            return "";
        }

    } // namespace

    ParseResult parse(std::string_view text)
    {
        if (text.size() > kMaxScriptBytes)
        {
            ParseResult result;
            result.errors.push_back({{1, 1}, "the script is longer than " + std::to_string(kMaxScriptBytes) + " bytes"});
            return result;
        }
        return Parser(tokenize(text)).run();
    }

    std::unique_ptr<Expr> parse_expression(std::string_view text)
    {
        return Parser(tokenize(text)).lone();
    }

    std::string dump(const Expr &expr)
    {
        std::string out;
        switch (expr.kind)
        {
            case ExprKind::Number:
                return expr.text + unitText(expr.unit);
            case ExprKind::String:
                return "\"" + expr.text + "\"";
            case ExprKind::Identifier:
                return expr.text;
            case ExprKind::Call:
            case ExprKind::List:
                out = expr.kind == ExprKind::Call ? "(" + expr.text : "[";
                for (std::size_t k = 0; k < expr.arguments.size(); ++k)
                {
                    const Argument &a = expr.arguments[k];
                    if (expr.kind == ExprKind::Call || k > 0)
                    {
                        out += ' ';
                    }
                    if (!a.name.empty())
                    {
                        out += a.name + "=";
                    }
                    out += dump(*a.value);
                }
                return out + (expr.kind == ExprKind::Call ? ")" : "]");
            case ExprKind::Selection:
            case ExprKind::Unary:
                return "(" + expr.text + " " + dump(*expr.left) + ")";
            case ExprKind::Binary:
                return "(" + expr.text + " " + dump(*expr.left) + " " + dump(*expr.right) + ")";
            case ExprKind::Within:
                return "(within " + dump(*expr.left) + " " + expr.text + ")";
        }
        return out;
    }

    std::string dump(const Script &script)
    {
        std::string out = "(strategy \"" + script.title + "\")";
        for (const Declaration &d : script.declarations)
        {
            out += "\n(" + std::string(keyword(d.kind));
            if (!d.name.empty())
            {
                out += " " + d.name;
            }
            for (const auto &item : d.items)
            {
                out += " " + dump(*item);
            }
            out += ")";
        }
        return out;
    }

} // namespace quantBacktest::script
