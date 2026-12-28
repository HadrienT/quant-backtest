// The named signals of B12, written with the operators of B11 (ADR-013). The
// checker attaches the expansion to each call; the interpreter evaluates it,
// and the lookback and the data a signal reads are those of its expansion.
#include "quantBacktest/script/operators.hpp"

#include <algorithm>
#include <utility>

namespace quantBacktest::script
{

    namespace
    {

        using Arguments = std::vector<std::pair<std::string, Node>>;

        // A call with its arguments sorted by name, as the checker leaves them.
        Node call(const char *op, Type type, Position at, Arguments arguments)
        {
            Node n;
            n.kind = Node::Kind::Call;
            n.type = type;
            n.at = at;
            n.text = op;
            n.arguments = std::move(arguments);
            std::sort(n.arguments.begin(), n.arguments.end(), [](const auto &a, const auto &b)
                      { return a.first < b.first; });
            return n;
        }

        Node operation(const char *op, Type type, Position at, std::vector<Node> items)
        {
            Node n;
            n.kind = Node::Kind::Operator;
            n.type = type;
            n.at = at;
            n.text = op;
            n.items = std::move(items);
            return n;
        }

        Node text(Node::Kind kind, Type type, Position at, std::string value)
        {
            Node n;
            n.kind = kind;
            n.type = type;
            n.at = at;
            n.text = std::move(value);
            return n;
        }

        Node number(double value, Position at)
        {
            Node n;
            n.kind = Node::Kind::Number;
            n.type = Type::Number;
            n.at = at;
            n.number = value;
            return n;
        }

        // fundamental(name, as_of=filed).
        Node fundamental(const char *name, Position at)
        {
            return call("fundamental", Type::Cross, at,
                        {{"as_of", text(Node::Kind::Keyword, Type::Keyword, at, "filed")}, {"name", text(Node::Kind::String, Type::String, at, name)}});
        }

        Node negative(Node x)
        {
            const Position at = x.at;
            return operation("neg", Type::Cross, at, {std::move(x)});
        }

    } // namespace

    std::shared_ptr<const Node> expand(const Node &c)
    {
        if (c.kind != Node::Kind::Call)
        {
            return nullptr;
        }
        const std::string &op = c.text;
        const Position at = c.at;
        if (op == "reversal")
        {
            // Jegadeesh (1990), Lehmann (1990): the past losers are bought.
            return std::make_shared<const Node>(negative(call("return", Type::Cross, at, {{"window", c.argument("horizon")}})));
        }
        if (op == "low_volatility")
        {
            // Ang, Hodrick, Xing and Zhang (2006): total volatility of the
            // daily returns; the least volatile are bought.
            return std::make_shared<const Node>(negative(call("volatility", Type::Cross, at, {{"window", c.argument("window")}})));
        }
        if (op == "low_idiosyncratic_volatility")
        {
            // Ang, Hodrick, Xing and Zhang (2006), section II: the residuals
            // of the daily excess returns on the factors.
            return std::make_shared<const Node>(
                negative(call("residual_volatility", Type::Cross, at, {{"factors", c.argument("factors")}, {"window", c.argument("window")}})));
        }
        if (op == "value")
        {
            // Fama and French (1993): book equity over market equity, the
            // firms of negative book equity left out; the market equity
            // lagged as Novy-Marx (2013), section 4.1, writes it.
            Node book = fundamental("book_equity", at);
            Node market = call("market_equity", Type::Cross, at,
                               {{"lag", c.argument("price_lag")}, {"shares", text(Node::Kind::String, Type::String, at, "shares_outstanding")}});
            Node ratio = operation("/", Type::Cross, at, {book, std::move(market)});
            Node positive = operation(">", Type::Mask, at, {std::move(book), number(0.0, at)});
            return std::make_shared<const Node>(call("where", Type::Cross, at, {{"mask", std::move(positive)}, {"x", std::move(ratio)}}));
        }
        if (op == "profitability")
        {
            // Novy-Marx (2013): gross profits over total assets.
            return std::make_shared<const Node>(operation("/", Type::Cross, at, {fundamental("gross_profit", at), fundamental("total_assets", at)}));
        }
        if (op == "grinold_alpha")
        {
            // Grinold (1994): alpha = volatility x IC x score. The evaluator
            // annualises it, with the periods per year of the run.
            Node standardised = call("zscore", Type::Cross, at, {{"within", text(Node::Kind::Group, Type::Group, at, "universe")}, {"x", c.argument("score")}});
            return std::make_shared<const Node>(operation("*", Type::Cross, at, {c.argument("ic"), c.argument("volatility"), std::move(standardised)}));
        }
        return nullptr;
    }

} // namespace quantBacktest::script
