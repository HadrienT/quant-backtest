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
        return nullptr;
    }

} // namespace quantBacktest::script
