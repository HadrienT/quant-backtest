#include "quantBacktest/script/operators.hpp"
#include "quantBacktest/script/program.hpp"

#include "quantBacktest/core/types.hpp"

#include <algorithm>
#include <cstdio>
#include <charconv>
#include <cmath>
#include <map>
#include <set>

namespace quantBacktest::script
{

    std::string type_name(Type type)
    {
        switch (type)
        {
            case Type::Number:
                return "a plain number";
            case Type::Fraction:
                return "a fraction (10% or 5bp)";
            case Type::Days:
                return "a number of trading days (63d)";
            case Type::Months:
                return "a number of months (12m)";
            case Type::String:
                return "a string";
            case Type::Keyword:
                return "a keyword";
            case Type::Group:
                return "a group";
            case Type::Series:
                return "a series (one value per date)";
            case Type::Cross:
                return "a cross-section (one value per asset)";
            case Type::Mask:
                return "a mask (a condition on each asset)";
            case Type::Selection:
                return "a selection (top 10%)";
            case Type::StringList:
                return "a list of strings";
            case Type::Estimator:
                return "an estimator (realized(63d) or ewma(0.94, 126d))";
            case Type::Calendar:
                return "a calendar";
            case Type::Drift:
                return "a drift band";
            case Type::Portfolio:
                return "a portfolio";
            case Type::Overlay:
                return "an overlay";
            case Type::Cost:
                return "a cost";
            case Type::Schedule:
                return "a schedule";
        }
        return "a value";
    }

    std::string type_names(TypeSet types)
    {
        std::vector<std::string> names;
        for (std::uint32_t bit = 1; bit != 0 && bit <= static_cast<std::uint32_t>(Type::Schedule); bit <<= 1)
        {
            if ((types & bit) != 0 && bit != static_cast<std::uint32_t>(Type::Keyword))
            {
                names.push_back(type_name(static_cast<Type>(bit)));
            }
        }
        std::string out;
        for (std::size_t k = 0; k < names.size(); ++k)
        {
            out += (k == 0 ? "" : (k + 1 == names.size() ? " or " : ", ")) + names[k];
        }
        return out;
    }

    const Node &Node::argument(std::string_view name) const
    {
        for (const auto &[key, value] : arguments)
        {
            if (key == name)
            {
                return value;
            }
        }
        throw std::logic_error("no argument '" + std::string(name) + "' in " + text);
    }

    std::string describe(const Lookback &lookback)
    {
        if (lookback.months == 0 && lookback.days == 0)
        {
            return "none";
        }
        std::string out;
        if (lookback.months > 0)
        {
            out = std::to_string(lookback.months) + (lookback.months == 1 ? " month" : " months");
        }
        if (lookback.days > 0)
        {
            out += (out.empty() ? "" : " and ") + std::to_string(lookback.days) + (lookback.days == 1 ? " trading day" : " trading days");
        }
        return out;
    }

    std::string describe(const std::vector<Lookback> &paths)
    {
        if (paths.size() == 1)
        {
            return describe(paths.front());
        }
        std::string out;
        for (const Lookback &path : paths)
        {
            out += describe(path) + ", or ";
        }
        return paths.empty() ? "none" : out.substr(0, out.size() - 3) + "whichever is longer";
    }

    std::string describe_need(const std::vector<Lookback> &paths)
    {
        return describe(paths) + (paths.size() > 1 ? ", of data" : " of data");
    }

    namespace
    {

        // The lookback of each path of a tree. The paths of two expressions
        // read on the same day are those of the one and those of the other;
        // months and days do not compare, so neither path is dropped unless it
        // is the shorter one in both.
        using Paths = std::vector<Lookback>;

        void add(Paths &paths, Lookback path)
        {
            const auto covers = [](Lookback a, Lookback b)
            { return a.months >= b.months && a.days >= b.days; };
            if (std::any_of(paths.begin(), paths.end(), [&](Lookback p)
                            { return covers(p, path); }))
            {
                return;
            }
            std::erase_if(paths, [&](Lookback p)
                          { return covers(path, p); });
            // The longest in months first.
            paths.insert(std::find_if(paths.begin(), paths.end(), [&](Lookback p)
                                      { return p.months < path.months; }),
                         path);
        }

        void add(Paths &paths, const Paths &more)
        {
            for (const Lookback path : more)
            {
                add(paths, path);
            }
        }

        // One after the other: the lookbacks add up along each path.
        Paths plus(const Paths &a, const Paths &b)
        {
            Paths out;
            for (const Lookback x : a)
            {
                for (const Lookback y : b)
                {
                    add(out, {x.months + y.months, x.days + y.days});
                }
            }
            return out;
        }

        // The largest of each unit over the paths.
        Lookback bound(const Paths &paths)
        {
            Lookback out;
            for (const Lookback path : paths)
            {
                out = {std::max(out.months, path.months), std::max(out.days, path.days)};
            }
            return out;
        }

        // The lookback of a duration argument.
        Lookback span(const Node &duration, std::int64_t lessDays = 0)
        {
            const auto n = static_cast<std::int64_t>(duration.number);
            if (duration.type == Type::Months)
            {
                return {n, 0};
            }
            return {0, std::max<std::int64_t>(0, n - lessDays)};
        }

        Paths own(const Node &node)
        {
            if (node.kind != Node::Kind::Call)
            {
                return {Lookback{}};
            }
            const std::string &op = node.text;
            if (op == "total_return")
            {
                return {Lookback{0, 1}};
            }
            if (op == "return")
            {
                return {span(node.argument("window"))};
            }
            if (op == "momentum")
            {
                return {span(node.argument("lookback"))};
            }
            if (op == "market_equity")
            {
                return {span(node.argument("lag"))};
            }
            if (op == "shrunk_beta")
            {
                // The three-day returns of the correlation start two days
                // before its window.
                const auto days = std::max(static_cast<std::int64_t>(node.argument("volatility").number), static_cast<std::int64_t>(node.argument("correlation").number) + 2);
                return {Lookback{0, days}};
            }
            if (op == "ts_momentum")
            {
                Paths out;
                add(out, span(node.argument("lookback")));
                add(out, span(node.argument("window")));
                return out;
            }
            if (op == "volatility" || op == "ewma_volatility" || op == "beta" || op == "residual_volatility" || op == "realized" || op == "ewma" ||
                op == "equal_weight" || is_optimised(op) || op == "risk_parity" || op == "long_short" ||
                op == "rank_weights" || op == "proportional" || op == "betting_against_beta" || op == "stat_arb_residual")
            {
                return {span(node.argument("window"))};
            }
            if (op == "stat_arb_pca")
            {
                return {span(node.argument("correlation"))};
            }
            if (op == "pairs_distance")
            {
                return {span(node.argument("formation"))};
            }
            if (op == "moving_average" || op == "min_dollar_volume")
            {
                return {span(node.argument("window"), 1)};
            }
            if (op == "lag")
            {
                return {span(node.argument("by"))};
            }
            return {Lookback{}};
        }

        // The paths of the signals and scores already walked, by name: a
        // declaration is walked once, however many others refer to it.
        using Walked = std::map<std::string, Paths, std::less<>>;

        Paths walk(const Node &node, const Program &program, Walked &walked)
        {
            if (node.expansion)
            {
                return walk(*node.expansion, program, walked);
            }
            if (node.kind == Node::Kind::Reference)
            {
                if (const auto known = walked.find(node.text); known != walked.end())
                {
                    return known->second;
                }
                for (const std::vector<Declared> *table : {&program.signals, &program.scores})
                {
                    for (const Declared &d : *table)
                    {
                        if (d.name == node.text)
                        {
                            return walked.emplace(d.name, walk(d.expression, program, walked)).first->second;
                        }
                    }
                }
                return {Lookback{}};
            }
            Paths children{Lookback{}};
            for (const auto &[name, value] : node.arguments)
            {
                add(children, walk(value, program, walked));
            }
            for (const Node &item : node.items)
            {
                add(children, walk(item, program, walked));
            }
            // A time series of an expression reads that expression in the
            // past: the lookbacks add up. Anything else reads its arguments
            // on the day, each on a path of its own.
            if (node.kind == Node::Kind::Call && (node.text == "moving_average" || node.text == "lag"))
            {
                return plus(own(node), children);
            }
            if (node.kind == Node::Kind::Call && (node.text == "beta" || node.text == "shrunk_beta"))
            {
                // The first return of the window starts at the close of the
                // day before it; the series is read from the first return on.
                Paths out = own(node);
                add(out, plus({Lookback{0, out.front().days - 1}}, children));
                return out;
            }
            add(children, own(node));
            return children;
        }

        // How deep the evaluation of a node goes, through the signals and the
        // scores it names, whose own depths are given.
        std::size_t depthOf(const Node &node, const std::map<std::string, std::size_t> &declared)
        {
            std::size_t deepest = 0;
            if (node.kind == Node::Kind::Reference)
            {
                const auto found = declared.find(node.text);
                deepest = found == declared.end() ? 0 : found->second;
            }
            if (node.expansion)
            {
                deepest = std::max(deepest, depthOf(*node.expansion, declared));
            }
            for (const auto &[name, value] : node.arguments)
            {
                deepest = std::max(deepest, depthOf(value, declared));
            }
            for (const Node &item : node.items)
            {
                deepest = std::max(deepest, depthOf(item, declared));
            }
            return deepest + 1;
        }

        bool sameText(const std::vector<std::string> &values, const std::string &name)
        {
            return std::find(values.begin(), values.end(), name) != values.end();
        }

        // The decimal text of a number, scaled by a power of ten, read
        // exactly: 0.05% is the closest double to 0.0005, as 5bp is.
        std::optional<double> decimal(const std::string &text, int shift)
        {
            std::string mantissa = text;
            long exponent = 0;
            const std::size_t e = text.find('e');
            if (e != std::string::npos)
            {
                mantissa = text.substr(0, e);
                const std::string tail = text.substr(e + 1);
                const char *begin = tail.data() + (tail[0] == '+' ? 1 : 0);
                if (std::from_chars(begin, tail.data() + tail.size(), exponent).ec != std::errc())
                {
                    return std::nullopt;
                }
            }
            const std::string scaled = mantissa + "e" + std::to_string(exponent + shift);
            double value = 0.0;
            const std::from_chars_result r = std::from_chars(scaled.data(), scaled.data() + scaled.size(), value);
            if (r.ec != std::errc() || r.ptr != scaled.data() + scaled.size() || !std::isfinite(value))
            {
                return std::nullopt;
            }
            return value;
        }

        std::string orList(const std::vector<std::string> &values)
        {
            std::string out;
            for (std::size_t k = 0; k < values.size(); ++k)
            {
                out += (k == 0 ? "" : (k + 1 == values.size() ? " or " : ", ")) + values[k];
            }
            return out;
        }

        std::string suggestion(const std::string &name, const std::vector<std::string> &candidates)
        {
            const std::vector<std::string> near = closest(name, candidates);
            return near.empty() ? "" : " (did you mean " + orList(near) + "?)";
        }

        std::string numberText(double value)
        {
            char buffer[64];
            const std::to_chars_result r = std::to_chars(buffer, buffer + sizeof(buffer), value);
            return std::string(buffer, r.ptr);
        }

        // How a bound is written in a message, in the unit of the parameter.
        std::string boundText(double value, TypeSet accepts)
        {
            if (accepts == static_cast<TypeSet>(Type::Fraction) || (accepts & ~static_cast<TypeSet>(Type::Keyword)) == static_cast<TypeSet>(Type::Fraction))
            {
                return numberText(value * 100.0) + "%";
            }
            if (accepts == static_cast<TypeSet>(Type::Days))
            {
                return numberText(value) + "d";
            }
            return numberText(value);
        }

        const char *const kReservedNames[] = {"universe", "none", "true", "false", "all"};

        struct Symbol
        {
            Type type = Type::Cross;
            Position at;
            bool score = false;
            bool used = false;
            /// Its declaration failed: its uses report nothing more.
            bool broken = false;
        };

        class Checker
        {
          public:
            explicit Checker(const CheckOptions &options)
                : options_(options) {}

            CheckResult run(const Script &script)
            {
                Program program;
                program.title = script.title;
                bool hasSchedule = false;
                bool hasPortfolio = false;
                const bool overOptions = std::any_of(script.declarations.begin(), script.declarations.end(), [](const Declaration &d)
                                                     { return d.kind == DeclarationKind::Underlying || d.kind == DeclarationKind::Options ||
                                                              d.kind == DeclarationKind::Size || d.kind == DeclarationKind::Hedge; });
                OptionLines lines;
                lines.hedge.kind = Node::Kind::Keyword;
                lines.hedge.type = Type::Keyword;
                lines.hedge.text = "none";
                bool hasContract = false;
                bool hasSize = false;
                for (const Declaration &d : script.declarations)
                {
                    switch (d.kind)
                    {
                        case DeclarationKind::Universe:
                            program.universe = d.name;
                            program.universe_at = d.name_at;
                            break;
                        case DeclarationKind::Underlying:
                            lines.underlying = d.name;
                            lines.underlying_at = d.name_at;
                            break;
                        case DeclarationKind::Schedule:
                            if (std::optional<Node> s = schedule(d, overOptions))
                            {
                                (overOptions ? lines.schedule : program.schedule) = std::move(*s);
                                hasSchedule = true;
                            }
                            break;
                        case DeclarationKind::Options:
                            if (d.name != "long" && d.name != "short")
                            {
                                error(d.name_at, "options takes long or short before its contract" + suggestion(d.name, {"long", "short"}));
                            }
                            lines.side = d.name;
                            if (std::optional<Node> c = call(*d.items[0], Context::Options))
                            {
                                lines.contract = std::move(*c);
                                hasContract = true;
                            }
                            break;
                        case DeclarationKind::Size:
                            if (std::optional<Node> z = call(*d.items[0], Context::Size))
                            {
                                lines.size = std::move(*z);
                                hasSize = true;
                            }
                            break;
                        case DeclarationKind::Hedge:
                            if (std::optional<Node> h = call(*d.items[0], Context::Hedge))
                            {
                                lines.hedge = std::move(*h);
                            }
                            break;
                        case DeclarationKind::Signal:
                        case DeclarationKind::Score:
                            declare(d, program);
                            break;
                        case DeclarationKind::Portfolio:
                            if (std::optional<Node> p = call(*d.items[0], Context::Portfolio))
                            {
                                program.portfolio = std::move(*p);
                                hasPortfolio = true;
                            }
                            break;
                        case DeclarationKind::Overlay:
                        case DeclarationKind::Costs:
                        {
                            const bool overlay = d.kind == DeclarationKind::Overlay;
                            std::vector<Node> &into = overlay ? program.overlays : program.costs;
                            for (const auto &item : d.items)
                            {
                                std::optional<Node> n = call(*item, overlay ? Context::Overlay : Context::Cost);
                                if (!n)
                                {
                                    continue;
                                }
                                if (!overOptions && n->text == "fill")
                                {
                                    error(item->at, "fill is the cost of a script over options, which names its 'underlying'");
                                    continue;
                                }
                                // neutral may be given once for each of its kinds.
                                const bool twice = std::any_of(into.begin(), into.end(), [&](const Node &o)
                                                               { return o.text == n->text && (o.text != "neutral" || o.argument("to").text == n->argument("to").text); });
                                if (twice)
                                {
                                    error(item->at, "'" + n->text + (n->text == "neutral" ? "(" + n->argument("to").text + ")" : "") + "' is given twice");
                                    continue;
                                }
                                into.push_back(std::move(*n));
                            }
                            break;
                        }
                        case DeclarationKind::OnUndefined:
                            if (d.name != "fail" && d.name != "hold" && d.name != "cash")
                            {
                                error(d.name_at, "on_undefined takes fail, hold or cash" + suggestion(d.name, {"fail", "hold", "cash"}));
                            }
                            program.on_undefined = d.name;
                            break;
                    }
                }
                // By name, then by kind for neutral: the canonical order.
                const auto byName = [](const Node &a, const Node &b)
                {
                    if (a.text != b.text)
                    {
                        return a.text < b.text;
                    }
                    return a.text == "neutral" && a.argument("to").text < b.argument("to").text;
                };
                std::sort(program.overlays.begin(), program.overlays.end(), byName);
                std::sort(program.costs.begin(), program.costs.end(), byName);

                for (const auto &[name, symbol] : symbols_)
                {
                    if (!symbol.used)
                    {
                        error(symbol.at, std::string("the ") + (symbol.score ? "score" : "signal") + " '" + name +
                                             "' is not used: neither the portfolio, an overlay nor another declaration refers to it");
                    }
                }
                if (overOptions)
                {
                    optionDomain(lines, program.costs, script);
                }
                else if (hasSchedule && hasPortfolio)
                {
                    domain(program);
                }
                std::sort(errors_.begin(), errors_.end(), [](const Diagnostic &a, const Diagnostic &b)
                          { return a.at.line != b.at.line ? a.at.line < b.at.line : a.at.column < b.at.column; });
                CheckResult result;
                if (overOptions)
                {
                    if (errors_.empty() && hasSchedule && hasContract && hasSize && !lines.underlying.empty())
                    {
                        program.options = std::move(lines);
                        result.program = std::move(program);
                    }
                }
                else if (errors_.empty() && hasSchedule && hasPortfolio && !program.universe.empty())
                {
                    // What the target of one day reads, then the window over
                    // which the unscaled portfolio is measured: every path of
                    // the target comes before it, the betas of a neutrality
                    // included.
                    Walked walked;
                    Paths warm = walk(program.portfolio, program, walked);
                    Paths measured{Lookback{}};
                    for (const Node &o : program.overlays)
                    {
                        if (o.text == "volatility_managed" || o.text == "risk_managed")
                        {
                            measured = {span(o.argument("window"))};
                        }
                        else
                        {
                            add(warm, walk(o, program, walked));
                        }
                    }
                    warm = plus(warm, measured);
                    program.warm_up = bound(warm);
                    program.warm_up_paths = std::move(warm);
                    result.program = std::move(program);
                }
                result.errors = std::move(errors_);
                return result;
            }

          private:
            void error(Position at, std::string message) { errors_.push_back({at, std::move(message)}); }

            // ---- Declarations ----

            void declare(const Declaration &d, Program &program)
            {
                const bool score = d.kind == DeclarationKind::Score;
                const char *what = score ? "score" : "signal";
                for (const char *reserved : kReservedNames)
                {
                    if (d.name == reserved)
                    {
                        error(d.name_at, "'" + d.name + "' is a name of the language: choose another name for the " + what);
                        return;
                    }
                }
                if (symbols_.count(d.name) != 0)
                {
                    error(d.name_at, "'" + d.name + "' is already declared, line " + std::to_string(symbols_.at(d.name).at.line));
                    return;
                }
                std::optional<Node> e = expression(*d.items[0]);
                if (!e)
                {
                    // Declared all the same, so that its uses are not reported
                    // as unknown names.
                    symbols_[d.name] = {Type::Cross, d.name_at, score, true, true};
                    return;
                }
                if (score && e->type != Type::Cross)
                {
                    error(e->at, "a score is a cross-section (one value per asset); this is " + type_name(e->type));
                    symbols_[d.name] = {Type::Cross, d.name_at, score, true, true};
                    return;
                }
                if (!score && e->type != Type::Cross && e->type != Type::Series && e->type != Type::Mask)
                {
                    error(e->at, "a signal is a cross-section, a series or a mask; this is " + type_name(e->type));
                    symbols_[d.name] = {Type::Cross, d.name_at, score, true, true};
                    return;
                }
                const std::size_t depth = depthOf(*e, depths_);
                if (depth > kMaxEvaluationDepth)
                {
                    error(d.name_at, "'" + d.name + "' goes through too many other signals: at most " + std::to_string(kMaxEvaluationDepth) +
                                         " levels, one inside the other");
                    symbols_[d.name] = {Type::Cross, d.name_at, score, true, true};
                    return;
                }
                depths_[d.name] = depth;
                symbols_[d.name] = {e->type, d.name_at, score, false};
                (score ? program.scores : program.signals).push_back({d.name, d.name_at, std::move(*e)});
            }

            std::optional<Node> schedule(const Declaration &d, bool options = false)
            {
                const OperatorSpec &spec = *find_operator(options ? "option_schedule" : "schedule", Context::Schedule);
                std::map<std::string, Node> given;
                std::map<std::string, Position> where;
                bool ok = true;
                for (const auto &item : d.items)
                {
                    const Parameter *p = spec.parameter(item->text);
                    if (p == nullptr)
                    {
                        std::vector<std::string> names;
                        for (const Parameter &q : spec.parameters)
                        {
                            names.push_back(q.name);
                        }
                        error(item->at, "unknown schedule item '" + item->text + "'" + suggestion(item->text, names) + ": the items are " + orList(names));
                        ok = false;
                        continue;
                    }
                    if (given.count(p->name) != 0)
                    {
                        error(item->at, "'" + p->name + "' is given twice");
                        ok = false;
                        continue;
                    }
                    std::optional<Node> value;
                    if (p->name == "drift" && !(item->arguments.size() == 1 && item->arguments[0].name.empty() && item->arguments[0].value->kind == ExprKind::Identifier))
                    {
                        value = call(*item, Context::Drift);
                    }
                    else if (item->arguments.size() != 1 || !item->arguments[0].name.empty())
                    {
                        error(item->at, "'" + p->name + "' takes one value, such as " + p->name + " " + example(*p));
                        ok = false;
                        continue;
                    }
                    else
                    {
                        value = argument(*item->arguments[0].value, *p, spec);
                    }
                    if (!value)
                    {
                        ok = false;
                        continue;
                    }
                    where[p->name] = item->at;
                    given.emplace(p->name, std::move(*value));
                }
                if (!ok)
                {
                    return std::nullopt;
                }
                Node node;
                node.kind = Node::Kind::Call;
                node.type = Type::Schedule;
                node.text = spec.name;
                node.at = d.at;
                for (const Parameter &p : spec.parameters)
                {
                    auto found = given.find(p.name);
                    if (found != given.end())
                    {
                        node.arguments.emplace_back(p.name, std::move(found->second));
                        continue;
                    }
                    if (!p.default_value)
                    {
                        error(d.at, options ? "the schedule says when the options are renewed: add roll at_expiry (or roll every(21d))"
                                            : "the schedule says when to rebalance: add rebalance monthly (or weekly, quarterly, every(21d), none)");
                        return std::nullopt;
                    }
                    std::optional<Node> fallback = defaulted(p, spec, d.at);
                    if (!fallback)
                    {
                        return std::nullopt;
                    }
                    node.arguments.emplace_back(p.name, std::move(*fallback));
                }
                std::sort(node.arguments.begin(), node.arguments.end(), [](const auto &a, const auto &b)
                          { return a.first < b.first; });
                return node;
            }

            static std::string example(const Parameter &p)
            {
                if (p.default_value)
                {
                    return *p.default_value;
                }
                if (!p.choices.empty())
                {
                    return p.choices.front();
                }
                return "...";
            }

            // ---- Calls ----

            std::vector<std::string> namesIn(Context context) const
            {
                std::vector<std::string> names;
                for (const OperatorSpec &o : operators())
                {
                    if (o.context == context)
                    {
                        names.push_back(o.name);
                    }
                }
                return names;
            }

            std::optional<Node> defaulted(const Parameter &p, const OperatorSpec &spec, Position at)
            {
                const std::unique_ptr<Expr> e = parse_expression(*p.default_value);
                if (!e)
                {
                    error(at, "internal: the default of '" + p.name + "' of " + spec.name + " does not parse");
                    return std::nullopt;
                }
                std::optional<Node> n = argument(*e, p, spec);
                if (n)
                {
                    relocate(*n, at);
                }
                return n;
            }

            static void relocate(Node &node, Position at)
            {
                node.at = at;
                for (auto &[name, value] : node.arguments)
                {
                    relocate(value, at);
                }
                for (Node &item : node.items)
                {
                    relocate(item, at);
                }
            }

            // `within` given after the call (`rank(x) within sector`) is the
            // argument `within` of the call.
            std::optional<Node> call(const Expr &e, Context context, const Expr *within = nullptr)
            {
                const OperatorSpec *spec = find_operator(e.text, context);
                if (spec == nullptr)
                {
                    for (const OperatorSpec &o : operators())
                    {
                        if (o.name == e.text)
                        {
                            error(e.at, "'" + e.text + "' is " + (o.context == Context::Expression ? std::string("an expression") : "a " + std::string(context_name(o.context))) +
                                            ", it cannot stand here, where " + article(context) + " is expected");
                            return std::nullopt;
                        }
                    }
                    const std::vector<std::string> names = namesIn(context);
                    error(e.at, "unknown " + std::string(context_name(context)) + " '" + e.text + "'" + suggestion(e.text, names) +
                                    (context == Context::Expression ? "" : ": the choices are " + orList(names)));
                    return std::nullopt;
                }
                std::map<std::string, const Expr *> given;
                std::map<std::string, Position> names;
                bool ok = true;
                bool named = false;
                // An argument whose name is unknown is most likely the missing
                // one misspelt: its message says so, the missing one is not
                // reported as well.
                bool misspelt = false;
                std::size_t position = 0;
                for (const Argument &a : e.arguments)
                {
                    const Parameter *p = nullptr;
                    if (a.name.empty())
                    {
                        if (named)
                        {
                            error(a.value->at, "a positional argument comes before the named ones");
                            ok = false;
                            continue;
                        }
                        if (position >= spec->parameters.size())
                        {
                            error(a.value->at, spec->name + " takes " + std::to_string(spec->parameters.size()) + " argument" +
                                                   (spec->parameters.size() == 1 ? "" : "s") + signature(*spec));
                            ok = false;
                            continue;
                        }
                        p = &spec->parameters[position++];
                    }
                    else
                    {
                        named = true;
                        p = spec->parameter(a.name);
                        if (p == nullptr)
                        {
                            std::vector<std::string> all;
                            for (const Parameter &q : spec->parameters)
                            {
                                all.push_back(q.name);
                            }
                            error(a.name_at, spec->name + " has no argument '" + a.name + "'" + suggestion(a.name, all) + signature(*spec));
                            ok = false;
                            misspelt = true;
                            continue;
                        }
                    }
                    if (given.count(p->name) != 0)
                    {
                        error(a.name.empty() ? a.value->at : a.name_at, "'" + p->name + "' of " + spec->name + " is given twice");
                        ok = false;
                        continue;
                    }
                    given[p->name] = a.value.get();
                }
                if (within != nullptr)
                {
                    if (spec->parameter("within") == nullptr)
                    {
                        error(within->at, spec->name + " is not taken within groups: 'within' applies to rank, zscore, winsorize, demean, top, bottom and quantile");
                        ok = false;
                    }
                    else if (given.count("within") != 0)
                    {
                        error(within->at, "'within' of " + spec->name + " is given twice");
                        ok = false;
                    }
                }
                Node node;
                node.kind = Node::Kind::Call;
                node.text = spec->name;
                node.at = e.at;
                node.type = spec->result;
                for (const Parameter &p : spec->parameters)
                {
                    std::optional<Node> value;
                    if (p.name == "within" && within != nullptr)
                    {
                        value = Node{};
                        value->kind = Node::Kind::Group;
                        value->type = Type::Group;
                        value->text = within->text;
                        value->at = within->at;
                    }
                    else if (given.count(p.name) != 0)
                    {
                        value = argument(*given[p.name], p, *spec);
                    }
                    else if (p.default_value)
                    {
                        value = defaulted(p, *spec, e.at);
                    }
                    else if (misspelt)
                    {
                        ok = false;
                    }
                    else
                    {
                        error(e.at, spec->name + " needs '" + p.name + "': " + p.description + (p.paper.empty() ? "" : " (" + p.paper + ")") + signature(*spec));
                        ok = false;
                        continue;
                    }
                    if (!value)
                    {
                        ok = false;
                        continue;
                    }
                    if (spec->result_follows_x && p.name == "x")
                    {
                        node.type = value->type;
                    }
                    node.arguments.emplace_back(p.name, std::move(*value));
                }
                if (!ok)
                {
                    return std::nullopt;
                }
                std::sort(node.arguments.begin(), node.arguments.end(), [](const auto &a, const auto &b)
                          { return a.first < b.first; });
                if (!spec->available())
                {
                    error(e.at, spec->name + " is not available yet: it comes with " + spec->runs_in + " (issue " + spec->issue + ")");
                }
                rules(node);
                node.expansion = expand(node);
                return node;
            }

            static std::string article(Context context)
            {
                switch (context)
                {
                    case Context::Expression:
                        return "an expression";
                    case Context::Overlay:
                    case Context::Estimator:
                        return std::string("an ") + context_name(context);
                    default:
                        return std::string("a ") + context_name(context);
                }
            }

            static std::string signature(const OperatorSpec &spec)
            {
                std::string out = ": " + spec.name + "(";
                for (std::size_t k = 0; k < spec.parameters.size(); ++k)
                {
                    const Parameter &p = spec.parameters[k];
                    out += (k == 0 ? "" : ", ") + p.name + (p.default_value ? "=" + *p.default_value : "");
                }
                return out + ")";
            }

            // The checks of one operator that bind several of its arguments.
            void rules(const Node &node)
            {
                const std::string &op = node.text;
                if (op == "momentum")
                {
                    const Node &lookback = node.argument("lookback");
                    const Node &skip = node.argument("skip");
                    if (lookback.type == skip.type && skip.number >= lookback.number)
                    {
                        error(skip.at, "the skipped period must be shorter than the lookback");
                    }
                }
                if (op == "quantile" && node.argument("k").number > node.argument("of").number)
                {
                    error(node.argument("k").at, "there are only " + numberText(node.argument("of").number) + " quantiles");
                }
                if ((op == "top" || op == "bottom") && node.arguments.size() > 0)
                {
                    sizeRule(node.argument("size"));
                }
                if (op == "spread")
                {
                    // A window of n days holds n - 1 pairs of days.
                    const Node &window = node.argument("window");
                    const Node &pairs = node.argument("min_pairs");
                    if (pairs.number > window.number - 1.0)
                    {
                        error(window.at, "a window of " + numberText(window.number) + " days holds " + numberText(window.number - 1.0) +
                                             " pairs of days, and min_pairs asks for " + numberText(pairs.number));
                    }
                }
                if (op == "every" && !node.argument("anchor").is_none() && !parse_date(node.argument("anchor").text))
                {
                    error(node.argument("anchor").at, "the anchor \"" + node.argument("anchor").text + "\" is not a date: write it \"YYYY-MM-DD\"");
                }
                if (op == "drift" && node.argument("absolute").is_none() && node.argument("relative").is_none())
                {
                    error(node.at, "a drift band needs an absolute or a relative width: drift(absolute=5%) or drift(relative=25%)");
                }
                if (is_optimised(op))
                {
                    const Node &low = node.argument("min_weight");
                    const Node &high = node.argument("max_weight");
                    if (low.number > high.number)
                    {
                        error(low.at, "the minimum weight is above the maximum");
                    }
                    if (low.number < 0.0 && !options_.allow_short)
                    {
                        error(low.at, "a negative minimum weight is a short position: the run must allow short selling (allow_short)");
                    }
                }
                if ((op == "target_volatility" || op == "volatility_managed" || op == "risk_managed") && node.argument("max_gross").number > 1.0 &&
                    !options_.allow_borrowing)
                {
                    error(node.argument("max_gross").at, "a gross exposure above 100% borrows: the run must allow borrowing (allow_borrowing)");
                }
                if (op == "long_short" && !node.argument("short").is_none())
                {
                    const Node &longLeg = node.argument("long");
                    const Node &shortLeg = node.argument("short");
                    if (!options_.allow_short)
                    {
                        error(shortLeg.at, "a short leg sells short: the run must allow short selling (allow_short)");
                    }
                    if (longLeg.text == shortLeg.text)
                    {
                        error(shortLeg.at, "the legs are chosen at opposite ends of the score: with long=" + longLeg.text + ", write short=" +
                                               (longLeg.text == "top" ? "bottom" : "top"));
                    }
                    const Node &a = longLeg.argument("size");
                    const Node &b = shortLeg.argument("size");
                    if (a.type == Type::Fraction && b.type == Type::Fraction && a.number + b.number > 1.0)
                    {
                        error(shortLeg.at, "the legs overlap: together they take more than 100% of the assets");
                    }
                }
                if (op == "pairs_distance" && node.argument("formation").type == Type::Days && node.argument("formation").number < 2.0)
                {
                    error(node.argument("formation").at, "the standard deviation of a pair needs at least 2 daily returns: write formation=2d or more");
                }
                if (op == "stat_arb_residual" || op == "stat_arb_pca")
                {
                    const bool components = op == "stat_arb_pca";
                    for (const char *table : {"sectors", "hedges"})
                    {
                        if (components && std::string(table) == "sectors")
                        {
                            continue;
                        }
                        const Node &group = node.argument(table);
                        if (group.kind != Node::Kind::Group || group.text == "universe")
                        {
                            error(group.at, std::string("'") + table + "' of " + op + " is a table of 'groups', such as " + (components ? "market_etf" : "sector"));
                        }
                    }
                    if (!components && node.argument("sectors").text == node.argument("hedges").text)
                    {
                        error(node.argument("hedges").at, "'sectors' and 'hedges' are two tables: an asset that stands for a sector is not a stock of it");
                    }
                    if (components)
                    {
                        const Node &window = node.argument("window");
                        const Real least = node.argument("components").number + 4.0;
                        if (window.number < least)
                        {
                            error(window.at, "a regression on that many components needs a window of at least " + std::to_string(static_cast<long long>(least)) + "d");
                        }
                        const Node &correlation = node.argument("correlation");
                        if (correlation.number < window.number)
                        {
                            error(correlation.at, "the correlation matrix reads at least the days of the regressions: correlation must not be below window");
                        }
                    }
                    for (const std::string side : {"long", "short"})
                    {
                        const Node &close = node.argument("close_" + side);
                        if (close.number >= node.argument("open_" + side).number)
                        {
                            error(close.at, "a " + side + " closes nearer to zero than it opens: close_" + side + " must be below open_" + side);
                        }
                    }
                }
                if ((op == "rank_weights" || op == "proportional" || op == "betting_against_beta" || op == "ts_momentum" || op == "pairs_distance" ||
                     op == "stat_arb_residual" || op == "stat_arb_pca") &&
                    node.type == Type::Portfolio && !options_.allow_short)
                {
                    error(node.at, op + " holds a short leg: the run must allow short selling (allow_short)");
                }
                if (op == "betting_against_beta" && !options_.allow_borrowing)
                {
                    error(node.at, "betting_against_beta levers its legs to a beta of one: the run must allow borrowing (allow_borrowing)");
                }
                if (op == "sector_limits")
                {
                    const Node &by = node.argument("by");
                    const Node &low = node.argument("minimum");
                    const Node &high = node.argument("maximum");
                    if (by.kind == Node::Kind::Group && by.text == "universe")
                    {
                        error(by.at, "sector_limits needs the table of 'groups' of the sectors: sector_limits(by=gics, maximum=30%)");
                    }
                    if (low.is_none() && high.is_none())
                    {
                        error(node.at, "sector_limits needs a limit: a maximum, a minimum or both");
                    }
                    else if (!low.is_none() && !high.is_none() && low.number > high.number)
                    {
                        error(low.at, "the minimum weight of a sector is above the maximum");
                    }
                }
                if (op == "neutral")
                {
                    const std::string &to = node.argument("to").text;
                    const Node &by = node.argument("by");
                    if (to == "dollar" && !by.is_none())
                    {
                        error(by.at, "neutral(dollar) takes no 'by': the net weight is the sum of the weights");
                    }
                    if (to == "beta" && (by.is_none() || by.type != Type::Cross))
                    {
                        error(by.is_none() ? node.at : by.at, "neutral(beta) needs the betas: neutral(beta, by=beta(factor(\"market\"), 252d))");
                    }
                    if (to == "sector" && (by.kind != Node::Kind::Group || by.text == "universe"))
                    {
                        error(by.is_none() ? node.at : by.at, "neutral(sector) needs the table of 'groups' of the sectors: neutral(sector, by=gics)");
                    }
                }
            }

            void sizeRule(const Node &size)
            {
                if (size.type == Type::Fraction && size.number > 1.0)
                {
                    error(size.at, "a share of the assets is at most 100%");
                }
                if (size.type == Type::Number && size.number != std::floor(size.number))
                {
                    error(size.at, "a number of assets is whole; for a share, write it with % (10%)");
                }
                else if (size.type == Type::Number && size.number > kMaxWhole)
                {
                    error(size.at, "a number of assets is at most " + numberText(kMaxWhole));
                }
            }

            // ---- Arguments and values ----

            std::optional<Node> number(const Expr &e)
            {
                int shift = 0;
                Type type = Type::Number;
                switch (e.unit)
                {
                    case Unit::None:
                        break;
                    case Unit::Percent:
                        shift = -2;
                        type = Type::Fraction;
                        break;
                    case Unit::BasisPoints:
                        shift = -4;
                        type = Type::Fraction;
                        break;
                    case Unit::Days:
                        type = Type::Days;
                        break;
                    case Unit::Months:
                        type = Type::Months;
                        break;
                    case Unit::Years:
                        type = Type::Months;
                        break;
                }
                std::optional<double> value = decimal(e.text, shift);
                if (!value)
                {
                    error(e.at, "the number " + e.text + " is out of range");
                    return std::nullopt;
                }
                if (e.unit == Unit::Years)
                {
                    *value *= 12.0;
                }
                if ((type == Type::Days || type == Type::Months) && *value != std::floor(*value))
                {
                    error(e.at, "a duration is a whole number of days or months");
                    return std::nullopt;
                }
                if ((type == Type::Days || type == Type::Months) && *value > kMaxWhole)
                {
                    error(e.at, "the duration " + e.text + " is out of range");
                    return std::nullopt;
                }
                Node node;
                node.kind = Node::Kind::Number;
                node.type = type;
                node.number = *value;
                node.at = e.at;
                return node;
            }

            std::optional<Node> argument(const Expr &e, const Parameter &p, const OperatorSpec &owner)
            {
                std::optional<Node> node;
                if (e.kind == ExprKind::Identifier)
                {
                    const auto symbol = symbols_.find(e.text);
                    if (symbol != symbols_.end() && symbol->second.broken)
                    {
                        return std::nullopt;
                    }
                    if (symbol != symbols_.end() && (p.accepts & static_cast<TypeSet>(symbol->second.type)) != 0)
                    {
                        node = expression(e);
                    }
                    else if (accepts(p.accepts, Type::Keyword) && sameText(p.choices, e.text))
                    {
                        node = Node{};
                        node->kind = Node::Kind::Keyword;
                        node->type = Type::Keyword;
                        node->text = e.text;
                        node->at = e.at;
                    }
                    else if (accepts(p.accepts, Type::Group) && symbol == symbols_.end())
                    {
                        node = Node{};
                        node->kind = Node::Kind::Group;
                        node->type = Type::Group;
                        node->text = e.text;
                        node->at = e.at;
                    }
                    else if (symbol == symbols_.end())
                    {
                        std::vector<std::string> candidates = p.choices;
                        for (const auto &[name, s] : symbols_)
                        {
                            candidates.push_back(name);
                        }
                        std::string message = "unknown name '" + e.text + "'" + suggestion(e.text, candidates);
                        if (!p.choices.empty())
                        {
                            message += ": '" + p.name + "' of " + owner.name + " takes " + orList(p.choices) +
                                       (p.accepts == static_cast<TypeSet>(Type::Keyword) ? "" : ", or " + type_names(p.accepts));
                        }
                        else
                        {
                            message += ": declare it with signal " + e.text + " = ... on a line before this one";
                        }
                        error(e.at, message);
                        return std::nullopt;
                    }
                    else
                    {
                        node = expression(e);
                    }
                }
                else if (e.kind == ExprKind::Call && accepts(p.accepts, Type::Estimator))
                {
                    node = call(e, Context::Estimator);
                }
                else if (e.kind == ExprKind::Call && accepts(p.accepts, Type::Calendar))
                {
                    node = call(e, Context::Calendar);
                }
                else if (e.kind == ExprKind::Call && accepts(p.accepts, Type::Drift))
                {
                    node = call(e, Context::Drift);
                }
                else
                {
                    node = expression(e);
                }
                if (!node)
                {
                    return std::nullopt;
                }
                // The run reads the number of the argument itself: an operation
                // has none, and would be read as zero. Checked before the type:
                // an operation on fractions has the type of a plain number.
                if (node->kind == Node::Kind::Operator && node->type == Type::Number && !accepts(p.accepts, Type::Series) &&
                    !accepts(p.accepts, Type::Cross) && (accepts(p.accepts, Type::Number) || accepts(p.accepts, Type::Fraction)))
                {
                    error(e.at, "'" + p.name + "' of " + owner.name + " takes " + (accepts(p.accepts, Type::Number) ? "a number" : "a fraction (10% or 5bp)") +
                                    ", not a calculation: write its result");
                    return std::nullopt;
                }
                if (!accepts(p.accepts, node->type))
                {
                    std::string message = "'" + p.name + "' of " + owner.name + " expects " + type_names(p.accepts);
                    if (!p.choices.empty())
                    {
                        message += (p.accepts == static_cast<TypeSet>(Type::Keyword) ? "" : ", or ") + orList(p.choices);
                    }
                    message += "; this is " + type_name(node->type);
                    if (node->type == Type::Number && accepts(p.accepts, Type::Fraction))
                    {
                        message += ": write a fraction with its unit, " + numberText(node->number * 100.0) + "% rather than " + numberText(node->number);
                    }
                    else if (node->type == Type::Months && accepts(p.accepts, Type::Days))
                    {
                        message += ": this window counts trading days, write it in d";
                    }
                    else if (node->type == Type::Number && (accepts(p.accepts, Type::Days) || accepts(p.accepts, Type::Months)))
                    {
                        message += ": a duration carries its unit, d (trading days) or m (months)";
                    }
                    error(e.at, message);
                    return std::nullopt;
                }
                if (node->kind == Node::Kind::Number)
                {
                    const double v = node->number;
                    const bool low = p.low_open ? v > p.low : v >= p.low;
                    const bool high = p.high_open ? v < p.high : v <= p.high;
                    if (!low || !high)
                    {
                        std::string range;
                        if (std::isfinite(p.low))
                        {
                            range += (p.low_open ? "above " : "at least ") + boundText(p.low, p.accepts);
                        }
                        if (std::isfinite(p.high))
                        {
                            range += (range.empty() ? "" : " and ") + std::string(p.high_open ? "below " : "at most ") + boundText(p.high, p.accepts);
                        }
                        error(e.at, "'" + p.name + "' of " + owner.name + " must be " + range);
                        return std::nullopt;
                    }
                    if (p.integer && v != std::floor(v))
                    {
                        error(e.at, "'" + p.name + "' of " + owner.name + " is a whole number");
                        return std::nullopt;
                    }
                }
                return node;
            }

            // ---- Expressions ----

            static bool numeric(Type t) { return t == Type::Number || t == Type::Fraction || t == Type::Series || t == Type::Cross; }

            static Type broadest(Type a, Type b)
            {
                if (a == Type::Cross || b == Type::Cross)
                {
                    return Type::Cross;
                }
                if (a == Type::Series || b == Type::Series)
                {
                    return Type::Series;
                }
                return Type::Number;
            }

            // Flattens the operands of a commutative operator and sorts them
            // by their canonical text.
            static Node commutative(const std::string &op, Type type, Position at, Node left, Node right)
            {
                Node node;
                node.kind = Node::Kind::Operator;
                node.text = op;
                node.type = type;
                node.at = at;
                for (Node *side : {&left, &right})
                {
                    if (side->kind == Node::Kind::Operator && side->text == op)
                    {
                        for (Node &item : side->items)
                        {
                            node.items.push_back(std::move(item));
                        }
                    }
                    else
                    {
                        node.items.push_back(std::move(*side));
                    }
                }
                std::stable_sort(node.items.begin(), node.items.end(), [](const Node &a, const Node &b)
                                 { return to_json(a) < to_json(b); });
                return node;
            }

            std::optional<Node> expression(const Expr &e)
            {
                switch (e.kind)
                {
                    case ExprKind::Number:
                        return number(e);
                    case ExprKind::String:
                    {
                        Node node;
                        node.kind = Node::Kind::String;
                        node.type = Type::String;
                        node.text = e.text;
                        node.at = e.at;
                        return node;
                    }
                    case ExprKind::Identifier:
                    {
                        const auto symbol = symbols_.find(e.text);
                        if (symbol == symbols_.end())
                        {
                            std::vector<std::string> names;
                            for (const auto &[name, s] : symbols_)
                            {
                                names.push_back(name);
                            }
                            std::string message = "unknown name '" + e.text + "'" + suggestion(e.text, names);
                            if (find_operator(e.text, Context::Expression) != nullptr)
                            {
                                message += ": " + e.text + " is an operator, call it as " + e.text + "(...)";
                            }
                            else
                            {
                                message += ": declare it with signal " + e.text + " = ... on a line before this one";
                            }
                            error(e.at, message);
                            return std::nullopt;
                        }
                        symbol->second.used = true;
                        if (symbol->second.broken)
                        {
                            return std::nullopt;
                        }
                        Node node;
                        node.kind = Node::Kind::Reference;
                        node.type = symbol->second.type;
                        node.text = e.text;
                        node.at = e.at;
                        return node;
                    }
                    case ExprKind::Call:
                        return call(e, Context::Expression);
                    case ExprKind::List:
                    {
                        Node node;
                        node.kind = Node::Kind::List;
                        node.type = Type::StringList;
                        node.at = e.at;
                        for (const Argument &a : e.arguments)
                        {
                            if (a.value->kind != ExprKind::String)
                            {
                                error(a.value->at, "a list holds strings, such as [\"mkt_rf\", \"smb\"]");
                                return std::nullopt;
                            }
                            std::optional<Node> item = expression(*a.value);
                            node.items.push_back(std::move(*item));
                        }
                        if (node.items.empty())
                        {
                            error(e.at, "the list is empty");
                            return std::nullopt;
                        }
                        return node;
                    }
                    case ExprKind::Selection:
                    {
                        std::optional<Node> size = number(*e.left);
                        if (!size)
                        {
                            return std::nullopt;
                        }
                        if (size->type != Type::Fraction && size->type != Type::Number)
                        {
                            error(e.left->at, e.text + " takes a share of the assets (10%) or a number of them (50)");
                            return std::nullopt;
                        }
                        if (!(size->number > 0.0))
                        {
                            error(e.left->at, "the size of a selection must be above 0");
                            return std::nullopt;
                        }
                        sizeRule(*size);
                        Node node;
                        node.kind = Node::Kind::Call;
                        node.type = Type::Selection;
                        node.text = e.text;
                        node.at = e.at;
                        node.arguments.emplace_back("size", std::move(*size));
                        return node;
                    }
                    case ExprKind::Within:
                        if (e.left->kind != ExprKind::Call)
                        {
                            error(e.at, "'within' follows a call, such as rank(mom) within sector");
                            return std::nullopt;
                        }
                        {
                            Expr group;
                            group.text = e.text;
                            group.at = e.at;
                            return call(*e.left, Context::Expression, &group);
                        }
                    case ExprKind::Unary:
                    {
                        std::optional<Node> operand = expression(*e.left);
                        if (!operand)
                        {
                            return std::nullopt;
                        }
                        Node node;
                        node.kind = Node::Kind::Operator;
                        node.at = e.at;
                        if (e.text == "not")
                        {
                            if (operand->type != Type::Mask)
                            {
                                error(e.at, "'not' applies to a mask; this is " + type_name(operand->type));
                                return std::nullopt;
                            }
                            node.text = "not";
                            node.type = Type::Mask;
                        }
                        else
                        {
                            if (operand->kind == Node::Kind::Number && (operand->type == Type::Number || operand->type == Type::Fraction))
                            {
                                operand->number = -operand->number;
                                operand->at = e.at;
                                return operand;
                            }
                            if (operand->type != Type::Cross && operand->type != Type::Series)
                            {
                                error(e.at, "'-' applies to a number, a series or a cross-section; this is " + type_name(operand->type));
                                return std::nullopt;
                            }
                            node.text = "neg";
                            node.type = operand->type;
                        }
                        node.items.push_back(std::move(*operand));
                        return node;
                    }
                    case ExprKind::Binary:
                        return binary(e);
                }
                return std::nullopt;
            }

            std::optional<Node> binary(const Expr &e)
            {
                std::optional<Node> left = expression(*e.left);
                std::optional<Node> right = expression(*e.right);
                if (!left || !right)
                {
                    return std::nullopt;
                }
                const std::string &op = e.text;
                if (op == "and" || op == "or")
                {
                    for (const Node *side : {&*left, &*right})
                    {
                        if (side->type != Type::Mask)
                        {
                            error(side->at, "'" + op + "' joins masks; this is " + type_name(side->type));
                            return std::nullopt;
                        }
                    }
                    return commutative(op, Type::Mask, e.at, std::move(*left), std::move(*right));
                }
                for (const Node *side : {&*left, &*right})
                {
                    if (!numeric(side->type))
                    {
                        error(side->at, "'" + op + "' applies to numbers, series and cross-sections; this is " + type_name(side->type));
                        return std::nullopt;
                    }
                }
                if (op == "<" || op == "<=" || op == ">" || op == ">=")
                {
                    if (left->type != Type::Cross && right->type != Type::Cross)
                    {
                        error(e.at, "a comparison gives a mask: it needs a cross-section on one side");
                        return std::nullopt;
                    }
                    Node node;
                    node.kind = Node::Kind::Operator;
                    node.text = op;
                    node.type = Type::Mask;
                    node.at = e.at;
                    node.items.push_back(std::move(*left));
                    node.items.push_back(std::move(*right));
                    return node;
                }
                const Type type = broadest(left->type, right->type);
                if (op == "+" || op == "*")
                {
                    return commutative(op, type, e.at, std::move(*left), std::move(*right));
                }
                Node node;
                node.kind = Node::Kind::Operator;
                node.text = op;
                node.type = type;
                node.at = e.at;
                node.items.push_back(std::move(*left));
                node.items.push_back(std::move(*right));
                return node;
            }

            // ---- Checks across declarations ----

            // The buy/hold band of Novy-Marx and Velikov (2016, section 5.1)
            // widens the legs of long_short, given as fractions of the
            // ranking, with what is held.
            void band(const Node &portfolio, const Node &o)
            {
                if (portfolio.text != "long_short")
                {
                    error(o.at, "buy_hold_band applies to the legs of long_short: " + portfolio.text + " has no leg chosen on a ranking");
                    return;
                }
                const Node &buy = o.argument("buy");
                const Node &hold = o.argument("hold");
                const auto percent = [](Real x)
                {
                    char text[32];
                    std::snprintf(text, sizeof(text), "%g%%", 100.0 * x);
                    return std::string(text);
                };
                const Node &shortLeg = portfolio.argument("short");
                for (const Node *leg : {&portfolio.argument("long"), &shortLeg})
                {
                    if (leg->is_none())
                    {
                        continue;
                    }
                    const Node &size = leg->argument("size");
                    if (size.type != Type::Fraction)
                    {
                        error(size.at, "buy_hold_band needs the legs as fractions of the ranking (" + leg->text + " 10%), not as a count");
                        return;
                    }
                    if (size.number != buy.number)
                    {
                        error(buy.at, "the buy fraction is the fraction of each leg: " + percent(size.number) + " here, not " + percent(buy.number));
                        return;
                    }
                }
                if (hold.number < buy.number)
                {
                    error(hold.at, "the hold fraction must be at least the buy fraction: an asset leaves a leg later than it enters it");
                }
                else if (!shortLeg.is_none() && buy.number + hold.number > 1.0)
                {
                    error(hold.at, "with a short leg, buy and hold together take at most 100% of the ranking: otherwise an asset held in one leg "
                                   "could be bought into the other");
                }
            }

            // The checks of a script over options that its operators' signatures
            // cannot say (blueprint/wp/B18-option-strategies.md, section 5.6).
            void optionDomain(const OptionLines &lines, const std::vector<Node> &costs, const Script &script)
            {
                const Position costsAt = [&]
                {
                    for (const Declaration &d : script.declarations)
                    {
                        if (d.kind == DeclarationKind::Costs)
                        {
                            return d.at;
                        }
                    }
                    return Position{};
                }();
                bool fill = false;
                for (const Node &c : costs)
                {
                    if (c.text == "fill")
                    {
                        fill = true;
                    }
                    else
                    {
                        error(c.at, "'" + c.text + "' is a cost of a script over assets; the options of this script pay fill(half_spread=...)");
                    }
                }
                if (!fill)
                {
                    error(costsAt.line == 0 ? lines.underlying_at : costsAt,
                          "a script over options declares its fill: costs fill(half_spread=50%) pays half of the quoted half-spread; there is no default");
                }
                if (lines.contract.kind != Node::Kind::Call)
                {
                    return;
                }
                const Node &contract = lines.contract;
                const std::string &rule = contract.argument("strike").text;
                const Node &value = contract.argument("value");
                const Node &within = contract.argument("within");
                if (rule == "moneyness")
                {
                    if (value.is_none() || value.type != Type::Fraction || !(value.number > 0.0))
                    {
                        error(value.is_none() ? contract.at : value.at, "strike=moneyness takes the moneyness as a positive fraction: value=95%");
                    }
                }
                else if (rule == "delta")
                {
                    const bool isCall = contract.text == "call";
                    if (value.is_none() || value.type != Type::Number)
                    {
                        error(value.is_none() ? contract.at : value.at, std::string("strike=delta takes the target delta as a number: value=") +
                                                                            (isCall ? "0.25" : "-0.25"));
                    }
                    else if (contract.text != "straddle" &&
                             !(isCall ? value.number > 0.0 && value.number < 1.0 : value.number < 0.0 && value.number > -1.0))
                    {
                        error(value.at, std::string("the delta of a ") + contract.text + " lies in " + (isCall ? "(0, 1)" : "(-1, 0)"));
                    }
                    if (within.is_none())
                    {
                        error(contract.at, "strike=delta needs the largest gap to the target it accepts: within=0.05");
                    }
                }
                else
                {
                    if (!value.is_none())
                    {
                        error(value.at, "strike=" + rule + " takes no value");
                    }
                }
                if (rule != "delta" && !within.is_none())
                {
                    error(within.at, "within is for strike=delta");
                }
                if (lines.size.kind == Node::Kind::Call)
                {
                    const std::string &size = lines.size.text;
                    const bool shortCall = lines.side == "short" && contract.text == "call";
                    if ((size == "collateral" || size == "collateral_with_premium") && !(lines.side == "short" && contract.text == "put"))
                    {
                        error(lines.size.at, size + " sizes short puts only; use " + (shortCall ? "covered(...)" : "notional(...) or contracts(...)"));
                    }
                    else if (size == "covered" && !shortCall)
                    {
                        error(lines.size.at, "covered sizes short calls only: it holds the underlying they are written on");
                    }
                    else if (shortCall && size != "covered")
                    {
                        error(lines.size.at, "a short call is covered by the underlying: size covered(100%)");
                    }
                }
                if (lines.schedule.kind == Node::Kind::Call)
                {
                    const Node &roll = lines.schedule.argument("roll");
                    if (roll.kind == Node::Kind::Call && !roll.argument("anchor").is_none())
                    {
                        error(roll.argument("anchor").at, "the roll of options counts its days from each opening: every() takes no anchor here");
                    }
                }
            }

            // A pair closes on the day it crosses, whatever the weights are, and
            // its formation days are those of the calendar (ADR-022, points 3
            // and 7): nothing else may move a weight or hold a trade back.
            void pairsDomain(const Program &program)
            {
                for (const Node &o : program.overlays)
                {
                    error(o.at, o.text + " does not apply to pairs_distance: the size of a leg is fixed when its pair opens, and nothing may hold back its "
                                         "closing");
                }
                const Node &drift = program.schedule.argument("drift");
                if (!drift.is_none())
                {
                    error(drift.at, "drift does not apply to pairs_distance: a leg grows with its own return until its pair closes");
                }
                for (const char *name : {"cooldown", "min_trade"})
                {
                    const Node &value = program.schedule.argument(name);
                    if (value.number != 0.0)
                    {
                        error(value.at, std::string(name) + " does not apply to pairs_distance: it could hold back the closing of a pair");
                    }
                }
                const Node &rebalance = program.schedule.argument("rebalance");
                if (rebalance.is_none())
                {
                    error(rebalance.at, "pairs_distance forms its pairs on a calendar: it needs a rebalancing calendar");
                }
                else if (rebalance.kind == Node::Kind::Call && rebalance.argument("anchor").is_none())
                {
                    error(rebalance.at, "pairs_distance needs the anchor of every(...), the first formation date: every(21d, anchor=\"2015-01-02\"); without "
                                        "one the pairs would depend on the first date of the data");
                }
            }

            // sector_limits and max_turnover are constraints of an
            // optimisation: nothing may move the weights after it (ADR-027).
            void constraint(const Program &program, const Node &o)
            {
                if (!is_optimised(program.portfolio.text))
                {
                    error(o.at, o.text + " is a constraint of an optimisation: it applies to minimum_variance, maximum_sharpe, mean_variance and "
                                         "black_litterman, not to " +
                                    program.portfolio.text);
                    return;
                }
                const bool turnover = o.text == "max_turnover";
                for (const Node &other : program.overlays)
                {
                    const std::string &name = other.text;
                    const bool moves = name == "overlapping" || ((name == "volatility_cap" || name == "risk_contribution_cap") &&
                                                                 other.argument("action").text == "redistribute");
                    const bool trades = name == "target_volatility" || name == "volatility_managed" || name == "risk_managed" || name == "volatility_cap" ||
                                        name == "risk_contribution_cap" || name == "max_gross";
                    if (moves || (turnover && trades))
                    {
                        error(o.at, o.text + " does not go with " + name + ", which " + (turnover ? "changes what is traded" : "moves weight between the sectors") +
                                        " after the optimisation");
                    }
                }
                const Node &drift = program.schedule.argument("drift");
                if (turnover && !drift.is_none() && drift.argument("action").text != "reestimate")
                {
                    error(drift.at, "a drift band that trades back to the target could trade more than max_turnover: write action=reestimate");
                }
            }

            // The residuals are read every day and a position closes on its
            // s-score, whatever the weights are (ADR-026).
            void residualsDomain(const Program &program)
            {
                const std::string &op = program.portfolio.text;
                for (const Node &o : program.overlays)
                {
                    error(o.at, o.text + " does not apply to " + op +
                                    ": the size of a position is fixed when it opens, and nothing may hold back its "
                                    "closing");
                }
                const Node &drift = program.schedule.argument("drift");
                if (!drift.is_none())
                {
                    error(drift.at, "drift does not apply to " + op + ": a leg grows with its own return until its position closes");
                }
                for (const char *name : {"cooldown", "min_trade"})
                {
                    const Node &value = program.schedule.argument(name);
                    if (value.number != 0.0)
                    {
                        error(value.at, std::string(name) + " does not apply to " + op + ": it could hold back the closing of a position");
                    }
                }
                const Node &rebalance = program.schedule.argument("rebalance");
                if (!rebalance.is_none())
                {
                    error(rebalance.at, op + " reads its residuals after every close and trades when one crosses a threshold: it takes no calendar, "
                                             "write rebalance none");
                }
            }

            void domain(const Program &program)
            {
                const Node &portfolio = program.portfolio;
                if (portfolio.text == "stat_arb_residual" || portfolio.text == "stat_arb_pca")
                {
                    residualsDomain(program);
                    return;
                }
                if (portfolio.text == "pairs_distance")
                {
                    pairsDomain(program);
                    return;
                }
                const Node &rebalance = program.schedule.argument("rebalance");
                const Node *estimator = nullptr;
                bool risk = false;
                const Node *scaling = nullptr;
                for (const Node &o : program.overlays)
                {
                    if (o.text == "target_volatility" || o.text == "volatility_managed" || o.text == "risk_managed")
                    {
                        if (scaling != nullptr)
                        {
                            error(o.at, "the exposure is set once: " + scaling->text + " and " + o.text + " both scale the portfolio");
                        }
                        scaling = &o;
                    }
                    if ((o.text == "volatility_managed" || o.text == "risk_managed") && rebalance.is_none())
                    {
                        error(o.at, o.text + " measures the unscaled portfolio between its rebalancings: it needs a rebalancing calendar");
                    }
                    if (o.text == "buy_hold_band")
                    {
                        band(portfolio, o);
                        continue;
                    }
                    if (o.text == "overlapping")
                    {
                        if (rebalance.is_none())
                        {
                            error(o.at, "overlapping portfolios are formed on a calendar: it needs a rebalancing calendar");
                        }
                        const Node &band = program.schedule.argument("drift");
                        if (!band.is_none() && band.argument("action").text == "reestimate")
                        {
                            error(o.at, "overlapping portfolios are formed on the calendar only: a drift band cannot form a new one (action reestimate)");
                        }
                        continue;
                    }
                    if ((o.text == "neutral" || o.text == "max_weight") && (portfolio.text == "betting_against_beta" || portfolio.text == "ts_momentum"))
                    {
                        error(o.at, portfolio.text == "betting_against_beta"
                                        ? o.text + " does not apply to betting_against_beta: its legs at a beta of one already make it beta neutral, "
                                                   "and levering them moves every weight"
                                        : o.text + " does not apply to ts_momentum: each position is sized on its own volatility");
                        continue;
                    }
                    if (o.text == "neutral")
                    {
                        const std::string &to = o.argument("to").text;
                        const std::string &p = portfolio.text;
                        const bool signal = p == "rank_weights" || p == "proportional" || (p == "long_short" && !portfolio.argument("short").is_none());
                        if (p == "minimum_variance" || p == "mean_variance")
                        {
                            if (to != "beta")
                            {
                                error(o.at, std::string("a ") + (p == "minimum_variance" ? "minimum" : "mean") + "-variance portfolio invests 100%: it can be beta neutral, not " + to + " neutral");
                            }
                        }
                        else if (p == "long_short" && portfolio.argument("short").is_none())
                        {
                            error(o.at, "a long leg alone cannot be neutral at its gross exposure: add a short leg");
                        }
                        else if (!signal)
                        {
                            error(o.at, p + " cannot be made neutral: only long_short with a short leg, rank_weights, proportional, or minimum_variance and "
                                            "mean_variance for the beta");
                        }
                        continue;
                    }
                    if (o.text == "max_weight")
                    {
                        if (portfolio.text == "risk_parity")
                        {
                            error(o.at, "risk parity takes no bounds: a bounded portfolio does not have equal risk contributions");
                        }
                        else if (is_optimised(portfolio.text) && portfolio.argument("max_weight").number != 1.0)
                        {
                            error(o.at, "the maximum weight is given twice: in the portfolio and in this overlay");
                        }
                        else if (is_optimised(portfolio.text) &&
                                 portfolio.argument("min_weight").number > o.argument("maximum").number)
                        {
                            error(o.argument("maximum").at, "the maximum weight is below the minimum weight of the portfolio");
                        }
                        continue;
                    }
                    if (o.text == "sector_limits" || o.text == "max_turnover")
                    {
                        constraint(program, o);
                        continue;
                    }
                    if (o.text != "target_volatility" && o.text != "volatility_cap" && o.text != "risk_contribution_cap")
                    {
                        continue;
                    }
                    risk = true;
                    const Node &e = o.argument("estimator");
                    if (estimator != nullptr && to_json(*estimator) != to_json(e))
                    {
                        error(e.at, "the risk overlays share one volatility estimator: give them the same");
                    }
                    estimator = &e;
                    if (e.argument("window").number > portfolio.argument("window").number)
                    {
                        error(e.at, "the window of the estimator is longer than the estimation window of the portfolio (" +
                                        numberText(portfolio.argument("window").number) + "d)");
                    }
                    const bool shorts = (is_optimised(portfolio.text) && portfolio.argument("min_weight").number < 0.0) ||
                                        portfolio.text == "rank_weights" || portfolio.text == "proportional" || portfolio.text == "betting_against_beta" ||
                                        portfolio.text == "ts_momentum" || (portfolio.text == "long_short" && !portfolio.argument("short").is_none());
                    if (o.text != "target_volatility" && (o.text == "risk_contribution_cap" || o.argument("action").text == "redistribute") && shorts)
                    {
                        error(o.at, "the risk-contribution cap and the redistribution of a capped weight apply to long portfolios only");
                    }
                }
                if (portfolio.text == "ts_momentum" && !options_.allow_borrowing)
                {
                    const auto cap = std::find_if(program.overlays.begin(), program.overlays.end(), [](const Node &o)
                                                  { return o.text == "max_gross"; });
                    if (cap == program.overlays.end() || cap->argument("maximum").number > 1.0)
                    {
                        error(portfolio.at, "ts_momentum sizes each position on its volatility and can hold more than its capital: the run must allow "
                                            "borrowing (allow_borrowing), or the script cap the gross exposure with max_gross(100%)");
                    }
                }
                const bool drift = !program.schedule.argument("drift").is_none();
                if (rebalance.is_none() && !drift && !risk)
                {
                    error(rebalance.at, "a portfolio without a rebalancing calendar needs a trigger (drift or a risk overlay), or it is never rebalanced");
                }
            }

            CheckOptions options_;
            std::map<std::string, Symbol> symbols_;
            std::map<std::string, std::size_t> depths_;
            std::vector<Diagnostic> errors_;
        };

    } // namespace

    Lookback lookback_of(const Node &node, const Program &program)
    {
        Walked walked;
        return bound(walk(node, program, walked));
    }

    CheckResult check(const Script &script, const CheckOptions &options)
    {
        return Checker(options).run(script);
    }

    CheckResult compile(std::string_view text, const CheckOptions &options)
    {
        ParseResult parsed = parse(text);
        if (!parsed.errors.empty())
        {
            CheckResult result;
            result.errors = std::move(parsed.errors);
            return result;
        }
        return check(parsed.script, options);
    }

} // namespace quantBacktest::script
