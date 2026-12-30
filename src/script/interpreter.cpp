#include "quantBacktest/script/interpreter.hpp"

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/script/operators.hpp"
#include "quantBacktest/script/strategy_script.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <tuple>

namespace quantBacktest::script
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr std::int64_t kBefore = -1;

        std::string located(Position at, const std::string &message)
        {
            return format(Diagnostic{at, message});
        }

        // The fundamentals of one name, sorted by asset then filing date.
        struct Filings
        {
            std::string name;
            // Per asset: the filing dates and values, in order.
            std::vector<std::vector<Date>> filed;
            std::vector<std::vector<Real>> value;
        };

        // The groups of one name: one per asset, or a row of them per date.
        struct Groups
        {
            std::span<const std::int64_t> group;
            bool by_date = false;
        };

        // The returns of one factor: one per day of the market or, `dated`,
        // the values published for each day with the date of publication.
        struct Factor
        {
            struct Published
            {
                Index day = 0;
                Date available = 0;
                Real value = kNaN;
            };

            std::span<const Real> values;
            bool dated = false;
            // Sorted by day, then by date of publication; those of day k are
            // at offsets[k] to offsets[k + 1].
            std::vector<Published> published;
            std::vector<Index> offsets;

            // The return of day k as known on the date `known`.
            Real at(Index k, Date known) const
            {
                if (!dated)
                {
                    return values[k];
                }
                for (Index j = offsets[k + 1]; j-- > offsets[k];)
                {
                    if (published[j].available <= known)
                    {
                        return published[j].value;
                    }
                }
                return kNaN;
            }
        };

        Factor published(const FactorSeries &f, std::span<const Date> dates)
        {
            if (f.dates.size() != f.values.size() || f.available.size() != f.values.size())
            {
                throw Error("the factor \"" + f.name + "\" needs as many dates, values and availability dates");
            }
            Factor out;
            out.dated = true;
            for (Index j = 0; j < f.values.size(); ++j)
            {
                if (f.available[j] < f.dates[j])
                {
                    throw Error("the factor \"" + f.name + "\" has a value of " + format_date(f.dates[j]) + " available from " + format_date(f.available[j]) +
                                ", before its own day");
                }
                if (dates.empty() || f.dates[j] < dates.front() || f.dates[j] > dates.back() || f.available[j] > dates.back())
                {
                    continue; // never read on these dates
                }
                const auto day = std::lower_bound(dates.begin(), dates.end(), f.dates[j]);
                if (*day != f.dates[j])
                {
                    throw Error("the factor \"" + f.name + "\" has a value of " + format_date(f.dates[j]) +
                                ", which is not a date of the market: no return of an asset is aligned on it");
                }
                out.published.push_back({static_cast<Index>(day - dates.begin()), f.available[j], f.values[j]});
            }
            std::stable_sort(out.published.begin(), out.published.end(), [](const Factor::Published &a, const Factor::Published &b)
                             { return a.day != b.day ? a.day < b.day : a.available < b.available; });
            out.offsets.assign(dates.size() + 1, 0);
            for (Index j = 0; j < out.published.size(); ++j)
            {
                const Factor::Published &p = out.published[j];
                if (j > 0 && out.published[j - 1].day == p.day && out.published[j - 1].available == p.available)
                {
                    throw Error("the factor \"" + f.name + "\" holds two values of " + format_date(dates[p.day]) + " available from " + format_date(p.available));
                }
                ++out.offsets[p.day + 1];
            }
            std::partial_sum(out.offsets.begin(), out.offsets.end(), out.offsets.begin());
            return out;
        }

        // The tables of `ScriptData`, checked and indexed once.
        // Their columns are those of the data, read through
        // `MarketView::table_column`, never by an index of the view.
        struct Prepared
        {
            Index assets = 0;
            std::map<std::string, Filings> fundamentals;
            std::map<std::string, Factor> factors;
            std::map<std::string, Groups> groups;
            std::map<std::string, std::span<const std::uint8_t>> universes;
        };

        template <class Table>
        std::string namesOf(const std::map<std::string, Table> &tables)
        {
            std::string out;
            for (const auto &[name, table] : tables)
            {
                out += (out.empty() ? "" : ", ") + ("\"" + name + "\"");
            }
            return out.empty() ? "none" : out;
        }

        // `dates` are those of the market. The tables must have their length
        // if `whole`; otherwise it is not checked (an evaluation on one view).
        Prepared prepare(const ScriptData &data, Index assets, std::span<const Date> dates, bool whole)
        {
            const std::optional<Index> days = whole ? std::optional<Index>(dates.size()) : std::nullopt;
            Prepared p;
            p.assets = assets;
            for (const FundamentalTable &t : data.fundamentals)
            {
                if (t.asset.size() != t.filed.size() || t.asset.size() != t.value.size())
                {
                    throw Error("the fundamentals \"" + t.name + "\" need as many assets, filing dates and values");
                }
                if (p.fundamentals.count(t.name) != 0)
                {
                    throw Error("the fundamentals \"" + t.name + "\" are given twice");
                }
                Filings f;
                f.name = t.name;
                f.filed.resize(assets);
                f.value.resize(assets);
                std::vector<Index> order(t.asset.size());
                std::iota(order.begin(), order.end(), Index{0});
                std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                                 { return t.asset[a] != t.asset[b] ? t.asset[a] < t.asset[b] : t.filed[a] < t.filed[b]; });
                for (const Index k : order)
                {
                    const Index i = t.asset[k];
                    if (i >= assets)
                    {
                        throw Error("the fundamentals \"" + t.name + "\" name asset " + std::to_string(i) + ", and the market holds " + std::to_string(assets));
                    }
                    if (!f.filed[i].empty() && f.filed[i].back() == t.filed[k])
                    {
                        // Two values filed the same day: which one was known
                        // is not said, and none is chosen for the caller.
                        throw Error("the fundamentals \"" + t.name + "\" hold two values for asset " + std::to_string(i) + " filed on " + format_date(t.filed[k]));
                    }
                    f.filed[i].push_back(t.filed[k]);
                    f.value[i].push_back(t.value[k]);
                }
                p.fundamentals.emplace(t.name, std::move(f));
            }
            for (const FactorSeries &f : data.factors)
            {
                const bool dated = !f.dates.empty() || !f.available.empty();
                if (!dated && days && f.values.size() != *days)
                {
                    throw Error("the factor \"" + f.name + "\" holds " + std::to_string(f.values.size()) + " values for " + std::to_string(*days) + " dates");
                }
                Factor factor;
                factor.values = f.values;
                if (!p.factors.emplace(f.name, dated ? published(f, dates) : std::move(factor)).second)
                {
                    throw Error("the factor \"" + f.name + "\" is given twice");
                }
            }
            for (const GroupTable &g : data.groups)
            {
                if (g.by_date)
                {
                    if (days && g.group.size() != *days * assets)
                    {
                        throw Error("the groups \"" + g.name + "\" must hold one group per date and asset");
                    }
                }
                else if (g.group.size() != assets)
                {
                    throw Error("the groups \"" + g.name + "\" hold " + std::to_string(g.group.size()) + " values for " + std::to_string(assets) + " assets");
                }
                if (g.name == "universe" || !p.groups.emplace(g.name, Groups{g.group, g.by_date}).second)
                {
                    throw Error("the groups \"" + g.name + "\" are given twice, or take the name universe");
                }
            }
            for (const UniverseTable &u : data.universes)
            {
                if (days && u.members.size() != *days * assets)
                {
                    throw Error("the universe \"" + u.name + "\" must hold one flag per date and asset");
                }
                if (u.name == "all" || !p.universes.emplace(u.name, u.members).second)
                {
                    throw Error("the universe \"" + u.name + "\" is given twice, or takes the name all");
                }
            }
            return p;
        }

        // Every name a program reads in the data, with where it is read.
        void requireNames(const Node &node, const Prepared &data, const std::string &op, const std::string &parameter)
        {
            if (node.kind == Node::Kind::String && (op == "fundamental" || op == "market_equity") && data.fundamentals.count(node.text) == 0)
            {
                throw Error(located(node.at, "the data hold no fundamentals \"" + node.text + "\" (given: " + namesOf(data.fundamentals) + ")"));
            }
            if (node.kind == Node::Kind::String && (op == "factor" || op == "residual_volatility") && data.factors.count(node.text) == 0)
            {
                throw Error(located(node.at, "the data hold no factor \"" + node.text + "\" (given: " + namesOf(data.factors) + ")"));
            }
            if (node.kind == Node::Kind::String && op == "membership" && data.universes.count(node.text) == 0)
            {
                throw Error(located(node.at, "the data hold no universe \"" + node.text + "\" (given: " + namesOf(data.universes) + ")"));
            }
            if (node.kind == Node::Kind::Group && node.text != "universe" && data.groups.count(node.text) == 0)
            {
                throw Error(located(node.at, "the data hold no groups \"" + node.text + "\" (given: " + namesOf(data.groups) + ")"));
            }
            (void)parameter;
            if (node.expansion)
            {
                requireNames(*node.expansion, data, "", "");
            }
            for (const auto &[name, value] : node.arguments)
            {
                requireNames(value, data, node.kind == Node::Kind::Call ? node.text : op, name);
            }
            for (const Node &item : node.items)
            {
                requireNames(item, data, op, parameter);
            }
        }

        const Node &declaredIn(const Program &program, std::string_view name)
        {
            for (const std::vector<Declared> *table : {&program.signals, &program.scores})
            {
                for (const Declared &d : *table)
                {
                    if (d.name == name)
                    {
                        return d.expression;
                    }
                }
            }
            throw Error("the script declares no signal or score '" + std::string(name) + "'");
        }

        bool isRegression(const Node &n)
        {
            return n.kind == Node::Kind::Call && (n.text == "beta" || n.text == "shrunk_beta" || n.text == "residual_volatility");
        }

        // The names of the factors a node reads, through the signals it names,
        // each of them read once.
        void factorsRead(const Node &node, const Program &program, const std::string &op, std::set<std::string> &names, std::set<std::string> &visited)
        {
            if (node.kind == Node::Kind::String && (op == "factor" || op == "residual_volatility"))
            {
                names.insert(node.text);
            }
            if (node.kind == Node::Kind::Reference && visited.insert(node.text).second)
            {
                factorsRead(declaredIn(program, node.text), program, "", names, visited);
            }
            if (node.expansion)
            {
                factorsRead(*node.expansion, program, "", names, visited);
                return;
            }
            for (const auto &[name, value] : node.arguments)
            {
                factorsRead(value, program, node.kind == Node::Kind::Call ? node.text : op, names, visited);
            }
            for (const Node &item : node.items)
            {
                factorsRead(item, program, op, names, visited);
            }
        }

        void factorsRead(const Node &node, const Program &program, const std::string &op, std::set<std::string> &names)
        {
            std::set<std::string> visited;
            factorsRead(node, program, op, names, visited);
        }

        // The betas of a beta neutrality or of betting against beta, or null.
        const Node *betasOf(const Program &program)
        {
            if (program.portfolio.text == "betting_against_beta")
            {
                return &program.portfolio.argument("beta");
            }
            for (const Node &o : program.overlays)
            {
                if (o.text == "neutral" && o.argument("to").text == "beta")
                {
                    return &o.argument("by");
                }
            }
            return nullptr;
        }

        bool anyDated(const std::set<std::string> &names, const Prepared &data)
        {
            return std::any_of(names.begin(), names.end(), [&](const std::string &name)
                               { return data.factors.at(name).dated; });
        }

        // The daily returns the regression `n` needs.
        Index regressionDays(const Node &n)
        {
            if (n.text == "shrunk_beta")
            {
                // Those of the volatilities, and the three-day returns of the
                // correlation, which start two days before its window.
                return std::max(static_cast<Index>(n.argument("volatility").number), static_cast<Index>(n.argument("correlation").number) + 2);
            }
            return static_cast<Index>(n.argument("window").number);
        }

        // A value of the evaluator: a number for a series, one per asset for
        // a cross-section or a mask (1 or 0).
        struct Value
        {
            bool scalar = false;
            Real number = kNaN;
            std::vector<Real> values;
        };

        // Evaluates the tree on the view of one day; built for one call, so
        // that the selection holds no state between days.
        class Evaluator
        {
          public:
            Evaluator(const Program &program, const Prepared &data, const MarketView &market, Real periodsPerYear)
                : program_(program), data_(data), market_(market), ppy_(periodsPerYear), assets_(market.assets())
            {
                if (data.assets != market.table_assets())
                {
                    throw Error("the tables of the script describe " + std::to_string(data.assets) + " assets, and the market holds " +
                                std::to_string(market.table_assets()));
                }
                dated_ = std::any_of(data.factors.begin(), data.factors.end(), [](const auto &f)
                                     { return f.second.dated; });
            }

            const Node &declared(std::string_view name) const
            {
                return declaredIn(program_, name);
            }

            Value eval(const Node &node, Index s) { return eval(node, s, s); }

            // The value of day s as known on day `known`, not before s. They
            // differ only for a series that reads a factor published with a
            // lag: a regression on day `known` reads its past values with what
            // has been published since. A cross-section is always the one a
            // desk would have computed on its own day.
            Value eval(const Node &node, Index s, Index known)
            {
                if (!dated_)
                {
                    known = s;
                }
                if (node.expansion)
                {
                    if (node.text == "grinold_alpha")
                    {
                        // Over one horizon, volatility and alpha are both those
                        // of the horizon: sigma sqrt(h / year) x IC x score. Per
                        // year, that times year / h.
                        Value alpha = eval(*node.expansion, s, known);
                        const Real horizons = std::sqrt(ppy_ / node.argument("horizon").number);
                        for (Real &x : alpha.values)
                        {
                            x *= horizons;
                        }
                        return alpha;
                    }
                    return eval(*node.expansion, s, known);
                }
                if (node.kind == Node::Kind::Reference)
                {
                    const auto key = std::make_tuple(node.text, s, known);
                    const auto found = memo_.find(key);
                    if (found != memo_.end())
                    {
                        return found->second;
                    }
                    Value v = eval(declared(node.text), s, known);
                    memo_.emplace(key, v);
                    return v;
                }
                switch (node.kind)
                {
                    case Node::Kind::Number:
                        return scalar(node.number);
                    case Node::Kind::Operator:
                        return operation(node, s, known);
                    case Node::Kind::Call:
                        return call(node, s, known);
                    default:
                        throw Error(located(node.at, "internal: this value cannot be evaluated"));
                }
            }

            // ---- The first day of a decision ----

            // True when every path of the script reads only days inside the
            // data, each on its own, on day s (B11, section 4): the run
            // decides nothing before, and `plan` refuses data that never get
            // there. The window of the assets that can be held is one path,
            // each expression of the portfolio another.
            bool inside(Index s)
            {
                const Node &portfolio = program_.portfolio;
                if (portfolio.text == "pairs_distance")
                {
                    return back(s, portfolio.argument("formation")) >= 0;
                }
                if (portfolio.text == "stat_arb_pca")
                {
                    return back(s, portfolio.argument("correlation")) >= 0;
                }
                if (back(s, portfolio.argument("window")) < 0)
                {
                    return false;
                }
                const auto t = static_cast<std::int64_t>(s);
                for (const auto &[name, value] : portfolio.arguments)
                {
                    if ((name == "where" || name == "score") && !value.is_none() && reach(value, t) < 0)
                    {
                        return false;
                    }
                }
                if (portfolio.text == "ts_momentum" && reach(portfolio, t) < 0)
                {
                    return false;
                }
                const Node *betas = betasOf(program_);
                return betas == nullptr || reach(*betas, t) >= 0;
            }

            // ---- The earliest day a node reads ----

            std::int64_t reach(const Node &node, std::int64_t s)
            {
                if (s < 0)
                {
                    return kBefore;
                }
                const Index day = static_cast<Index>(s);
                if (node.kind == Node::Kind::Reference)
                {
                    const auto key = std::make_pair(node.text, s);
                    if (const auto found = reach_.find(key); found != reach_.end())
                    {
                        return found->second;
                    }
                    const std::int64_t earliest = reach(declared(node.text), s);
                    reach_.emplace(key, earliest);
                    return earliest;
                }
                if (node.expansion)
                {
                    return reach(*node.expansion, s);
                }
                std::int64_t earliest = s;
                const auto child = [&](const Node &n, std::int64_t at)
                { earliest = std::min(earliest, reach(n, at)); };
                if (node.kind == Node::Kind::Operator || node.kind == Node::Kind::List)
                {
                    for (const Node &item : node.items)
                    {
                        child(item, s);
                    }
                    return earliest;
                }
                if (node.kind != Node::Kind::Call)
                {
                    return earliest;
                }
                const std::string &op = node.text;
                if (op == "total_return")
                {
                    return s - 1;
                }
                if (op == "return")
                {
                    return back(day, node.argument("window"));
                }
                if (op == "momentum")
                {
                    return back(day, node.argument("lookback"));
                }
                if (op == "market_equity")
                {
                    return back(day, node.argument("lag"));
                }
                if (isRegression(node) && onPublished(node))
                {
                    // The window ends on the last day whose factor values are
                    // known: it starts earlier than its length says.
                    const std::optional<Sample> sample = sampleOf(node, day, regressionDays(node));
                    if (!sample)
                    {
                        return kBefore;
                    }
                    const auto first = static_cast<std::int64_t>(sample->days.front());
                    return op == "residual_volatility" ? first - 1 : std::min(first - 1, reach(node.argument("to"), first));
                }
                if (op == "volatility" || op == "ewma_volatility" || op == "residual_volatility")
                {
                    return s - static_cast<std::int64_t>(node.argument("window").number);
                }
                if (op == "beta")
                {
                    const std::int64_t w = static_cast<std::int64_t>(node.argument("window").number);
                    return std::min(s - w, reach(node.argument("to"), s - w + 1));
                }
                if (op == "shrunk_beta")
                {
                    const auto w = static_cast<std::int64_t>(regressionDays(node));
                    return std::min(s - w, reach(node.argument("to"), s - w + 1));
                }
                if (op == "ts_momentum")
                {
                    return std::min(back(day, node.argument("lookback")), s - static_cast<std::int64_t>(node.argument("window").number));
                }
                if (op == "moving_average")
                {
                    const std::int64_t first = windowStart(day, node.argument("window"));
                    return first < 0 ? kBefore : reach(node.argument("x"), first);
                }
                if (op == "lag")
                {
                    const std::int64_t at = back(day, node.argument("by"));
                    return at < 0 ? kBefore : reach(node.argument("x"), at);
                }
                if (op == "min_dollar_volume")
                {
                    return s - static_cast<std::int64_t>(node.argument("window").number) + 1;
                }
                for (const auto &[name, value] : node.arguments)
                {
                    child(value, s);
                }
                return earliest;
            }

            // The sizes of time-series momentum on day s (Moskowitz, Ooi and
            // Pedersen 2012, section 2.4 and section 4.1): the sign of the
            // excess return over the lookback, times the target over the
            // ex-ante volatility. That volatility is
            //   sigma^2 = 261 sum_i (1 - delta) delta^i (r_{s-i} - rbar)^2,
            // delta / (1 - delta) the centre of mass, rbar the mean with the
            // same weights, over the daily returns of the window (the weights
            // normalised to one over it): the paper sums to infinity. NaN for
            // an asset without its whole window, or a return of zero.
            Value timeSeriesMomentum(const Node &n, Index s)
            {
                Value out = cross();
                const std::int64_t from = back(s, n.argument("lookback"));
                const auto length = static_cast<Index>(n.argument("window").number);
                if (from < 0 || s < length)
                {
                    return out;
                }
                const Real com = n.argument("center_of_mass").number;
                const Real delta = com / (1.0 + com);
                std::vector<Real> weights(length);
                Real total = 0.0;
                for (Index j = 0; j < length; ++j)
                {
                    // The last return of the window has the largest weight.
                    weights[j] = (1.0 - delta) * std::pow(delta, static_cast<Real>(length - 1 - j));
                    total += weights[j];
                }
                for (Real &w : weights)
                {
                    w /= total;
                }
                Real cash = 1.0;
                for (Index k = static_cast<Index>(from) + 1; k <= s; ++k)
                {
                    cash *= 1.0 + market_.cash_rate(k);
                }
                const Real target = n.argument("target").number;
                for (Index i = 0; i < assets_; ++i)
                {
                    const Real excess = growth(static_cast<Index>(from), s, i) + 1.0 - cash;
                    if (is_missing(excess) || excess == 0.0 || !window(s, length, i, r_))
                    {
                        continue;
                    }
                    Real mean = 0.0;
                    for (Index j = 0; j < length; ++j)
                    {
                        mean += weights[j] * r_[j];
                    }
                    Real variance = 0.0;
                    for (Index j = 0; j < length; ++j)
                    {
                        variance += weights[j] * (r_[j] - mean) * (r_[j] - mean);
                    }
                    const Real sigma = std::sqrt(261.0 * variance);
                    if (sigma > 0.0)
                    {
                        out.values[i] = (excess > 0.0 ? 1.0 : -1.0) * target / sigma;
                    }
                }
                return out;
            }

          private:
            // The days a regression reads and the returns of its factors on
            // them, one vector per factor.
            struct Sample
            {
                std::vector<Index> days;
                std::vector<std::vector<Real>> factors;
            };

            // True when a factor of the regression has availability dates.
            bool onPublished(const Node &n) const
            {
                if (!dated_)
                {
                    return false;
                }
                std::set<std::string> names;
                factorsRead(n, program_, "", names);
                return anyDated(names, data_);
            }

            // The sample of a regression on day s, oldest day first: the
            // `length` days that end on s or, when a factor has availability
            // dates, the last `length` days on which every factor has a value
            // known on s. Nothing when there are not that many days, or when a
            // factor without availability dates has no value on one of them.
            std::optional<Sample> sampleOf(const Node &n, Index s, Index length)
            {
                std::vector<const Factor *> series;
                if (n.text == "residual_volatility")
                {
                    for (const Node &name : n.argument("factors").items)
                    {
                        series.push_back(&data_.factors.at(name.text));
                    }
                }
                const Index count = series.empty() ? 1 : series.size();
                const bool skips = onPublished(n);
                Sample out;
                out.factors.resize(count);
                std::vector<Real> row(count);
                for (Index k = s; k > 0 && out.days.size() < length; --k)
                {
                    for (Index j = 0; j < count; ++j)
                    {
                        row[j] = series.empty() ? eval(n.argument("to"), k, s).number : series[j]->at(k, market_.date(s));
                    }
                    if (std::any_of(row.begin(), row.end(), [](Real x)
                                    { return is_missing(x); }))
                    {
                        if (skips)
                        {
                            continue;
                        }
                        return std::nullopt;
                    }
                    out.days.push_back(k);
                    for (Index j = 0; j < count; ++j)
                    {
                        out.factors[j].push_back(row[j]);
                    }
                }
                if (out.days.size() < length)
                {
                    return std::nullopt;
                }
                std::reverse(out.days.begin(), out.days.end());
                for (std::vector<Real> &factor : out.factors)
                {
                    std::reverse(factor.begin(), factor.end());
                }
                return out;
            }

            // The beta of Frazzini and Pedersen (2014), section 3.1:
            // beta_ts = rho sigma_i / sigma_m, the volatilities those of the
            // daily log returns over `volatility` (sample, n - 1), rho the
            // correlation of the overlapping three-day log returns over
            // `correlation`; then beta = shrink beta_ts + (1 - shrink). NaN
            // without every return of the windows. The paper accepts 120 and
            // 750 valid days; here none may be missing. With a factor published
            // with a lag, the days are the last ones whose values are known.
            Value shrunkBeta(const Node &n, Index s)
            {
                Value out = cross();
                const Index days = regressionDays(n);
                const std::optional<Sample> sample = sampleOf(n, s, days);
                if (!sample)
                {
                    return out;
                }
                const auto volatility = static_cast<Index>(n.argument("volatility").number);
                const auto correlation = static_cast<Index>(n.argument("correlation").number);
                // Daily log returns of the sample, oldest first.
                std::vector<Real> market(days);
                for (Index k = 0; k < days; ++k)
                {
                    const Real m = sample->factors.front()[k];
                    if (!(m > -1.0))
                    {
                        return out;
                    }
                    market[k] = std::log1p(m);
                }
                const auto deviation = [](std::span<const Real> x)
                {
                    const Real mean = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<Real>(x.size());
                    Real squares = 0.0;
                    for (const Real v : x)
                    {
                        squares += (v - mean) * (v - mean);
                    }
                    return std::sqrt(squares / static_cast<Real>(x.size() - 1));
                };
                // Three-day sums ending on each day of the correlation window.
                const auto threeDay = [&](const std::vector<Real> &x)
                {
                    std::vector<Real> out3(correlation);
                    for (Index k = 0; k < correlation; ++k)
                    {
                        const Index end = days - correlation + k;
                        out3[k] = x[end] + x[end - 1] + x[end - 2];
                    }
                    return out3;
                };
                const Real sigmaMarket = deviation(std::span<const Real>(market).last(volatility));
                const std::vector<Real> market3 = threeDay(market);
                const Real shrink = n.argument("shrink").number;
                std::vector<Real> asset(days);
                for (Index i = 0; i < assets_; ++i)
                {
                    if (!returnsOn(sample->days, i, r_))
                    {
                        continue;
                    }
                    bool valid = true;
                    for (Index k = 0; k < days && valid; ++k)
                    {
                        valid = r_[k] > -1.0;
                        asset[k] = valid ? std::log1p(r_[k]) : kNaN;
                    }
                    if (!valid)
                    {
                        continue;
                    }
                    const Real sigmaAsset = deviation(std::span<const Real>(asset).last(volatility));
                    const std::vector<Real> asset3 = threeDay(asset);
                    const Real ma = std::accumulate(market3.begin(), market3.end(), 0.0) / static_cast<Real>(correlation);
                    const Real aa = std::accumulate(asset3.begin(), asset3.end(), 0.0) / static_cast<Real>(correlation);
                    Real cov = 0.0;
                    Real vm = 0.0;
                    Real va = 0.0;
                    for (Index k = 0; k < correlation; ++k)
                    {
                        cov += (asset3[k] - aa) * (market3[k] - ma);
                        vm += (market3[k] - ma) * (market3[k] - ma);
                        va += (asset3[k] - aa) * (asset3[k] - aa);
                    }
                    if (!(vm > 0.0) || !(va > 0.0) || !(sigmaMarket > 0.0))
                    {
                        continue;
                    }
                    const Real rho = cov / std::sqrt(vm * va);
                    out.values[i] = shrink * rho * sigmaAsset / sigmaMarket + (1.0 - shrink);
                }
                return out;
            }

            static Value scalar(Real x)
            {
                Value v;
                v.scalar = true;
                v.number = x;
                return v;
            }

            Value cross() const
            {
                Value v;
                v.values.assign(assets_, kNaN);
                return v;
            }

            Value mask() const
            {
                Value v;
                v.values.assign(assets_, 0.0);
                return v;
            }

            // The day `duration` before day s: trading days counted on the
            // rows, months on the calendar (the last trading day on or before
            // the same day of the month, months earlier). Negative when it is
            // before the first day of the data.
            std::int64_t back(Index s, const Node &duration) const
            {
                const auto n = static_cast<std::int64_t>(duration.number);
                if (duration.type == Type::Days)
                {
                    return static_cast<std::int64_t>(s) - n;
                }
                const Index before = months_before(market_.dates(), s, static_cast<Index>(n));
                return before == npos ? kBefore : static_cast<std::int64_t>(before);
            }

            // The first day of the window that ends on day s: `63d` holds 63
            // days, `3m` the days after the day three months earlier.
            std::int64_t windowStart(Index s, const Node &window) const
            {
                if (window.type == Type::Days)
                {
                    return static_cast<std::int64_t>(s) - static_cast<std::int64_t>(window.number) + 1;
                }
                const std::int64_t before = back(s, window);
                return before < 0 ? kBefore : before + 1;
            }

            Real dailyReturn(Index k, Index i) const
            {
                if (k == 0)
                {
                    return kNaN;
                }
                const Real previous = market_.close(k - 1, i);
                const Real now = market_.close(k, i);
                if (is_missing(previous) || is_missing(now))
                {
                    return kNaN;
                }
                return market_.split_ratio(k, i) * (now + market_.dividend(k, i)) / previous - 1.0;
            }

            // The compounded total return from the close of day a to the close
            // of day b, a <= b.
            Real growth(Index a, Index b, Index i) const
            {
                Real g = 1.0;
                for (Index k = a + 1; k <= b; ++k)
                {
                    g *= 1.0 + dailyReturn(k, i);
                }
                return g - 1.0;
            }

            // The daily total returns of the window that ends on day s.
            bool window(Index s, Index length, Index i, std::vector<Real> &out) const
            {
                out.clear();
                if (s < length)
                {
                    return false;
                }
                for (Index k = s - length + 1; k <= s; ++k)
                {
                    const Real r = dailyReturn(k, i);
                    if (is_missing(r))
                    {
                        return false;
                    }
                    out.push_back(r);
                }
                return true;
            }

            // The daily total returns on the given days.
            bool returnsOn(const std::vector<Index> &days, Index i, std::vector<Real> &out) const
            {
                out.clear();
                for (const Index k : days)
                {
                    const Real r = dailyReturn(k, i);
                    if (is_missing(r))
                    {
                        return false;
                    }
                    out.push_back(r);
                }
                return true;
            }

            // The group of each asset on day s.
            std::vector<std::int64_t> groupsOf(const Node &group, Index s) const
            {
                if (group.text == "universe")
                {
                    return std::vector<std::int64_t>(assets_, 0);
                }
                const Groups &g = data_.groups.at(group.text);
                return market_.table_row<std::int64_t>(g.group, s, -1, g.by_date);
            }

            // The assets of each group that take part in a cross-section on
            // day s: in the universe, in a group, with a defined value.
            std::map<std::int64_t, std::vector<Index>> members(const std::vector<Real> &x, const Node &group, Index s) const
            {
                const std::vector<std::int64_t> ids = groupsOf(group, s);
                std::map<std::int64_t, std::vector<Index>> out;
                for (Index i = 0; i < assets_; ++i)
                {
                    if (ids[i] >= 0 && !is_missing(x[i]) && market_.in_universe(s, i))
                    {
                        out[ids[i]].push_back(i);
                    }
                }
                return out;
            }

            // The assets ordered by value, lowest first, ties by index.
            static void ascending(std::vector<Index> &assets, const std::vector<Real> &x)
            {
                std::stable_sort(assets.begin(), assets.end(), [&](Index a, Index b)
                                 { return x[a] < x[b]; });
            }

            static Index howMany(const Node &size, Index n)
            {
                if (size.type == Type::Fraction)
                {
                    const auto k = static_cast<Index>(std::llround(size.number * static_cast<Real>(n)));
                    return n == 0 ? 0 : std::clamp<Index>(k, 1, n);
                }
                return std::min(static_cast<Index>(size.number), n);
            }

            Value select(const std::vector<Real> &x, const Node &size, bool top, const Node &group, Index s) const
            {
                Value out = mask();
                for (auto &[id, assets] : members(x, group, s))
                {
                    ascending(assets, x);
                    if (top)
                    {
                        std::stable_sort(assets.begin(), assets.end(), [&](Index a, Index b)
                                         { return x[a] > x[b]; });
                    }
                    const Index k = howMany(size, assets.size());
                    for (Index j = 0; j < k; ++j)
                    {
                        out.values[assets[j]] = 1.0;
                    }
                }
                return out;
            }

            Value crossSection(const Node &n, Index s)
            {
                const std::string &op = n.text;
                const std::vector<Real> x = eval(n.argument("x"), s).values;
                Value out = cross();
                if (op == "neutralize" && n.argument("by").kind != Node::Kind::Group)
                {
                    const std::vector<Real> by = eval(n.argument("by"), s).values;
                    std::vector<Index> used;
                    for (Index i = 0; i < assets_; ++i)
                    {
                        if (!is_missing(x[i]) && !is_missing(by[i]) && market_.in_universe(s, i))
                        {
                            used.push_back(i);
                        }
                    }
                    if (used.size() < 3)
                    {
                        return out;
                    }
                    // Least squares of x on a constant and `by`, across the
                    // assets; the residual is what is left.
                    Real mx = 0.0, mb = 0.0;
                    for (const Index i : used)
                    {
                        mx += x[i];
                        mb += by[i];
                    }
                    mx /= static_cast<Real>(used.size());
                    mb /= static_cast<Real>(used.size());
                    Real sxy = 0.0, sxx = 0.0;
                    for (const Index i : used)
                    {
                        sxy += (by[i] - mb) * (x[i] - mx);
                        sxx += (by[i] - mb) * (by[i] - mb);
                    }
                    const Real slope = sxx > 0.0 ? sxy / sxx : 0.0;
                    for (const Index i : used)
                    {
                        out.values[i] = x[i] - mx - slope * (by[i] - mb);
                    }
                    return out;
                }
                const Node &group = n.argument(op == "neutralize" ? "by" : "within");
                for (auto &[id, assets] : members(x, group, s))
                {
                    const auto m = static_cast<Real>(assets.size());
                    Real mean = 0.0;
                    for (const Index i : assets)
                    {
                        mean += x[i] / m;
                    }
                    if (op == "demean" || op == "neutralize")
                    {
                        for (const Index i : assets)
                        {
                            out.values[i] = x[i] - mean;
                        }
                    }
                    else if (op == "zscore")
                    {
                        Real squares = 0.0;
                        for (const Index i : assets)
                        {
                            squares += (x[i] - mean) * (x[i] - mean);
                        }
                        const Real sd = assets.size() > 1 ? std::sqrt(squares / (m - 1.0)) : 0.0;
                        for (const Index i : assets)
                        {
                            out.values[i] = sd > 0.0 ? (x[i] - mean) / sd : kNaN;
                        }
                    }
                    else if (op == "rank")
                    {
                        ascending(assets, x);
                        // Ties share their mean rank.
                        for (Index a = 0; a < assets.size();)
                        {
                            Index b = a;
                            while (b + 1 < assets.size() && x[assets[b + 1]] == x[assets[a]])
                            {
                                ++b;
                            }
                            const Real rank = 0.5 * static_cast<Real>(a + b);
                            for (Index j = a; j <= b; ++j)
                            {
                                out.values[assets[j]] = assets.size() > 1 ? rank / (m - 1.0) : 0.5;
                            }
                            a = b + 1;
                        }
                    }
                    else if (op == "winsorize")
                    {
                        // The p-quantile is the value of rank ceil(p n) among
                        // the n sorted values (the inverse of the empirical
                        // distribution): a value of the data, never an
                        // interpolation.
                        std::vector<Real> sorted;
                        for (const Index i : assets)
                        {
                            sorted.push_back(x[i]);
                        }
                        std::sort(sorted.begin(), sorted.end());
                        const Real p = n.argument("p").number;
                        const auto lowRank = static_cast<Index>(std::max<Real>(1.0, std::ceil(p * m)));
                        const Real low = sorted[std::min(lowRank, assets.size()) - 1];
                        const Real high = sorted[assets.size() - std::min(lowRank, assets.size())];
                        for (const Index i : assets)
                        {
                            out.values[i] = std::clamp(x[i], low, high);
                        }
                    }
                }
                return out;
            }

            Value call(const Node &n, Index s, Index known)
            {
                const std::string &op = n.text;
                Value out = cross();
                std::vector<Real> r;
                if (op == "price" || op == "volume" || op == "dollar_volume")
                {
                    for (Index i = 0; i < assets_; ++i)
                    {
                        const Real close = market_.close(s, i);
                        out.values[i] = op == "price" ? close : (op == "volume" ? market_.volume(s, i) : close * market_.volume(s, i));
                    }
                    return out;
                }
                if (op == "total_return")
                {
                    for (Index i = 0; i < assets_; ++i)
                    {
                        out.values[i] = dailyReturn(s, i);
                    }
                    return out;
                }
                if (op == "return" || op == "momentum")
                {
                    const std::int64_t from = back(s, n.argument(op == "return" ? "window" : "lookback"));
                    const std::int64_t to = op == "return" ? static_cast<std::int64_t>(s) : back(s, n.argument("skip"));
                    if (from < 0 || to < from)
                    {
                        return out;
                    }
                    for (Index i = 0; i < assets_; ++i)
                    {
                        out.values[i] = growth(static_cast<Index>(from), static_cast<Index>(to), i);
                    }
                    return out;
                }
                if (op == "volatility" || op == "ewma_volatility")
                {
                    const auto length = static_cast<Index>(n.argument("window").number);
                    std::vector<Real> weights;
                    if (op == "ewma_volatility")
                    {
                        // RiskMetrics: zero mean, weights decaying by
                        // lambda = 2^(-1 / half-life) per day back, normalised
                        // over the window.
                        const Real lambda = std::pow(0.5, 1.0 / n.argument("halflife").number);
                        Real total = 0.0;
                        for (Index j = 0; j < length; ++j)
                        {
                            weights.push_back(std::pow(lambda, static_cast<Real>(length - 1 - j)));
                            total += weights.back();
                        }
                        for (Real &x : weights)
                        {
                            x /= total;
                        }
                    }
                    for (Index i = 0; i < assets_; ++i)
                    {
                        if (!window(s, length, i, r))
                        {
                            continue;
                        }
                        Real variance = 0.0;
                        if (op == "volatility")
                        {
                            const Real mean = std::accumulate(r.begin(), r.end(), 0.0) / static_cast<Real>(length);
                            for (const Real x : r)
                            {
                                variance += (x - mean) * (x - mean);
                            }
                            variance /= static_cast<Real>(length - 1);
                        }
                        else
                        {
                            for (Index j = 0; j < length; ++j)
                            {
                                variance += weights[j] * r[j] * r[j];
                            }
                        }
                        out.values[i] = std::sqrt(variance * ppy_);
                    }
                    return out;
                }
                if (op == "beta" || op == "residual_volatility")
                {
                    return regression(n, s);
                }
                if (op == "shrunk_beta")
                {
                    return shrunkBeta(n, s);
                }
                if (op == "carry")
                {
                    // Koijen, Moskowitz, Pedersen and Vrugt (2018), section
                    // 2.3: the carry (S - F) / F of a one-month future, the
                    // spot and that future taken on the curve through the two
                    // nearest contracts, log-linear in the time to expiry.
                    // With b = ln(F2 / F1) / (T2 - T1), S / F(1 month) =
                    // exp(-b x 1 month), whatever the day.
                    constexpr Real kMonth = 365.25 / 12.0;
                    for (Index i = 0; i < assets_; ++i)
                    {
                        const CurvePoint p = market_.curve(s, i);
                        if (is_missing(p.near) || is_missing(p.next) || !(p.near > 0.0) || !(p.next > 0.0) || p.next_expiry <= p.near_expiry)
                        {
                            continue;
                        }
                        const auto gap = static_cast<Real>(p.next_expiry - p.near_expiry);
                        out.values[i] = std::pow(p.near / p.next, kMonth / gap) - 1.0;
                    }
                    return out;
                }
                if (op == "moving_average")
                {
                    const std::int64_t first = windowStart(s, n.argument("window"));
                    const Node &x = n.argument("x");
                    if (first < 0)
                    {
                        return x.type == Type::Series ? scalar(kNaN) : out;
                    }
                    // An average inside an average is read once per day, not
                    // once per day of each window around it.
                    const auto key = std::make_tuple(&n, s, known);
                    if (const auto found = averages_.find(key); found != averages_.end())
                    {
                        return found->second;
                    }
                    const auto at = [&](Index k)
                    { return eval(x, k, x.type == Type::Series ? known : k); };
                    Value sum = at(static_cast<Index>(first));
                    const auto count = static_cast<Real>(s - static_cast<Index>(first) + 1);
                    for (Index k = static_cast<Index>(first) + 1; k <= s; ++k)
                    {
                        const Value v = at(k);
                        sum.number += v.number;
                        for (Index i = 0; i < sum.values.size(); ++i)
                        {
                            sum.values[i] += v.values[i];
                        }
                    }
                    sum.number /= count;
                    for (Real &v : sum.values)
                    {
                        v /= count;
                    }
                    averages_.emplace(key, sum);
                    return sum;
                }
                if (op == "lag")
                {
                    const std::int64_t at = back(s, n.argument("by"));
                    const Node &x = n.argument("x");
                    if (at < 0)
                    {
                        return x.type == Type::Series ? scalar(kNaN) : (x.type == Type::Mask ? mask() : out);
                    }
                    return eval(x, static_cast<Index>(at), x.type == Type::Series ? known : static_cast<Index>(at));
                }
                if (op == "rank" || op == "zscore" || op == "demean" || op == "winsorize" || op == "neutralize")
                {
                    return crossSection(n, s);
                }
                if (op == "top" || op == "bottom")
                {
                    return select(eval(n.argument("x"), s).values, n.argument("size"), op == "top", n.argument("within"), s);
                }
                if (op == "quantile")
                {
                    const std::vector<Real> x = eval(n.argument("x"), s).values;
                    const auto k = static_cast<Index>(n.argument("k").number);
                    const auto of = static_cast<Index>(n.argument("of").number);
                    Value m = mask();
                    for (auto &[id, assets] : members(x, n.argument("within"), s))
                    {
                        ascending(assets, x);
                        for (Index j = 0; j < assets.size(); ++j)
                        {
                            if (j * of / assets.size() + 1 == k)
                            {
                                m.values[assets[j]] = 1.0;
                            }
                        }
                    }
                    return m;
                }
                if (op == "where")
                {
                    const std::vector<Real> x = eval(n.argument("x"), s).values;
                    const std::vector<Real> keep = eval(n.argument("mask"), s).values;
                    for (Index i = 0; i < assets_; ++i)
                    {
                        out.values[i] = keep[i] != 0.0 ? x[i] : kNaN;
                    }
                    return out;
                }
                if (op == "min_price")
                {
                    Value m = mask();
                    for (Index i = 0; i < assets_; ++i)
                    {
                        m.values[i] = market_.close(s, i) >= n.argument("minimum").number ? 1.0 : 0.0;
                    }
                    return m;
                }
                if (op == "min_dollar_volume")
                {
                    Value m = mask();
                    const auto length = static_cast<Index>(n.argument("window").number);
                    if (s + 1 < length)
                    {
                        return m;
                    }
                    for (Index i = 0; i < assets_; ++i)
                    {
                        Real total = 0.0;
                        for (Index k = s + 1 - length; k <= s; ++k)
                        {
                            total += market_.close(k, i) * market_.volume(k, i);
                        }
                        m.values[i] = total / static_cast<Real>(length) >= n.argument("minimum").number ? 1.0 : 0.0;
                    }
                    return m;
                }
                if (op == "fundamental")
                {
                    const Filings &f = data_.fundamentals.at(n.argument("name").text);
                    const Date today = market_.date(s);
                    for (Index i = 0; i < assets_; ++i)
                    {
                        const Index column = market_.table_column(s, i);
                        if (column == npos)
                        {
                            continue;
                        }
                        const std::vector<Date> &filed = f.filed[column];
                        // The latest filing on or before the day: one made
                        // after it is not known yet.
                        const auto it = std::upper_bound(filed.begin(), filed.end(), today);
                        if (it != filed.begin())
                        {
                            out.values[i] = f.value[column][static_cast<Index>(it - filed.begin()) - 1];
                        }
                    }
                    return out;
                }
                if (op == "market_equity")
                {
                    return marketEquity(n, s);
                }
                if (op == "factor")
                {
                    // Through the view: never after the day.
                    return scalar(data_.factors.at(n.argument("name").text).at(s, market_.date(known)));
                }
                if (op == "membership")
                {
                    const std::vector<std::uint8_t> members = market_.table_row<std::uint8_t>(data_.universes.at(n.argument("name").text), s, 0);
                    Value m = mask();
                    for (Index i = 0; i < assets_; ++i)
                    {
                        m.values[i] = members[i] != 0 ? 1.0 : 0.0;
                    }
                    return m;
                }
                throw Error(located(n.at, op + " cannot be evaluated"));
            }

            // The shares outstanding of the latest filing on or before the date
            // `lag` before day s, times the splits from the filing date to that
            // date, times its close. A split on the filing date counts: the
            // count of a cover page is taken some days before the filing. A
            // filing made before the first date of the data gives nothing, the
            // splits since then being unknown.
            Value marketEquity(const Node &n, Index s)
            {
                Value out = cross();
                const std::int64_t at = back(s, n.argument("lag"));
                if (at < 0)
                {
                    return out;
                }
                const auto day = static_cast<Index>(at);
                const Filings &f = data_.fundamentals.at(n.argument("shares").text);
                const Date date = market_.date(day);
                const Date first = market_.date(0);
                for (Index i = 0; i < assets_; ++i)
                {
                    const Index column = market_.table_column(day, i);
                    if (column == npos)
                    {
                        continue;
                    }
                    const std::vector<Date> &filed = f.filed[column];
                    const auto it = std::upper_bound(filed.begin(), filed.end(), date);
                    if (it == filed.begin() || *(it - 1) < first)
                    {
                        continue;
                    }
                    const Date when = *(it - 1);
                    Real shares = f.value[column][static_cast<Index>(it - filed.begin()) - 1];
                    for (Index k = day + 1; k-- > 0 && market_.date(k) >= when;)
                    {
                        shares *= market_.split_ratio(k, i);
                    }
                    out.values[i] = shares * market_.close(day, i);
                }
                return out;
            }

            // Least squares of the daily excess total returns of each asset on
            // the factors (beta: one series, its slope; residual volatility:
            // the annualised standard deviation of the residuals), both taken
            // on the days of the sample.
            Value regression(const Node &n, Index s)
            {
                Value out = cross();
                const Index length = regressionDays(n);
                const std::optional<Sample> sample = sampleOf(n, s, length);
                if (!sample)
                {
                    return out;
                }
                const std::vector<std::vector<Real>> &factors = sample->factors;
                const Index f = factors.size();
                Eigen::MatrixXd design(static_cast<Eigen::Index>(length), static_cast<Eigen::Index>(f + 1));
                for (Index k = 0; k < length; ++k)
                {
                    design(static_cast<Eigen::Index>(k), 0) = 1.0;
                    for (Index j = 0; j < f; ++j)
                    {
                        design(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(j + 1)) = factors[j][k];
                    }
                }
                const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(design);
                if (qr.rank() < static_cast<Eigen::Index>(f + 1) || length <= f + 1)
                {
                    return out;
                }
                Eigen::VectorXd y(static_cast<Eigen::Index>(length));
                for (Index i = 0; i < assets_; ++i)
                {
                    if (!returnsOn(sample->days, i, r_))
                    {
                        continue;
                    }
                    for (Index k = 0; k < length; ++k)
                    {
                        y(static_cast<Eigen::Index>(k)) = r_[k] - market_.cash_rate(sample->days[k]);
                    }
                    const Eigen::VectorXd coefficients = qr.solve(y);
                    if (n.text == "beta")
                    {
                        out.values[i] = coefficients(1);
                        continue;
                    }
                    const Eigen::VectorXd residual = y - design * coefficients;
                    out.values[i] = std::sqrt(residual.squaredNorm() / static_cast<Real>(length - f - 1) * ppy_);
                }
                return out;
            }

            Value operation(const Node &n, Index s, Index known)
            {
                const std::string &op = n.text;
                std::vector<Value> operands;
                for (const Node &item : n.items)
                {
                    operands.push_back(eval(item, s, known));
                }
                if (op == "not")
                {
                    Value v = operands[0];
                    for (Real &x : v.values)
                    {
                        x = x != 0.0 ? 0.0 : 1.0;
                    }
                    return v;
                }
                if (op == "neg")
                {
                    Value v = operands[0];
                    v.number = -v.number;
                    for (Real &x : v.values)
                    {
                        x = -x;
                    }
                    return v;
                }
                const bool anyCross = std::any_of(operands.begin(), operands.end(), [](const Value &v)
                                                  { return !v.scalar; });
                const auto at = [&](const Value &v, Index i)
                { return v.scalar ? v.number : v.values[i]; };
                const auto combine = [&](Real a, Real b) -> Real
                {
                    if (op == "+")
                    {
                        return a + b;
                    }
                    if (op == "*")
                    {
                        return a * b;
                    }
                    if (op == "-")
                    {
                        return a - b;
                    }
                    if (op == "/")
                    {
                        return b != 0.0 ? a / b : kNaN;
                    }
                    if (op == "and")
                    {
                        return a != 0.0 && b != 0.0 ? 1.0 : 0.0;
                    }
                    if (op == "or")
                    {
                        return a != 0.0 || b != 0.0 ? 1.0 : 0.0;
                    }
                    // A comparison with an undefined value is false.
                    if (is_missing(a) || is_missing(b))
                    {
                        return 0.0;
                    }
                    if (op == "<")
                    {
                        return a < b ? 1.0 : 0.0;
                    }
                    if (op == "<=")
                    {
                        return a <= b ? 1.0 : 0.0;
                    }
                    if (op == ">")
                    {
                        return a > b ? 1.0 : 0.0;
                    }
                    return a >= b ? 1.0 : 0.0;
                };
                if (!anyCross)
                {
                    Real x = operands[0].number;
                    for (Index k = 1; k < operands.size(); ++k)
                    {
                        x = combine(x, operands[k].number);
                    }
                    return scalar(x);
                }
                Value out = cross();
                for (Index i = 0; i < assets_; ++i)
                {
                    Real x = at(operands[0], i);
                    for (Index k = 1; k < operands.size(); ++k)
                    {
                        x = combine(x, at(operands[k], i));
                    }
                    out.values[i] = x;
                }
                return out;
            }

            const Program &program_;
            const Prepared &data_;
            const MarketView &market_;
            Real ppy_;
            Index assets_;
            // A factor has availability dates.
            bool dated_ = false;
            std::map<std::tuple<std::string, Index, Index>, Value> memo_;
            std::map<std::tuple<const Node *, Index, Index>, Value> averages_;
            std::map<std::pair<std::string, std::int64_t>, std::int64_t> reach_;
            std::vector<Real> r_;
        };

        // The selection of a script: the mask `where` of its portfolio, and
        // for long_short the leg chosen on the score among what remains.
        class ScriptSelection final : public AssetSelection
        {
          public:
            // `legs`: select() keeps the long leg (long_short long only, in
            // equal weights, which is the equal-weight portfolio of that leg);
            // otherwise select() applies the mask only, and signal() gives the
            // legs.
            ScriptSelection(Program program, Prepared data, Real periodsPerYear, bool legs)
                : program_(std::move(program)), data_(std::move(data)), ppy_(periodsPerYear), legs_(legs) {}

            bool ready(const MarketView &market) const override
            {
                return Evaluator(program_, data_, market, ppy_).inside(market.day());
            }

            void signal(const MarketView &market, std::span<const std::uint8_t> flags, SignalDay &day) const override
            {
                Evaluator e(program_, data_, market, ppy_);
                const Index t = market.day();
                const Index assets = flags.size();
                std::vector<std::uint8_t> kept(flags.begin(), flags.end());
                if (const Node *betas = betasOf(program_))
                {
                    const Value beta = e.eval(*betas, t);
                    day.beta = beta.values;
                    for (Index i = 0; i < assets; ++i)
                    {
                        if (std::isnan(day.beta[i]))
                        {
                            kept[i] = 0;
                        }
                    }
                }
                const Node &portfolio = program_.portfolio;
                const bool alphas = portfolio.text == "mean_variance" || portfolio.text == "black_litterman";
                const Node *scoreNode = find(alphas ? "alpha" : "score");
                if (portfolio.text == "black_litterman")
                {
                    day.market = e.eval(portfolio.argument("market"), t).values;
                }
                Value score;
                if (portfolio.text == "betting_against_beta")
                {
                    // Long the low betas: the score is minus the beta.
                    score.values = day.beta;
                    for (Real &x : score.values)
                    {
                        x = -x;
                    }
                }
                else if (portfolio.text == "ts_momentum")
                {
                    score = e.timeSeriesMomentum(portfolio, t);
                }
                else if (scoreNode != nullptr)
                {
                    score = e.eval(*scoreNode, t);
                }
                else
                {
                    return;
                }
                day.score.assign(assets, kNaN);
                std::vector<Index> candidates;
                for (Index i = 0; i < assets; ++i)
                {
                    if (kept[i] != 0 && !is_missing(score.values[i]))
                    {
                        day.score[i] = score.values[i];
                        candidates.push_back(i);
                    }
                }
                if (portfolio.text != "long_short")
                {
                    return;
                }
                day.side.assign(assets, 0);
                const std::vector<Index> longLeg = leg(portfolio.argument("long"), candidates, score.values);
                for (const Index i : longLeg)
                {
                    day.side[i] = 1;
                }
                const Node &shortNode = portfolio.argument("short");
                if (shortNode.is_none())
                {
                    return;
                }
                for (const Index i : leg(shortNode, candidates, score.values))
                {
                    if (day.side[i] != 0)
                    {
                        throw Undefined("the legs overlap on " + format_date(market.date(t)) + ": " + std::to_string(candidates.size()) +
                                        " assets have a score, too few for both legs");
                    }
                    day.side[i] = -1;
                }
            }

            void select(const MarketView &market, std::span<std::uint8_t> flags) const override
            {
                Evaluator e(program_, data_, market, ppy_);
                const Index t = market.day();
                const Node &portfolio = program_.portfolio;
                const Node &where = portfolio.argument("where");
                if (!where.is_none())
                {
                    const Value keep = e.eval(where, t);
                    for (Index i = 0; i < flags.size(); ++i)
                    {
                        flags[i] = flags[i] != 0 && keep.values[i] != 0.0 ? 1 : 0;
                    }
                }
                if (!legs_)
                {
                    return;
                }
                const Value score = e.eval(portfolio.argument("score"), t);
                std::vector<Index> candidates;
                for (Index i = 0; i < flags.size(); ++i)
                {
                    if (flags[i] != 0 && !is_missing(score.values[i]))
                    {
                        candidates.push_back(i);
                    }
                }
                const std::vector<Index> chosen = leg(portfolio.argument("long"), candidates, score.values);
                std::fill(flags.begin(), flags.end(), std::uint8_t{0});
                for (const Index i : chosen)
                {
                    flags[i] = 1;
                }
            }

            std::string describe() const override
            {
                const Node &portfolio = program_.portfolio;
                std::string text = "selected by the script (fingerprint " + fingerprint(program_).substr(0, 12) + ")";
                if (portfolio.text == "long_short")
                {
                    const Node &size = portfolio.argument("long").argument("size");
                    text += ": long the " + std::string(portfolio.argument("long").text) + " " + words(size);
                    const Node &shortNode = portfolio.argument("short");
                    if (!shortNode.is_none())
                    {
                        text += ", short the " + std::string(shortNode.text) + " " + words(shortNode.argument("size"));
                    }
                    text += " by the score, ties broken by the order of the assets";
                }
                return text;
            }

          private:
            // The assets of a leg: the first k candidates from its end of the
            // score, ties in the order of the assets; a share of the
            // candidates is rounded to the nearest count, at least one.
            static std::vector<Index> leg(const Node &node, std::vector<Index> candidates, const std::vector<Real> &score)
            {
                const bool top = node.text == "top";
                std::stable_sort(candidates.begin(), candidates.end(), [&](Index a, Index b)
                                 { return top ? score[a] > score[b] : score[a] < score[b]; });
                const Node &size = node.argument("size");
                Index k = 0;
                if (size.type == Type::Fraction)
                {
                    const auto rounded = static_cast<Index>(std::llround(size.number * static_cast<Real>(candidates.size())));
                    k = candidates.empty() ? 0 : std::clamp<Index>(rounded, 1, candidates.size());
                }
                else
                {
                    k = std::min(static_cast<Index>(size.number), candidates.size());
                }
                candidates.resize(k);
                return candidates;
            }

            const Node *find(const char *argument) const
            {
                for (const auto &[name, value] : program_.portfolio.arguments)
                {
                    if (name == argument)
                    {
                        return &value;
                    }
                }
                return nullptr;
            }

            Program program_;
            Prepared data_;
            Real ppy_;
            bool legs_ = false;
        };

        CapAction capAction(const Node &overlay)
        {
            return overlay.argument("action").text == "to_cash" ? CapAction::ToCash : CapAction::Redistribute;
        }

        VolatilityModel modelOf(const Node &estimator)
        {
            VolatilityModel model;
            model.window = static_cast<Index>(estimator.argument("window").number);
            if (estimator.text == "ewma")
            {
                model.estimator = VolatilityEstimator::Ewma;
                model.decay = estimator.argument("decay").number;
            }
            return model;
        }

        Index whole(const Node &n)
        {
            return static_cast<Index>(n.number);
        }

        // A regression on a factor published with a lag waits for its window;
        // one that never gets it is an error, not a run without a decision.
        void requirePublishedDays(const Node &node, const Program &program, const Prepared &data, std::span<const Date> dates)
        {
            if (node.expansion)
            {
                requirePublishedDays(*node.expansion, program, data, dates);
                return;
            }
            if (isRegression(node))
            {
                std::set<std::string> names;
                factorsRead(node, program, "", names);
                if (anyDated(names, data))
                {
                    Index known = 0;
                    for (Index k = 0; k < dates.size(); ++k)
                    {
                        known += std::none_of(names.begin(), names.end(), [&](const std::string &name)
                                              { return is_missing(data.factors.at(name).at(k, dates.back())); })
                                     ? 1
                                     : 0;
                    }
                    const Index needed = regressionDays(node);
                    if (known < needed)
                    {
                        throw Error(located(node.at, node.text + " needs " + std::to_string(needed) + " days whose factor values are available, and on " +
                                                         format_date(dates.back()) + ", the last date of the data, there are " + std::to_string(known)));
                    }
                }
            }
            for (const auto &[name, value] : node.arguments)
            {
                requirePublishedDays(value, program, data, dates);
            }
            for (const Node &item : node.items)
            {
                requirePublishedDays(item, program, data, dates);
            }
        }

        // Why the run decides nothing on these dates for want of data, or an
        // empty text. The rule is the one of the run, on the same dates: a
        // decision taken at a date is refused on no day the backtest decides
        // (issue #101), and is not taken with less data than the backtest
        // waits for. `unscaled` days pass between the first target and the
        // first decision.
        std::string missingWarmUp(const Program &program, const Prepared &data, Index assets, std::span<const Date> dates, Real periodsPerYear, Index unscaled)
        {
            // The rule reads the dates and the factors, never a price.
            MarketData calendar;
            calendar.dates = dates;
            calendar.assets = assets;
            const EventIndex noEvent{MarketData{}};
            // The last day is inside as soon as one is, except when a factor
            // is revised to no value: hence the days before it.
            for (Index rows = dates.size(); rows > unscaled; --rows)
            {
                const MarketView view(calendar, noEvent, rows - 1 - unscaled);
                if (Evaluator(program, data, view, periodsPerYear).inside(view.day()))
                {
                    return "";
                }
            }
            return "the script needs " + describe_need(program.warm_up_paths) + " before its first decision, and the data run from " +
                   format_date(dates.front()) + " to " + format_date(dates.back()) +
                   (std::any_of(data.factors.begin(), data.factors.end(), [](const auto &f)
                                { return f.second.dated; })
                        ? "; a regression counts the days whose factor values are available"
                        : "");
        }

        // How the factors given with their availability dates are read.
        std::string factorConvention(const std::set<std::string> &names, const Prepared &data, std::span<const Date> dates)
        {
            std::string text;
            for (const std::string &name : names)
            {
                const Factor &f = data.factors.at(name);
                if (!f.dated)
                {
                    continue;
                }
                // The last day with a value, and when it first had one.
                const auto last = std::find_if(f.published.rbegin(), f.published.rend(), [](const Factor::Published &p)
                                               { return !is_missing(p.value); });
                if (last == f.published.rend())
                {
                    text += "; \"" + name + "\": no value available on these dates";
                    continue;
                }
                const auto first = std::find_if(f.published.begin() + static_cast<std::ptrdiff_t>(f.offsets[last->day]), f.published.end(),
                                                [](const Factor::Published &p)
                                                { return !is_missing(p.value); });
                text += "; \"" + name + "\": the last value is of " + format_date(dates[last->day]) + ", available from " + format_date(first->available);
                const auto after = std::upper_bound(dates.begin(), dates.end(), first->available);
                if (after != dates.end())
                {
                    text += ": from " + format_date(*after) + " on the regressions are stale, they reuse the window that ends on " + format_date(dates[last->day]) +
                            " at the latest";
                }
            }
            if (text.empty())
            {
                return text;
            }
            return "a factor return is read from the date it became available, and a regression uses the last days of its window length whose values were "
                   "available on the decision day, the returns of the assets taken on the same days" +
                   text;
        }

    } // namespace

    ScriptPlan plan(const Program &program, const ScriptData &data, Index assets, std::span<const Date> dates, Real periodsPerYear)
    {
        if (program.options)
        {
            throw Error("a script over options (underlying " + program.options->underlying +
                        ") runs with option_strategy(), not with the engine of a portfolio of assets");
        }
        Prepared prepared = prepare(data, assets, dates, true);
        if (program.universe != "all" && prepared.universes.count(program.universe) == 0)
        {
            throw Error(located(program.universe_at, "the data hold no universe \"" + program.universe + "\" (given: " + namesOf(prepared.universes) + ")"));
        }
        for (const Declared &d : program.signals)
        {
            requireNames(d.expression, prepared, "", "");
        }
        for (const Declared &d : program.scores)
        {
            requireNames(d.expression, prepared, "", "");
        }
        requireNames(program.portfolio, prepared, "", "");
        for (const Node &o : program.overlays)
        {
            requireNames(o, prepared, "", "");
        }

        ScriptPlan out;
        std::set<std::string> factors;
        const auto read = [&](const Node &node)
        {
            factorsRead(node, program, "", factors);
            requirePublishedDays(node, program, prepared, dates);
        };
        for (const Declared &d : program.signals)
        {
            read(d.expression);
        }
        for (const Declared &d : program.scores)
        {
            read(d.expression);
        }
        read(program.portfolio);
        for (const Node &o : program.overlays)
        {
            read(o);
        }
        out.factor_convention = factorConvention(factors, prepared, dates);
        out.universe = program.universe;
        AllocationConfig &a = out.allocation;
        const Node &p = program.portfolio;
        if (p.text == "minimum_variance")
        {
            a.method = AllocationMethod::MinimumVariance;
        }
        else if (p.text == "maximum_sharpe")
        {
            a.method = AllocationMethod::MaximumSharpe;
        }
        else if (p.text == "mean_variance" || p.text == "black_litterman")
        {
            const bool market = p.text == "black_litterman";
            a.method = market ? AllocationMethod::BlackLitterman : AllocationMethod::MeanVariance;
            a.risk_aversion = p.argument("risk_aversion").number;
            a.confidence = market ? p.argument("confidence").number : 0.0;
        }
        else if (p.text == "risk_parity")
        {
            a.method = AllocationMethod::RiskParity;
        }
        else if (p.text == "rank_weights")
        {
            a.method = AllocationMethod::RankWeights;
        }
        else if (p.text == "proportional")
        {
            a.method = AllocationMethod::Proportional;
        }
        else if (p.text == "betting_against_beta")
        {
            a.method = AllocationMethod::RankWeights;
            a.leg_beta = 1.0;
        }
        else if (p.text == "ts_momentum")
        {
            a.method = AllocationMethod::TimeSeries;
        }
        else if (p.text == "pairs_distance")
        {
            // `end`, `first`, `outside` and `shared` have one value each.
            a.method = AllocationMethod::PairsDistance;
            const Node &formation = p.argument("formation");
            PairsConfig pairs;
            pairs.formation = {whole(formation), formation.type == Type::Months};
            pairs.trading = whole(p.argument("trading"));
            pairs.pairs = whole(p.argument("pairs"));
            pairs.open_at = p.argument("open_at").number;
            pairs.normalized = p.argument("normalized").text == "trading" ? PairNormalization::Trading : PairNormalization::Formation;
            a.pairs = pairs;
        }
        else if (p.text == "stat_arb_residual" || p.text == "stat_arb_pca")
        {
            a.method = AllocationMethod::StatArbResidual;
            ResidualConfig residuals;
            residuals.daily_hedge = p.argument("hedge").text == "daily";
            residuals.window = whole(p.argument("window"));
            residuals.reversion = p.argument("reversion").number;
            residuals.open_long = p.argument("open_long").number;
            residuals.open_short = p.argument("open_short").number;
            residuals.close_long = p.argument("close_long").number;
            residuals.close_short = p.argument("close_short").number;
            residuals.centered = p.argument("mean").text == "centered";
            residuals.size = p.argument("size").number;
            if (p.text == "stat_arb_pca")
            {
                residuals.components = whole(p.argument("components"));
                residuals.estimation = whole(p.argument("correlation"));
            }
            else
            {
                const Groups &sectors = prepared.groups.at(p.argument("sectors").text);
                residuals.sectors.assign(sectors.group.begin(), sectors.group.end());
                residuals.sectors_by_date = sectors.by_date;
            }
            const Groups &hedges = prepared.groups.at(p.argument("hedges").text);
            residuals.hedges.assign(hedges.group.begin(), hedges.group.end());
            residuals.hedges_by_date = hedges.by_date;
            a.residuals = std::move(residuals);
        }
        else if (p.text == "long_short" && (!p.argument("short").is_none() || p.argument("weights").text != "equal" ||
                                            std::any_of(program.overlays.begin(), program.overlays.end(), [](const Node &o)
                                                        { return o.text == "buy_hold_band"; })))
        {
            // Long only in equal weights stays the equal-weight portfolio of
            // the long leg, as in B11, unless a buy/hold band widens the leg
            // with what is held.
            a.method = AllocationMethod::LongShort;
            const std::string &weights = p.argument("weights").text;
            a.leg_weighting = weights == "rank" ? LegWeighting::Rank : (weights == "proportional" ? LegWeighting::Proportional : LegWeighting::Equal);
            a.short_leg = !p.argument("short").is_none();
            a.long_at_top = p.argument("long").text == "top";
        }
        else
        {
            a.method = AllocationMethod::EqualWeight;
        }
        if (!a.pairs)
        {
            a.lookback = whole(p.argument("window"));
        }
        if (is_optimised(p.text) || p.text == "risk_parity")
        {
            a.covariance = p.argument("covariance").text == "sample" ? CovarianceEstimator::Sample : CovarianceEstimator::LedoitWolf;
            a.expanding = p.argument("expanding").text == "true";
        }
        if (is_optimised(p.text))
        {
            a.min_weight = p.argument("min_weight").number;
            a.max_weight = p.argument("max_weight").number;
        }
        a.periods_per_year = periodsPerYear;
        a.on_undefined = program.on_undefined == "hold" ? OnUndefined::Hold : (program.on_undefined == "cash" ? OnUndefined::Cash : OnUndefined::Fail);

        RebalancePolicy &policy = a.rebalancing;
        policy = RebalancePolicy{};
        const Node &schedule = program.schedule;
        const Node &rebalance = schedule.argument("rebalance");
        if (rebalance.kind == Node::Kind::Call)
        {
            policy.calendar.rule = CalendarRule::EveryNDays;
            policy.calendar.every = whole(rebalance.argument("days"));
            if (!rebalance.argument("anchor").is_none())
            {
                policy.calendar.anchor = *parse_date(rebalance.argument("anchor").text);
            }
        }
        else
        {
            const std::string &rule = rebalance.text;
            policy.calendar.rule = rule == "weekly"      ? CalendarRule::FirstDayOfWeek
                                   : rule == "monthly"   ? CalendarRule::FirstDayOfMonth
                                   : rule == "quarterly" ? CalendarRule::FirstDayOfQuarter
                                                         : CalendarRule::None;
        }
        const Node &drift = schedule.argument("drift");
        if (!drift.is_none())
        {
            DriftBand band;
            band.absolute = drift.argument("absolute").is_none() ? kNaN : drift.argument("absolute").number;
            band.relative = drift.argument("relative").is_none() ? kNaN : drift.argument("relative").number;
            const std::string &action = drift.argument("action").text;
            band.action = action == "to_band_edge" ? DriftAction::ToBandEdge : (action == "reestimate" ? DriftAction::Reestimate : DriftAction::ToTarget);
            policy.drift = band;
        }
        policy.cooldown = whole(schedule.argument("cooldown"));
        policy.min_trade = schedule.argument("min_trade").number;
        for (const Node &o : program.overlays)
        {
            if (o.text == "max_weight")
            {
                a.max_weight = o.argument("maximum").number;
            }
            else if (o.text == "target_volatility")
            {
                policy.volatility_target = VolatilityTarget{o.argument("target").number, o.argument("band").number, o.argument("max_gross").number};
                policy.volatility = modelOf(o.argument("estimator"));
            }
            else if (o.text == "volatility_managed" || o.text == "risk_managed")
            {
                const bool managed = o.text == "volatility_managed";
                policy.realized_scaling = RealizedScaling{o.argument("target").number, whole(o.argument("window")), managed ? 2 : 1, managed, o.argument("max_gross").number};
            }
            else if (o.text == "volatility_cap")
            {
                policy.volatility_cap = VolatilityCap{o.argument("maximum").number, o.argument("band").number, capAction(o)};
                policy.volatility = modelOf(o.argument("estimator"));
            }
            else if (o.text == "risk_contribution_cap")
            {
                policy.risk_contribution_cap = RiskContributionCap{o.argument("maximum").number, o.argument("band").number, capAction(o)};
                policy.volatility = modelOf(o.argument("estimator"));
            }
            else if (o.text == "neutral")
            {
                const std::string &to = o.argument("to").text;
                if (to == "dollar")
                {
                    a.neutral.dollar = true;
                }
                else if (to == "beta")
                {
                    a.neutral.beta = true;
                }
                else
                {
                    const Groups &groups = prepared.groups.at(o.argument("by").text);
                    a.neutral.sectors.assign(groups.group.begin(), groups.group.end());
                    a.neutral.sectors_by_date = groups.by_date;
                }
            }
            else if (o.text == "sector_limits")
            {
                const Groups &groups = prepared.groups.at(o.argument("by").text);
                SectorLimits limits;
                limits.sectors.assign(groups.group.begin(), groups.group.end());
                limits.sectors_by_date = groups.by_date;
                if (!o.argument("minimum").is_none())
                {
                    limits.minimum = o.argument("minimum").number;
                }
                if (!o.argument("maximum").is_none())
                {
                    limits.maximum = o.argument("maximum").number;
                }
                a.sector_limits = std::move(limits);
            }
            else if (o.text == "max_turnover")
            {
                a.max_turnover = o.argument("maximum").number;
            }
            else if (o.text == "max_gross")
            {
                a.max_gross = o.argument("maximum").number;
            }
            else if (o.text == "overlapping")
            {
                a.cohorts = whole(o.argument("holding"));
            }
            else if (o.text == "buy_hold_band")
            {
                a.band = BuyHoldBand{o.argument("buy").number, o.argument("hold").number};
            }
        }
        if (!dates.empty())
        {
            // A portfolio scaled by its own realized volatility is formed
            // unscaled over that window before the first target.
            const Index unscaled = policy.realized_scaling ? policy.realized_scaling->window : 0;
            const std::string missing = missingWarmUp(program, prepared, assets, dates, periodsPerYear, unscaled);
            // Selling everything on a day without a portfolio does not wait
            // for the measure. Only the run knows whether there is such a day.
            const bool mayDecide = !missing.empty() && unscaled > 0 && a.on_undefined == OnUndefined::Cash &&
                                   missingWarmUp(program, prepared, assets, dates, periodsPerYear, 0).empty();
            if (!missing.empty() && !mayDecide)
            {
                throw Error(missing);
            }
            a.no_decision_error = missing;
        }
        const bool legs = p.text == "long_short" && a.method == AllocationMethod::EqualWeight;
        if (p.text == "long_short" || p.text == "rank_weights" || p.text == "proportional" || p.text == "betting_against_beta" || p.text == "ts_momentum" ||
            p.text == "mean_variance" || p.text == "black_litterman" || (!a.pairs && !a.residuals && !p.argument("where").is_none()) || a.neutral.beta)
        {
            a.selection = std::make_shared<ScriptSelection>(program, std::move(prepared), periodsPerYear, legs);
        }

        const std::string &execute = schedule.argument("execute").text;
        out.timing = execute == "next_open" ? ExecutionTiming::NextOpen : (execute == "same_close" ? ExecutionTiming::SameClose : ExecutionTiming::NextClose);
        out.extra_lag_days = whole(schedule.argument("lag"));
        for (const Node &c : program.costs)
        {
            if (c.text == "proportional")
            {
                out.proportional_cost = c.argument("rate").number;
            }
            else if (c.text == "spread")
            {
                out.spread = c.argument("estimator").text == "abdi_ranaldo" ? SpreadEstimator::AbdiRanaldo : SpreadEstimator::CorwinSchultz;
                out.spread_window = whole(c.argument("window"));
                out.spread_min_pairs = whole(c.argument("min_pairs"));
            }
            else if (c.text == "impact")
            {
                out.impact_coefficient = c.argument("coefficient").number;
                out.impact_window = whole(c.argument("window"));
            }
        }
        return out;
    }

    namespace
    {

        Prepared prepared(const ScriptData &data, const MarketView &market)
        {
            return prepare(data, market.table_assets(), market.dates(), false);
        }

    } // namespace

    std::vector<Real> evaluate(const Program &program, std::string_view name, const MarketView &market, const ScriptData &data, Real periodsPerYear)
    {
        const Prepared p = prepared(data, market);
        Evaluator e(program, p, market, periodsPerYear);
        return e.eval(e.declared(name), market.day()).values;
    }

    Real evaluate_series(const Program &program, std::string_view name, const MarketView &market, const ScriptData &data, Real periodsPerYear)
    {
        const Prepared p = prepared(data, market);
        Evaluator e(program, p, market, periodsPerYear);
        return e.eval(e.declared(name), market.day()).number;
    }

    std::int64_t reach(const Program &program, std::string_view name, const MarketView &market, const ScriptData &data)
    {
        const Prepared p = prepared(data, market);
        Evaluator e(program, p, market, 252.0);
        return e.reach(e.declared(name), static_cast<std::int64_t>(market.day()));
    }

} // namespace quantBacktest::script
