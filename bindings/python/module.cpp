#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "quantBacktest/attribution/factor_regression.hpp"
#include "quantBacktest/construction/allocation_strategy.hpp"
#include "quantBacktest/construction/capacity.hpp"
#include "quantBacktest/construction/grid.hpp"
#include "quantBacktest/core/build_info.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/fingerprint.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/costs/cost_model.hpp"
#include "quantBacktest/costs/impact.hpp"
#include "quantBacktest/costs/spread_estimators.hpp"
#include "quantBacktest/data/returns.hpp"
#include "quantBacktest/inference/performance_report.hpp"
#include "quantBacktest/inference/sharpe_difference.hpp"
#include "quantBacktest/metrics/cost_report.hpp"
#include "quantBacktest/report/strategy_report.hpp"
#include "quantBacktest/risk_models/bias_statistic.hpp"
#include "quantBacktest/risk_models/factor_risk.hpp"
#include "quantBacktest/risk_models/pla_test.hpp"
#include "quantBacktest/risk_models/var_backtest.hpp"
#include "quantBacktest/script/interpreter.hpp"
#include "quantBacktest/script/operators.hpp"
#include "quantBacktest/script/strategy_script.hpp"
#include "quantBacktest/validation/cpcv.hpp"
#include "quantBacktest/validation/effective_trials.hpp"
#include "quantBacktest/validation/multiple_testing.hpp"
#include "quantBacktest/inference/forecast_evaluation.hpp"
#include "quantBacktest/validation/overfitting.hpp"
#include "quantBacktest/validation/walk_forward.hpp"

#ifdef QB_HAS_HEDGING
#include "quantBacktest/hedging/hedging_backtest.hpp"
#include "quantBacktest/hedging/option_strategy.hpp"
#endif

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace qb = quantBacktest;

// The interface carries plain data only (docs/contract.md, section 3): numpy
// arrays, numbers, strings, dictionaries. No C++ object is exposed.

namespace
{

    using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
    using Callback = std::optional<py::function>;

    std::span<const double> vector(const Array &array, const char *name)
    {
        if (array.ndim() != 1)
        {
            throw qb::Error(std::string("'") + name + "' must be a one-dimensional array");
        }
        return {array.data(), static_cast<std::size_t>(array.size())};
    }

    py::dict toDict(const qb::Estimate &e)
    {
        py::dict out;
        out["value"] = e.value;
        out["standard_error"] = e.standard_error;
        out["lower"] = e.lower;
        out["upper"] = e.upper;
        out["confidence"] = e.confidence;
        out["method"] = e.method;
        out["convention"] = e.convention;
        if (!e.unit.empty())
        {
            out["unit"] = e.unit;
        }
        return out;
    }

    // Long calls release the GIL. Progress is reported from the calling
    // thread: the callback takes the GIL back, calls `progress`, then asks
    // `cancel` whether to stop.
    class Control
    {
      public:
        Control(const Callback &progress, const Callback &cancel)
        {
            control_.cancel = &cancelled_;
            if (progress || cancel)
            {
                control_.progress = [this, progress, cancel](double fraction)
                {
                    const py::gil_scoped_acquire gil;
                    if (progress)
                    {
                        (*progress)(fraction);
                    }
                    if (cancel && py::cast<bool>((*cancel)()))
                    {
                        cancelled_.store(true);
                    }
                };
            }
        }

        const qb::RunControl &get() const { return control_; }

      private:
        std::atomic<bool> cancelled_{false};
        qb::RunControl control_;
    };

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict performanceReport(const Array &returns, const Array &cashRate, const std::optional<Array> &benchmark,
                               std::size_t bootstrapReplications, double meanBlockLength, std::uint64_t seed,
                               double periodsPerYear, double confidence, double tail, std::size_t threads,
                               const Callback &progress, const Callback &cancel)
    {
        qb::PerformanceConfig config;
        config.periods_per_year = periodsPerYear;
        config.confidence = confidence;
        config.tail = tail;
        config.bootstrap.replications = bootstrapReplications;
        config.bootstrap.mean_block_length = meanBlockLength;
        config.bootstrap.seed = seed;
        config.bootstrap.threads = threads;

        const std::span<const double> r = vector(returns, "returns");
        const std::span<const double> c = vector(cashRate, "cash_rate");
        const std::span<const double> b = benchmark ? vector(*benchmark, "benchmark") : std::span<const double>{};

        const Control control(progress, cancel);
        qb::PerformanceReport report;
        {
            const py::gil_scoped_release release;
            report = qb::performance_report(r, c, b, config, control.get());
        }

        py::dict metrics;
        for (const qb::NamedEstimate &metric : report.metrics)
        {
            metrics[py::str(metric.name)] = toDict(metric.estimate);
        }
        py::dict omitted;
        for (const qb::OmittedMetric &metric : report.omitted)
        {
            omitted[py::str(metric.name)] = metric.reason;
        }
        py::dict out;
        out["observations"] = report.observations;
        out["periods_per_year"] = report.periods_per_year;
        out["years"] = report.years;
        out["metrics"] = metrics;
        out["omitted"] = omitted;
        out["t_statistic"] = report.t_statistic;
        out["probabilistic_sharpe_ratio"] = report.probabilistic_sharpe_ratio;
        out["minimum_track_record_years"] = report.minimum_track_record_years;
        return out;
    }

    py::dict factorRegression(const Array &excess, const Array &factors, std::size_t neweyWestLags, double periodsPerYear, double confidence)
    {
        if (factors.ndim() != 2)
        {
            throw qb::Error("'factors' must be a two-dimensional array, one row per period and one column per factor");
        }
        qb::FactorRegressionConfig config;
        config.periods_per_year = periodsPerYear;
        config.confidence = confidence;
        config.newey_west_lags = neweyWestLags;
        const qb::MatrixView view(factors.data(), static_cast<std::size_t>(factors.shape(0)), static_cast<std::size_t>(factors.shape(1)));
        const qb::FactorRegression r = qb::factor_regression(vector(excess, "excess"), view, config);

        py::list betas;
        for (const qb::Estimate &beta : r.betas)
        {
            betas.append(toDict(beta));
        }
        py::dict out;
        out["alpha"] = toDict(r.alpha);
        out["betas"] = betas;
        out["alpha_t_statistic"] = r.alpha_t_statistic;
        out["beta_t_statistics"] = r.beta_t_statistics;
        out["r_squared"] = r.r_squared;
        out["residual_volatility"] = r.residual_volatility;
        out["observations"] = r.observations;
        out["newey_west_lags"] = r.newey_west_lags;
        return out;
    }

    py::dict toDict(const qb::LikelihoodRatio &test)
    {
        py::dict out;
        out["statistic"] = test.statistic;
        out["p_value"] = test.p_value;
        out["degrees_of_freedom"] = test.degrees_of_freedom;
        return out;
    }

    py::dict varBacktest(const Array &pnl, const Array &valueAtRisk, double tailProbability)
    {
        const std::vector<std::uint8_t> exceptions = qb::var_exceptions(vector(pnl, "pnl"), vector(valueAtRisk, "value_at_risk"));
        const qb::CoverageTests tests = qb::var_coverage_tests(exceptions, tailProbability);
        const qb::TrafficLight light = qb::traffic_light(tests.exceptions, tests.observations, tailProbability);

        py::dict zone;
        zone["zone"] = qb::zone_name(light.zone);
        zone["cumulative_probability"] = light.cumulative_probability;
        zone["basel_plus_factor"] = light.basel_plus_factor;
        zone["frtb_multiplier"] = light.frtb_multiplier;

        py::dict out;
        out["observations"] = tests.observations;
        out["exceptions"] = tests.exceptions;
        out["expected_exceptions"] = tests.expected_exceptions;
        out["exception_days"] = py::array_t<std::uint8_t>(static_cast<py::ssize_t>(exceptions.size()), exceptions.data());
        out["unconditional_coverage"] = toDict(tests.unconditional_coverage);
        out["independence"] = toDict(tests.independence);
        out["conditional_coverage"] = toDict(tests.conditional_coverage);
        out["transitions"] = py::make_tuple(py::make_tuple(tests.transitions[0][0], tests.transitions[0][1]),
                                            py::make_tuple(tests.transitions[1][0], tests.transitions[1][1]));
        out["traffic_light"] = zone;
        return out;
    }

    py::dict sharpeDifference(const Array &first, const Array &second, std::size_t bootstrapReplications, double meanBlockLength,
                              std::uint64_t seed, const std::optional<std::size_t> &blockSize, double periodsPerYear, double confidence,
                              std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        qb::BootstrapConfig bootstrap;
        bootstrap.replications = bootstrapReplications;
        bootstrap.mean_block_length = meanBlockLength;
        bootstrap.seed = seed;
        bootstrap.threads = threads;
        const std::span<const double> a = vector(first, "first");
        const std::span<const double> b = vector(second, "second");
        const Control control(progress, cancel);
        qb::SharpeDifference d;
        {
            const py::gil_scoped_release release;
            // Without a block size, the studentized bootstrap takes the mean
            // block length of the stationary one, rounded.
            const std::size_t block = blockSize ? *blockSize : static_cast<std::size_t>(std::max(1.0, std::round(meanBlockLength)));
            d = qb::sharpe_difference(a, b, periodsPerYear, confidence, bootstrap, block, control.get());
        }
        py::dict out;
        out["analytical"] = toDict(d.analytical);
        out["z_statistic"] = d.z_statistic;
        out["p_value"] = d.p_value;
        out["correlation"] = d.correlation;
        out["hac"] = toDict(d.hac);
        out["hac_p_value"] = d.hac_p_value;
        out["studentized"] = d.studentized ? py::object(toDict(*d.studentized)) : py::object(py::none());
        out["studentized_p_value"] = d.studentized_p_value;
        out["block_size"] = d.studentized ? py::object(py::int_(d.block_size)) : py::object(py::none());
        out["bootstrap"] = d.bootstrap ? py::object(toDict(*d.bootstrap)) : py::object(py::none());
        out["bootstrap_p_value"] = d.bootstrap_p_value;
        return out;
    }

    // ---- The strategy backtest ----

    // datetime64 of any unit, to days since 1970-01-01.
    std::vector<qb::Date> toDates(const py::object &dates, const char *name)
    {
        const py::array array = py::array::ensure(dates);
        if (!array || array.dtype().kind() != 'M' || array.ndim() != 1)
        {
            throw qb::Error(std::string("'") + name + "' must be a one-dimensional datetime64 array");
        }
        const auto days = py::array_t<std::int64_t>(array.attr("astype")("datetime64[D]").attr("astype")("int64"));
        std::vector<qb::Date> out(static_cast<std::size_t>(days.size()));
        for (py::ssize_t k = 0; k < days.size(); ++k)
        {
            out[static_cast<std::size_t>(k)] = static_cast<qb::Date>(days.at(k));
        }
        return out;
    }

    py::object fromDates(const std::vector<qb::Date> &dates)
    {
        py::array_t<std::int64_t> days(static_cast<py::ssize_t>(dates.size()));
        for (std::size_t k = 0; k < dates.size(); ++k)
        {
            days.mutable_at(static_cast<py::ssize_t>(k)) = dates[k];
        }
        return days.attr("astype")("datetime64[D]");
    }

    qb::MatrixView table(const std::optional<Array> &array, const char *name)
    {
        if (!array)
        {
            return {};
        }
        if (array->ndim() != 2)
        {
            throw qb::Error(std::string("'") + name + "' must be a two-dimensional array, one row per date and one column per asset");
        }
        return {array->data(), static_cast<std::size_t>(array->shape(0)), static_cast<std::size_t>(array->shape(1))};
    }

    py::array_t<double> toArray(const std::vector<double> &values)
    {
        return py::array_t<double>(static_cast<py::ssize_t>(values.size()), values.data());
    }

    py::array_t<double> toArray(const std::vector<double> &values, std::size_t rows, std::size_t cols)
    {
        py::array_t<double> out({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
    }

    const char *statusName(qb::OrderStatus status)
    {
        switch (status)
        {
            case qb::OrderStatus::Filled:
                return "filled";
            case qb::OrderStatus::PartiallyFilled:
                return "partially_filled";
            case qb::OrderStatus::RejectedNoQuote:
                return "rejected_no_quote";
            case qb::OrderStatus::RejectedNoCostEstimate:
                return "rejected_no_cost_estimate";
            case qb::OrderStatus::RejectedExpired:
                return "rejected_expired";
            case qb::OrderStatus::Expired:
                return "expired";
            case qb::OrderStatus::Liquidated:
                return "liquidated";
            case qb::OrderStatus::ReducedForMargin:
                return "reduced_for_margin";
            case qb::OrderStatus::RejectedNoBorrow:
                return "rejected_no_borrow";
            case qb::OrderStatus::Recalled:
                return "recalled";
            case qb::OrderStatus::Delisted:
                return "delisted";
        }
        return "";
    }

    py::dict toDict(const qb::BacktestResult &r)
    {
        const std::size_t days = r.dates.size();
        py::dict out;
        out["dates"] = fromDates(r.dates);
        out["value"] = toArray(r.value);
        out["cash"] = toArray(r.cash);
        out["position_pnl"] = toArray(r.position_pnl);
        out["dividends"] = toArray(r.dividends);
        out["interest"] = toArray(r.interest);
        out["costs"] = toArray(r.costs);
        out["borrow_cost"] = toArray(r.borrow_cost);
        out["traded_notional"] = toArray(r.traded_notional);
        out["turnover"] = toArray(r.turnover);
        out["stale_positions"] = py::array_t<std::uint64_t>(static_cast<py::ssize_t>(days), r.stale_positions.data());
        out["shares"] = toArray(r.shares, days, r.assets);
        out["exposure"] = toArray(r.exposure, days, r.assets);
        out["initial_margin"] = toArray(r.initial_margin);
        out["maintenance_margin"] = toArray(r.maintenance_margin);
        out["margin_calls"] = fromDates(r.margin_calls);

        const std::size_t orders = r.journal.size();
        std::vector<qb::Date> decided(orders);
        std::vector<qb::Date> executed(orders);
        py::array_t<std::uint64_t> asset(static_cast<py::ssize_t>(orders));
        std::vector<double> requested(orders);
        std::vector<double> quantity(orders);
        std::vector<double> price(orders);
        std::vector<double> cost(orders);
        py::list status;
        for (std::size_t k = 0; k < orders; ++k)
        {
            const qb::OrderRecord &order = r.journal[k];
            decided[k] = order.decision_date;
            executed[k] = order.execution_date;
            asset.mutable_at(static_cast<py::ssize_t>(k)) = order.asset;
            requested[k] = order.requested;
            quantity[k] = order.quantity;
            price[k] = order.price;
            cost[k] = order.cost;
            status.append(statusName(order.status));
        }
        py::dict journal;
        journal["decision_date"] = fromDates(decided);
        journal["execution_date"] = fromDates(executed);
        journal["asset"] = asset;
        journal["requested"] = toArray(requested);
        journal["quantity"] = toArray(quantity);
        journal["price"] = toArray(price);
        journal["cost"] = toArray(cost);
        journal["status"] = status;
        out["journal"] = journal;
        return out;
    }

    template <typename Enum>
    Enum choose(const std::string &value, const char *name, std::initializer_list<std::pair<const char *, Enum>> choices)
    {
        std::string known;
        for (const auto &[text, result] : choices)
        {
            if (value == text)
            {
                return result;
            }
            known += known.empty() ? "" : ", ";
            known += text;
        }
        throw qb::Error(std::string("unknown ") + name + " '" + value + "': expected one of " + known);
    }

    // Events: (assets, dates, amounts or ratios), three arrays of one length.
    void readEvents(const py::object &given, const char *name, std::vector<std::size_t> &assets, std::vector<qb::Date> &when, std::vector<double> &values)
    {
        assets.clear();
        when.clear();
        values.clear();
        if (given.is_none())
        {
            return;
        }
        const py::tuple parts = py::tuple(given);
        if (parts.size() != 3)
        {
            throw qb::Error(std::string("'") + name + "' must be a tuple of three arrays: assets, dates, values");
        }
        assets = py::cast<std::vector<std::size_t>>(parts[0]);
        when = toDates(parts[1], name);
        values = py::cast<std::vector<double>>(parts[2]);
        if (assets.size() != when.size() || assets.size() != values.size())
        {
            throw qb::Error(std::string("the three arrays of '") + name + "' must have the same length");
        }
    }

    std::vector<qb::Dividend> toDividends(const py::object &given)
    {
        std::vector<std::size_t> assets;
        std::vector<qb::Date> when;
        std::vector<double> values;
        readEvents(given, "dividends", assets, when, values);
        std::vector<qb::Dividend> out;
        for (std::size_t k = 0; k < assets.size(); ++k)
        {
            out.push_back({assets[k], when[k], values[k]});
        }
        return out;
    }

    std::vector<qb::Split> toSplits(const py::object &given)
    {
        std::vector<std::size_t> assets;
        std::vector<qb::Date> when;
        std::vector<double> values;
        readEvents(given, "splits", assets, when, values);
        std::vector<qb::Split> out;
        for (std::size_t k = 0; k < assets.size(); ++k)
        {
            out.push_back({assets[k], when[k], values[k]});
        }
        return out;
    }

    // (assets, dates, kinds): the first day each asset no longer trades, and
    // why it stopped (B17): "performance", "merger" or "other".
    std::vector<qb::Delisting> toDelistings(const py::object &given)
    {
        std::vector<qb::Delisting> out;
        if (given.is_none())
        {
            return out;
        }
        const py::tuple parts = py::tuple(given);
        if (parts.size() != 3)
        {
            throw qb::Error("'delistings' must be a tuple of three arrays: assets, dates, kinds");
        }
        const auto assets = py::cast<std::vector<std::size_t>>(parts[0]);
        const std::vector<qb::Date> when = toDates(parts[1], "delistings");
        const auto kinds = py::cast<std::vector<std::string>>(parts[2]);
        if (assets.size() != when.size() || assets.size() != kinds.size())
        {
            throw qb::Error("the three arrays of 'delistings' must have the same length");
        }
        for (std::size_t k = 0; k < assets.size(); ++k)
        {
            out.push_back({assets[k], when[k],
                           choose<qb::DelistingKind>(kinds[k], "delisting kind",
                                                     {{"performance", qb::DelistingKind::Performance},
                                                      {"merger", qb::DelistingKind::Merger},
                                                      {"other", qb::DelistingKind::Other}})});
        }
        return out;
    }

    py::array_t<double> totalReturns(const py::object &dates, const Array &close, const py::object &dividends, const py::object &splits)
    {
        const std::vector<qb::Date> days = toDates(dates, "dates");
        if (close.ndim() != 2 || static_cast<std::size_t>(close.shape(0)) != days.size())
        {
            throw qb::Error("'close' must be a two-dimensional array, one row per date and one column per asset");
        }
        const std::vector<qb::Dividend> dividendList = toDividends(dividends);
        const std::vector<qb::Split> splitList = toSplits(splits);
        qb::MarketData market;
        market.dates = days;
        market.assets = static_cast<std::size_t>(close.shape(1));
        market.close = {close.data(), days.size(), market.assets};
        market.dividends = dividendList;
        market.splits = splitList;
        return toArray(qb::total_returns(market), days.size(), market.assets);
    }

    py::array_t<double> periodRates(const py::object &dates, const Array &annualRate, double basis)
    {
        const std::vector<qb::Date> days = toDates(dates, "dates");
        return toArray(qb::period_rates_from_annualized(days, vector(annualRate, "annual_rate"), basis));
    }

    py::dict keysOf(const py::object &given, const char *name, std::initializer_list<const char *> known, std::initializer_list<const char *> required);

    // {"kind": ["equity" | "future", ...], "multiplier", "expiry",
    // "final_settlement", "initial_margin", "maintenance_margin"}: one value
    // per asset each, NaN or NaT where it does not apply.
    std::vector<qb::InstrumentSpec> toInstruments(const py::object &given, std::size_t assets)
    {
        if (given.is_none())
        {
            return {};
        }
        const py::dict d = keysOf(given, "instruments", {"kind", "multiplier", "expiry", "final_settlement", "initial_margin", "maintenance_margin"}, {"kind"});
        const std::vector<std::string> kinds = py::cast<std::vector<std::string>>(d["kind"]);
        if (kinds.size() != assets)
        {
            throw qb::Error("'instruments' needs one entry per asset in each of its lists");
        }
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const auto column = [&](const char *key, double otherwise)
        {
            if (!d.contains(key))
            {
                return std::vector<double>(assets, otherwise);
            }
            std::vector<double> values = py::cast<std::vector<double>>(d[key]);
            if (values.size() != assets)
            {
                throw qb::Error(std::string("'instruments[\"") + key + "\"]' needs one value per asset");
            }
            return values;
        };
        const std::vector<double> multiplier = column("multiplier", 1.0);
        const std::vector<double> finals = column("final_settlement", nan);
        const std::vector<double> initial = column("initial_margin", nan);
        const std::vector<double> maintenance = column("maintenance_margin", nan);
        std::vector<std::uint8_t> hasExpiry(assets, 0);
        std::vector<std::int64_t> expiry(assets, 0);
        if (d.contains("expiry"))
        {
            const py::module_ np = py::module_::import("numpy");
            const py::object array = np.attr("asarray")(d["expiry"], "datetime64[D]");
            if (py::len(array) != assets)
            {
                throw qb::Error("'instruments[\"expiry\"]' needs one date per asset (NaT for an equity)");
            }
            const std::vector<bool> nat = py::cast<std::vector<bool>>(np.attr("isnat")(array));
            const std::vector<std::int64_t> ints = py::cast<std::vector<std::int64_t>>(array.attr("astype")("int64"));
            for (std::size_t i = 0; i < assets; ++i)
            {
                hasExpiry[i] = !nat[i];
                expiry[i] = ints[i];
            }
        }
        std::vector<qb::InstrumentSpec> specs(assets);
        for (std::size_t i = 0; i < assets; ++i)
        {
            qb::InstrumentSpec &s = specs[i];
            s.kind = choose<qb::InstrumentKind>(kinds[i], "instrument kind", {{"equity", qb::InstrumentKind::Equity}, {"future", qb::InstrumentKind::Future}});
            s.multiplier = multiplier[i];
            if (hasExpiry[i])
            {
                s.expiry = static_cast<qb::Date>(expiry[i]);
            }
            s.final_settlement = finals[i];
            s.initial_margin = initial[i];
            s.maintenance_margin = maintenance[i];
        }
        return specs;
    }

    // {"ES": [columns...], ...} and the roll, declared together.
    std::optional<qb::FuturesBook> toFuturesBook(const py::object &roots, const py::object &rollDays)
    {
        if (roots.is_none())
        {
            if (!rollDays.is_none())
            {
                throw qb::Error("'roll_days_before_expiry' needs 'futures_roots'");
            }
            return std::nullopt;
        }
        if (rollDays.is_none())
        {
            throw qb::Error("'futures_roots' needs 'roll_days_before_expiry': the calendar days before an expiry when its contract stops being held");
        }
        if (!py::isinstance<py::dict>(roots))
        {
            throw qb::Error("'futures_roots' must be a dict: product name -> list of its columns");
        }
        qb::FuturesBook book;
        book.roll_days = py::cast<std::size_t>(rollDays);
        for (const auto &item : py::cast<py::dict>(roots))
        {
            book.roots.push_back({py::cast<std::string>(item.first), py::cast<std::vector<std::size_t>>(item.second)});
        }
        return book;
    }

    using Members = std::optional<py::array_t<bool, py::array::c_style | py::array::forcecast>>;

    // Everything a strategy backtest shares with a grid of them: the market,
    // the costs and the execution rules. It holds pointers into itself and
    // into the arrays it was given: built in place, never copied.
    struct Setup
    {
        std::vector<qb::Date> days;
        std::vector<std::uint8_t> members;
        std::vector<qb::Dividend> dividends;
        std::vector<qb::Split> splits;
        std::vector<qb::Delisting> delistings;
        std::vector<qb::InstrumentSpec> specs;
        qb::MarketData market;

        std::optional<qb::ProportionalCost> proportional;
        std::vector<double> spreads;
        std::vector<double> volatility;
        std::vector<double> dollarVolume;
        std::unique_ptr<qb::SpreadCost> spread;
        std::unique_ptr<qb::SquareRootImpactCost> impact;
        std::unique_ptr<qb::PerUnitCost> perUnit;
        std::unique_ptr<qb::CostStack> stack;
        qb::BacktestConfig backtest;

        Setup(const Setup &) = delete;
        Setup &operator=(const Setup &) = delete;

        Setup(const py::object &dates, const Array &close,
              const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
              const Members &universe, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
              const py::object &dividendEvents, const py::object &splitEvents, const py::object &delistingEvents,
              double initialCapital, double proportionalCost,
              const std::string &timing, std::size_t extraLagDays, std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
              const py::object &spreadEstimator, std::size_t spreadWindow, std::size_t spreadMinPairs,
              const py::object &impactCoefficient, std::size_t impactWindow, const py::object &instruments,
              const std::optional<Array> &initialMargin, const std::optional<Array> &maintenanceMargin, const py::object &costPerUnit)
            : days(toDates(dates, "dates")), dividends(toDividends(dividendEvents)), splits(toSplits(splitEvents)), delistings(toDelistings(delistingEvents))
        {
            if (close.ndim() != 2 || static_cast<std::size_t>(close.shape(0)) != days.size())
            {
                throw qb::Error("'close' must be a two-dimensional array, one row per date and one column per asset");
            }
            market.dates = days;
            market.assets = static_cast<std::size_t>(close.shape(1));
            market.close = {close.data(), days.size(), market.assets};
            market.open = table(open, "open");
            market.high = table(high, "high");
            market.low = table(low, "low");
            market.volume = table(volume, "volume");
            if (universe)
            {
                if (universe->ndim() != 2)
                {
                    throw qb::Error("'universe' must be a two-dimensional array, one row per date and one column per asset");
                }
                members.assign(universe->data(), universe->data() + universe->size());
                market.universe = members;
            }
            if (cashRate)
            {
                market.cash_rate = vector(*cashRate, "cash_rate");
            }
            // One rate for every asset, or a table of the fee of each asset
            // (B16): NaN where its shares cannot be borrowed.
            if (borrowRate && borrowRate->ndim() == 2)
            {
                market.borrow_fee = table(borrowRate, "borrow_rate");
            }
            else if (borrowRate)
            {
                market.borrow_rate = vector(*borrowRate, "borrow_rate");
            }
            market.dividends = dividends;
            market.splits = splits;
            market.delistings = delistings;
            specs = toInstruments(instruments, market.assets);
            market.instruments = specs;
            market.initial_margin = table(initialMargin, "initial_margin_table");
            market.maintenance_margin = table(maintenanceMargin, "maintenance_margin_table");

            // Costs: a proportional rate, plus half an estimated spread and
            // a square-root impact if asked.
            proportional.emplace(proportionalCost);
            std::vector<const qb::CostModel *> models{&*proportional};
            if (!spreadEstimator.is_none())
            {
                const auto estimator = choose<qb::SpreadEstimator>(py::cast<std::string>(spreadEstimator), "spread_estimator",
                                                                   {{"corwin_schultz", qb::SpreadEstimator::CorwinSchultz}, {"abdi_ranaldo", qb::SpreadEstimator::AbdiRanaldo}});
                spreads = qb::estimated_spreads(market, estimator, spreadWindow, spreadMinPairs);
                spread = std::make_unique<qb::SpreadCost>(qb::MatrixView{spreads.data(), days.size(), market.assets},
                                                          (estimator == qb::SpreadEstimator::CorwinSchultz ? "Corwin and Schultz (2012)" : "Abdi and Ranaldo (2017)") +
                                                              std::string(", estimated over the ") + std::to_string(spreadWindow) + " days before the execution");
                models.push_back(spread.get());
            }
            // The traded amount of each day, whenever volumes are given: the
            // impact cost needs it, and so does the share of volume traded.
            const std::size_t minimum = std::max<std::size_t>(2, impactWindow / 2);
            if (!market.volume.empty())
            {
                dollarVolume = qb::trailing_dollar_volume(market, impactWindow, minimum);
            }
            if (!impactCoefficient.is_none())
            {
                if (dollarVolume.empty())
                {
                    throw qb::Error("'impact_coefficient' needs the 'volume' table");
                }
                volatility = qb::trailing_volatility(market, impactWindow, minimum);
                impact = std::make_unique<qb::SquareRootImpactCost>(qb::MatrixView{volatility.data(), days.size(), market.assets},
                                                                    qb::MatrixView{dollarVolume.data(), days.size(), market.assets},
                                                                    py::cast<double>(impactCoefficient));
                models.push_back(impact.get());
            }
            if (!costPerUnit.is_none())
            {
                std::vector<double> amounts;
                if (py::isinstance<py::float_>(costPerUnit) || py::isinstance<py::int_>(costPerUnit))
                {
                    amounts.assign(market.assets, py::cast<double>(costPerUnit));
                }
                else
                {
                    amounts = py::cast<std::vector<double>>(costPerUnit);
                }
                perUnit = std::make_unique<qb::PerUnitCost>(amounts);
                models.push_back(perUnit.get());
            }
            stack = std::make_unique<qb::CostStack>(models);

            backtest.initial_capital = initialCapital;
            backtest.timing = choose<qb::ExecutionTiming>(timing, "timing",
                                                          {{"next_close", qb::ExecutionTiming::NextClose},
                                                           {"next_open", qb::ExecutionTiming::NextOpen},
                                                           {"same_close", qb::ExecutionTiming::SameClose}});
            backtest.extra_lag_days = extraLagDays;
            backtest.start_index = startIndex;
            backtest.allow_borrowing = allowBorrowing;
            backtest.allow_short = allowShort;
            backtest.whole_shares = wholeShares;
            backtest.sizing = choose<qb::Sizing>(sizing, "sizing", {{"execution", qb::Sizing::AtExecution}, {"decision_close", qb::Sizing::AtDecisionClose}});
            // A zero rate and nothing else is "no cost": said as such in the
            // conventions, and refused by the engine at the signal's own close.
            backtest.costs = proportionalCost == 0.0 && !spread && !impact && !perUnit ? nullptr : stack.get();
        }
    };

    // A dict whose keys are checked: an unknown key is an error, not ignored.
    py::dict keysOf(const py::object &given, const char *name, std::initializer_list<const char *> known, std::initializer_list<const char *> required)
    {
        if (!py::isinstance<py::dict>(given))
        {
            throw qb::Error(std::string("'") + name + "' must be a dict");
        }
        const py::dict entry = py::cast<py::dict>(given);
        for (const auto &item : entry)
        {
            const std::string key = py::cast<std::string>(item.first);
            if (std::find_if(known.begin(), known.end(), [&](const char *k)
                             { return key == k; }) == known.end())
            {
                std::string list;
                for (const char *k : known)
                {
                    list += list.empty() ? k : std::string(", ") + k;
                }
                throw qb::Error("unknown key '" + key + "' in '" + name + "': expected " + list);
            }
        }
        for (const char *key : required)
        {
            if (!entry.contains(key))
            {
                throw qb::Error(std::string("'") + name + "' needs the key '" + key + "'");
            }
        }
        return entry;
    }

    double numberOr(const py::dict &entry, const char *key, double otherwise)
    {
        return entry.contains(key) && !entry[key].is_none() ? py::cast<double>(entry[key]) : otherwise;
    }

    qb::CapAction capAction(const py::dict &entry, const char *name)
    {
        return choose<qb::CapAction>(py::cast<std::string>(entry["action"]), name,
                                     {{"redistribute", qb::CapAction::Redistribute}, {"to_cash", qb::CapAction::ToCash}});
    }

    // One date given as datetime64, datetime.date or 'YYYY-MM-DD'.
    qb::Date toDate(const py::object &given, const char *name)
    {
        const py::object array = py::module_::import("numpy").attr("asarray")(py::make_tuple(given), "datetime64[D]");
        return toDates(array, name).front();
    }

    // The rebalancing policy of ADR-018, from the Python arguments.
    qb::RebalancePolicy toPolicy(const py::object &rebalance, const py::object &anchor, const py::object &triggers, double minTrade, std::size_t cooldown)
    {
        qb::RebalancePolicy policy;
        qb::CalendarSchedule &calendar = policy.calendar;
        if (rebalance.is_none())
        {
            calendar.rule = qb::CalendarRule::None;
        }
        else if (py::isinstance<py::str>(rebalance))
        {
            calendar.rule = choose<qb::CalendarRule>(py::cast<std::string>(rebalance), "rebalance",
                                                     {{"weekly", qb::CalendarRule::FirstDayOfWeek},
                                                      {"monthly", qb::CalendarRule::FirstDayOfMonth},
                                                      {"quarterly", qb::CalendarRule::FirstDayOfQuarter}});
        }
        else
        {
            calendar.rule = qb::CalendarRule::EveryNDays;
            calendar.every = py::cast<std::size_t>(rebalance);
        }
        if (!anchor.is_none())
        {
            if (calendar.rule != qb::CalendarRule::EveryNDays)
            {
                throw qb::Error("'rebalance_anchor' only applies to a rebalancing every N days");
            }
            calendar.anchor = toDate(anchor, "rebalance_anchor");
        }
        policy.min_trade = minTrade;
        policy.cooldown = cooldown;
        if (triggers.is_none())
        {
            return policy;
        }
        const py::dict all = keysOf(triggers, "triggers", {"drift", "volatility_cap", "risk_contribution_cap", "volatility_target", "volatility"}, {});
        const double nan = std::numeric_limits<double>::quiet_NaN();
        if (all.contains("drift"))
        {
            // The action has no default: it is declared (ADR-018).
            const py::dict d = keysOf(all["drift"], "drift", {"absolute", "relative", "action"}, {"action"});
            policy.drift = qb::DriftBand{numberOr(d, "absolute", nan), numberOr(d, "relative", nan),
                                         choose<qb::DriftAction>(py::cast<std::string>(d["action"]), "drift action",
                                                                 {{"to_target", qb::DriftAction::ToTarget},
                                                                  {"to_band_edge", qb::DriftAction::ToBandEdge},
                                                                  {"reestimate", qb::DriftAction::Reestimate}})};
        }
        if (all.contains("volatility_cap"))
        {
            const py::dict d = keysOf(all["volatility_cap"], "volatility_cap", {"maximum", "band", "action"}, {"maximum", "band", "action"});
            policy.volatility_cap = qb::VolatilityCap{py::cast<double>(d["maximum"]), py::cast<double>(d["band"]), capAction(d, "volatility_cap action")};
        }
        if (all.contains("risk_contribution_cap"))
        {
            const py::dict d = keysOf(all["risk_contribution_cap"], "risk_contribution_cap", {"maximum", "band", "action"}, {"maximum", "band", "action"});
            policy.risk_contribution_cap =
                qb::RiskContributionCap{py::cast<double>(d["maximum"]), py::cast<double>(d["band"]), capAction(d, "risk_contribution_cap action")};
        }
        if (all.contains("volatility_target"))
        {
            const py::dict d = keysOf(all["volatility_target"], "volatility_target", {"target", "band", "max_gross"}, {"target", "band"});
            policy.volatility_target = qb::VolatilityTarget{py::cast<double>(d["target"]), py::cast<double>(d["band"]), numberOr(d, "max_gross", 1.0)};
        }
        if (all.contains("volatility"))
        {
            const py::dict d = keysOf(all["volatility"], "volatility", {"estimator", "window", "decay"}, {"estimator", "window"});
            const auto estimator = choose<qb::VolatilityEstimator>(py::cast<std::string>(d["estimator"]), "volatility estimator",
                                                                   {{"window", qb::VolatilityEstimator::Window}, {"ewma", qb::VolatilityEstimator::Ewma}});
            if (estimator == qb::VolatilityEstimator::Ewma && !d.contains("decay"))
            {
                throw qb::Error("an 'ewma' volatility needs its 'decay' (RiskMetrics uses 0.94 for daily returns)");
            }
            policy.volatility = qb::VolatilityModel{estimator, py::cast<std::size_t>(d["window"]), numberOr(d, "decay", 0.0)};
        }
        return policy;
    }

    qb::OnUndefined toOnUndefined(const std::string &rule)
    {
        return choose<qb::OnUndefined>(rule, "on_undefined", {{"fail", qb::OnUndefined::Fail}, {"hold", qb::OnUndefined::Hold}, {"cash", qb::OnUndefined::Cash}});
    }

    const char *onUndefinedName(qb::OnUndefined rule)
    {
        return rule == qb::OnUndefined::Hold ? "hold" : (rule == qb::OnUndefined::Cash ? "cash" : "fail");
    }

    qb::AllocationConfig toAllocation(const std::string &method, std::size_t lookback, const qb::RebalancePolicy &policy, const std::string &covariance,
                                      bool expanding, double minWeight, double maxWeight, double periodsPerYear, const std::string &onUndefined = "fail")
    {
        qb::AllocationConfig allocation;
        allocation.method = choose<qb::AllocationMethod>(method, "method",
                                                         {{"equal_weight", qb::AllocationMethod::EqualWeight},
                                                          {"minimum_variance", qb::AllocationMethod::MinimumVariance},
                                                          {"maximum_sharpe", qb::AllocationMethod::MaximumSharpe},
                                                          {"risk_parity", qb::AllocationMethod::RiskParity}});
        allocation.covariance = choose<qb::CovarianceEstimator>(covariance, "covariance",
                                                                {{"ledoit_wolf", qb::CovarianceEstimator::LedoitWolf}, {"sample", qb::CovarianceEstimator::Sample}});
        allocation.lookback = lookback;
        allocation.expanding = expanding;
        allocation.rebalancing = policy;
        allocation.min_weight = minWeight;
        allocation.max_weight = maxWeight;
        allocation.periods_per_year = periodsPerYear;
        allocation.on_undefined = toOnUndefined(onUndefined);
        return allocation;
    }

    // One entry of a grid: {"method", "lookback", "rebalance"} and, optional,
    // the other parameters of run_allocation that describe the strategy.
    qb::AllocationConfig toAllocation(const py::dict &entry, double periodsPerYear)
    {
        const py::dict e = keysOf(entry, "a configuration of the grid",
                                  {"method", "lookback", "rebalance", "rebalance_anchor", "triggers", "min_trade", "cooldown", "covariance", "expanding",
                                   "min_weight", "max_weight", "on_undefined"},
                                  {"method", "lookback", "rebalance"});
        const py::object none = py::none();
        const qb::RebalancePolicy policy = toPolicy(e["rebalance"], e.contains("rebalance_anchor") ? py::object(e["rebalance_anchor"]) : none,
                                                    e.contains("triggers") ? py::object(e["triggers"]) : none, numberOr(e, "min_trade", 0.0),
                                                    e.contains("cooldown") ? py::cast<std::size_t>(e["cooldown"]) : 0);
        return toAllocation(py::cast<std::string>(e["method"]), py::cast<std::size_t>(e["lookback"]), policy,
                            e.contains("covariance") ? py::cast<std::string>(e["covariance"]) : std::string("ledoit_wolf"),
                            e.contains("expanding") && py::cast<bool>(e["expanding"]), numberOr(e, "min_weight", 0.0), numberOr(e, "max_weight", 1.0),
                            periodsPerYear, e.contains("on_undefined") ? py::cast<std::string>(e["on_undefined"]) : std::string("fail"));
    }

    // The rebalancing days without a portfolio and the rule the strategy
    // followed on them (B13, section 4).
    py::dict toUndefined(const std::vector<qb::UndefinedDay> &days, qb::OnUndefined rule)
    {
        std::vector<qb::Date> dates;
        py::list messages;
        for (const qb::UndefinedDay &d : days)
        {
            dates.push_back(d.date);
            messages.append(d.message);
        }
        py::dict out;
        out["rule"] = onUndefinedName(rule);
        out["count"] = days.size();
        out["dates"] = fromDates(dates);
        out["messages"] = messages;
        return out;
    }

    // `pairs`: the reasons of a portfolio of pairs, which name two assets.
    py::list toReasons(const std::vector<qb::RebalanceReason> &reasons, bool pairs)
    {
        py::list out;
        for (const qb::RebalanceReason &r : reasons)
        {
            py::dict item;
            item["cause"] = qb::cause_name(r.cause);
            item["asset"] = r.asset == qb::npos ? py::object(py::none()) : py::object(py::int_(r.asset));
            item["observed"] = r.observed;
            item["limit"] = r.limit;
            if (pairs)
            {
                item["other"] = r.other == qb::npos ? py::object(py::none()) : py::object(py::int_(r.other));
            }
            out.append(item);
        }
        return out;
    }

    // Dates of which some do not exist: NaT.
    py::object fromDates(const std::vector<std::optional<qb::Date>> &dates)
    {
        py::array_t<std::int64_t> days(static_cast<py::ssize_t>(dates.size()));
        for (std::size_t k = 0; k < dates.size(); ++k)
        {
            days.mutable_at(static_cast<py::ssize_t>(k)) = dates[k] ? static_cast<std::int64_t>(*dates[k]) : std::numeric_limits<std::int64_t>::min();
        }
        return days.attr("astype")("datetime64[D]");
    }

    // One row per pair: its formation date, its two assets, their distance and
    // the standard deviation of the difference of their indices.
    template <class T>
    py::dict toPairTable(const std::vector<T> &pairs)
    {
        const std::size_t n = pairs.size();
        std::vector<qb::Date> formed(n);
        py::array_t<std::int64_t> asset(static_cast<py::ssize_t>(n));
        py::array_t<std::int64_t> other(static_cast<py::ssize_t>(n));
        std::vector<double> distance(n);
        std::vector<double> sigma(n);
        for (std::size_t k = 0; k < n; ++k)
        {
            formed[k] = pairs[k].formed;
            asset.mutable_at(static_cast<py::ssize_t>(k)) = static_cast<std::int64_t>(pairs[k].pair.first);
            other.mutable_at(static_cast<py::ssize_t>(k)) = static_cast<std::int64_t>(pairs[k].pair.second);
            distance[k] = pairs[k].pair.distance;
            sigma[k] = pairs[k].pair.sigma;
        }
        py::dict out;
        out["formed"] = fromDates(formed);
        out["asset"] = asset;
        out["other"] = other;
        out["distance"] = toArray(distance);
        out["sigma"] = toArray(sigma);
        return out;
    }

    // Every pair of a run, and its positions: `openings` has one row for each,
    // `pair` being the row of its pair.
    py::dict toPairs(const std::vector<qb::PairRecord> &pairs)
    {
        std::vector<std::int64_t> pair;
        std::vector<std::int64_t> side;
        std::vector<std::optional<qb::Date>> opened;
        std::vector<std::optional<qb::Date>> closed;
        py::list cause;
        for (std::size_t k = 0; k < pairs.size(); ++k)
        {
            for (const qb::PairOpening &o : pairs[k].openings)
            {
                pair.push_back(static_cast<std::int64_t>(k));
                side.push_back(o.side);
                opened.emplace_back(o.opened);
                closed.push_back(o.closed);
                cause.append(o.closed ? py::object(py::str(qb::cause_name(o.cause))) : py::object(py::none()));
            }
        }
        py::dict openings;
        openings["pair"] = py::array_t<std::int64_t>(static_cast<py::ssize_t>(pair.size()), pair.data());
        openings["side"] = py::array_t<std::int64_t>(static_cast<py::ssize_t>(side.size()), side.data());
        openings["opened"] = fromDates(opened);
        openings["closed"] = fromDates(closed);
        openings["cause"] = cause;
        py::dict out = toPairTable(pairs);
        out["openings"] = openings;
        return out;
    }

    // The pairs that can trade on the day of a decision.
    py::dict toPairs(const std::vector<qb::LivePair> &pairs)
    {
        std::vector<std::int64_t> side;
        std::vector<std::optional<qb::Date>> opened;
        std::vector<double> spread;
        for (const qb::LivePair &p : pairs)
        {
            side.push_back(p.side);
            opened.push_back(p.opened);
            spread.push_back(p.spread);
        }
        py::dict out = toPairTable(pairs);
        out["side"] = py::array_t<std::int64_t>(static_cast<py::ssize_t>(side.size()), side.data());
        out["opened"] = fromDates(opened);
        out["spread"] = toArray(spread);
        return out;
    }

    py::array_t<std::int64_t> toIntegers(const std::vector<std::int64_t> &values)
    {
        return py::array_t<std::int64_t>(static_cast<py::ssize_t>(values.size()), values.data());
    }

    // Every position of a portfolio of residuals (ADR-026).
    py::dict toResiduals(const std::vector<qb::ResidualRecord> &positions)
    {
        std::vector<std::int64_t> asset;
        std::vector<std::int64_t> other;
        std::vector<std::int64_t> side;
        std::vector<double> beta;
        std::vector<double> score;
        std::vector<qb::Date> opened;
        std::vector<std::optional<qb::Date>> closed;
        py::list cause;
        for (const qb::ResidualRecord &p : positions)
        {
            asset.push_back(static_cast<std::int64_t>(p.stock));
            other.push_back(static_cast<std::int64_t>(p.hedge));
            side.push_back(p.side);
            beta.push_back(p.beta);
            score.push_back(p.score);
            opened.push_back(p.opened);
            closed.push_back(p.closed);
            cause.append(p.closed ? py::object(py::str(qb::cause_name(p.cause))) : py::object(py::none()));
        }
        py::dict out;
        out["asset"] = toIntegers(asset);
        out["other"] = toIntegers(other);
        out["side"] = toIntegers(side);
        out["beta"] = toArray(beta);
        out["score"] = toArray(score);
        out["opened"] = fromDates(opened);
        out["closed"] = fromDates(closed);
        out["cause"] = cause;
        return out;
    }

    // The stocks with a model or a position on the day of a decision.
    py::dict toResiduals(const std::vector<qb::LiveResidual> &stocks)
    {
        std::vector<std::int64_t> asset;
        std::vector<std::int64_t> other;
        std::vector<std::int64_t> side;
        std::vector<double> beta;
        std::vector<double> score;
        std::vector<double> reversion;
        std::vector<std::optional<qb::Date>> opened;
        for (const qb::LiveResidual &p : stocks)
        {
            asset.push_back(static_cast<std::int64_t>(p.stock));
            other.push_back(static_cast<std::int64_t>(p.state.hedge));
            side.push_back(p.state.side);
            beta.push_back(p.state.beta);
            score.push_back(p.state.score);
            reversion.push_back(p.state.reversion);
            opened.push_back(p.opened);
        }
        py::dict out;
        out["asset"] = toIntegers(asset);
        out["other"] = toIntegers(other);
        out["side"] = toIntegers(side);
        out["beta"] = toArray(beta);
        out["score"] = toArray(score);
        out["reversion"] = toArray(reversion);
        out["opened"] = fromDates(opened);
        return out;
    }

    py::list columnNames(const std::vector<qb::StrategyColumn> &columns, const py::object &assets, std::size_t width);

    py::dict toConventions(const qb::Conventions &c, const std::string &strategy)
    {
        py::dict conventions;
        conventions["execution"] = c.execution;
        conventions["valuation"] = c.valuation;
        conventions["costs"] = c.costs;
        conventions["cash"] = c.cash;
        conventions["corporate_actions"] = c.corporate_actions;
        conventions["turnover"] = c.turnover;
        conventions["strategy"] = strategy;
        if (!c.futures.empty())
        {
            conventions["futures"] = c.futures;
        }
        return conventions;
    }

    py::list toQuality(const qb::QualityReport &report)
    {
        py::list quality;
        for (const qb::QualityIssue &issue : report.issues)
        {
            py::dict item;
            item["severity"] = issue.severity == qb::Severity::Error ? "error" : "warning";
            item["asset"] = issue.asset == qb::npos ? py::object(py::none()) : py::object(py::int_(issue.asset));
            item["count"] = issue.count;
            item["message"] = issue.message;
            quality.append(item);
        }
        return quality;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict runAllocationGrid(const py::object &dates, const Array &close, const py::list &grid, double initialCapital, double proportionalCost,
                               const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
                               const Members &universe, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
                               const py::object &dividends, const py::object &splits, const py::object &delistings,
                               const std::string &timing, std::size_t extraLagDays, std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                               const py::object &spreadEstimator, std::size_t spreadWindow, std::size_t spreadMinPairs,
                               const py::object &impactCoefficient, std::size_t impactWindow,
                               const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                               const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                               double periodsPerYear, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const Setup setup(dates, close, open, high, low, volume, universe, cashRate, borrowRate, dividends, splits, delistings, initialCapital, proportionalCost,
                          timing, extraLagDays, startIndex, allowBorrowing, allowShort, wholeShares, sizing, spreadEstimator, spreadWindow, spreadMinPairs,
                          impactCoefficient, impactWindow, instruments, initialMarginTable, maintenanceMarginTable, costPerUnit);
        std::vector<qb::AllocationConfig> configurations;
        for (const py::handle &entry : grid)
        {
            configurations.push_back(toAllocation(py::cast<py::dict>(entry), periodsPerYear));
        }
        const std::optional<qb::FuturesBook> book = toFuturesBook(futuresRoots, rollDays);
        const Control control(progress, cancel);
        qb::GridResult result;
        {
            const py::gil_scoped_release release;
            result = qb::run_allocation_grid(setup.market, configurations, setup.backtest, threads, control.get(), book ? &*book : nullptr);
        }
        py::dict out;
        out["dates"] = fromDates(result.dates);
        out["returns"] = toArray(result.returns, result.dates.size(), result.configurations);
        out["descriptions"] = result.descriptions;
        out["final_values"] = toArray(result.final_values);
        return out;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    // The run of an allocation and its comparison points, as run_allocation
    // and run_strategy return it.
    py::dict allocationRun(const Setup &setup, const qb::AllocationConfig &allocation, const py::object &futuresRoots, const py::object &rollDays,
                           std::size_t startIndex, double periodsPerYear, const Callback &progress, const Callback &cancel)
    {
        const qb::MarketData &market = setup.market;
        const qb::BacktestConfig &backtest = setup.backtest;
        const std::optional<qb::FuturesBook> book = toFuturesBook(futuresRoots, rollDays);
        const Control control(progress, cancel);
        qb::ComparedRuns runs;
        {
            const py::gil_scoped_release release;
            runs = qb::run_with_comparisons(market, allocation, backtest, control.get(), book ? &*book : nullptr);
        }

        const bool pairs = allocation.pairs.has_value();
        const bool residuals = allocation.residuals.has_value();
        py::dict conventions = toConventions(runs.strategy.conventions, runs.description);
        if (!runs.buy_and_hold_omitted.empty())
        {
            conventions["buy_and_hold"] = runs.buy_and_hold_omitted;
        }
        if (!runs.equal_weight_rule.empty())
        {
            conventions["equal_weight"] = runs.equal_weight_rule;
        }
        const py::list quality = toQuality(runs.strategy.quality);

        const std::size_t rebalancings = runs.allocations.size();
        std::vector<qb::Date> allocationDates(rebalancings);
        std::vector<double> weights;
        std::vector<double> inSample(rebalancings);
        std::vector<double> shrinkage(rebalancings);
        py::array_t<std::uint64_t> eligible(static_cast<py::ssize_t>(rebalancings));
        py::list reasons;
        for (std::size_t k = 0; k < rebalancings; ++k)
        {
            const qb::AllocationRecord &record = runs.allocations[k];
            reasons.append(toReasons(record.reasons, pairs || residuals));
            allocationDates[k] = record.date;
            weights.insert(weights.end(), record.weights.begin(), record.weights.end());
            inSample[k] = record.in_sample_sharpe;
            shrinkage[k] = record.shrinkage;
            eligible.mutable_at(static_cast<py::ssize_t>(k)) = record.eligible;
        }
        py::dict allocations;
        allocations["dates"] = fromDates(allocationDates);
        allocations["weights"] = toArray(weights, rebalancings, runs.columns.empty() ? market.assets : runs.columns.size());
        allocations["eligible"] = eligible;
        allocations["in_sample_sharpe"] = toArray(inSample);
        allocations["shrinkage"] = toArray(shrinkage);
        allocations["reasons"] = reasons;
        allocations["columns"] = columnNames(runs.columns, py::none(), runs.columns.empty() ? market.assets : runs.columns.size());

        // Section 5.2 of the companion: what trading costs the strategy.
        const qb::CostSummary summary = qb::summarize_costs(runs.strategy, runs.gross ? *runs.gross : runs.strategy, market.cash_rate,
                                                            startIndex, periodsPerYear, 0.95);
        py::dict costSummary;
        costSummary["annualized_turnover"] = summary.annualized_turnover;
        costSummary["annual_cost_bps"] = summary.annual_cost_bps;
        costSummary["break_even_cost"] = summary.break_even_cost ? py::object(toDict(*summary.break_even_cost)) : py::object(py::none());
        if (setup.dollarVolume.empty())
        {
            costSummary["participation"] = py::none();
        }
        else
        {
            // Share of the daily traded amount taken by the executions.
            const qb::Participation share = qb::participation(runs.strategy, {setup.dollarVolume.data(), setup.days.size(), market.assets}, setup.days);
            py::dict participation;
            participation["executions"] = share.executions;
            participation["maximum"] = share.maximum;
            participation["median"] = share.median;
            costSummary["participation"] = participation;
        }

        py::dict out;
        out["strategy"] = toDict(runs.strategy);
        out["equal_weight"] = toDict(runs.equal_weight);
        out["buy_and_hold"] = runs.buy_and_hold ? py::object(toDict(*runs.buy_and_hold)) : py::object(py::none());
        out["gross"] = runs.gross ? py::object(toDict(*runs.gross)) : py::object(py::none());
        out["cost_summary"] = costSummary;
        out["allocations"] = allocations;
        if (pairs)
        {
            out["pairs"] = toPairs(runs.pairs);
        }
        if (residuals)
        {
            out["residuals"] = toResiduals(runs.residuals);
        }
        out["undefined_days"] = toUndefined(runs.undefined_days, allocation.on_undefined);
        out["conventions"] = conventions;
        out["quality"] = quality;
        return out;
    }

    py::dict runAllocation(const py::object &dates, const Array &close,
                           const std::string &method, std::size_t lookback, const py::object &rebalance, double initialCapital, double proportionalCost,
                           const py::object &rebalanceAnchor, const py::object &triggers, double minTrade, std::size_t cooldown,
                           const std::string &onUndefined, const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
                           const Members &universe, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
                           const py::object &dividends, const py::object &splits, const py::object &delistings,
                           const std::string &covariance, bool expanding, double minWeight, double maxWeight,
                           const std::string &timing, std::size_t extraLagDays, std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                           const py::object &spreadEstimator, std::size_t spreadWindow, std::size_t spreadMinPairs,
                           const py::object &impactCoefficient, std::size_t impactWindow,
                           const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                           const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                           double periodsPerYear, const Callback &progress, const Callback &cancel)
    {
        const Setup setup(dates, close, open, high, low, volume, universe, cashRate, borrowRate, dividends, splits, delistings, initialCapital, proportionalCost,
                          timing, extraLagDays, startIndex, allowBorrowing, allowShort, wholeShares, sizing, spreadEstimator, spreadWindow, spreadMinPairs,
                          impactCoefficient, impactWindow, instruments, initialMarginTable, maintenanceMarginTable, costPerUnit);
        const qb::AllocationConfig allocation = toAllocation(method, lookback, toPolicy(rebalance, rebalanceAnchor, triggers, minTrade, cooldown), covariance,
                                                             expanding, minWeight, maxWeight, periodsPerYear, onUndefined);

        return allocationRun(setup, allocation, futuresRoots, rollDays, startIndex, periodsPerYear, progress, cancel);
    }

    // ---- The decision at one date (B9) ----

    // The first `rows` rows of an optional array.
    template <class T>
    std::optional<T> head(const std::optional<T> &array, std::size_t rows)
    {
        if (!array)
        {
            return array;
        }
        return py::cast<T>(array->attr("__getitem__")(py::slice(0, static_cast<py::ssize_t>(rows), 1)));
    }

    // The name of each column the strategy decides on: the name given in
    // `assets` (or the index) of an equity, the name of a futures product.
    py::list columnNames(const std::vector<qb::StrategyColumn> &columns, const py::object &assets, std::size_t width)
    {
        py::list out;
        for (std::size_t j = 0; j < width; ++j)
        {
            if (!columns.empty() && columns[j].asset == qb::npos)
            {
                out.append(py::str(columns[j].root));
                continue;
            }
            const std::size_t asset = columns.empty() ? j : columns[j].asset;
            out.append(assets.is_none() ? py::object(py::int_(asset)) : py::object(assets[py::int_(asset)]));
        }
        return out;
    }

    py::object byAsset(const std::vector<double> &values, const py::list &names, bool named)
    {
        if (!named)
        {
            return py::none();
        }
        py::dict out;
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            if (!std::isnan(values[i]))
            {
                out[names[i]] = values[i];
            }
        }
        return out;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    // The decision at one date, as decision_at and decide_strategy return it.
    py::dict decisionOutput(const qb::DecisionAt &d, const std::vector<qb::Date> &all, const py::object &assets, const qb::AllocationConfig &allocation)
    {
        const bool pairs = allocation.pairs.has_value();
        const bool residuals = allocation.residuals.has_value();
        const py::list names = columnNames(d.columns, assets, d.held.size());
        const bool named = !assets.is_none() || !d.columns.empty();
        py::dict out;
        out["as_of"] = py::module_::import("numpy").attr("datetime64")(qb::format_date(d.as_of), "D");
        out["rebalances"] = d.rebalances;
        out["columns"] = names;
        out["held"] = toArray(d.held);
        out["held_by_asset"] = byAsset(d.held, names, named);
        if (d.rebalances)
        {
            const qb::AllocationRecord &r = *d.record;
            py::list untouched;
            for (std::size_t i = 0; i < r.weights.size(); ++i)
            {
                if (std::isnan(r.weights[i]))
                {
                    untouched.append(names[i]);
                }
            }
            out["weights"] = toArray(r.weights);
            out["weights_by_asset"] = byAsset(r.weights, names, named);
            out["untouched"] = untouched;
            out["reasons"] = toReasons(r.reasons, pairs || residuals);
            out["eligible"] = r.eligible;
            out["in_sample_sharpe"] = r.in_sample_sharpe;
            out["shrinkage"] = r.shrinkage;
        }
        else
        {
            for (const char *key : {"weights", "weights_by_asset", "untouched", "eligible", "in_sample_sharpe", "shrinkage"})
            {
                out[key] = py::none();
            }
            out["reasons"] = py::list();
        }
        if (pairs)
        {
            out["pairs"] = toPairs(d.pairs);
        }
        if (residuals)
        {
            out["residuals"] = toResiduals(d.residuals);
        }
        // Sized at the decision close (issue #45): the shares or contracts to
        // hold once executed, one per column of 'close' (a contract, not a
        // product), None where the asset is left untouched.
        const std::vector<double> &targets = d.run.decision_targets;
        if (!targets.empty())
        {
            out["target_quantities"] = toArray(targets);
            if (assets.is_none())
            {
                out["target_quantities_by_asset"] = py::none();
            }
            else
            {
                py::dict byName;
                for (std::size_t i = 0; i < targets.size(); ++i)
                {
                    byName[assets[py::int_(i)]] = std::isnan(targets[i]) ? py::object(py::none()) : py::object(py::float_(targets[i]));
                }
                out["target_quantities_by_asset"] = byName;
            }
        }
        else
        {
            out["target_quantities"] = py::none();
            out["target_quantities_by_asset"] = py::none();
        }
        py::dict conventions = toConventions(d.run.conventions, d.description);
        conventions["decision"] = "taken after the close of " + qb::format_date(d.as_of) + " with the data up to that close, by replaying the strategy from " +
                                  qb::format_date(all.front()) + ": the state of its calendar and of its triggers is that of the backtest on that day";
        out["conventions"] = conventions;
        out["quality"] = toQuality(d.run.quality);
        out["undefined_days"] = toUndefined(d.undefined_days, allocation.on_undefined);
        const qb::BuildInfo &b = qb::build_info();
        py::dict info;
        info["version"] = std::string(b.version);
        info["git_sha"] = std::string(b.git_sha);
        out["build_info"] = info;
        return out;
    }

    py::dict decisionAt(const py::object &dates, const Array &close, const py::object &asOf,
                        const std::string &method, std::size_t lookback, const py::object &rebalance, double initialCapital, double proportionalCost,
                        const py::object &rebalanceAnchor, const py::object &triggers, double minTrade, std::size_t cooldown, const std::string &onUndefined,
                        const py::object &assets,
                        const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
                        const Members &universe, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
                        const py::object &dividends, const py::object &splits, const py::object &delistings,
                        const std::string &covariance, bool expanding, double minWeight, double maxWeight,
                        const std::string &timing, std::size_t extraLagDays, std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                        const py::object &spreadEstimator, std::size_t spreadWindow, std::size_t spreadMinPairs,
                        const py::object &impactCoefficient, std::size_t impactWindow,
                        const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                        const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                        double periodsPerYear, const Callback &progress, const Callback &cancel)
    {
        // Only the rows up to the decision day reach the engine: what comes
        // after cannot be read, by the strategy or by a cost estimate.
        const std::vector<qb::Date> all = toDates(dates, "dates");
        const qb::Date day = toDate(asOf, "as_of");
        const auto found = std::lower_bound(all.begin(), all.end(), day);
        if (found == all.end() || *found != day)
        {
            throw qb::Error("as_of " + qb::format_date(day) +
                            " is not a date of the data: a decision is taken after the close of a trading day, with the data up to it");
        }
        const std::size_t rows = static_cast<std::size_t>(found - all.begin()) + 1;
        if (startIndex >= rows)
        {
            throw qb::Error("'start_index' is after as_of: the book does not exist yet on that day");
        }
        const std::size_t columns = close.ndim() == 2 ? static_cast<std::size_t>(close.shape(1)) : 0;
        if (!assets.is_none() && py::len(assets) != columns)
        {
            throw qb::Error("'assets' must name every column of 'close', in order: " + std::to_string(py::len(assets)) + " names for " +
                            std::to_string(columns) + " columns");
        }
        const py::object cutDates = dates.attr("__getitem__")(py::slice(0, static_cast<py::ssize_t>(rows), 1));
        const Array cutClose = *head(std::optional<Array>(close), rows);
        const std::optional<Array> cutOpen = head(open, rows), cutHigh = head(high, rows), cutLow = head(low, rows), cutVolume = head(volume, rows);
        const Members cutUniverse = head(universe, rows);
        const std::optional<Array> cutCash = head(cashRate, rows), cutBorrow = head(borrowRate, rows);

        const Setup setup(cutDates, cutClose, cutOpen, cutHigh, cutLow, cutVolume, cutUniverse, cutCash, cutBorrow, dividends, splits, delistings, initialCapital,
                          proportionalCost, timing, extraLagDays, startIndex, allowBorrowing, allowShort, wholeShares, sizing, spreadEstimator, spreadWindow,
                          spreadMinPairs, impactCoefficient, impactWindow, instruments, head(initialMarginTable, rows), head(maintenanceMarginTable, rows),
                          costPerUnit);
        const qb::AllocationConfig allocation = toAllocation(method, lookback, toPolicy(rebalance, rebalanceAnchor, triggers, minTrade, cooldown), covariance,
                                                             expanding, minWeight, maxWeight, periodsPerYear, onUndefined);
        const std::optional<qb::FuturesBook> book = toFuturesBook(futuresRoots, rollDays);
        const Control control(progress, cancel);
        qb::DecisionAt d;
        {
            const py::gil_scoped_release release;
            d = qb::decide_at(setup.market, allocation, setup.backtest, control.get(), book ? &*book : nullptr);
        }

        return decisionOutput(d, all, assets, allocation);
    }

    // ---- Validation: a table of returns, one column per configuration ----

    qb::MatrixView configurations(const Array &returns)
    {
        if (returns.ndim() != 2)
        {
            throw qb::Error("'returns' must be a two-dimensional array, one row per period and one column per configuration tried");
        }
        return {returns.data(), static_cast<std::size_t>(returns.shape(0)), static_cast<std::size_t>(returns.shape(1))};
    }

    py::array_t<std::uint64_t> toIndexArray(const std::vector<std::size_t> &values)
    {
        py::array_t<std::uint64_t> out(static_cast<py::ssize_t>(values.size()));
        for (std::size_t k = 0; k < values.size(); ++k)
        {
            out.mutable_at(static_cast<py::ssize_t>(k)) = values[k];
        }
        return out;
    }

    py::dict walkForward(const Array &returns, std::size_t train, std::size_t test, bool expanding, double periodsPerYear)
    {
        const qb::WalkForwardResult r = qb::walk_forward(configurations(returns), {train, test, expanding, periodsPerYear});
        py::list folds;
        for (const qb::WalkForwardFold &fold : r.folds)
        {
            py::dict item;
            item["train_begin"] = fold.train_begin;
            item["train_end"] = fold.train_end;
            item["test_begin"] = fold.test_begin;
            item["test_end"] = fold.test_end;
            item["chosen"] = fold.chosen;
            item["in_sample_sharpe"] = fold.in_sample_sharpe;
            item["out_of_sample_sharpe"] = fold.out_of_sample_sharpe;
            folds.append(item);
        }
        py::dict out;
        out["folds"] = folds;
        out["first_row"] = r.first_row;
        out["returns"] = toArray(r.returns);
        out["chosen"] = toIndexArray(r.chosen);
        return out;
    }

    py::dict combinatorialPurgedCv(const Array &returns, std::size_t groups, std::size_t testGroups, std::size_t purge, std::size_t embargo, double periodsPerYear)
    {
        qb::CpcvConfig config;
        config.groups = groups;
        config.test_groups = testGroups;
        config.purge = purge;
        config.embargo = embargo;
        config.periods_per_year = periodsPerYear;
        const qb::MatrixView view = configurations(returns);
        const qb::CpcvResult r = qb::combinatorial_purged_cv(view, config);
        py::dict out;
        out["splits"] = r.splits;
        out["paths"] = r.paths;
        out["path_sharpes"] = toArray(r.path_sharpes);
        out["path_returns"] = toArray(r.path_returns, r.paths, view.rows());
        out["in_sample_sharpes"] = toArray(r.in_sample_sharpes);
        out["out_of_sample_sharpes"] = toArray(r.out_of_sample_sharpes);
        out["chosen"] = toIndexArray(r.chosen);
        return out;
    }

    py::dict deflatedSharpe(const Array &returns, long long otherTrials, double periodsPerYear)
    {
        if (!(periodsPerYear > 0.0))
        {
            throw qb::Error("the number of periods per year must be positive");
        }
        if (otherTrials < 0)
        {
            throw qb::Error("'other_trials' must be a non-negative count");
        }
        const qb::DeflatedSharpe d = qb::deflated_sharpe_of_best(configurations(returns), static_cast<qb::Index>(otherTrials));
        const double annual = std::sqrt(periodsPerYear);
        py::dict out;
        out["best"] = d.best;
        out["sharpe"] = d.sharpe * annual;
        out["expected_maximum"] = d.expected_maximum * annual;
        out["trials"] = d.trials;
        out["columns"] = d.columns;
        out["other_trials"] = d.other_trials;
        out["sharpe_deviation"] = d.sharpe_deviation * annual;
        out["deflated_sharpe_ratio"] = d.deflated_sharpe_ratio;
        return out;
    }

    py::dict backtestOverfitting(const Array &returns, std::size_t blocks, double periodsPerYear)
    {
        if (!(periodsPerYear > 0.0))
        {
            throw qb::Error("the number of periods per year must be positive");
        }
        const qb::BacktestOverfitting r = qb::probability_of_backtest_overfitting(configurations(returns), blocks);
        const double annual = std::sqrt(periodsPerYear);
        py::dict out;
        out["probability"] = r.probability;
        out["warning"] = qb::kBacktestOverfittingWarning;
        out["splits"] = r.splits;
        out["logits"] = toArray(r.logits);
        out["mean_in_sample_sharpe"] = r.mean_in_sample_sharpe * annual;
        out["mean_out_of_sample_sharpe"] = r.mean_out_of_sample_sharpe * annual;
        return out;
    }

    // ---- Multiple testing and forecast evaluation (B15) ----

    qb::BootstrapConfig bootstrapOf(std::size_t replications, double meanBlockLength, std::uint64_t seed, std::size_t threads)
    {
        qb::BootstrapConfig b;
        b.replications = replications;
        b.mean_block_length = meanBlockLength;
        b.seed = seed;
        b.threads = threads;
        return b;
    }

    py::dict dataSnooping(const Array &returns, const std::optional<Array> &benchmark, double level, std::size_t replications, double meanBlockLength,
                          std::uint64_t seed, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const qb::MatrixView view = configurations(returns);
        const std::span<const double> b = benchmark ? vector(*benchmark, "benchmark") : std::span<const double>{};
        const Control control(progress, cancel);
        qb::DataSnooping d;
        {
            const py::gil_scoped_release release;
            d = qb::data_snooping(view, b, level, bootstrapOf(replications, meanBlockLength, seed, threads), control.get());
        }
        py::dict rc;
        rc["best"] = d.reality_check.best;
        rc["statistic"] = d.reality_check.statistic;
        rc["p_value"] = d.reality_check.p_value;
        py::dict spa;
        spa["statistic"] = d.superior_predictive_ability.statistic;
        spa["p_lower"] = d.superior_predictive_ability.p_lower;
        spa["p_consistent"] = d.superior_predictive_ability.p_consistent;
        spa["p_upper"] = d.superior_predictive_ability.p_upper;
        spa["standard_errors"] = toArray(d.superior_predictive_ability.standard_errors);
        py::dict stepm;
        stepm["rejected"] = toIndexArray(d.stepm.rejected);
        stepm["critical_values"] = toArray(d.stepm.critical_values);
        stepm["t_statistics"] = toArray(d.stepm.t_statistics);
        stepm["level"] = d.stepm.level;
        py::dict out;
        out["trials"] = d.trials;
        out["observations"] = d.observations;
        out["reality_check"] = rc;
        out["superior_predictive_ability"] = spa;
        out["stepm"] = stepm;
        return out;
    }

    py::dict modelConfidenceSet(const Array &losses, double level, const std::string &statistic, std::size_t replications, double meanBlockLength,
                                std::uint64_t seed, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        qb::ConfidenceSetStatistic kind;
        if (statistic == "max")
        {
            kind = qb::ConfidenceSetStatistic::maximum;
        }
        else if (statistic == "range")
        {
            kind = qb::ConfidenceSetStatistic::range;
        }
        else
        {
            throw qb::Error("'statistic' must be 'max' or 'range'");
        }
        if (losses.ndim() != 2)
        {
            throw qb::Error("'losses' must be a two-dimensional array, one row per period and one column per model");
        }
        const qb::MatrixView view(losses.data(), static_cast<std::size_t>(losses.shape(0)), static_cast<std::size_t>(losses.shape(1)));
        const Control control(progress, cancel);
        qb::ModelConfidenceSet r;
        {
            const py::gil_scoped_release release;
            r = qb::model_confidence_set(view, level, kind, bootstrapOf(replications, meanBlockLength, seed, threads), control.get());
        }
        py::dict out;
        out["p_values"] = toArray(r.p_values);
        out["elimination_order"] = toIndexArray(r.elimination_order);
        out["included"] = toIndexArray(r.included);
        out["level"] = r.level;
        return out;
    }

    py::array_t<double> adjustedPValues(const Array &pValues, const std::string &method)
    {
        qb::PValueAdjustment kind;
        if (method == "bonferroni")
        {
            kind = qb::PValueAdjustment::bonferroni;
        }
        else if (method == "holm")
        {
            kind = qb::PValueAdjustment::holm;
        }
        else if (method == "benjamini_hochberg")
        {
            kind = qb::PValueAdjustment::benjamini_hochberg;
        }
        else if (method == "benjamini_yekutieli")
        {
            kind = qb::PValueAdjustment::benjamini_yekutieli;
        }
        else
        {
            throw qb::Error("'method' must be 'bonferroni', 'holm', 'benjamini_hochberg' or 'benjamini_yekutieli'");
        }
        return toArray(qb::adjusted_p_values(vector(pValues, "p_values"), kind));
    }

    py::dict toDict(const qb::HaircutAdjustment &a)
    {
        py::dict out;
        out["p_value"] = a.p_value;
        out["sharpe"] = a.sharpe;
        out["haircut"] = a.haircut;
        return out;
    }

    py::dict haircutSharpe(double sharpe, std::size_t observations, double periodsPerYear, double autocorrelation, const py::object &tests,
                           double correlation, std::size_t simulations, std::uint64_t seed, const std::optional<Array> &otherPValues, long long otherTrials, std::size_t threads)
    {
        qb::HaircutConfig config;
        config.observations = observations;
        config.periods_per_year = periodsPerYear;
        config.autocorrelation = autocorrelation;
        config.correlation = correlation;
        config.simulations = simulations;
        config.seed = seed;
        config.threads = threads;
        qb::HaircutSharpe h;
        if (otherTrials < 0)
        {
            throw qb::Error("'other_trials' must be a non-negative count");
        }
        if (otherPValues)
        {
            if (!tests.is_none())
            {
                throw qb::Error("give 'tests' or 'other_p_values', not both: with the p-values, the number of tests is one plus their number");
            }
            const std::span<const double> given = vector(*otherPValues, "other_p_values");
            const py::gil_scoped_release release;
            h = qb::haircut_sharpe_ratio(sharpe, config, given, static_cast<std::size_t>(otherTrials));
        }
        else
        {
            if (tests.is_none())
            {
                throw qb::Error("the haircut needs 'tests' (the number of tests, this one included) or 'other_p_values'");
            }
            if (otherTrials > 0)
            {
                throw qb::Error("'other_trials' goes with 'other_p_values': 'tests' already counts every test");
            }
            config.tests = py::cast<std::size_t>(tests);
            const py::gil_scoped_release release;
            h = qb::haircut_sharpe_ratio(sharpe, config);
        }
        py::dict out;
        out["sharpe"] = h.sharpe;
        out["corrected_sharpe"] = h.corrected_sharpe;
        out["t_statistic"] = h.t_statistic;
        out["p_value"] = h.p_value;
        out["tests"] = h.tests;
        out["bonferroni"] = toDict(h.bonferroni);
        out["holm"] = toDict(h.holm);
        out["bhy"] = toDict(h.bhy);
        out["average"] = toDict(h.average);
        return out;
    }

    // The tables of a factor risk model, kept alive for the time of the call.
    struct FactorTables
    {
        using Codes = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

        Array returns;
        Array marketEquity;
        std::optional<Array> styles;
        std::vector<std::int32_t> industries;
        qb::FactorMarket market;

        FactorTables(const Array &r, const Array &equity, const std::optional<py::array> &codes, const std::optional<Array> &s)
            : returns(r), marketEquity(equity), styles(s)
        {
            market.returns = table(returns, "returns");
            market.market_equity = table(marketEquity, "market_equity");
            const std::size_t rows = market.returns.rows();
            const std::size_t assets = market.returns.cols();
            if (codes)
            {
                // A float table would hide a NaN or a fraction in the cast.
                if (codes->dtype().kind() != 'i' && codes->dtype().kind() != 'u')
                {
                    throw qb::Error("'industries' must be an array of integers: 0, 1, 2..., and -1 where it is missing");
                }
                const Codes values(*codes);
                if (values.ndim() != 2 || static_cast<std::size_t>(values.shape(0)) != rows || static_cast<std::size_t>(values.shape(1)) != assets)
                {
                    throw qb::Error("'industries' must have the shape of 'returns'");
                }
                industries.reserve(rows * assets);
                for (py::ssize_t k = 0; k < values.size(); ++k)
                {
                    const std::int64_t code = values.data()[k];
                    if (code >= static_cast<std::int64_t>(assets))
                    {
                        throw qb::Error("there are more industries than assets: number the industries 0, 1, 2...");
                    }
                    industries.push_back(code < 0 ? -1 : static_cast<std::int32_t>(code));
                }
                market.industries = industries;
            }
            if (styles)
            {
                if (styles->ndim() != 3 || static_cast<std::size_t>(styles->shape(0)) != rows || static_cast<std::size_t>(styles->shape(1)) != assets)
                {
                    throw qb::Error("'styles' must have one value per period, asset and style, in that order");
                }
                market.styles = {styles->data(), static_cast<std::size_t>(styles->size())};
                market.style_count = static_cast<std::size_t>(styles->shape(2));
            }
        }

        FactorTables(const FactorTables &) = delete;
        FactorTables &operator=(const FactorTables &) = delete;
    };

    std::size_t rowOf(const std::optional<std::int64_t> &row, std::size_t fallback, const char *name)
    {
        if (row && *row < 0)
        {
            throw qb::Error(std::string("'") + name + "' must be a row of the data, counted from 0");
        }
        return row ? static_cast<std::size_t>(*row) : fallback;
    }

    py::dict factorRiskModel(const Array &returns, const Array &marketEquity, const std::optional<py::array> &industries,
                             const std::optional<Array> &styles, const std::optional<std::int64_t> &asOf, const std::optional<Array> &portfolios,
                             const qb::FactorRiskConfig &config)
    {
        const FactorTables tables(returns, marketEquity, industries, styles);
        const std::size_t assets = tables.market.returns.cols();
        const std::size_t rows = tables.market.returns.rows();
        const std::size_t row = rowOf(asOf, rows == 0 ? 0 : rows - 1, "as_of");
        const qb::MatrixView weights = table(portfolios, "portfolios");
        if (!weights.empty() && weights.cols() != assets)
        {
            throw qb::Error("'portfolios' must have one row per portfolio and one column per asset");
        }
        qb::FactorRiskModel m;
        std::vector<qb::PortfolioRisk> risks;
        {
            const py::gil_scoped_release release;
            m = qb::factor_risk_model(tables.market, row, config);
            for (std::size_t p = 0; p < weights.rows(); ++p)
            {
                risks.push_back(qb::portfolio_risk(m, weights.row(p)));
            }
        }
        py::array_t<bool> structural(static_cast<py::ssize_t>(assets));
        std::transform(m.structural.begin(), m.structural.end(), structural.mutable_data(), [](std::uint8_t x)
                       { return x != 0; });
        py::list held;
        for (const qb::PortfolioRisk &r : risks)
        {
            py::dict risk;
            risk["volatility"] = r.volatility;
            risk["factor_volatility"] = r.factor_volatility;
            risk["specific_volatility"] = r.specific_volatility;
            risk["exposures"] = toArray(r.exposures);
            risk["factor_contributions"] = toArray(r.factor_contributions);
            risk["specific_contribution"] = r.specific_contribution;
            risk["asset_contributions"] = toArray(r.asset_contributions);
            held.append(risk);
        }
        py::dict out;
        out["as_of"] = m.as_of;
        out["industries"] = m.industries;
        out["styles"] = m.styles;
        out["exposures"] = toArray(m.exposures, m.assets, m.factors);
        out["factor_covariance"] = toArray(m.factor_covariance, m.factors, m.factors);
        out["specific_volatility"] = toArray(m.specific_volatility);
        out["structural"] = structural;
        out["factor_returns"] = toArray(m.factor_returns, config.lookback, m.factors);
        out["clipped_eigenvalues"] = m.clipped_eigenvalues;
        out["factor_multiplier"] = m.factor_multiplier;
        out["specific_multiplier"] = m.specific_multiplier;
        out["portfolios"] = held;
        out["convention"] = "volatilities per period of the returns, not annualised; factors in order: market, industries, styles";
        return out;
    }

    qb::TestPortfolios testPortfolios(const std::optional<Array> &values, std::size_t rows, std::size_t assets, const char *name)
    {
        qb::TestPortfolios out;
        if (!values)
        {
            return out;
        }
        const py::ssize_t last = values->ndim() - 1;
        const bool dated = values->ndim() == 3;
        if ((values->ndim() != 2 && !dated) || static_cast<std::size_t>(values->shape(last)) != assets ||
            (dated && static_cast<std::size_t>(values->shape(1)) != rows))
        {
            throw qb::Error(std::string("'") + name + "' must have the shape (portfolios, assets) or (portfolios, periods, assets)");
        }
        out.values = {values->data(), static_cast<std::size_t>(values->size())};
        out.count = static_cast<std::size_t>(values->shape(0));
        out.dated = dated;
        return out;
    }

    py::dict factorRiskBacktest(const Array &returns, const Array &marketEquity, const std::optional<py::array> &industries,
                                const std::optional<Array> &styles, const std::optional<Array> &portfolios, const std::optional<Array> &alphas,
                                const std::optional<std::int64_t> &first, std::size_t horizon, std::size_t neweyWestLags, double confidence,
                                std::size_t threads, const Callback &progress, const Callback &cancel, const qb::FactorRiskConfig &model)
    {
        const FactorTables tables(returns, marketEquity, industries, styles);
        const std::size_t rows = tables.market.returns.rows();
        const std::size_t assets = tables.market.returns.cols();
        const qb::TestPortfolios given = testPortfolios(portfolios, rows, assets, "portfolios");
        const qb::TestPortfolios optimized = testPortfolios(alphas, rows, assets, "alphas");
        qb::FactorRiskBacktestConfig config;
        config.model = model;
        config.first = rowOf(first, model.first_forecast(), "first");
        config.horizon = horizon;
        config.bias = {neweyWestLags, confidence};
        config.threads = threads;
        const Control control(progress, cancel);
        qb::FactorRiskBacktest r;
        {
            const py::gil_scoped_release release;
            r = qb::factor_risk_backtest(tables.market, given, optimized, config, control.get());
        }
        const auto estimates = [&](std::size_t begin, std::size_t end)
        {
            py::list out;
            for (std::size_t p = begin; p < end; ++p)
            {
                out.append(toDict(r.bias[p]));
            }
            return out;
        };
        py::array_t<double> weights({static_cast<py::ssize_t>(r.as_of.size()), static_cast<py::ssize_t>(optimized.count), static_cast<py::ssize_t>(assets)});
        std::copy(r.optimized.begin(), r.optimized.end(), weights.mutable_data());
        py::dict out;
        out["as_of"] = toIndexArray(r.as_of);
        out["bias"] = estimates(0, given.count);
        out["optimized_bias"] = estimates(given.count, r.portfolios);
        out["volatility"] = toArray(r.volatility, r.as_of.size(), r.portfolios);
        out["realized"] = toArray(r.realized, r.as_of.size(), r.portfolios);
        const auto cube = [&r](const std::vector<double> &values)
        {
            py::array_t<double> a({static_cast<py::ssize_t>(r.as_of.size()), static_cast<py::ssize_t>(r.portfolios), static_cast<py::ssize_t>(r.factors)});
            std::copy(values.begin(), values.end(), a.mutable_data());
            return a;
        };
        out["exposures"] = cube(r.exposures);
        out["factor_contributions"] = cube(r.factor_contributions);
        out["specific_contribution"] = toArray(r.specific_contribution, r.as_of.size(), r.portfolios);
        out["omitted"] = toIndexArray(r.omitted);
        out["unrealized"] = toIndexArray(r.unrealized);
        out["idle"] = toIndexArray(r.idle);
        out["optimized_weights"] = weights;
        return out;
    }

    // factor_risk_backtest on the book of a run: the weights are the exposures
    // at each close over the value. The tables may start before the run, which
    // the lookback needs.
    py::dict strategyFactorRisk(const py::dict &run, const Array &returns, const Array &marketEquity, const std::optional<py::array> &industries,
                                const std::optional<Array> &styles, const py::object &dates, const py::object &industryNames, const py::object &styleNames,
                                std::size_t neweyWestLags, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel,
                                const qb::FactorRiskConfig &model)
    {
        const py::dict strategy = run.contains("strategy") ? py::cast<py::dict>(run["strategy"]) : run;
        const std::vector<qb::Date> runDates = toDates(strategy["dates"], "run dates");
        const std::vector<qb::Date> rowDates = dates.is_none() ? runDates : toDates(dates, "dates");
        const FactorTables tables(returns, marketEquity, industries, styles);
        const std::size_t rows = tables.market.returns.rows();
        const std::size_t assets = tables.market.returns.cols();
        if (!strategy.contains("exposure"))
        {
            throw qb::Error("the run has no 'exposure': give the result of a backtest");
        }
        const Array exposure = py::cast<Array>(strategy["exposure"]);
        const Array value = py::cast<Array>(strategy["value"]);
        if (rowDates.size() != rows)
        {
            throw qb::Error("the tables must have one row per date of the run, or of 'dates' when it is given");
        }
        if (exposure.ndim() != 2 || static_cast<std::size_t>(exposure.shape(0)) != runDates.size() || static_cast<std::size_t>(exposure.shape(1)) != assets ||
            static_cast<std::size_t>(value.size()) != runDates.size())
        {
            throw qb::Error("the tables must have one column per asset of the run");
        }
        const auto start = runDates.empty() ? rowDates.end() : std::find(rowDates.begin(), rowDates.end(), runDates.front());
        const std::size_t offset = static_cast<std::size_t>(start - rowDates.begin());
        if (rows - offset < runDates.size() || !std::equal(runDates.begin(), runDates.end(), start))
        {
            throw qb::Error("the dates of the run must be consecutive rows of 'dates': a forecast covers the next row");
        }
        for (std::size_t t = 1; t < rowDates.size(); ++t)
        {
            if (rowDates[t] <= rowDates[t - 1])
            {
                throw qb::Error("'dates' must be increasing");
            }
        }
        std::vector<double> weights(rows * assets, 0.0);
        for (std::size_t t = 0; t < runDates.size(); ++t)
        {
            bool finite = value.data()[t] > 0.0;
            for (std::size_t i = 0; i < assets; ++i)
            {
                const double w = exposure.data()[t * assets + i] / value.data()[t];
                weights[(offset + t) * assets + i] = w;
                finite = finite && std::isfinite(w);
            }
            if (!finite)
            {
                throw qb::Error("the value of the run must be positive and its exposures finite, on " + qb::format_date(runDates[t]));
            }
        }
        const std::size_t end = offset + runDates.size();
        qb::FactorMarket market = tables.market;
        market.returns = tables.market.returns.first_rows(end);
        market.market_equity = tables.market.market_equity.first_rows(end);
        market.industries = market.industries.empty() ? market.industries : market.industries.first(end * assets);
        market.styles = market.styles.first(end * assets * market.style_count);
        qb::FactorRiskBacktestConfig config;
        config.model = model;
        config.first = std::max(offset, model.first_forecast());
        config.bias = {neweyWestLags, confidence};
        config.threads = threads;
        const qb::TestPortfolios book{{weights.data(), end * assets}, 1, true};
        const Control control(progress, cancel);
        qb::FactorRiskBacktest r;
        {
            const py::gil_scoped_release release;
            r = qb::factor_risk_backtest(market, book, {}, config, control.get());
        }
        const std::size_t styleCount = market.style_count;
        const std::size_t industryCount = r.factors - 1 - styleCount;
        py::list names;
        names.append("market");
        const auto name = [&names](const py::object &given, const char *argument, const char *what, std::size_t count)
        {
            if (!given.is_none() && py::len(given) != count)
            {
                throw qb::Error(std::string("'") + argument + "' must have " + std::to_string(count) + " names");
            }
            for (std::size_t k = 0; k < count; ++k)
            {
                names.append(given.is_none() ? py::str(std::string(what) + " " + std::to_string(k)) : py::str(given[py::int_(k)]));
            }
        };
        name(industryNames, "industry_names", "industry", industryCount);
        name(styleNames, "style_names", "style", styleCount);
        std::vector<qb::Date> forecastDates;
        for (const std::size_t row : r.as_of)
        {
            forecastDates.push_back(rowDates[row]);
        }
        py::dict out;
        out["dates"] = fromDates(forecastDates);
        out["factor_names"] = names;
        out["industries"] = industryCount;
        out["bias"] = toDict(r.bias[0]);
        out["volatility"] = toArray(r.volatility);
        out["realized"] = toArray(r.realized);
        out["exposures"] = toArray(r.exposures, r.as_of.size(), r.factors);
        out["factor_contributions"] = toArray(r.factor_contributions, r.as_of.size(), r.factors);
        out["specific_contribution"] = toArray(r.specific_contribution);
        out["omitted"] = r.omitted[0];
        out["unrealized"] = r.unrealized[0];
        out["idle"] = r.idle[0];
        const auto held = weights.begin() + static_cast<std::ptrdiff_t>(config.first * assets);
        out["weights"] = toArray(std::vector<double>(held, held + static_cast<std::ptrdiff_t>(r.as_of.size() * assets)), r.as_of.size(), assets);
        out["convention"] = "factor risk model of ADR-025, on the exposures at the close over the value of the book, held still over the next period; cash and costs carry no risk";
        return out;
    }

    py::dict effectiveTrials(const Array &returns, std::uint64_t seed, std::size_t initializations, std::size_t maxClusters, double periodsPerYear,
                             std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const qb::MatrixView view = configurations(returns);
        qb::EffectiveTrialsConfig config;
        config.seed = seed;
        config.initializations = initializations;
        config.max_clusters = maxClusters;
        config.threads = threads;
        const Control control(progress, cancel);
        qb::EffectiveTrials e;
        {
            const py::gil_scoped_release release;
            e = qb::effective_number_of_trials(view, config, control.get());
        }
        const double annual = std::sqrt(periodsPerYear);
        std::vector<double> sharpes = e.cluster_sharpes;
        for (double &x : sharpes)
        {
            x *= annual;
        }
        py::dict out;
        out["trials"] = e.trials;
        out["clusters"] = e.clusters;
        out["labels"] = toIndexArray(e.labels);
        out["silhouettes"] = toArray(e.silhouettes);
        out["quality"] = e.quality;
        out["cluster_sharpes"] = toArray(sharpes);
        out["sharpe_deviation"] = e.sharpe_deviation * annual;
        return out;
    }

    qb::ForecastLoss lossOf(const std::string &loss)
    {
        if (loss == "squared")
        {
            return qb::ForecastLoss::squared;
        }
        if (loss == "absolute")
        {
            return qb::ForecastLoss::absolute;
        }
        throw qb::Error("'loss' must be 'squared' or 'absolute'");
    }

    py::dict toDict(const qb::ForecastTest &t)
    {
        py::dict out;
        out["statistic"] = t.statistic;
        out["p_value"] = t.p_value;
        out["observations"] = t.observations;
        out["lags"] = t.lags;
        out["mean_differential"] = t.mean_differential;
        return out;
    }

    py::dict outOfSampleR2(const Array &actual, const Array &forecast, const std::optional<Array> &benchmark, bool truncateNegative, double confidence,
                           std::size_t replications, double meanBlockLength, std::uint64_t seed, std::size_t threads)
    {
        std::span<const double> y = vector(actual, "actual");
        std::span<const double> f = vector(forecast, "forecast");
        std::vector<double> mean;
        std::span<const double> b;
        if (benchmark)
        {
            b = vector(*benchmark, "benchmark");
        }
        else
        {
            // The historical mean of the realised values, from the second
            // period on.
            mean = qb::expanding_mean_forecasts(y);
            y = y.subspan(1);
            if (f.size() != actual.size())
            {
                throw qb::Error("the realised values and the forecasts must have the same length");
            }
            f = f.subspan(1);
            b = std::span<const double>(mean).subspan(1);
        }
        qb::OutOfSampleRSquared r;
        {
            const py::gil_scoped_release release;
            r = qb::out_of_sample_r_squared(y, f, b, truncateNegative, confidence, bootstrapOf(replications, meanBlockLength, seed, threads));
        }
        py::dict out;
        out["r_squared"] = toDict(r.r_squared);
        out["observations"] = r.observations;
        out["truncated"] = r.truncated;
        return out;
    }

    py::dict dieboldMariano(const Array &actual, const Array &first, const Array &second, std::size_t horizon, const std::string &loss)
    {
        const qb::DieboldMariano d =
            qb::diebold_mariano(vector(actual, "actual"), vector(first, "first"), vector(second, "second"), horizon, lossOf(loss));
        py::dict out = toDict(d.test);
        out["corrected_statistic"] = d.corrected_statistic;
        out["corrected_p_value"] = d.corrected_p_value;
        return out;
    }

    py::dict clarkWest(const Array &actual, const Array &nested, const Array &larger, std::size_t horizon)
    {
        return toDict(qb::clark_west(vector(actual, "actual"), vector(nested, "nested"), vector(larger, "larger"), horizon));
    }

    py::dict giacominiWhite(const Array &actual, const Array &first, const Array &second, std::size_t horizon, const std::string &loss, bool conditional)
    {
        const qb::GiacominiWhite g =
            qb::giacomini_white(vector(actual, "actual"), vector(first, "first"), vector(second, "second"), horizon, lossOf(loss), conditional);
        py::dict out = toDict(g.test);
        out["degrees_of_freedom"] = g.degrees_of_freedom;
        out["second_preferred_share"] = g.second_preferred_share;
        return out;
    }

#ifdef QB_HAS_HEDGING
    // Readers of one argument, or of one entry of a dict argument. A value of
    // another type is an error that names it (`name`), never a pybind11 cast
    // error, which names neither the argument nor the type expected.

    // True or False (numpy's too). Without conversion: None would be read as false.
    std::optional<bool> flagOf(const py::handle &value)
    {
        py::detail::make_caster<bool> caster;
        return caster.load(value, false) ? std::optional<bool>(py::detail::cast_op<bool>(caster)) : std::nullopt;
    }

    bool asFlag(const py::handle &value, const std::string &name)
    {
        const std::optional<bool> flag = flagOf(value);
        if (!flag)
        {
            throw qb::Error(name + " must be True or False");
        }
        return *flag;
    }

    // An int or a float, not a bool, a string or None.
    double asNumber(const py::handle &value, const std::string &name)
    {
        py::detail::make_caster<double> caster;
        if (flagOf(value) || !caster.load(value, true))
        {
            throw qb::Error(name + " must be a number");
        }
        return py::detail::cast_op<double>(caster);
    }

    // An int, Python's or numpy's. A number of another type is refused, even
    // whole: pybind11 would cut 2.7 to 2 when it is a numpy.float32 or a Decimal.
    std::size_t asCount(const py::handle &value, const std::string &name)
    {
        const py::object index = flagOf(value) ? py::object() : py::reinterpret_steal<py::object>(PyNumber_Index(value.ptr()));
        PyErr_Clear();
        py::detail::make_caster<std::size_t> caster;
        if (!index || !caster.load(index, false))
        {
            throw qb::Error(name + " must be a non-negative integer");
        }
        return py::detail::cast_op<std::size_t>(caster);
    }

    std::string asText(const py::handle &value, const std::string &name)
    {
        // A str can still fail to load: a lone surrogate has no UTF-8 form.
        py::detail::make_caster<std::string> caster;
        if (!py::isinstance<py::str>(value) || !caster.load(value, false))
        {
            throw qb::Error(name + " must be a string of valid Unicode text");
        }
        return py::detail::cast_op<std::string>(caster);
    }

    // A dict, or what dict() reads as one.
    py::dict asDict(const py::object &value, const std::string &name)
    {
        try
        {
            return py::dict(value);
        }
        catch (const py::error_already_set &e)
        {
            if (e.matches(PyExc_TypeError) || e.matches(PyExc_ValueError))
            {
                throw qb::Error(name + " must be a dict");
            }
            throw;
        }
    }

    std::string entryName(const char *key, const char *where)
    {
        return std::string("'") + key + "' of '" + where + "'";
    }

    py::object item(const py::dict &values, const char *key, const char *where)
    {
        if (!values.contains(key))
        {
            throw qb::Error(std::string("'") + where + "' needs the key '" + key + "'");
        }
        return values[key];
    }

    double number(const py::dict &values, const char *key, const char *where)
    {
        return asNumber(item(values, key, where), entryName(key, where));
    }

    double optionalNumber(const py::dict &values, const char *key, const char *where, double fallback)
    {
        return values.contains(key) && !values[key].is_none() ? number(values, key, where) : fallback;
    }

    std::size_t count(const py::dict &values, const char *key, const char *where)
    {
        return asCount(item(values, key, where), entryName(key, where));
    }

    std::string text(const py::dict &values, const char *key, const char *where)
    {
        return asText(item(values, key, where), entryName(key, where));
    }

    py::dict dict(const py::dict &values, const char *key, const char *where)
    {
        return asDict(item(values, key, where), entryName(key, where));
    }

    // world: {"model": "black_scholes", "spot", "rate", "dividend_yield", "volatility"}
    //     or {"model": "heston", "spot", "rate", "dividend_yield", "v0", "kappa", "theta", "xi", "rho"}.
    // "merton" is the first and "bates" the second, with the jumps: "jump_intensity"
    // (per year), "jump_mean" and "jump_deviation" (of the log of the jump).
    // A model is named and given by its parameters: no object of the pricing
    // wheel crosses (ADR-005).
    qb::HedgingConfig hedgingConfig(const py::dict &world, double strike, double maturity, const py::object &isCall, std::size_t rebalances,
                                    std::size_t paths, std::uint64_t seed, std::size_t threads)
    {
        qb::HedgingConfig config;
        const std::string model = text(world, "model", "world");
        config.world.kind = choose<qb::WorldKind>(model, "model",
                                                  {{"black_scholes", qb::WorldKind::BlackScholes},
                                                   {"heston", qb::WorldKind::Heston},
                                                   {"merton", qb::WorldKind::BlackScholes},
                                                   {"bates", qb::WorldKind::Heston}});
        const bool jumps = model == "merton" || model == "bates";
        for (const char *key : {"jump_intensity", "jump_mean", "jump_deviation"})
        {
            if (!jumps && world.contains(key))
            {
                throw qb::Error("the model '" + model + "' has no jumps: '" + key + "' is for 'merton' and 'bates'");
            }
        }
        if (jumps)
        {
            config.world.jumps = {number(world, "jump_intensity", "world"), number(world, "jump_mean", "world"), number(world, "jump_deviation", "world")};
        }
        config.world.spot = number(world, "spot", "world");
        config.world.rate = number(world, "rate", "world");
        config.world.dividend_yield = number(world, "dividend_yield", "world");
        if (config.world.kind == qb::WorldKind::BlackScholes)
        {
            config.world.volatility = number(world, "volatility", "world");
        }
        else
        {
            config.world.heston = {number(world, "v0", "world"), number(world, "kappa", "world"), number(world, "theta", "world"),
                                   number(world, "xi", "world"), number(world, "rho", "world")};
            if (world.contains("substeps"))
            {
                config.world.substeps = count(world, "substeps", "world");
            }
        }
        // Not a bool argument of the function: pybind11 would read None as false, a put.
        config.option = {strike, maturity, asFlag(isCall, "'is_call'")};
        config.rebalances = rebalances;
        config.paths = paths;
        config.seed = seed;
        config.threads = threads;
        return config;
    }

    py::dict toDict(const qb::MinimumVarianceCoefficients &k)
    {
        py::dict out;
        out["a"] = k.a;
        out["b"] = k.b;
        out["c"] = k.c;
        out["is_call"] = k.is_call.value();
        return out;
    }

    py::dict fitMinimumVarianceDelta(const py::dict &world, double strike, double maturity, std::size_t rebalances, std::size_t paths,
                                     std::uint64_t seed, const py::object &isCall, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const qb::HedgingConfig config = hedgingConfig(world, strike, maturity, isCall, rebalances, paths, seed, threads);
        const Control control(progress, cancel);
        qb::MinimumVarianceCoefficients k;
        {
            const py::gil_scoped_release release;
            k = qb::fit_minimum_variance_delta(config, control.get());
        }
        return toDict(k);
    }

    // ---- Option strategies on historical chains (B18, lot 1) ----

    std::vector<double> reals(const py::object &values, const char *name, std::size_t size)
    {
        const Array array = Array::ensure(values);
        if (!array || array.ndim() != 1 || static_cast<std::size_t>(array.size()) != size)
        {
            throw qb::Error(std::string("'") + name + "' must be a one-dimensional array of " + std::to_string(size) + " numbers");
        }
        return {array.data(), array.data() + array.size()};
    }

    // spec: {"side": "long" | "short", "type": "call" | "put",
    //        "expiry": {"rule": "nearest" | "first_after", "days"},
    //        "strike": {"rule": "atm" | "atm_below" | "atm_above" | "moneyness" | "delta", "value", "within"},
    //        "size": {"rule": "collateral" | "notional" | "contracts", "value"},
    //        "roll": {"rule": "at_expiry"} | {"rule": "every", "days"},
    //        "half_spread_fraction", "multiplier", "settlement": "cash_am" | "cash_pm" | "physical",
    //        "max_model_mark_age", "max_expiry_days", "max_abs_log_moneyness", "initial_equity", "name"}
    qb::OptionStrategySpec optionSpec(const py::dict &spec)
    {
        qb::OptionStrategySpec s;
        if (spec.contains("name"))
        {
            s.name = text(spec, "name", "spec");
        }
        s.side = choose<qb::OptionSide>(text(spec, "side", "spec"), "side",
                                        {{"long", qb::OptionSide::Long}, {"short", qb::OptionSide::Short}});
        s.is_call = choose<bool>(text(spec, "type", "spec"), "type", {{"call", true}, {"put", false}});

        const py::dict expiry = dict(spec, "expiry", "spec");
        s.expiry_rule = choose<qb::ExpiryRule>(text(expiry, "rule", "expiry"), "expiry rule",
                                               {{"nearest", qb::ExpiryRule::Nearest}, {"first_after", qb::ExpiryRule::FirstAfter}});
        s.expiry_days = number(expiry, "days", "expiry");

        const py::dict strike = dict(spec, "strike", "spec");
        s.strike_rule = choose<qb::StrikeRule>(text(strike, "rule", "strike"), "strike rule",
                                               {{"atm", qb::StrikeRule::Atm},
                                                {"atm_below", qb::StrikeRule::AtmBelow},
                                                {"atm_above", qb::StrikeRule::AtmAbove},
                                                {"moneyness", qb::StrikeRule::Moneyness},
                                                {"delta", qb::StrikeRule::Delta}});
        if (s.strike_rule == qb::StrikeRule::Moneyness || s.strike_rule == qb::StrikeRule::Delta)
        {
            s.strike_value = number(strike, "value", "strike");
        }
        if (s.strike_rule == qb::StrikeRule::Delta)
        {
            s.delta_within = number(strike, "within", "strike");
        }

        const py::dict size = dict(spec, "size", "spec");
        s.size_rule = choose<qb::SizeRule>(text(size, "rule", "size"), "size rule",
                                           {{"collateral", qb::SizeRule::Collateral},
                                            {"collateral_with_premium", qb::SizeRule::CollateralWithPremium},
                                            {"covered", qb::SizeRule::Covered},
                                            {"notional", qb::SizeRule::Notional},
                                            {"contracts", qb::SizeRule::Contracts}});
        s.size_value = number(size, "value", "size");

        const py::dict roll = dict(spec, "roll", "spec");
        s.roll_rule = choose<qb::RollRule>(text(roll, "rule", "roll"), "roll rule",
                                           {{"at_expiry", qb::RollRule::AtExpiry}, {"every", qb::RollRule::EveryTradingDays}});
        if (s.roll_rule == qb::RollRule::EveryTradingDays)
        {
            s.roll_every = count(roll, "days", "roll");
        }

        // No default: a missing fraction reaches the engine as NaN and is refused there.
        s.half_spread_fraction = optionalNumber(spec, "half_spread_fraction", "spec", std::numeric_limits<double>::quiet_NaN());
        s.multiplier = optionalNumber(spec, "multiplier", "spec", s.multiplier);
        if (spec.contains("settlement"))
        {
            s.settlement = choose<qb::OptionSettlement>(text(spec, "settlement", "spec"), "settlement",
                                                        {{"cash_am", qb::OptionSettlement::CashAm}, {"cash_pm", qb::OptionSettlement::CashPm}, {"physical", qb::OptionSettlement::Physical}});
        }
        if (spec.contains("max_model_mark_age"))
        {
            s.max_model_mark_age = count(spec, "max_model_mark_age", "spec");
        }
        s.max_expiry_days = optionalNumber(spec, "max_expiry_days", "spec", s.max_expiry_days);
        s.max_abs_log_moneyness = optionalNumber(spec, "max_abs_log_moneyness", "spec", s.max_abs_log_moneyness);
        s.initial_equity = optionalNumber(spec, "initial_equity", "spec", s.initial_equity);
        return s;
    }

    // Defined with the other script functions, below.
    quantBacktest::script::Program checkedOptionScript(const std::string &script);

    // The keys of `spec` that are facts of the data, which a script leaves to it.
    const char *const kOptionFacts[] = {"multiplier", "settlement", "max_model_mark_age", "max_expiry_days", "max_abs_log_moneyness",
                                        "initial_equity"};

    // The facts of the data a script leaves out, from `facts`.
    qb::OptionStrategySpec optionFacts(const py::object &factsObject)
    {
        qb::OptionStrategySpec s;
        if (factsObject.is_none())
        {
            return s;
        }
        const py::dict facts = asDict(factsObject, "'facts'");
        for (const auto &[key, unused] : facts)
        {
            const std::string name = asText(py::isinstance<py::str>(key) ? py::reinterpret_borrow<py::object>(key) : py::object(py::str(key)),
                                            "a key of 'facts'");
            if (std::find(std::begin(kOptionFacts), std::end(kOptionFacts), name) == std::end(kOptionFacts))
            {
                throw qb::Error("'facts' has no key '" + name + "': it holds the facts of the data a script leaves out (multiplier, "
                                                                "settlement, max_model_mark_age, max_expiry_days, max_abs_log_moneyness, initial_equity)");
            }
        }
        s.multiplier = optionalNumber(facts, "multiplier", "facts", s.multiplier);
        if (facts.contains("settlement"))
        {
            s.settlement = choose<qb::OptionSettlement>(text(facts, "settlement", "facts"), "settlement",
                                                        {{"cash_am", qb::OptionSettlement::CashAm}, {"cash_pm", qb::OptionSettlement::CashPm}, {"physical", qb::OptionSettlement::Physical}});
        }
        if (facts.contains("max_model_mark_age"))
        {
            s.max_model_mark_age = count(facts, "max_model_mark_age", "facts");
        }
        s.max_expiry_days = optionalNumber(facts, "max_expiry_days", "facts", s.max_expiry_days);
        s.max_abs_log_moneyness = optionalNumber(facts, "max_abs_log_moneyness", "facts", s.max_abs_log_moneyness);
        s.initial_equity = optionalNumber(facts, "initial_equity", "facts", s.initial_equity);
        return s;
    }

    py::dict optionStrategy(const py::dict &underlying, const py::dict &chain, const py::dict &terms, const py::object &settlements,
                            const py::object &specObject, const py::object &script, const py::object &facts, const Callback &progress,
                            const Callback &cancel)
    {
        if (specObject.is_none() == script.is_none())
        {
            throw qb::Error("give either a script over options or a spec, not both and not neither");
        }
        if (!specObject.is_none() && !facts.is_none())
        {
            throw qb::Error("'facts' goes with a script; a spec holds its facts itself");
        }
        const std::vector<qb::Date> days = toDates(item(underlying, "dates", "underlying"), "underlying dates");
        const std::vector<double> close = reals(item(underlying, "close", "underlying"), "close", days.size());
        const std::vector<double> rate = underlying.contains("cash_rate") && !underlying["cash_rate"].is_none()
                                             ? reals(underlying["cash_rate"], "cash_rate", days.size())
                                             : std::vector<double>{};

        const std::vector<double> dividend = underlying.contains("dividend") && !underlying["dividend"].is_none()
                                                 ? reals(underlying["dividend"], "dividend", days.size())
                                                 : std::vector<double>{};

        const std::vector<qb::Date> qdate = toDates(item(chain, "date", "chain"), "chain date");
        const std::vector<qb::Date> qexpiry = toDates(item(chain, "expiry", "chain"), "chain expiry");
        const std::vector<double> callFlag = reals(item(chain, "is_call", "chain"), "is_call", qdate.size());
        std::vector<std::uint8_t> qcall(callFlag.size());
        for (std::size_t r = 0; r < callFlag.size(); ++r)
        {
            qcall[r] = callFlag[r] != 0.0 ? 1 : 0;
        }
        const std::vector<double> qstrike = reals(item(chain, "strike", "chain"), "strike", qdate.size());
        const std::vector<double> qbid = reals(item(chain, "bid", "chain"), "bid", qdate.size());
        const std::vector<double> qask = reals(item(chain, "ask", "chain"), "ask", qdate.size());

        const std::vector<qb::Date> tdate = toDates(item(terms, "date", "terms"), "terms date");
        const std::vector<qb::Date> texpiry = toDates(item(terms, "expiry", "terms"), "terms expiry");
        const std::vector<double> forward = reals(item(terms, "forward", "terms"), "forward", tdate.size());
        const std::vector<double> discount = reals(item(terms, "discount", "terms"), "discount", tdate.size());
        const std::vector<double> parityForward = terms.contains("parity_forward") && !terms["parity_forward"].is_none()
                                                      ? reals(terms["parity_forward"], "parity_forward", tdate.size())
                                                      : std::vector<double>{};

        std::vector<qb::Date> sexpiry;
        std::vector<double> svalue;
        if (!settlements.is_none())
        {
            const py::dict s = asDict(settlements, "'settlements'");
            sexpiry = toDates(item(s, "expiry", "settlements"), "settlement expiry");
            svalue = reals(item(s, "value", "settlements"), "settlement value", sexpiry.size());
        }

        qb::OptionStrategySpec config;
        if (script.is_none())
        {
            config = optionSpec(asDict(specObject, "'spec'"));
        }
        else
        {
            const quantBacktest::script::Program program = checkedOptionScript(asText(script, "'script'"));
            config = qb::option_strategy_spec(program, optionFacts(facts));
        }
        const Control control(progress, cancel);
        qb::OptionStrategyResult r;
        {
            const py::gil_scoped_release release;
            r = qb::run_option_strategy({days, close, rate, dividend}, {qdate, qexpiry, qcall, qstrike, qbid, qask},
                                        {tdate, texpiry, forward, discount, parityForward}, {sexpiry, svalue}, config, control.get());
        }

        py::dict journal;
        std::vector<qb::Date> jdate;
        std::vector<std::optional<qb::Date>> jexpiry;
        std::vector<double> jstrike, jquantity, jprice, jmid, jcost, jdelta;
        py::list jtype, jevent;
        for (const auto &e : r.journal)
        {
            jdate.push_back(e.date);
            jexpiry.push_back(e.event == qb::OptionEvent::UnderlyingTraded ? std::nullopt : std::optional<qb::Date>(e.expiry));
            jtype.append(e.event == qb::OptionEvent::UnderlyingTraded ? "underlying" : e.is_call ? "call"
                                                                                                 : "put");
            jstrike.push_back(e.strike);
            jquantity.push_back(e.quantity);
            jprice.push_back(e.price);
            jmid.push_back(e.mid);
            jcost.push_back(e.cost);
            jdelta.push_back(e.delta);
            jevent.append(qb::option_event_name(e.event));
        }
        journal["date"] = fromDates(jdate);
        journal["expiry"] = fromDates(jexpiry);
        journal["type"] = jtype;
        journal["strike"] = toArray(jstrike);
        journal["quantity"] = toArray(jquantity);
        journal["price"] = toArray(jprice);
        journal["mid"] = toArray(jmid);
        journal["cost"] = toArray(jcost);
        journal["delta"] = toArray(jdelta);
        journal["event"] = jevent;

        py::dict parts;
        parts["premiums"] = r.premiums;
        parts["settlements"] = r.settlements;
        parts["interest"] = r.interest;
        parts["open_value"] = r.open_value;
        parts["underlying_moves"] = r.underlying_moves;
        parts["dividends"] = r.dividends;
        parts["costs"] = r.costs;

        py::dict marks;
        marks["mid"] = r.mid_marks;
        marks["model"] = r.model_marks;
        marks["oldest_model_mark"] = r.oldest_model_mark;
        marks["index"] = r.index_marks;
        marks["carried"] = r.carried_marks;

        // Columnar, as the journal; the expiry is an ISO date, None when none is concerned.
        std::vector<qb::Date> udate;
        py::list uexpiry, ureason, uaction, udetail;
        for (const auto &u : r.unusable_days)
        {
            udate.push_back(u.date);
            uexpiry.append(u.expiry == 0 ? py::object(py::none()) : py::object(py::str(qb::format_date(u.expiry))));
            ureason.append(qb::unusable_reason_name(u.reason));
            uaction.append(qb::unusable_action_name(u.action));
            udetail.append(u.detail);
        }
        py::dict unusable;
        unusable["date"] = fromDates(udate);
        unusable["expiry"] = uexpiry;
        unusable["reason"] = ureason;
        unusable["action"] = uaction;
        unusable["detail"] = udetail;

        py::dict out;
        out["dates"] = fromDates(r.dates);
        out["equity"] = toArray(r.equity);
        out["cash"] = toArray(r.cash);
        out["options_value"] = toArray(r.options_value);
        out["collateral"] = toArray(r.collateral);
        out["underlying_value"] = toArray(r.underlying_value);
        out["underlying_quantity"] = toArray(r.underlying_quantity);
        out["journal"] = journal;
        out["pnl_parts"] = parts;
        out["marks"] = marks;
        out["parity_checks"] = r.parity_checks;
        out["unusable_days"] = unusable;
        out["crossed_quotes"] = r.crossed_quotes;
        out["conventions"] = r.conventions;
        return out;
    }

    // A list of options, each a dict {"strike", "maturity", "is_call"}, all three
    // given. `name`: the argument read.
    std::vector<qb::HedgedOption> optionList(const py::object &options, const char *name)
    {
        const std::string where = name;
        if (!py::isinstance<py::list>(options) && !py::isinstance<py::tuple>(options))
        {
            throw qb::Error("'" + where + "' must be a list of dicts {'strike', 'maturity', 'is_call'}");
        }
        std::vector<qb::HedgedOption> out;
        for (const py::handle &entry : options)
        {
            if (!py::isinstance<py::dict>(entry))
            {
                throw qb::Error("each of '" + where + "' must be a dict {'strike', 'maturity', 'is_call'}");
            }
            const py::dict option = py::reinterpret_borrow<py::dict>(entry);
            for (const auto &[key, unused] : option)
            {
                const std::string field = py::str(key);
                if (field != "strike" && field != "maturity" && field != "is_call")
                {
                    throw qb::Error("unknown key '" + field + "' in '" + where + "': strike, maturity, is_call");
                }
            }
            for (const char *key : {"strike", "maturity", "is_call"})
            {
                if (!option.contains(key))
                {
                    throw qb::Error(std::string("'") + name + "' needs the key '" + key + "'");
                }
            }
            out.push_back({number(option, "strike", name), number(option, "maturity", name),
                           asFlag(option["is_call"], entryName("is_call", name))});
        }
        return out;
    }

    // The hedging options of hedging_backtest(): None, or a list of dicts
    // {"strike", "maturity", "is_call"}, all three given.
    void setHedgingOptions(qb::HedgingConfig &config, const py::object &hedgingOptions, const py::object &neutralize,
                           const py::object &maxOptionPosition, const py::object &optionCostRate)
    {
        const auto listed = [](const py::object &value)
        { return py::isinstance<py::list>(value) || py::isinstance<py::tuple>(value); };
        if (!hedgingOptions.is_none() && !listed(hedgingOptions))
        {
            throw qb::Error("'hedging_options' must be a list of dicts {'strike', 'maturity', 'is_call'}");
        }
        const bool given = !hedgingOptions.is_none() && py::len(hedgingOptions) > 0;
        if (!given)
        {
            if (!neutralize.is_none() || !maxOptionPosition.is_none() || !optionCostRate.is_none())
            {
                throw qb::Error("'neutralize', 'max_option_position' and 'option_cost_rate' are for 'hedging_options', which are not given");
            }
            return;
        }
        if (neutralize.is_none() || maxOptionPosition.is_none() || optionCostRate.is_none())
        {
            throw qb::Error("'hedging_options' need 'neutralize', 'max_option_position' and 'option_cost_rate'");
        }
        config.hedging_options = optionList(hedgingOptions, "hedging_options");
        bool gamma = false;
        bool vega = false;
        if (!listed(neutralize))
        {
            throw qb::Error("'neutralize' is a list among 'gamma' and 'vega'");
        }
        for (const py::handle &entry : neutralize)
        {
            if (!py::isinstance<py::str>(entry))
            {
                throw qb::Error("'neutralize' is a list among 'gamma' and 'vega'");
            }
            const std::string greek = py::cast<std::string>(entry);
            bool &flag = *choose<bool *>(greek, "greek to neutralise", {{"gamma", &gamma}, {"vega", &vega}});
            if (flag)
            {
                throw qb::Error("'" + greek + "' is given twice in 'neutralize'");
            }
            flag = true;
        }
        config.neutralize = gamma && vega ? qb::NeutralGreeks::GammaVega
                            : gamma       ? qb::NeutralGreeks::Gamma
                            : vega        ? qb::NeutralGreeks::Vega
                                          : qb::NeutralGreeks::None;
        config.max_option_position = asNumber(maxOptionPosition, "'max_option_position'");
        config.option_cost_rate = asNumber(optionCostRate, "'option_cost_rate'");
    }

    py::dict toDict(const qb::PnlExplanation &e)
    {
        py::dict out;
        out["delta"] = toDict(e.delta);
        out["gamma"] = toDict(e.gamma);
        out["theta"] = toDict(e.theta);
        out["vega"] = toDict(e.vega);
        out["unexplained"] = toDict(e.unexplained);
        out["unexplained_step_deviation"] = e.unexplained_step_deviation;
        out["option_step_deviation"] = e.option_step_deviation;
        return out;
    }

    // None instead of NaN: the figure does not apply.
    py::object orNone(double value)
    {
        return std::isnan(value) ? py::object(py::none()) : py::object(py::float_(value));
    }

    // The hedge by its name, with the arguments that some hedges need.
    void setHedge(qb::HedgingConfig &config, const std::string &hedge, const py::object &hedgeVolatility, const py::object &coefficients,
                  const py::object &shortestQuotedMaturity)
    {
        config.hedge = choose<qb::HedgeKind>(hedge, "hedge",
                                             {{"black_scholes_fixed", qb::HedgeKind::BlackScholesFixed},
                                              {"black_scholes_implied", qb::HedgeKind::BlackScholesImplied},
                                              {"skew_adjusted", qb::HedgeKind::SkewAdjusted},
                                              {"local_volatility", qb::HedgeKind::LocalVolatility},
                                              {"minimum_variance", qb::HedgeKind::MinimumVariance},
                                              {"true_model", qb::HedgeKind::TrueModel}});
        if (config.hedge == qb::HedgeKind::BlackScholesFixed)
        {
            if (hedgeVolatility.is_none())
            {
                throw qb::Error("hedge 'black_scholes_fixed' needs 'hedge_volatility'");
            }
            config.hedge_volatility = asNumber(hedgeVolatility, "'hedge_volatility'");
        }
        if (config.hedge == qb::HedgeKind::MinimumVariance)
        {
            if (coefficients.is_none())
            {
                throw qb::Error("hedge 'minimum_variance' needs 'coefficients', as returned by fit_minimum_variance_delta()");
            }
            const py::dict k = asDict(coefficients, "'coefficients'");
            config.coefficients = {number(k, "a", "coefficients"), number(k, "b", "coefficients"), number(k, "c", "coefficients"),
                                   asFlag(item(k, "is_call", "coefficients"), entryName("is_call", "coefficients"))};
        }
        if (!shortestQuotedMaturity.is_none())
        {
            config.shortest_quoted_maturity = asNumber(shortestQuotedMaturity, "'shortest_quoted_maturity'");
        }
    }

    py::dict toDict(const qb::HedgingResult &r)
    {
        py::object optionHedge = py::none();
        if (r.option_hedge)
        {
            const qb::OptionHedge &h = *r.option_hedge;
            py::dict d;
            d["initial_quantities"] = toArray(h.initial_quantities);
            d["initial_prices"] = toArray(h.initial_prices);
            d["largest_quantity"] = h.largest_quantity;
            d["largest_net_gamma"] = orNone(h.largest_net_gamma);
            d["largest_net_vega"] = orNone(h.largest_net_vega);
            d["singular_steps"] = h.singular_steps;
            d["limited_steps"] = h.limited_steps;
            d["kept_fraction"] = h.kept_fraction;
            d["share_costs"] = toDict(h.share_costs);
            d["option_costs"] = toDict(h.option_costs);
            d["explanation"] = toDict(h.explanation);
            d["step_error_deviation"] = h.step_error_deviation;
            optionHedge = d;
        }

        py::dict out;
        out["premium"] = r.premium;
        out["inception_volatility"] = r.inception_volatility;
        out["inception_vega"] = r.inception_vega;
        out["mean"] = toDict(r.mean);
        out["standard_deviation"] = toDict(r.standard_deviation);
        out["skewness"] = r.skewness;
        out["kurtosis"] = r.kurtosis;
        py::dict quantiles;
        quantiles["0.01"] = r.quantile_01;
        quantiles["0.05"] = r.quantile_05;
        quantiles["0.95"] = r.quantile_95;
        quantiles["0.99"] = r.quantile_99;
        out["quantiles"] = quantiles;
        out["step_error_autocorrelation"] = r.step_error_autocorrelation;
        out["discretisation_noise"] = r.discretisation_noise;
        out["costs"] = toDict(r.costs);
        py::dict margins;
        margins["break_even"] = toDict(r.margins.break_even);
        margins["loss_probability"] = toDict(r.margins.loss_probability);
        margins["expected_shortfall"] = toDict(r.margins.expected_shortfall);
        out["margins"] = margins;
        out["gamma_integral"] = r.gamma_integral ? py::object(toDict(*r.gamma_integral)) : py::object(py::none());
        out["explanation"] = toDict(r.explanation);
        out["option_hedge"] = optionHedge;
        out["repricing_error"] = r.repricing_error ? py::object(py::float_(*r.repricing_error)) : py::object(py::none());
        out["largest_repricing_error"] = r.largest_repricing_error ? py::object(py::float_(*r.largest_repricing_error)) : py::object(py::none());
        out["pnl"] = toArray(r.pnl);
        out["uncalibrated_steps"] = r.uncalibrated_steps;
        out["convention"] = r.convention;
        return out;
    }

    void setPosition(qb::HedgingConfig &config, const std::string &side, const py::object &pathSteps)
    {
        config.side = choose<qb::HedgingSide>(side, "side", {{"buyer", qb::HedgingSide::Buyer}, {"seller", qb::HedgingSide::Seller}});
        if (!pathSteps.is_none())
        {
            config.path_steps = pathSteps.cast<std::size_t>();
            if (config.path_steps == 0)
            {
                throw qb::Error("'path_steps' must be a positive multiple of 'rebalances'");
            }
        }
    }

    py::dict hedgingBacktest(const py::dict &world, double strike, double maturity, const std::string &hedge, std::size_t rebalances,
                             std::size_t paths, std::uint64_t seed, const py::object &isCall, const py::object &hedgeVolatility, const py::object &coefficients,
                             double costRate, double confidence, const py::object &hedgingOptions, const py::object &neutralize,
                             const py::object &maxOptionPosition, const py::object &optionCostRate, const py::object &shortestQuotedMaturity, const std::string &side,
                             const py::object &pathSteps, double lossProbability, std::size_t threads,
                             const Callback &progress,
                             const Callback &cancel)
    {
        qb::HedgingConfig config = hedgingConfig(world, strike, maturity, isCall, rebalances, paths, seed, threads);
        setPosition(config, side, pathSteps);
        config.loss_probability = lossProbability;
        setHedge(config, hedge, hedgeVolatility, coefficients, shortestQuotedMaturity);
        config.cost_rate = costRate;
        config.confidence = confidence;
        setHedgingOptions(config, hedgingOptions, neutralize, maxOptionPosition, optionCostRate);

        const Control control(progress, cancel);
        qb::HedgingResult r;
        {
            const py::gil_scoped_release release;
            r = qb::run_hedging_backtest(config, control.get());
        }
        return toDict(r);
    }

    std::vector<double> edges(const py::object &values, const char *name)
    {
        const Array array = Array::ensure(values);
        if (!array || array.ndim() != 1)
        {
            PyErr_Clear();
            throw qb::Error(std::string("'") + name + "' must be a one-dimensional array of numbers");
        }
        return {array.data(), array.data() + array.size()};
    }

    py::dict hedgingBatch(const py::dict &world, double strike, double maturity, const py::object &runs, std::size_t paths, std::uint64_t seed,
                          const py::object &isCall, const py::object &fit, double costRate, double confidence, const std::string &side,
                          const py::object &pathSteps, double lossProbability, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        if (!py::isinstance<py::list>(runs) && !py::isinstance<py::tuple>(runs))
        {
            throw qb::Error("'runs' must be a list of dicts, one per hedge");
        }
        qb::HedgingBatch batch;
        if (!fit.is_none())
        {
            const py::dict given = asDict(fit, "'fit'");
            for (const auto &[key, value] : given)
            {
                const std::string name = py::cast<std::string>(key);
                if (name != "seed" && name != "rebalances")
                {
                    throw qb::Error("unknown key '" + name + "' in 'fit'");
                }
            }
            batch.fit = {.seed = asCount(item(given, "seed", "fit"), entryName("seed", "fit")),
                         .rebalances = asCount(item(given, "rebalances", "fit"), entryName("rebalances", "fit"))};
        }
        for (const py::handle &entry : runs)
        {
            const py::dict run = asDict(py::reinterpret_borrow<py::object>(entry), "an entry of 'runs'");
            static const std::set<std::string> keys{"hedge", "rebalances", "hedge_volatility", "coefficients", "hedging_options",
                                                    "neutralize", "max_option_position", "option_cost_rate", "shortest_quoted_maturity"};
            for (const auto &[key, value] : run)
            {
                const std::string name = py::cast<std::string>(key);
                if (!keys.contains(name))
                {
                    throw qb::Error("unknown key '" + name + "' in an entry of 'runs'");
                }
            }
            const auto optional = [&](const char *key) -> py::object
            { return run.contains(key) ? py::reinterpret_borrow<py::object>(run[key]) : py::none(); };
            qb::HedgingConfig config = hedgingConfig(world, strike, maturity, isCall, asCount(item(run, "rebalances", "runs"), entryName("rebalances", "runs")), paths, seed, threads);
            setPosition(config, side, pathSteps);
            config.loss_probability = lossProbability;
            const py::object hedge = item(run, "hedge", "runs");
            if (!py::isinstance<py::str>(hedge))
            {
                throw qb::Error(entryName("hedge", "runs") + " must be a string");
            }
            const std::string name = py::cast<std::string>(hedge);
            py::object coefficients = optional("coefficients");
            if (batch.fit && name == "minimum_variance")
            {
                if (!coefficients.is_none())
                {
                    throw qb::Error("'coefficients' are given and 'fit' asks to estimate them");
                }
                // Replaced by the estimates.
                coefficients = py::dict(py::arg("a") = 0.0, py::arg("b") = 0.0, py::arg("c") = 0.0, py::arg("is_call") = config.option.is_call);
            }
            setHedge(config, name, optional("hedge_volatility"), coefficients, optional("shortest_quoted_maturity"));
            config.cost_rate = costRate;
            config.confidence = confidence;
            setHedgingOptions(config, optional("hedging_options"), optional("neutralize"), optional("max_option_position"), optional("option_cost_rate"));
            batch.runs.push_back(std::move(config));
        }

        const Control control(progress, cancel);
        qb::HedgingBatchResult r;
        {
            const py::gil_scoped_release release;
            r = qb::run_hedging_batch(batch, control.get());
        }
        py::list results;
        for (const qb::HedgingResult &result : r.results)
        {
            results.append(toDict(result));
        }
        py::dict out;
        out["results"] = results;
        out["coefficients"] = r.coefficients ? py::object(toDict(*r.coefficients)) : py::object(py::none());
        return out;
    }

    py::dict hedgingBuckets(const py::dict &world, const py::object &options, const std::string &hedge, double datesPerYear, std::size_t paths,
                            std::uint64_t seed, const py::object &moneynessEdges, const py::object &maturityEdges, const py::object &hedgeVolatility,
                            const py::object &coefficients, const py::object &shortestQuotedMaturity, double costRate, double confidence,
                            std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        qb::HedgingBucketsConfig config;
        config.base = hedgingConfig(world, 1.0, 1.0, py::bool_(true), 1, paths, seed, threads);
        setHedge(config.base, hedge, hedgeVolatility, coefficients, shortestQuotedMaturity);
        config.base.cost_rate = costRate;
        config.base.confidence = confidence;
        config.options = optionList(options, "options");
        config.dates_per_year = datesPerYear;
        config.moneyness_edges = edges(moneynessEdges, "moneyness_edges");
        config.maturity_edges = edges(maturityEdges, "maturity_edges");
        const Control control(progress, cancel);
        qb::HedgingBuckets r;
        {
            const py::gil_scoped_release release;
            r = qb::run_hedging_buckets(config, control.get());
        }
        py::list buckets;
        for (const qb::HedgingBucket &b : r.buckets)
        {
            // Too few paths to bound anything: None, not a number.
            const bool measured = b.paths >= 4;
            py::dict d;
            d["moneyness"] = py::make_tuple(b.moneyness_lower, b.moneyness_upper);
            d["maturity"] = py::make_tuple(b.maturity_lower, b.maturity_upper);
            d["observations"] = b.observations;
            d["paths"] = b.paths;
            d["mean"] = measured ? py::object(toDict(b.mean)) : py::object(py::none());
            d["standard_deviation"] = measured ? py::object(toDict(b.standard_deviation)) : py::object(py::none());
            d["skewness"] = orNone(b.skewness);
            d["kurtosis"] = orNone(b.kurtosis);
            py::dict quantiles;
            quantiles["0.01"] = orNone(b.quantile_01);
            quantiles["0.05"] = orNone(b.quantile_05);
            quantiles["0.95"] = orNone(b.quantile_95);
            quantiles["0.99"] = orNone(b.quantile_99);
            d["quantiles"] = quantiles;
            d["autocorrelation"] = orNone(b.autocorrelation);
            d["discretisation_noise"] = orNone(b.discretisation_noise);
            d["mean_price"] = orNone(b.mean_price);
            buckets.append(d);
        }
        py::dict out;
        out["buckets"] = buckets;
        out["outside"] = r.outside;
        out["uncalibrated_steps"] = r.uncalibrated_steps;
        out["convention"] = r.convention;
        return out;
    }
#endif

    // Type, shape and bytes of each array, in order: the same values in
    // another type, another shape or another order are other data.
    std::string fingerprint(const py::args &arrays)
    {
        qb::Fingerprint hash;
        for (const py::handle &item : arrays)
        {
            const py::array array = py::array::ensure(item, py::array::c_style);
            if (!array)
            {
                throw qb::Error("fingerprint() takes numpy arrays");
            }
            const std::string type = py::str(array.dtype());
            if (array.dtype().kind() == 'O')
            {
                throw qb::Error("fingerprint() cannot read an array of Python objects");
            }
            hash.update(static_cast<std::uint64_t>(type.size()));
            hash.update(type.data(), type.size());
            hash.update(static_cast<std::uint64_t>(array.ndim()));
            for (py::ssize_t d = 0; d < array.ndim(); ++d)
            {
                hash.update(static_cast<std::uint64_t>(array.shape(d)));
            }
            hash.update(array.data(), static_cast<std::size_t>(array.nbytes()));
        }
        return hash.hex();
    }

    // ---- The strategy report (B14) ----

    py::dict toDict(const qb::Series &s)
    {
        py::dict out;
        if (s.x_unit == "date")
        {
            std::vector<qb::Date> days(s.x.size());
            std::transform(s.x.begin(), s.x.end(), days.begin(), [](double x)
                           { return static_cast<qb::Date>(x); });
            out["x"] = fromDates(days);
        }
        else
        {
            out["x"] = toArray(s.x);
        }
        out["y"] = toArray(s.y);
        if (!s.lower.empty())
        {
            out["lower"] = toArray(s.lower);
            out["upper"] = toArray(s.upper);
        }
        out["x_unit"] = s.x_unit;
        out["unit"] = s.unit;
        out["convention"] = s.convention;
        return out;
    }

    // A date column keeps NaT for an empty cell.
    py::object column(const qb::TableColumn &c)
    {
        if (c.unit != "date")
        {
            return toArray(c.values);
        }
        py::array_t<std::int64_t> days(static_cast<py::ssize_t>(c.values.size()));
        for (std::size_t k = 0; k < c.values.size(); ++k)
        {
            days.mutable_at(static_cast<py::ssize_t>(k)) =
                std::isnan(c.values[k]) ? std::numeric_limits<std::int64_t>::min() : static_cast<std::int64_t>(c.values[k]);
        }
        return days.attr("astype")("datetime64[D]");
    }

    py::dict toDict(const qb::Table &t)
    {
        py::dict values;
        py::dict units;
        for (const qb::TableColumn &c : t.columns)
        {
            values[py::str(c.name)] = column(c);
            units[py::str(c.name)] = c.unit;
        }
        py::dict out;
        out["convention"] = t.convention;
        out["units"] = units;
        out["values"] = values;
        return out;
    }

    py::dict toDict(const qb::ReportSection &s)
    {
        py::dict figures, charts, tables, omitted;
        for (const qb::NamedEstimate &f : s.figures)
        {
            figures[py::str(f.name)] = toDict(f.estimate);
        }
        for (const qb::Series &c : s.charts)
        {
            charts[py::str(c.name)] = toDict(c);
        }
        for (const qb::Table &t : s.tables)
        {
            tables[py::str(t.name)] = toDict(t);
        }
        for (const qb::OmittedMetric &o : s.omitted)
        {
            omitted[py::str(o.name)] = o.reason;
        }
        py::dict out;
        out["figures"] = figures;
        out["charts"] = charts;
        out["tables"] = tables;
        out["omitted"] = omitted;
        return out;
    }

    qb::Estimate toEstimate(const py::dict &d)
    {
        qb::Estimate e;
        e.value = py::cast<double>(d["value"]);
        e.standard_error = py::cast<double>(d["standard_error"]);
        e.lower = py::cast<double>(d["lower"]);
        e.upper = py::cast<double>(d["upper"]);
        e.confidence = py::cast<double>(d["confidence"]);
        e.method = py::cast<std::string>(d["method"]);
        e.convention = py::cast<std::string>(d["convention"]);
        if (d.contains("unit"))
        {
            e.unit = py::cast<std::string>(d["unit"]);
        }
        return e;
    }

    std::vector<qb::NamedWindow> toWindows(const py::object &given)
    {
        if (given.is_none())
        {
            return qb::reference_crises();
        }
        std::vector<qb::NamedWindow> out;
        for (const py::handle &item : given)
        {
            if (py::isinstance<py::dict>(item))
            {
                const py::dict d = keysOf(py::reinterpret_borrow<py::object>(item), "crises", {"name", "start", "end"}, {"name", "start", "end"});
                out.push_back({py::cast<std::string>(d["name"]), toDate(d["start"], "crises start"), toDate(d["end"], "crises end")});
                continue;
            }
            const py::tuple t = py::cast<py::tuple>(item);
            if (t.size() != 3)
            {
                throw qb::Error("each crisis is a dict {name, start, end} or a tuple (name, start, end)");
            }
            out.push_back({py::cast<std::string>(t[0]), toDate(t[1], "crises start"), toDate(t[2], "crises end")});
        }
        for (const qb::NamedWindow &w : out)
        {
            if (w.end < w.start)
            {
                throw qb::Error("the crisis '" + w.name + "' ends before it starts");
            }
        }
        return out;
    }

    // The rows of `given` (one per date of `seriesDates`, or one per date of
    // the run when no dates are given) at the dates of the run. A date of the
    // run missing from the series is an error, never a fill.
    std::vector<double> atRunDates(const std::optional<Array> &given, const char *name, const std::vector<qb::Date> &runDates,
                                   const std::optional<std::vector<qb::Date>> &seriesDates, bool twoDimensional, std::size_t &cols)
    {
        cols = 0;
        if (!given)
        {
            return {};
        }
        if (static_cast<std::size_t>(given->ndim()) != (twoDimensional ? 2u : 1u))
        {
            throw qb::Error(std::string("'") + name + (twoDimensional ? "' must be a two-dimensional array, one row per date" : "' must be a one-dimensional array"));
        }
        const std::size_t rows = static_cast<std::size_t>(given->shape(0));
        cols = twoDimensional ? static_cast<std::size_t>(given->shape(1)) : 1;
        const double *data = given->data();
        std::vector<double> out;
        out.reserve(runDates.size() * cols);
        if (!seriesDates)
        {
            if (rows != runDates.size())
            {
                throw qb::Error(std::string("'") + name + "' has " + std::to_string(rows) + " rows and the run " + std::to_string(runDates.size()) +
                                " dates: give the dates of the series as 'dates'");
            }
            out.assign(data, data + rows * cols);
            return out;
        }
        if (seriesDates->size() != rows)
        {
            throw qb::Error(std::string("'") + name + "' must have one row per date of 'dates'");
        }
        for (const qb::Date d : runDates)
        {
            const auto it = std::lower_bound(seriesDates->begin(), seriesDates->end(), d);
            if (it == seriesDates->end() || *it != d)
            {
                throw qb::Error(std::string("'") + name + "' has no value on " + qb::format_date(d) + ", a date of the run");
            }
            const std::size_t row = static_cast<std::size_t>(it - seriesDates->begin());
            out.insert(out.end(), data + row * cols, data + (row + 1) * cols);
        }
        return out;
    }

    std::vector<double> runSeries(const py::dict &result, const char *key)
    {
        const Array array = py::cast<Array>(result[key]);
        return {array.data(), array.data() + array.size()};
    }

    // The parameters are in the order of the py::arg list at the bottom.
    // The points of a curve of B16, back from the dicts of capacity_curve or
    // cost_sensitivity: what the report draws.
    std::vector<qb::CostPoint> toCostPoints(const py::object &given, const char *at)
    {
        std::vector<qb::CostPoint> out;
        for (const py::handle &item : py::cast<py::list>(given))
        {
            const py::dict d = py::cast<py::dict>(item);
            qb::CostPoint p;
            p.at = py::cast<double>(d[at]);
            p.sharpe = toEstimate(py::cast<py::dict>(d["sharpe"]));
            p.excess_return = toEstimate(py::cast<py::dict>(d["excess_return"]));
            p.annual_cost_bps = py::cast<double>(d["annual_cost_bps"]);
            p.annual_impact_bps = py::cast<double>(d["annual_impact_bps"]);
            p.annualized_turnover = py::cast<double>(d["annualized_turnover"]);
            if (!d["participation"].is_none())
            {
                const py::dict share = py::cast<py::dict>(d["participation"]);
                p.participation = qb::Participation{py::cast<std::size_t>(share["executions"]), py::cast<double>(share["maximum"]),
                                                    py::cast<double>(share["median"])};
            }
            p.final_value = py::cast<double>(d["final_value"]);
            out.push_back(std::move(p));
        }
        return out;
    }

    py::dict strategyReport(const py::dict &run, const std::optional<Array> &cashRate, const std::optional<Array> &benchmark, const py::object &dates,
                            const std::optional<Array> &factors, const py::object &factorNames, const py::object &marketFactor,
                            const std::optional<Array> &trials, const py::object &chosenTrial, long long otherTrials, const py::object &crises, const py::object &assets,
                            std::size_t bootstrapReplications, double meanBlockLength, std::uint64_t seed,
                            double periodsPerYear, double confidence, double tail, std::size_t rollingWindow, std::size_t autocorrelationLags,
                            double mppmRiskAversion, double pointsPerYear, std::size_t drawdownPaths, std::size_t weightsShown,
                            const py::object &neweyWestLags, const py::object &validation, const py::object &script, const py::object &dataFingerprint,
                            const py::object &capacity, const py::object &costSensitivity, const py::object &factorRisk,
                            std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        // The result of run_allocation, or one backtest result alone.
        const bool compared = run.contains("strategy");
        const py::dict strategy = compared ? py::cast<py::dict>(run["strategy"]) : run;
        const std::vector<qb::Date> runDates = toDates(strategy["dates"], "run dates");
        const std::vector<double> value = runSeries(strategy, "value");
        const auto other = [&](const char *key)
        {
            return compared && run.contains(key) && !run[key].is_none() ? runSeries(py::cast<py::dict>(run[key]), "value") : std::vector<double>{};
        };
        const std::vector<double> gross = other("gross");
        const std::vector<double> equalWeight = other("equal_weight");
        const std::vector<double> buyAndHold = other("buy_and_hold");
        const std::vector<double> costs = strategy.contains("costs") ? runSeries(strategy, "costs") : std::vector<double>{};
        const std::vector<double> turnover = strategy.contains("turnover") ? runSeries(strategy, "turnover") : std::vector<double>{};
        std::vector<double> exposure;
        std::size_t assetCount = 0;
        if (strategy.contains("exposure"))
        {
            const Array e = py::cast<Array>(strategy["exposure"]);
            if (e.ndim() != 2)
            {
                throw qb::Error("the exposure of the run must be a two-dimensional array");
            }
            assetCount = static_cast<std::size_t>(e.shape(1));
            exposure.assign(e.data(), e.data() + e.size());
        }

        const std::optional<std::vector<qb::Date>> seriesDates = dates.is_none() ? std::nullopt : std::optional(toDates(dates, "dates"));
        if (seriesDates && !std::is_sorted(seriesDates->begin(), seriesDates->end()))
        {
            throw qb::Error("'dates' must be increasing");
        }
        std::size_t cols = 0;
        const std::vector<double> cash = atRunDates(cashRate, "cash_rate", runDates, seriesDates, false, cols);
        const std::vector<double> bench = atRunDates(benchmark, "benchmark", runDates, seriesDates, false, cols);
        std::size_t factorCount = 0;
        const std::vector<double> factorRows = atRunDates(factors, "factors", runDates, seriesDates, true, factorCount);

        qb::ReportInputs in;
        in.dates = runDates;
        in.value = value;
        in.gross_value = gross;
        in.equal_weight_value = equalWeight;
        in.buy_and_hold_value = buyAndHold;
        in.cash_rate = cash;
        in.benchmark = bench;
        in.costs = costs;
        in.turnover = turnover;
        if (!exposure.empty())
        {
            in.exposure = qb::MatrixView(exposure.data(), runDates.size(), assetCount);
        }
        if (!assets.is_none())
        {
            for (const py::handle &name : assets)
            {
                in.asset_names.push_back(py::str(name));
            }
        }
        if (!factorRows.empty())
        {
            in.factors = qb::MatrixView(factorRows.data(), runDates.size(), factorCount);
            if (!factorNames.is_none())
            {
                in.factor_names = py::cast<std::vector<std::string>>(factorNames);
                if (in.factor_names.size() != factorCount)
                {
                    throw qb::Error("'factor_names' must name every column of 'factors'");
                }
            }
            if (!marketFactor.is_none())
            {
                if (py::isinstance<py::str>(marketFactor))
                {
                    const std::string name = py::cast<std::string>(marketFactor);
                    const auto it = std::find(in.factor_names.begin(), in.factor_names.end(), name);
                    if (it == in.factor_names.end())
                    {
                        throw qb::Error("the market factor '" + name + "' is not in 'factor_names'");
                    }
                    in.market_factor = static_cast<std::size_t>(it - in.factor_names.begin());
                }
                else
                {
                    in.market_factor = py::cast<std::size_t>(marketFactor);
                }
            }
        }
        else if (!factorNames.is_none() || !marketFactor.is_none())
        {
            throw qb::Error("'factor_names' and 'market_factor' need 'factors'");
        }
        in.trials = table(trials, "trials");
        if (!chosenTrial.is_none())
        {
            if (in.trials.empty())
            {
                throw qb::Error("'chosen_trial' needs 'trials'");
            }
            in.chosen_trial = py::cast<std::size_t>(chosenTrial);
            if (in.chosen_trial >= in.trials.cols())
            {
                throw qb::Error("'chosen_trial' must be a column of 'trials'");
            }
        }
        if (otherTrials < 0)
        {
            throw qb::Error("'other_trials' must be a non-negative count");
        }
        if (otherTrials > 0 && in.trials.empty())
        {
            throw qb::Error("'other_trials' needs 'trials': the dispersion of the Sharpe ratios is estimated on its columns");
        }
        in.other_trials = static_cast<qb::Index>(otherTrials);
        in.crises = toWindows(crises);
        if (compared && run.contains("cost_summary"))
        {
            const py::dict c = py::cast<py::dict>(run["cost_summary"]);
            qb::CostSummary summary;
            summary.annualized_turnover = py::cast<double>(c["annualized_turnover"]);
            summary.annual_cost_bps = py::cast<double>(c["annual_cost_bps"]);
            if (!c["break_even_cost"].is_none())
            {
                summary.break_even_cost = toEstimate(py::cast<py::dict>(c["break_even_cost"]));
            }
            in.cost_summary = summary;
        }

        // The curves of B16, as capacity_curve and cost_sensitivity return
        // them.
        std::optional<qb::CapacityCurve> capacityCurve;
        if (!capacity.is_none())
        {
            const py::dict c = keysOf(capacity, "capacity",
                                      {"points", "break_even_capital", "break_even_omitted", "bisection_runs", "description", "convention", "costs", "fingerprint"},
                                      {"points", "break_even_capital", "break_even_omitted", "convention"});
            capacityCurve.emplace();
            capacityCurve->points = toCostPoints(c["points"], "capital");
            if (!c["break_even_capital"].is_none())
            {
                capacityCurve->break_even_capital = toEstimate(py::cast<py::dict>(c["break_even_capital"]));
            }
            else
            {
                capacityCurve->break_even_omitted = py::cast<std::string>(c["break_even_omitted"]);
            }
            capacityCurve->convention = py::cast<std::string>(c["convention"]);
            in.capacity = &*capacityCurve;
        }
        std::optional<qb::CostSensitivity> sensitivity;
        if (!costSensitivity.is_none())
        {
            const py::dict c = keysOf(costSensitivity, "cost_sensitivity", {"points", "description", "convention", "other_costs", "fingerprint"},
                                      {"points", "convention"});
            sensitivity.emplace();
            sensitivity->points = toCostPoints(c["points"], "proportional_cost");
            sensitivity->convention = py::cast<std::string>(c["convention"]);
            in.cost_sensitivity = &*sensitivity;
        }
        std::optional<qb::FactorRiskPath> riskPath;
        if (!factorRisk.is_none())
        {
            const py::dict d = keysOf(factorRisk, "factor_risk",
                                      {"dates", "factor_names", "industries", "bias", "volatility", "realized", "exposures", "factor_contributions",
                                       "specific_contribution", "weights", "omitted", "unrealized", "idle", "convention"},
                                      {"dates", "factor_names", "industries", "bias", "volatility", "exposures", "factor_contributions",
                                       "specific_contribution", "weights", "omitted", "unrealized", "convention"});
            riskPath.emplace();
            riskPath->dates = toDates(d["dates"], "dates of factor_risk");
            riskPath->factor_names = py::cast<std::vector<std::string>>(d["factor_names"]);
            riskPath->industries = py::cast<std::size_t>(d["industries"]);
            riskPath->weights = runSeries(d, "weights");
            riskPath->omitted = py::cast<std::size_t>(d["omitted"]);
            riskPath->unrealized = py::cast<std::size_t>(d["unrealized"]);
            riskPath->bias = toEstimate(py::cast<py::dict>(d["bias"]));
            riskPath->volatility = runSeries(d, "volatility");
            riskPath->exposures = runSeries(d, "exposures");
            riskPath->factor_contributions = runSeries(d, "factor_contributions");
            riskPath->specific_contribution = runSeries(d, "specific_contribution");
            riskPath->convention = py::cast<std::string>(d["convention"]);
            in.factor_risk = &*riskPath;
        }

        qb::ReportConfig config;
        config.performance.periods_per_year = periodsPerYear;
        config.performance.confidence = confidence;
        config.performance.tail = tail;
        config.performance.bootstrap.replications = bootstrapReplications;
        config.performance.bootstrap.mean_block_length = meanBlockLength;
        config.performance.bootstrap.seed = seed;
        config.performance.bootstrap.threads = threads;
        config.rolling_window = rollingWindow;
        config.autocorrelation_lags = autocorrelationLags;
        config.mppm_risk_aversion = mppmRiskAversion;
        config.points_per_year = pointsPerYear;
        config.drawdown_paths = drawdownPaths;
        config.weights_shown = weightsShown;
        config.newey_west_lags = neweyWestLags.is_none() ? qb::npos : py::cast<std::size_t>(neweyWestLags);
        if (!validation.is_none())
        {
            const py::dict v = keysOf(validation, "validation", {"train", "test", "groups", "test_groups", "purge", "embargo", "blocks", "max_clusters"}, {});
            const auto take = [&v](const char *key, std::size_t &target)
            {
                if (v.contains(key))
                {
                    target = py::cast<std::size_t>(v[key]);
                }
            };
            take("train", config.validation.train);
            take("test", config.validation.test);
            take("groups", config.validation.groups);
            take("test_groups", config.validation.test_groups);
            take("purge", config.validation.purge);
            take("embargo", config.validation.embargo);
            take("blocks", config.validation.blocks);
            take("max_clusters", config.validation.max_clusters);
        }

        const Control control(progress, cancel);
        qb::StrategyReport report;
        {
            const py::gil_scoped_release release;
            report = qb::strategy_report(in, config, control.get());
        }

        py::dict out;
        py::list names;
        for (const qb::ReportSection &s : report.sections)
        {
            names.append(s.name);
            out[py::str(s.name)] = toDict(s);
        }
        py::dict omitted;
        for (const qb::OmittedMetric &o : report.omitted)
        {
            omitted[py::str(o.name)] = o.reason;
        }

        // What the engine does not know: the script, the data, the wheel.
        py::dict identity = out["identity"];
        py::dict identityOmitted = identity["omitted"];
        const auto given = [&](const char *key, const py::object &object, const char *reason)
        {
            if (object.is_none())
            {
                identityOmitted[key] = reason;
                omitted[py::str(std::string("identity.") + key)] = reason;
            }
            else
            {
                identity[key] = object;
            }
        };
        given("script", script, "no script was given: strategies described in a sentence come with work package B11");
        given("data_fingerprint", dataFingerprint, "no fingerprint of the data was given (see fingerprint())");
        given("conventions", compared && run.contains("conventions") ? py::object(run["conventions"]) : py::object(py::none()),
              "the run carries no conventions");
        // The rebalancing days without a portfolio, counted, with the rule
        // the strategy followed on them (B13, section 4).
        given("undefined_days", compared && run.contains("undefined_days") ? py::object(run["undefined_days"]) : py::object(py::none()),
              "the run carries no record of days without a portfolio");
        const qb::BuildInfo &b = qb::build_info();
        py::dict info;
        info["version"] = std::string(b.version);
        info["git_sha"] = std::string(b.git_sha);
        identity["build_info"] = info;
        py::dict settings;
        settings["periods_per_year"] = periodsPerYear;
        settings["confidence"] = confidence;
        settings["tail"] = tail;
        settings["bootstrap_replications"] = bootstrapReplications;
        settings["mean_block_length"] = meanBlockLength;
        settings["seed"] = seed;
        settings["rolling_window"] = rollingWindow;
        settings["autocorrelation_lags"] = autocorrelationLags;
        settings["mppm_risk_aversion"] = mppmRiskAversion;
        settings["points_per_year"] = pointsPerYear;
        settings["drawdown_paths"] = drawdownPaths;
        settings["weights_shown"] = weightsShown;
        settings["newey_west_lags"] = neweyWestLags;
        py::dict v;
        v["train"] = config.validation.train;
        v["test"] = config.validation.test;
        v["groups"] = config.validation.groups;
        v["test_groups"] = config.validation.test_groups;
        v["purge"] = config.validation.purge;
        v["embargo"] = config.validation.embargo;
        v["blocks"] = config.validation.blocks;
        v["max_clusters"] = config.validation.max_clusters;
        settings["validation"] = v;
        identity["settings"] = settings;

        py::dict quality;
        quality["issues"] = compared && run.contains("quality") ? py::object(run["quality"]) : py::object(py::list());
        names.append("data_quality");
        out["data_quality"] = quality;
        out["sections"] = names;
        out["omitted"] = omitted;
        return out;
    }

    // ---- The strategy language (B11) ----

    namespace qs = quantBacktest::script;

    py::list toErrors(const std::vector<qs::Diagnostic> &errors)
    {
        py::list out;
        for (const qs::Diagnostic &d : errors)
        {
            py::dict e;
            e["line"] = d.at.line;
            e["column"] = d.at.column;
            e["message"] = d.message;
            out.append(e);
        }
        return out;
    }

    py::dict toWarmUp(const qs::Program &program)
    {
        py::dict out;
        out["months"] = program.warm_up.months;
        out["days"] = program.warm_up.days;
        out["text"] = qs::describe(program.warm_up_paths);
        return out;
    }

    // Reads no Python object, so the other threads run meanwhile.
    qs::Validation validated(const std::string &script, const qs::CheckOptions &options)
    {
        const py::gil_scoped_release release;
        return qs::validate(script, options);
    }

    py::dict validateStrategy(const std::string &script, bool allowShort, bool allowBorrowing)
    {
        qs::CheckOptions options;
        options.allow_short = allowShort;
        options.allow_borrowing = allowBorrowing;
        const qs::Validation v = validated(script, options);
        py::dict out;
        out["ok"] = v.ok;
        out["errors"] = toErrors(v.errors);
        out["canonical"] = v.ok ? py::object(py::str(v.canonical)) : py::object(py::none());
        out["fingerprint"] = v.ok ? py::object(py::str(v.fingerprint)) : py::object(py::none());
        out["warm_up"] = v.ok ? py::object(toWarmUp(*v.program)) : py::object(py::none());
        out["read_back"] = v.ok ? py::object(py::str(v.read_back)) : py::object(py::none());
        return out;
    }

    // The errors of an invalid script, as one message an Error carries.
    [[noreturn]] void refuse(const std::vector<qs::Diagnostic> &errors)
    {
        std::string message = "the script is not valid:";
        for (const qs::Diagnostic &d : errors)
        {
            message += "\n" + qs::format(d);
        }
        throw qb::Error(message);
    }

#ifdef QB_HAS_HEDGING
    quantBacktest::script::Program checkedOptionScript(const std::string &script)
    {
        qs::Validation v = validated(script, {});
        if (!v.ok)
        {
            refuse(v.errors);
        }
        if (!v.program->options)
        {
            throw qb::Error("the script is over a universe of assets, not over options: run it with run_strategy()");
        }
        return std::move(*v.program);
    }
#endif

    std::string describeStrategy(const std::string &script, bool allowShort, bool allowBorrowing)
    {
        qs::CheckOptions options;
        options.allow_short = allowShort;
        options.allow_borrowing = allowBorrowing;
        const qs::Validation v = validated(script, options);
        if (!v.ok)
        {
            refuse(v.errors);
        }
        return v.read_back;
    }

    py::list typeList(qs::TypeSet types)
    {
        static const std::pair<qs::Type, const char *> names[] = {
            {qs::Type::Number, "number"},
            {qs::Type::Fraction, "fraction"},
            {qs::Type::Days, "days"},
            {qs::Type::Months, "months"},
            {qs::Type::String, "string"},
            {qs::Type::Keyword, "keyword"},
            {qs::Type::Group, "group"},
            {qs::Type::Series, "series"},
            {qs::Type::Cross, "cross_section"},
            {qs::Type::Mask, "mask"},
            {qs::Type::Selection, "selection"},
            {qs::Type::StringList, "string_list"},
            {qs::Type::Estimator, "estimator"},
            {qs::Type::Calendar, "calendar"},
            {qs::Type::Drift, "drift"},
            {qs::Type::Portfolio, "portfolio"},
            {qs::Type::Overlay, "overlay"},
            {qs::Type::Cost, "cost"},
            {qs::Type::Schedule, "schedule"},
        };
        py::list out;
        for (const auto &[type, name] : names)
        {
            if (qs::accepts(types, type))
            {
                out.append(name);
            }
        }
        return out;
    }

    py::dict strategyGrammar()
    {
        py::list operators;
        for (const qs::OperatorSpec &o : qs::operators())
        {
            py::list parameters;
            for (const qs::Parameter &p : o.parameters)
            {
                py::dict d;
                d["name"] = p.name;
                d["types"] = typeList(p.accepts);
                d["choices"] = p.choices;
                d["default"] = p.default_value ? py::object(py::str(*p.default_value)) : py::object(py::none());
                d["required"] = !p.default_value.has_value();
                d["minimum"] = std::isfinite(p.low) ? py::object(py::float_(p.low)) : py::object(py::none());
                d["minimum_excluded"] = p.low_open;
                d["maximum"] = std::isfinite(p.high) ? py::object(py::float_(p.high)) : py::object(py::none());
                d["maximum_excluded"] = p.high_open;
                d["whole"] = p.integer;
                d["description"] = p.description;
                d["paper"] = p.paper.empty() ? py::object(py::none()) : py::object(py::str(p.paper));
                parameters.append(d);
            }
            py::dict d;
            d["name"] = o.name;
            d["context"] = qs::context_name(o.context);
            d["family"] = o.family;
            d["parameters"] = parameters;
            d["returns"] = o.result_follows_x ? py::object(py::str("the type of x")) : py::object(typeList(static_cast<qs::TypeSet>(o.result))[0]);
            d["summary"] = o.summary;
            d["reference"] = o.reference.empty() ? py::object(py::none()) : py::object(py::str(o.reference));
            d["runs_in"] = o.runs_in;
            d["available"] = o.available();
            d["issue"] = o.issue.empty() ? py::object(py::none()) : py::object(py::str(o.issue));
            operators.append(d);
        }
        py::dict out;
        out["version"] = qs::kLanguageVersion;
        out["ebnf"] = qs::grammar_ebnf();
        out["operators"] = operators;
        return out;
    }

    py::list strategyCorpus()
    {
        py::list out;
        for (const qs::CorpusEntry &e : qs::corpus())
        {
            py::dict d;
            d["sentence"] = e.sentence;
            d["script"] = e.script;
            d["fingerprint"] = e.fingerprint;
            d["allow_short"] = e.allow_short;
            d["allow_borrowing"] = e.allow_borrowing;
            out.append(d);
        }
        return out;
    }

    // The tables a script reads beyond prices, copied from Python and cut to
    // their first `rows` dates (the decision at a date cuts them, as it cuts
    // the prices).
    struct ScriptTables
    {
        std::vector<std::string> universeNames;
        std::vector<std::vector<std::uint8_t>> members;
        std::vector<std::string> factorNames;
        std::vector<std::vector<double>> factors;
        // Empty for a factor given as one value per date.
        std::vector<std::vector<qb::Date>> factorDates;
        std::vector<std::vector<qb::Date>> factorAvailable;
        std::vector<std::string> groupNames;
        std::vector<std::vector<std::int64_t>> groups;
        std::vector<bool> groupsByDate;
        std::vector<std::string> fundamentalNames;
        std::vector<std::vector<std::size_t>> fundamentalAssets;
        std::vector<std::vector<qb::Date>> fundamentalFiled;
        std::vector<std::vector<double>> fundamentalValues;
        qs::ScriptData data;

        ScriptTables(const py::object &universes, const py::object &factorTables, const py::object &groupTables, const py::object &fundamentals,
                     std::size_t days, std::size_t rows, std::size_t assets)
        {
            for (const auto &[name, table] : dictOf(universes, "universes"))
            {
                const auto array = py::cast<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>>(table);
                if (array.ndim() != 2 || static_cast<std::size_t>(array.shape(0)) != days || static_cast<std::size_t>(array.shape(1)) != assets)
                {
                    throw qb::Error("the universe \"" + name + "\" must be a two-dimensional array, one row per date and one column per asset");
                }
                universeNames.push_back(name);
                members.emplace_back(array.data(), array.data() + rows * assets);
            }
            for (const auto &[name, table] : dictOf(factorTables, "factors"))
            {
                if (py::isinstance<py::tuple>(table) && py::len(table) == 3)
                {
                    const py::tuple parts = py::cast<py::tuple>(table);
                    const std::string what = "factor \"" + name + "\"";
                    std::vector<qb::Date> when = toDates(parts[0], what.c_str());
                    const Array given = py::cast<Array>(parts[1]);
                    const std::span<const double> values = vector(given, what.c_str());
                    std::vector<qb::Date> available = toDates(parts[2], what.c_str());
                    if (when.empty() || when.size() != values.size() || when.size() != available.size())
                    {
                        throw qb::Error("the factor \"" + name +
                                        "\" given with its availability needs three arrays of the same length, not empty: dates, values, available_from");
                    }
                    factorNames.push_back(name);
                    factors.emplace_back(values.begin(), values.end());
                    factorDates.push_back(std::move(when));
                    factorAvailable.push_back(std::move(available));
                    continue;
                }
                const Array array = py::cast<Array>(table);
                if (array.ndim() != 1 || static_cast<std::size_t>(array.shape(0)) != days)
                {
                    throw qb::Error("the factor \"" + name +
                                    "\" must be a one-dimensional array, one value per date, or a tuple (dates, values, available_from)");
                }
                factorDates.emplace_back();
                factorAvailable.emplace_back();
                factorNames.push_back(name);
                factors.emplace_back(array.data(), array.data() + rows);
            }
            for (const auto &[name, table] : dictOf(groupTables, "groups"))
            {
                const auto array = py::cast<py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>>(table);
                const bool perAsset = array.ndim() == 1 && static_cast<std::size_t>(array.shape(0)) == assets;
                const bool perDate =
                    array.ndim() == 2 && static_cast<std::size_t>(array.shape(0)) == days && static_cast<std::size_t>(array.shape(1)) == assets;
                if (!perAsset && !perDate)
                {
                    throw qb::Error("the groups \"" + name +
                                    "\" must be integers, a one-dimensional array (one per asset) or a two-dimensional one (one row per date and one "
                                    "column per asset)");
                }
                groupNames.push_back(name);
                groupsByDate.push_back(perDate);
                groups.emplace_back(array.data(), array.data() + (perDate ? rows * assets : assets));
            }
            for (const auto &[name, table] : dictOf(fundamentals, "fundamentals"))
            {
                std::vector<std::size_t> which;
                std::vector<qb::Date> filed;
                std::vector<double> values;
                readEvents(table, ("fundamentals \"" + name + "\"").c_str(), which, filed, values);
                fundamentalNames.push_back(name);
                fundamentalAssets.push_back(std::move(which));
                fundamentalFiled.push_back(std::move(filed));
                fundamentalValues.push_back(std::move(values));
            }
            // The spans, once every vector is in place.
            for (std::size_t k = 0; k < universeNames.size(); ++k)
            {
                data.universes.push_back({universeNames[k], members[k]});
            }
            for (std::size_t k = 0; k < factorNames.size(); ++k)
            {
                data.factors.push_back({factorNames[k], factors[k], factorDates[k], factorAvailable[k]});
            }
            for (std::size_t k = 0; k < groupNames.size(); ++k)
            {
                data.groups.push_back({groupNames[k], groups[k], groupsByDate[k]});
            }
            for (std::size_t k = 0; k < fundamentalNames.size(); ++k)
            {
                data.fundamentals.push_back({fundamentalNames[k], fundamentalAssets[k], fundamentalFiled[k], fundamentalValues[k]});
            }
        }

        // The universe of the run, as the Setup takes it.
        Members universe(const std::string &name, std::size_t rows, std::size_t assets) const
        {
            if (name == "all")
            {
                return std::nullopt;
            }
            for (std::size_t k = 0; k < universeNames.size(); ++k)
            {
                if (universeNames[k] == name)
                {
                    py::array_t<bool, py::array::c_style | py::array::forcecast> out({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(assets)});
                    for (std::size_t j = 0; j < rows * assets; ++j)
                    {
                        out.mutable_data()[j] = members[k][j] != 0;
                    }
                    return out;
                }
            }
            return std::nullopt;
        }

      private:
        static std::vector<std::pair<std::string, py::object>> dictOf(const py::object &given, const char *what)
        {
            std::vector<std::pair<std::string, py::object>> out;
            if (given.is_none())
            {
                return out;
            }
            if (!py::isinstance<py::dict>(given))
            {
                throw qb::Error(std::string("'") + what + "' must be a dictionary from a name to its table");
            }
            for (const auto &item : py::cast<py::dict>(given))
            {
                out.emplace_back(py::cast<std::string>(item.first), py::reinterpret_borrow<py::object>(item.second));
            }
            return out;
        }
    };

    const char *timingName(qb::ExecutionTiming timing)
    {
        switch (timing)
        {
            case qb::ExecutionTiming::NextOpen:
                return "next_open";
            case qb::ExecutionTiming::SameClose:
                return "same_close";
            default:
                return "next_close";
        }
    }

    py::object spreadName(const std::optional<qb::SpreadEstimator> &estimator)
    {
        if (!estimator)
        {
            return py::none();
        }
        return py::str(*estimator == qb::SpreadEstimator::AbdiRanaldo ? "abdi_ranaldo" : "corwin_schultz");
    }

    py::object impactOf(const qs::ScriptPlan &plan)
    {
        return plan.impact_coefficient ? py::object(py::float_(*plan.impact_coefficient)) : py::object(py::none());
    }

    // What every result of a script carries: its identity and its words, and
    // how it reads the factors given with their availability dates.
    void stamp(py::dict &out, const qs::Validation &v, const qs::ScriptPlan &plan)
    {
        if (!plan.factor_convention.empty())
        {
            py::dict conventions = out["conventions"];
            conventions["factors"] = plan.factor_convention;
        }
        out["fingerprint"] = v.fingerprint;
        out["canonical"] = v.canonical;
        out["read_back"] = v.read_back;
        out["warm_up"] = toWarmUp(*v.program);
    }

    qs::Validation checked(const std::string &script, bool allowShort, bool allowBorrowing)
    {
        qs::CheckOptions options;
        options.allow_short = allowShort;
        options.allow_borrowing = allowBorrowing;
        qs::Validation v = validated(script, options);
        if (!v.ok)
        {
            refuse(v.errors);
        }
        return v;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict runStrategy(const std::string &script, const py::object &dates, const Array &close, double initialCapital,
                         const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
                         const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate, const py::object &dividends, const py::object &splits, const py::object &delistings,
                         const py::object &universes, const py::object &factors, const py::object &groups, const py::object &fundamentals,
                         std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                         const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                         const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                         double periodsPerYear, const Callback &progress, const Callback &cancel)
    {
        const qs::Validation v = checked(script, allowShort, allowBorrowing);
        const std::vector<qb::Date> days = toDates(dates, "dates");
        const std::size_t assets = close.ndim() == 2 ? static_cast<std::size_t>(close.shape(1)) : 0;
        const ScriptTables tables(universes, factors, groups, fundamentals, days.size(), days.size(), assets);
        const qs::ScriptPlan plan = qs::plan(*v.program, tables.data, assets, days, periodsPerYear);
        const Setup setup(dates, close, open, high, low, volume, tables.universe(plan.universe, days.size(), assets), cashRate, borrowRate, dividends, splits, delistings,
                          initialCapital, plan.proportional_cost, timingName(plan.timing), plan.extra_lag_days, startIndex, allowBorrowing, allowShort, wholeShares, sizing,
                          spreadName(plan.spread), plan.spread_window, plan.spread_min_pairs, impactOf(plan), plan.impact_window, instruments, initialMarginTable,
                          maintenanceMarginTable, costPerUnit);
        py::dict out = allocationRun(setup, plan.allocation, futuresRoots, rollDays, startIndex, periodsPerYear, progress, cancel);
        stamp(out, v, plan);
        const py::dict allocations = out["allocations"];
        const py::object first = allocations["dates"];
        out["first_decision"] = py::len(first) > 0 ? py::object(first[py::int_(0)]) : py::object(py::none());
        return out;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict decideStrategy(const std::string &script, const py::object &dates, const Array &close, const py::object &asOf, double initialCapital,
                            const py::object &assets, const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low,
                            const std::optional<Array> &volume, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
                            const py::object &dividends, const py::object &splits, const py::object &delistings,
                            const py::object &universes, const py::object &factors, const py::object &groups, const py::object &fundamentals,
                            std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                            const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                            const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                            double periodsPerYear, const Callback &progress, const Callback &cancel)
    {
        const qs::Validation v = checked(script, allowShort, allowBorrowing);
        // Only the rows up to the decision day reach the engine, the tables
        // of the script included.
        const std::vector<qb::Date> all = toDates(dates, "dates");
        const qb::Date day = toDate(asOf, "as_of");
        const auto found = std::lower_bound(all.begin(), all.end(), day);
        if (found == all.end() || *found != day)
        {
            throw qb::Error("as_of " + qb::format_date(day) +
                            " is not a date of the data: a decision is taken after the close of a trading day, with the data up to it");
        }
        const std::size_t rows = static_cast<std::size_t>(found - all.begin()) + 1;
        if (startIndex >= rows)
        {
            throw qb::Error("'start_index' is after as_of: the book does not exist yet on that day");
        }
        const std::size_t columns = close.ndim() == 2 ? static_cast<std::size_t>(close.shape(1)) : 0;
        if (!assets.is_none() && py::len(assets) != columns)
        {
            throw qb::Error("'assets' must name every column of 'close', in order: " + std::to_string(py::len(assets)) + " names for " +
                            std::to_string(columns) + " columns");
        }
        const ScriptTables tables(universes, factors, groups, fundamentals, all.size(), rows, columns);
        const std::vector<qb::Date> cut(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(rows));
        const qs::ScriptPlan plan = qs::plan(*v.program, tables.data, columns, cut, periodsPerYear);

        const py::object cutDates = dates.attr("__getitem__")(py::slice(0, static_cast<py::ssize_t>(rows), 1));
        const Array cutClose = *head(std::optional<Array>(close), rows);
        const Setup setup(cutDates, cutClose, head(open, rows), head(high, rows), head(low, rows), head(volume, rows), tables.universe(plan.universe, rows, columns),
                          head(cashRate, rows), head(borrowRate, rows), dividends, splits, delistings, initialCapital, plan.proportional_cost, timingName(plan.timing),
                          plan.extra_lag_days, startIndex, allowBorrowing, allowShort, wholeShares, sizing, spreadName(plan.spread), plan.spread_window,
                          plan.spread_min_pairs, impactOf(plan), plan.impact_window, instruments, head(initialMarginTable, rows),
                          head(maintenanceMarginTable, rows), costPerUnit);
        const std::optional<qb::FuturesBook> book = toFuturesBook(futuresRoots, rollDays);
        const Control control(progress, cancel);
        qb::DecisionAt d;
        {
            const py::gil_scoped_release release;
            d = qb::decide_at(setup.market, plan.allocation, setup.backtest, control.get(), book ? &*book : nullptr);
        }
        py::dict out = decisionOutput(d, all, assets, plan.allocation);
        stamp(out, v, plan);
        return out;
    }

    // ---- Costs and capacity (B16) ----

    py::dict toDict(const qb::CostPoint &p, const char *at)
    {
        py::dict out;
        out[at] = p.at;
        out["sharpe"] = toDict(p.sharpe);
        out["excess_return"] = toDict(p.excess_return);
        out["annual_cost_bps"] = p.annual_cost_bps;
        out["annual_impact_bps"] = p.annual_impact_bps;
        out["annualized_turnover"] = p.annualized_turnover;
        if (p.participation)
        {
            py::dict participation;
            participation["executions"] = p.participation->executions;
            participation["maximum"] = p.participation->maximum;
            participation["median"] = p.participation->median;
            out["participation"] = participation;
        }
        else
        {
            out["participation"] = py::none();
        }
        py::dict notFilled;
        for (const auto &[status, count] : p.not_filled)
        {
            notFilled[statusName(status)] = count;
        }
        out["not_filled"] = notFilled;
        out["final_value"] = p.final_value;
        return out;
    }

    std::vector<double> listOf(const py::object &given, const char *name)
    {
        if (given.is_none() || py::isinstance<py::str>(given))
        {
            throw qb::Error(std::string("'") + name + "' must be a list of numbers");
        }
        return py::cast<std::vector<double>>(given);
    }

    qb::CapacityInputs inputsOf(const Setup &setup)
    {
        qb::CapacityInputs inputs;
        inputs.impact = setup.impact.get();
        if (!setup.dollarVolume.empty())
        {
            inputs.dollar_volume = {setup.dollarVolume.data(), setup.days.size(), setup.market.assets};
        }
        return inputs;
    }

    py::dict capacityOutput(const Setup &setup, const qb::AllocationConfig &allocation, const std::vector<double> &capitals,
                            const py::object &futuresRoots, const py::object &rollDays, double periodsPerYear, double confidence, std::size_t threads,
                            const Callback &progress, const Callback &cancel)
    {
        if (!setup.impact)
        {
            throw qb::Error("the capacity curve needs a square-root impact: without one the strategy scales and the curve is flat");
        }
        qb::CapacityConfig config;
        config.periods_per_year = periodsPerYear;
        config.confidence = confidence;
        const std::optional<qb::FuturesBook> book = toFuturesBook(futuresRoots, rollDays);
        const Control control(progress, cancel);
        qb::CapacityCurve curve;
        {
            const py::gil_scoped_release release;
            curve = qb::capacity_curve(setup.market, allocation, setup.backtest, capitals, inputsOf(setup), config, threads, control.get(),
                                       book ? &*book : nullptr);
        }
        py::list points;
        for (const qb::CostPoint &p : curve.points)
        {
            points.append(toDict(p, "capital"));
        }
        py::dict out;
        out["points"] = points;
        out["break_even_capital"] = curve.break_even_capital ? py::object(toDict(*curve.break_even_capital)) : py::object(py::none());
        out["break_even_omitted"] = curve.break_even_omitted.empty() ? py::object(py::none()) : py::object(py::str(curve.break_even_omitted));
        out["bisection_runs"] = curve.bisection_runs;
        out["description"] = curve.description;
        out["convention"] = curve.convention;
        out["costs"] = setup.backtest.costs != nullptr ? setup.backtest.costs->describe() : std::string("none");
        return out;
    }

    py::dict sensitivityOutput(const Setup &setup, const qb::AllocationConfig &allocation, const std::vector<double> &costs,
                               const py::object &futuresRoots, const py::object &rollDays, double periodsPerYear, double confidence, std::size_t threads,
                               const Callback &progress, const Callback &cancel)
    {
        qb::CapacityConfig config;
        config.periods_per_year = periodsPerYear;
        config.confidence = confidence;
        const std::optional<qb::FuturesBook> book = toFuturesBook(futuresRoots, rollDays);
        const Control control(progress, cancel);
        qb::CostSensitivity curve;
        {
            const py::gil_scoped_release release;
            curve = qb::cost_sensitivity(setup.market, allocation, setup.backtest, costs, inputsOf(setup), config, threads, control.get(),
                                         book ? &*book : nullptr);
        }
        py::list points;
        for (const qb::CostPoint &p : curve.points)
        {
            points.append(toDict(p, "proportional_cost"));
        }
        py::dict out;
        out["points"] = points;
        out["description"] = curve.description;
        out["convention"] = curve.convention;
        out["other_costs"] = setup.backtest.costs != nullptr ? setup.backtest.costs->describe() : std::string("none");
        return out;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict capacityCurve(const py::object &dates, const Array &close,
                           const std::string &method, std::size_t lookback, const py::object &rebalance, const py::object &capitals, double proportionalCost,
                           double impactCoefficient, const py::object &rebalanceAnchor, const py::object &triggers, double minTrade, std::size_t cooldown,
                           const std::string &onUndefined, const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low,
                           const std::optional<Array> &volume, const Members &universe, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
                           const py::object &dividends, const py::object &splits, const py::object &delistings,
                           const std::string &covariance, bool expanding, double minWeight, double maxWeight,
                           const std::string &timing, std::size_t extraLagDays, std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                           const py::object &spreadEstimator, std::size_t spreadWindow, std::size_t spreadMinPairs, std::size_t impactWindow,
                           const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                           const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                           double periodsPerYear, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const std::vector<double> grid = listOf(capitals, "capitals");
        const Setup setup(dates, close, open, high, low, volume, universe, cashRate, borrowRate, dividends, splits, delistings, grid.empty() ? 0.0 : grid.front(),
                          proportionalCost, timing, extraLagDays, startIndex, allowBorrowing, allowShort, wholeShares, sizing, spreadEstimator, spreadWindow,
                          spreadMinPairs, py::float_(impactCoefficient), impactWindow, instruments, initialMarginTable, maintenanceMarginTable, costPerUnit);
        const qb::AllocationConfig allocation = toAllocation(method, lookback, toPolicy(rebalance, rebalanceAnchor, triggers, minTrade, cooldown), covariance,
                                                             expanding, minWeight, maxWeight, periodsPerYear, onUndefined);
        return capacityOutput(setup, allocation, grid, futuresRoots, rollDays, periodsPerYear, confidence, threads, progress, cancel);
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict costSensitivity(const py::object &dates, const Array &close,
                             const std::string &method, std::size_t lookback, const py::object &rebalance, double initialCapital, const py::object &proportionalCosts,
                             const py::object &rebalanceAnchor, const py::object &triggers, double minTrade, std::size_t cooldown,
                             const std::string &onUndefined, const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low,
                             const std::optional<Array> &volume, const Members &universe, const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate,
                             const py::object &dividends, const py::object &splits, const py::object &delistings,
                             const std::string &covariance, bool expanding, double minWeight, double maxWeight,
                             const std::string &timing, std::size_t extraLagDays, std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                             const py::object &spreadEstimator, std::size_t spreadWindow, std::size_t spreadMinPairs,
                             const py::object &impactCoefficient, std::size_t impactWindow,
                             const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                             const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                             double periodsPerYear, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const std::vector<double> costs = listOf(proportionalCosts, "proportional_costs");
        const Setup setup(dates, close, open, high, low, volume, universe, cashRate, borrowRate, dividends, splits, delistings, initialCapital, 0.0,
                          timing, extraLagDays, startIndex, allowBorrowing, allowShort, wholeShares, sizing, spreadEstimator, spreadWindow, spreadMinPairs,
                          impactCoefficient, impactWindow, instruments, initialMarginTable, maintenanceMarginTable, costPerUnit);
        const qb::AllocationConfig allocation = toAllocation(method, lookback, toPolicy(rebalance, rebalanceAnchor, triggers, minTrade, cooldown), covariance,
                                                             expanding, minWeight, maxWeight, periodsPerYear, onUndefined);
        return sensitivityOutput(setup, allocation, costs, futuresRoots, rollDays, periodsPerYear, confidence, threads, progress, cancel);
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict strategyCapacityCurve(const std::string &script, const py::object &dates, const Array &close, const py::object &capitals,
                                   const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
                                   const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate, const py::object &dividends, const py::object &splits, const py::object &delistings,
                                   const py::object &universes, const py::object &factors, const py::object &groups, const py::object &fundamentals,
                                   std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                                   const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                                   const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                                   double periodsPerYear, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const qs::Validation v = checked(script, allowShort, allowBorrowing);
        const std::vector<qb::Date> days = toDates(dates, "dates");
        const std::size_t assets = close.ndim() == 2 ? static_cast<std::size_t>(close.shape(1)) : 0;
        const ScriptTables tables(universes, factors, groups, fundamentals, days.size(), days.size(), assets);
        const qs::ScriptPlan plan = qs::plan(*v.program, tables.data, assets, days, periodsPerYear);
        if (!plan.impact_coefficient)
        {
            throw qb::Error("the capacity curve needs a square-root impact: declare it in the costs of the script");
        }
        const std::vector<double> grid = listOf(capitals, "capitals");
        const Setup setup(dates, close, open, high, low, volume, tables.universe(plan.universe, days.size(), assets), cashRate, borrowRate, dividends, splits, delistings,
                          grid.empty() ? 0.0 : grid.front(), plan.proportional_cost, timingName(plan.timing), plan.extra_lag_days, startIndex, allowBorrowing,
                          allowShort, wholeShares, sizing, spreadName(plan.spread), plan.spread_window, plan.spread_min_pairs, impactOf(plan), plan.impact_window,
                          instruments, initialMarginTable, maintenanceMarginTable, costPerUnit);
        py::dict out = capacityOutput(setup, plan.allocation, grid, futuresRoots, rollDays, periodsPerYear, confidence, threads, progress, cancel);
        out["fingerprint"] = v.fingerprint;
        if (!plan.factor_convention.empty())
        {
            out["convention"] = py::cast<std::string>(out["convention"]) + "; " + plan.factor_convention;
        }
        return out;
    }

    // The parameters are in the order of the py::arg list at the bottom.
    py::dict strategyCostSensitivity(const std::string &script, const py::object &dates, const Array &close, double initialCapital,
                                     const py::object &proportionalCosts,
                                     const std::optional<Array> &open, const std::optional<Array> &high, const std::optional<Array> &low, const std::optional<Array> &volume,
                                     const std::optional<Array> &cashRate, const std::optional<Array> &borrowRate, const py::object &dividends, const py::object &splits, const py::object &delistings,
                                     const py::object &universes, const py::object &factors, const py::object &groups, const py::object &fundamentals,
                                     std::size_t startIndex, bool allowBorrowing, bool allowShort, bool wholeShares, const std::string &sizing,
                                     const py::object &instruments, const std::optional<Array> &initialMarginTable, const std::optional<Array> &maintenanceMarginTable,
                                     const py::object &costPerUnit, const py::object &futuresRoots, const py::object &rollDays,
                                     double periodsPerYear, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel)
    {
        const qs::Validation v = checked(script, allowShort, allowBorrowing);
        const std::vector<qb::Date> days = toDates(dates, "dates");
        const std::size_t assets = close.ndim() == 2 ? static_cast<std::size_t>(close.shape(1)) : 0;
        const ScriptTables tables(universes, factors, groups, fundamentals, days.size(), days.size(), assets);
        const qs::ScriptPlan plan = qs::plan(*v.program, tables.data, assets, days, periodsPerYear);
        const std::vector<double> costs = listOf(proportionalCosts, "proportional_costs");
        // The proportional costs of the curve take the place of the one the
        // script declares; its other costs stay.
        const Setup setup(dates, close, open, high, low, volume, tables.universe(plan.universe, days.size(), assets), cashRate, borrowRate, dividends, splits, delistings,
                          initialCapital, 0.0, timingName(plan.timing), plan.extra_lag_days, startIndex, allowBorrowing, allowShort, wholeShares, sizing,
                          spreadName(plan.spread), plan.spread_window, plan.spread_min_pairs, impactOf(plan), plan.impact_window, instruments, initialMarginTable,
                          maintenanceMarginTable, costPerUnit);
        py::dict out = sensitivityOutput(setup, plan.allocation, costs, futuresRoots, rollDays, periodsPerYear, confidence, threads, progress, cancel);
        out["fingerprint"] = v.fingerprint;
        if (!plan.factor_convention.empty())
        {
            out["convention"] = py::cast<std::string>(out["convention"]) + "; " + plan.factor_convention;
        }
        return out;
    }

} // namespace

PYBIND11_MODULE(quantbacktest, m)
{
    m.doc() = "quantBacktest: backtesting engine (strategy, hedging, risk models)";

    // An unusable input is a ValueError whose message can be shown as it is.
    py::register_exception<qb::Error>(m, "Error", PyExc_ValueError);
    py::register_exception<qb::Cancelled>(m, "Cancelled", m.attr("Error"));

    const qb::BuildInfo &info = qb::build_info();
    m.attr("__version__") = std::string(info.version);

    m.def(
        "build_info",
        []()
        {
            const qb::BuildInfo &b = qb::build_info();
            py::dict out;
            out["version"] = std::string(b.version);
            out["git_sha"] = std::string(b.git_sha);
            out["quantmodeling_sha"] = std::string(b.quantmodeling_sha);
            return out;
        },
        "What to record to replay a run: the version of the engine, the commit it was\n"
        "built from, and the commit of quantModeling the hedging module prices with.");

    m.def("validate_strategy", &validateStrategy,
          py::arg("script"),
          py::kw_only(),
          py::arg("allow_short") = false, py::arg("allow_borrowing") = false,
          "Parses and checks a strategy script (blueprint/wp/B11-strategy-language.md). Never\n"
          "raises on the script: returns {ok, errors: [{line, column, message}], canonical,\n"
          "fingerprint, warm_up: {months, days, text}, read_back}. The fingerprint is the\n"
          "SHA-256 of the canonical form without the title: the identity of the strategy.\n"
          "The read-back says in plain words what will run; it is generated by the engine.");

    m.def("describe_strategy", &describeStrategy,
          py::arg("script"),
          py::kw_only(),
          py::arg("allow_short") = false, py::arg("allow_borrowing") = false,
          "The read-back of a valid script; raises Error with every located error otherwise.\n"
          "The two flags are those of validate_strategy: what the account allows. A script\n"
          "that sells short or borrows is refused without them.");

    m.def("strategy_grammar", &strategyGrammar,
          "The strategy language as data, for the assistant that writes scripts: {version,\n"
          "ebnf, operators: [{name, context, family, parameters, returns, summary, reference,\n"
          "runs_in, available, issue}]}, read from the registry the type checker uses.");

    m.def("strategy_corpus", &strategyCorpus,
          "The evaluation set of the assistant: [{sentence, script, fingerprint}]. A\n"
          "translation of the sentence is right when its fingerprint is the one given.");

    m.def("run_strategy", &runStrategy,
          py::arg("script"), py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("initial_capital"),
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(), py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("universes") = py::none(), py::arg("factors") = py::none(), py::arg("groups") = py::none(), py::arg("fundamentals") = py::none(),
          py::arg("start_index") = 0, py::arg("allow_borrowing") = false, py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Runs a strategy script: the same dictionary as run_allocation, plus fingerprint,\n"
          "canonical, read_back, warm_up and first_decision. The script declares the method,\n"
          "the calendar, the triggers, the execution and the costs; the call gives the data and\n"
          "what the account allows. An invalid script raises Error with every located error.\n\n"
          "universes: {name: bool array (dates, assets)}; the script's universe is one of them,\n"
          "or 'all'. factors: {name: daily returns (dates,)}, each read on its own day, or\n"
          "{name: (dates, values, available_from)}, a value being read only from the date it\n"
          "became available: a regression uses the last days of its window length available\n"
          "on the decision day, and conventions['factors'] says from when it is stale. groups: {name: int array (assets,)\n"
          "or (dates, assets), negative for no group}, the row of a day being the\n"
          "classification in force at its close. fundamentals: {name: (assets, filed dates, values)}, a value\n"
          "being read only from its filing date on.\n\n"
          "For a portfolio pairs_distance, buy_and_hold is None (conventions['buy_and_hold'] says\n"
          "why), a reason has a key other, the second asset of its pair, and the result a key\n"
          "pairs, a dict of arrays with one row per pair: formed, asset, other, distance, sigma, and\n"
          "openings, a dict of arrays with one row per position: pair (its row), side (+1: long\n"
          "asset, short other), opened, closed (NaT while open), cause.\n\n"
          "For a portfolio stat_arb_residual or stat_arb_pca, the same, other being the hedge of the stock, and\n"
          "conventions['equal_weight'] says what the comparison holds, the strategy having no\n"
          "calendar. The result has a key residuals, a dict of arrays with one row per position:\n"
          "asset, other, side (+1: long the stock), beta (of the hedge, fixed that day), score (the\n"
          "s-score that opened it), opened, closed (NaT while open), cause.");

    m.def("decide_strategy", &decideStrategy,
          py::arg("script"), py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("as_of"), py::arg("initial_capital"), py::arg("assets") = py::none(),
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(), py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("universes") = py::none(), py::arg("factors") = py::none(), py::arg("groups") = py::none(), py::arg("fundamentals") = py::none(),
          py::arg("start_index") = 0, py::arg("allow_borrowing") = false, py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "The decision of a strategy script after the close of as_of, as decision_at gives it\n"
          "for a built-in method, plus fingerprint, canonical, read_back and warm_up: the rows\n"
          "after as_of, of the prices and of the tables of the script, are cut before they\n"
          "reach the engine. For a portfolio pairs_distance, also pairs: the pairs that can\n"
          "trade after that close (formed, asset, other, distance, sigma, side, opened, spread:\n"
          "the difference of the two indices, in standard deviations). For a portfolio\n"
          "stat_arb_residual or stat_arb_pca, also residuals: the stocks with a model or a position after that\n"
          "close (asset, other, side, beta, score, reversion in trading days, opened).");

    m.def("fingerprint", &fingerprint,
          "SHA-256 of the given numpy arrays (type, shape and bytes, in order), as 64\n"
          "hexadecimal digits: the fingerprint of the data a run was given.");

    m.def("total_returns", &totalReturns,
          py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("dividends") = py::none(), py::arg("splits") = py::none(),
          "Arithmetic total returns from raw closes and corporate actions, one row per date\n"
          "and one column per asset: s (P[t] + D[t]) / P[t-1] - 1, with s the split ratio\n"
          "and D the dividend taking effect on day t. The first row is NaN, and so is any\n"
          "return whose close or previous close is missing.");

    m.def("period_rates", &periodRates,
          py::arg("dates"), py::arg("annual_rate"),
          py::kw_only(),
          py::arg("basis"),
          "Simple rate of each period from annualised simple rates (as decimals, 0.05 for\n"
          "5 %): out[t] = annual_rate[t-1] x (dates[t] - dates[t-1] in days) / basis, and\n"
          "out[0] = 0. The rate of a period is the one known when it starts. basis is the\n"
          "number of days of the money-market year, 360 for USD.");

    m.def(
        "optimal_block_length",
        [](const Array &series)
        { return qb::optimal_block_length(vector(series, "series")); },
        py::arg("series"),
        "Mean block length of the stationary bootstrap chosen by the rule of Politis and\n"
        "White (2004), corrected by Patton, Politis and White (2009): optimal for the\n"
        "sample mean of the series, a starting point for other statistics. Pass it as\n"
        "mean_block_length.");

    m.def(
        "newey_west_lag",
        [](std::size_t observations)
        { return qb::newey_west_lag_rule(observations); },
        py::arg("observations"),
        "floor(4 (T / 100)^(2/9)): the fixed rule statistical software uses as a default\n"
        "number of Newey-West lags. A convention, not a data-driven selection. Pass it as\n"
        "newey_west_lags.");

    m.def("performance_report", &performanceReport,
          py::arg("returns"), py::arg("cash_rate"), py::arg("benchmark") = py::none(),
          py::kw_only(),
          py::arg("bootstrap_replications"), py::arg("mean_block_length"), py::arg("seed"),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95, py::arg("tail") = 0.05,
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Performance of a series of arithmetic returns, every figure with its interval.\n\n"
          "returns: portfolio returns per period, net of costs.\n"
          "cash_rate: simple risk-free rate of each period, aligned with returns.\n"
          "benchmark: returns of a total-return benchmark, or None.\n"
          "bootstrap_replications: resamples of the stationary bootstrap; 0 returns only\n"
          "    the metrics with an analytical standard error.\n"
          "mean_block_length: expected block length of the bootstrap, in periods.\n"
          "seed: seed of the bootstrap. Same inputs and seed, same result, whatever threads.\n"
          "progress: called with the completed fraction. cancel: called after each progress\n"
          "    report; a true value stops the run, which raises Cancelled.\n\n"
          "Returns a dict: observations, periods_per_year, years, metrics (name to value,\n"
          "standard_error, lower, upper, confidence, method, convention, unit), omitted (name\n"
          "to reason), t_statistic, probabilistic_sharpe_ratio, minimum_track_record_years.");

    m.def("strategy_report", &strategyReport,
          py::arg("run"),
          py::kw_only(),
          py::arg("cash_rate") = py::none(), py::arg("benchmark") = py::none(), py::arg("dates") = py::none(),
          py::arg("factors") = py::none(), py::arg("factor_names") = py::none(), py::arg("market_factor") = py::none(),
          py::arg("trials") = py::none(), py::arg("chosen_trial") = py::none(), py::arg("other_trials") = 0, py::arg("crises") = py::none(), py::arg("assets") = py::none(),
          py::arg("bootstrap_replications"), py::arg("mean_block_length"), py::arg("seed"),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95, py::arg("tail") = 0.05,
          py::arg("rolling_window") = 252, py::arg("autocorrelation_lags") = 10, py::arg("mppm_risk_aversion") = 3.0,
          py::arg("points_per_year") = 52.0, py::arg("drawdown_paths") = 5000, py::arg("weights_shown") = 10,
          py::arg("newey_west_lags") = py::none(), py::arg("validation") = py::none(),
          py::arg("script") = py::none(), py::arg("data_fingerprint") = py::none(),
          py::arg("capacity") = py::none(), py::arg("cost_sensitivity") = py::none(), py::arg("factor_risk") = py::none(),
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "The report of a strategy run (work package B14, ADR-016): every figure with its\n"
          "interval and convention, every chart as a series of numbers.\n\n"
          "run: the result of run_allocation, or one backtest result (its 'strategy' entry).\n"
          "cash_rate, benchmark: simple rate and benchmark return of each period, the value\n"
          "    at a date being that of the period ending there; factors: factor returns, one\n"
          "    row per date, named by factor_names; market_factor: the name or column of the\n"
          "    market excess return, for the timing regressions. They have one row per date\n"
          "    of the run, or one per date of 'dates', where every date of the run must be.\n"
          "trials: returns of every trial of the research family (ADR-014), one column per\n"
          "    trial (run_allocation_grid()['returns'], one row per period); without it the\n"
          "    validation section is omitted, never computed on one trial. With one row per\n"
          "    period of the run and a cash rate, the multiple-testing figures compare each\n"
          "    trial with cash. chosen_trial: the column of trials that is this run, or None\n"
          "    (the haircut Sharpe ratio then counts the run as one more test).\n"
          "other_trials: trials of the family without a column of trials (run on a window\n"
          "    that does not cover the run's periods): they add to N in the expected maximum\n"
          "    Sharpe ratio, the deflated Sharpe ratios and the minimum backtest length, and to\n"
          "    the tests of the haircut Sharpe ratio (their p-values drawn from the model of\n"
          "    Harvey, Liu and Zhu 2016); not to the dispersion of the Sharpe ratios (Bailey\n"
          "    and Lopez de Prado 2014, eq. 2), nor to the clusters of effective_trials.\n"
          "crises: list of {name, start, end} (or tuples); None uses reference_crises(),\n"
          "    [] none. assets: the names of the columns of the exposure.\n"
          "bootstrap_replications, mean_block_length, seed: the stationary bootstrap of every\n"
          "    interval that has no analytical form, and the seed of the drawdown simulation.\n"
          "rolling_window: periods of the rolling charts. autocorrelation_lags: lags of the\n"
          "    smoothing section. mppm_risk_aversion: 3 in Goetzmann et al. (2007).\n"
          "points_per_year: charts over time keep at most this many points a year, plus the\n"
          "    first, the last, the minimum and the maximum of each series.\n"
          "drawdown_paths: random walks of the expected maximum drawdown; 0 omits it.\n"
          "weights_shown: assets of the weights chart shown one by one, the rest summed.\n"
          "newey_west_lags: None applies newey_west_lag(). validation: dict of train, test\n"
          "    (walk-forward; default one year and a quarter), groups, test_groups, purge,\n"
          "    embargo (CPCV; 6, 2, 0, 0: purge at least the lookback of the strategies),\n"
          "    blocks (PBO; 16), max_clusters (effective number of trials; 0 is N - 1).\n"
          "capacity, cost_sensitivity: the results of capacity_curve and cost_sensitivity (or\n"
          "    their script versions) on this strategy, at the report's confidence: the costs\n"
          "    section then shows break_even_capital, the charts capacity,\n"
          "    capacity_excess_return and cost_sensitivity, and the tables of the points.\n"
          "factor_risk: the result of strategy_factor_risk on this run, at the report's confidence:\n"
          "    the exposure section then shows the ex-ante volatility of the book, the shares of\n"
          "    the market, the industries, the styles and the specific risk in it, and the bias\n"
          "    statistic of these forecasts.\n"
          "script, data_fingerprint: copied into the identity section.\n\n"
          "Returns a dict: 'sections' (the names in order), one entry per section with\n"
          "figures (name to estimate, with its unit), charts (name to x, y, lower, upper, x_unit, unit,\n"
          "convention), tables (name to convention, units and values by column) and omitted\n"
          "(name to reason); 'data_quality'; and 'omitted', every omission as section.name.");

    m.def(
        "reference_crises",
        []()
        {
            py::list out;
            for (const qb::NamedWindow &w : qb::reference_crises())
            {
                py::dict item;
                item["name"] = w.name;
                item["start"] = py::module_::import("numpy").attr("datetime64")(qb::format_date(w.start), "D");
                item["end"] = py::module_::import("numpy").attr("datetime64")(qb::format_date(w.end), "D");
                out.append(item);
            }
            return out;
        },
        "The crisis windows the report uses by default: from the peak to the trough of the\n"
        "S&P 500 in 2007-2009, 2011, 2020 and 2022.");

    m.def(
        "factor_risk_model",
        [](const Array &returns, const Array &marketEquity, const std::optional<py::array> &industries, const std::optional<Array> &styles,
           std::size_t lookback, double volatilityHalfLife, double correlationHalfLife, double specificHalfLife, std::size_t volatilityLags,
           std::size_t correlationLags, std::size_t specificLags, std::size_t minimumObservations, std::size_t simulations, std::uint64_t seed,
           std::size_t regimeLookback, double regimeHalfLife,
           const std::optional<std::int64_t> &asOf, const std::optional<Array> &portfolios)
        {
            return factorRiskModel(returns, marketEquity, industries, styles, asOf, portfolios, {lookback, volatilityHalfLife, correlationHalfLife, specificHalfLife, volatilityLags, correlationLags, specificLags, minimumObservations, simulations, seed, regimeLookback, regimeHalfLife});
        },
        py::arg("returns"), py::arg("market_equity"), py::arg("industries"), py::arg("styles"),
        py::kw_only(),
        py::arg("lookback"), py::arg("volatility_half_life"), py::arg("correlation_half_life"), py::arg("specific_half_life"),
        py::arg("volatility_lags"), py::arg("correlation_lags"), py::arg("specific_lags"), py::arg("minimum_observations"),
        py::arg("eigenfactor_simulations"), py::arg("seed"), py::arg("regime_lookback"), py::arg("regime_half_life"),
        py::arg("as_of") = py::none(), py::arg("portfolios") = py::none(),
        "Fundamental factor risk model of equities: V = X F X' + diag(delta^2) (ADR-025).\n\n"
        "returns, market_equity: one row per period, one column per asset, NaN where missing.\n"
        "industries: integers 0, 1, 2..., -1 where missing, or None. styles: raw\n"
        "characteristics (periods, assets, styles), standardised here, or None. A row of\n"
        "these three tables is known at the close of the row and explains the returns of the\n"
        "next one.\n"
        "lookback: periods read. Half-lives in periods; lags of Newey-West, 0 for none.\n"
        "minimum_observations: under it, an asset takes the specific volatility of the assets\n"
        "that look like it (structural). eigenfactor_simulations: 0 leaves the adjustment\n"
        "out. regime_lookback, regime_half_life: periods and half-life of the volatility regime\n"
        "adjustment, 0 and 0 to leave it out; it reads that many periods before the lookback.\n"
        "as_of: row of the model, the last one by default; no later row is read.\n"
        "portfolios: weights, one row per portfolio, whose risk is decomposed.\n\n"
        "Returns a dict: as_of, industries, styles (counts), exposures, factor_covariance,\n"
        "specific_volatility, structural, factor_returns (one row per period of the\n"
        "lookback), clipped_eigenvalues, factor_multiplier and specific_multiplier (of the\n"
        "volatility regime, 1 without it), portfolios (volatility, factor_volatility,\n"
        "specific_volatility, exposures, factor_contributions, specific_contribution,\n"
        "asset_contributions), convention. Volatilities are per period.");

    m.def(
        "factor_risk_backtest",
        [](const Array &returns, const Array &marketEquity, const std::optional<py::array> &industries, const std::optional<Array> &styles,
           std::size_t lookback, double volatilityHalfLife, double correlationHalfLife, double specificHalfLife, std::size_t volatilityLags,
           std::size_t correlationLags, std::size_t specificLags, std::size_t minimumObservations, std::size_t simulations, std::uint64_t seed,
           std::size_t regimeLookback, double regimeHalfLife,
           std::size_t neweyWestLags, const std::optional<Array> &portfolios, const std::optional<Array> &alphas, const std::optional<std::int64_t> &first,
           std::size_t horizon, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel)
        {
            return factorRiskBacktest(returns, marketEquity, industries, styles, portfolios, alphas, first, horizon, neweyWestLags, confidence,
                                      threads, progress, cancel, {lookback, volatilityHalfLife, correlationHalfLife, specificHalfLife, volatilityLags, correlationLags, specificLags, minimumObservations, simulations, seed, regimeLookback, regimeHalfLife});
        },
        py::arg("returns"), py::arg("market_equity"), py::arg("industries"), py::arg("styles"),
        py::kw_only(),
        py::arg("lookback"), py::arg("volatility_half_life"), py::arg("correlation_half_life"), py::arg("specific_half_life"),
        py::arg("volatility_lags"), py::arg("correlation_lags"), py::arg("specific_lags"), py::arg("minimum_observations"),
        py::arg("eigenfactor_simulations"), py::arg("seed"), py::arg("regime_lookback"), py::arg("regime_half_life"),
        py::arg("newey_west_lags"), py::arg("portfolios") = py::none(), py::arg("alphas") = py::none(), py::arg("first") = py::none(),
        py::arg("horizon") = 1, py::arg("confidence") = 0.95, py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
        "Backtest of factor_risk_model: the volatility forecast for test portfolios, date after\n"
        "date, against the return that followed.\n\n"
        "The first arguments are those of factor_risk_model. portfolios: weights, (portfolios,\n"
        "assets) or (portfolios, periods, assets), read at the row of the forecast. alphas: same\n"
        "shapes; each gives the portfolio V^-1 alpha of gross exposure one, built from the model\n"
        "of the date (a constant alpha: minimum variance). first: row of the first forecast,\n"
        "`lookback` + `regime_lookback` by default. horizon: periods per forecast, which do not overlap.\n"
        "newey_west_lags: for the standard error of the bias statistic.\n\n"
        "Returns a dict: as_of (rows), bias and optimized_bias (one estimate per portfolio: 1\n"
        "when the forecasts are right on average, above 1 when the risk is under-forecast),\n"
        "volatility and realized (forecasts x portfolios, the optimized ones last, NaN where a\n"
        "holding is not covered; realized also where one has no return), exposures and factor_contributions\n"
        "(forecasts x portfolios x factors), specific_contribution (the contributions sum to\n"
        "volatility), and the forecasts that the bias statistic does not count: omitted (a\n"
        "holding is not covered), unrealized (one has no return), idle (nothing is held);\n"
        "optimized_weights (forecasts x alphas x assets).");

    m.def(
        "strategy_factor_risk",
        [](const py::dict &run, const Array &returns, const Array &marketEquity, const std::optional<py::array> &industries, const std::optional<Array> &styles,
           std::size_t lookback, double volatilityHalfLife, double correlationHalfLife, double specificHalfLife, std::size_t volatilityLags,
           std::size_t correlationLags, std::size_t specificLags, std::size_t minimumObservations, std::size_t simulations, std::uint64_t seed,
           std::size_t regimeLookback, double regimeHalfLife, std::size_t neweyWestLags, const py::object &dates, const py::object &industryNames,
           const py::object &styleNames, double confidence, std::size_t threads, const Callback &progress, const Callback &cancel)
        {
            return strategyFactorRisk(run, returns, marketEquity, industries, styles, dates, industryNames, styleNames, neweyWestLags, confidence, threads, progress, cancel,
                                      {lookback, volatilityHalfLife, correlationHalfLife, specificHalfLife, volatilityLags, correlationLags, specificLags, minimumObservations, simulations, seed, regimeLookback, regimeHalfLife});
        },
        py::arg("run"), py::arg("returns"), py::arg("market_equity"), py::arg("industries"), py::arg("styles"),
        py::kw_only(),
        py::arg("lookback"), py::arg("volatility_half_life"), py::arg("correlation_half_life"), py::arg("specific_half_life"),
        py::arg("volatility_lags"), py::arg("correlation_lags"), py::arg("specific_lags"), py::arg("minimum_observations"),
        py::arg("eigenfactor_simulations"), py::arg("seed"), py::arg("regime_lookback"), py::arg("regime_half_life"),
        py::arg("newey_west_lags"), py::arg("dates") = py::none(), py::arg("industry_names") = py::none(), py::arg("style_names") = py::none(),
        py::arg("confidence") = 0.95, py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
        "The ex-ante risk of the book of a run, close after close, by factor_risk_model: what\n"
        "strategy_report(factor_risk=...) lays out.\n\n"
        "run: the result of run_allocation, or one backtest result. The tables and the model\n"
        "arguments are those of factor_risk_model, one column per asset of the run and one row\n"
        "per date of the run, or of 'dates', of which the dates of the run must be consecutive\n"
        "rows: earlier rows give the lookback, later ones change nothing. The last close of the\n"
        "run has no forecast, since no return follows it. Put the return of a delisting in\n"
        "returns: without it the bias statistic leaves that day out. Futures have no market\n"
        "value, so the model does not cover them. At least 30 dates must be judged.\n\n"
        "Returns a dict: dates, factor_names, industries (count), bias (statistic of the\n"
        "forecasts), volatility and realized (per period; NaN where a holding is not covered,\n"
        "realized also where one has no return; 0 where nothing is held), exposures and factor_contributions (dates x factors),\n"
        "specific_contribution, weights (dates x assets), omitted, unrealized and\n"
        "idle (dates not covered, without a return, without a position),\n"
        "convention.");

    m.def(
        "bias_statistic",
        [](const Array &returns, const Array &volatilities, std::size_t neweyWestLags, double confidence)
        {
            return toDict(qb::bias_statistic(vector(returns, "returns"), vector(volatilities, "volatilities"), {neweyWestLags, confidence}));
        },
        py::arg("returns"), py::arg("volatilities"),
        py::kw_only(),
        py::arg("newey_west_lags"), py::arg("confidence") = 0.95,
        "Bias statistic of volatility forecasts: the standard deviation of returns over the\n"
        "volatility forecast before each of them. 1 when the forecasts are right on average,\n"
        "above 1 when the risk is under-forecast. Returns an estimate with its interval.");

    m.def("var_backtest", &varBacktest,
          py::arg("pnl"), py::arg("value_at_risk"),
          py::kw_only(),
          py::arg("tail_probability"),
          "Backtest of a value-at-risk model: realised losses against announced ones.\n\n"
          "pnl: signed P&L of each day, the hypothetical one (yesterday's portfolio held\n"
          "    still). value_at_risk: the VaR announced for that day, a positive loss.\n"
          "tail_probability: 0.01 for a 99 % VaR.\n\n"
          "Returns a dict: observations, exceptions, expected_exceptions, exception_days\n"
          "(0/1 per day), unconditional_coverage (Kupiec), independence and\n"
          "conditional_coverage (Christoffersen), each with statistic, p_value,\n"
          "degrees_of_freedom (NaN when the sample cannot be tested), transitions\n"
          "((n00, n01), (n10, n11)), traffic_light (zone, cumulative_probability, and for\n"
          "250 days at 99 % only, else None: basel_plus_factor, frtb_multiplier).");

    m.def("sharpe_difference", &sharpeDifference,
          py::arg("first"), py::arg("second"),
          py::kw_only(),
          py::arg("bootstrap_replications"), py::arg("mean_block_length"), py::arg("seed"), py::arg("block_size") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95,
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Test of the difference between the Sharpe ratios of two series of excess returns\n"
          "over the same periods (first minus second, annualised).\n\n"
          "block_size: blocks of the studentized circular block bootstrap; None takes\n"
          "    mean_block_length, rounded. Ledoit and Wolf calibrate it (their algorithm 3.1).\n\n"
          "Returns a dict: analytical (Jobson-Korkie with Memmel's correction: value,\n"
          "standard_error, lower, upper, confidence, method, convention, unit), z_statistic,\n"
          "p_value, correlation; hac and hac_p_value (Ledoit and Wolf 2008, section 3.1:\n"
          "prewhitened Parzen kernel, valid for heavy tails and time series); and, unless\n"
          "bootstrap_replications is 0 (then None): studentized and studentized_p_value (the\n"
          "studentized circular block bootstrap of their section 3.2.2, the test they\n"
          "recommend), block_size, bootstrap and bootstrap_p_value (stationary bootstrap,\n"
          "percentile interval).");

    m.def("run_allocation", &runAllocation,
          py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("method"), py::arg("lookback"), py::arg("rebalance"), py::arg("initial_capital"), py::arg("proportional_cost"),
          py::arg("rebalance_anchor") = py::none(), py::arg("triggers") = py::none(), py::arg("min_trade") = 0.0, py::arg("cooldown") = 0,
          py::arg("on_undefined") = "fail",
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("universe") = py::none(), py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(),
          py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("covariance") = "ledoit_wolf", py::arg("expanding") = false, py::arg("min_weight") = 0.0, py::arg("max_weight") = 1.0,
          py::arg("timing") = "next_close", py::arg("extra_lag_days") = 0, py::arg("start_index") = 0, py::arg("allow_borrowing") = false,
          py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("spread_estimator") = py::none(), py::arg("spread_window") = 21, py::arg("spread_min_pairs") = 10,
          py::arg("impact_coefficient") = py::none(), py::arg("impact_window") = 21,
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Backtest of an allocation strategy on raw daily data, with its comparison points.\n\n"
          "dates: datetime64 array, strictly increasing. close, open, high, low, volume: raw\n"
          "    (unadjusted) tables, one row per date and one column per asset; NaN = no quote.\n"
          "universe: boolean table of index membership. cash_rate: simple rate of each period.\n"
          "dividends: (assets, ex_dates, amounts per share). splits: (assets, dates, ratios).\n"
          "delistings: (assets, dates, kinds), the first day each asset no longer trades and why\n"
          "(\"performance\", \"merger\" or \"other\"): a position held that day is closed at the last\n"
          "close times one plus -30% for performance (Shumway 1997), the last close otherwise.\n"
          "method: equal_weight, minimum_variance, maximum_sharpe or risk_parity.\n"
          "lookback: daily returns used by the estimates (with expanding=True, the history\n"
          "    required before the first decision, the window then growing).\n"
          "rebalance: a number of trading days, 'weekly', 'monthly' or 'quarterly' (the first\n"
          "    trading day of each), or None: built once, then rebalanced by its triggers only.\n"
          "rebalance_anchor: with a number of days, the date of the data they are counted from\n"
          "    (default: the first date). triggers: dict of optional rules checked after every\n"
          "    close (ADR-018): drift {absolute, relative, action: to_target | to_band_edge |\n"
          "    reestimate}; volatility_cap {maximum, band, action: redistribute | to_cash};\n"
          "    risk_contribution_cap {maximum, band, action}; volatility_target {target, band,\n"
          "    max_gross=1}; volatility {estimator: window | ewma, window, decay}, required by\n"
          "    the three risk rules. min_trade: a weight that would change by less is not\n"
          "    traded, except a full exit. cooldown: days without trigger after a rebalancing.\n"
          "on_undefined: what the strategy does on a rebalancing day without a portfolio (no\n"
          "    positive expected excess return for maximum_sharpe): fail (the run stops), hold\n"
          "    (it keeps what it holds) or cash (it sells everything).\n"
          "proportional_cost: fraction of the amount traded (0.0005 = 5 basis points).\n"
          "timing: next_close, next_open or same_close.\n"
          "spread_estimator: None, corwin_schultz or abdi_ranaldo (needs high and low).\n"
          "impact_coefficient: None, or Y of the square-root impact (needs volume). The costs\n"
          "    of Frazzini, Israel and Moskowitz (2018) give Y x daily volatility = 0.96 %.\n"
          "allow_short: negative weights (min_weight < 0), with borrow_rate, the fee of each\n"
          "    period on the value borrowed at the previous close: one rate per date, or a\n"
          "    table (dates x assets) of the fee of each asset, NaN where it cannot be\n"
          "    borrowed: a short held is then recalled at the execution, and a short sale\n"
          "    is cut to what borrows nothing (status rejected_no_borrow).\n"
          "    whole_shares: orders rounded towards zero.\n"
          "sizing: 'execution' (weights sized at the execution price, the default) or\n"
          "    'decision_close': target = weight x (value - estimated costs) / (close x\n"
          "    multiplier) at the close of the decision day, towards zero for whole shares\n"
          "    and contracts; the order is the target minus the position then held.\n"
          "instruments: dict of lists, one entry per column (ADR-019): kind ('equity' or\n"
          "    'future'), multiplier, expiry (NaT for an equity), final_settlement,\n"
          "    initial_margin and maintenance_margin (fractions of the notional). For a future\n"
          "    'close' is the daily settlement. initial_margin_table, maintenance_margin_table:\n"
          "    currency per contract and per day, for the futures without a margin rate.\n"
          "cost_per_unit: commission and fees per share or contract (a number, or one per asset).\n"
          "futures_roots: {product: [columns]}, with roll_days_before_expiry (calendar days):\n"
          "    the allocation decides over the equities and the products, the contracts are\n"
          "    held and rolled for it; allocations['columns'] names what the weights are on.\n\n"
          "Returns a dict: strategy, equal_weight, buy_and_hold, and gross (the strategy\n"
          "without costs; None when it had none), each with dates, value, cash,\n"
          "position_pnl, dividends, interest, costs, traded_notional, turnover,\n"
          "stale_positions, shares, journal), allocations (dates, weights, eligible,\n"
          "in_sample_sharpe, shrinkage, reasons; NaN weight = asset left untouched),\n"
          "undefined_days (rule, count, dates, messages: the days without a portfolio),\n"
          "cost_summary (annualized_turnover, annual_cost_bps,\n"
          "break_even_cost, participation), conventions, quality.");

    m.def("decision_at", &decisionAt,
          py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("as_of"),
          py::arg("method"), py::arg("lookback"), py::arg("rebalance"), py::arg("initial_capital"), py::arg("proportional_cost"),
          py::arg("rebalance_anchor") = py::none(), py::arg("triggers") = py::none(), py::arg("min_trade") = 0.0, py::arg("cooldown") = 0,
          py::arg("on_undefined") = "fail", py::arg("assets") = py::none(),
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("universe") = py::none(), py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(),
          py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("covariance") = "ledoit_wolf", py::arg("expanding") = false, py::arg("min_weight") = 0.0, py::arg("max_weight") = 1.0,
          py::arg("timing") = "next_close", py::arg("extra_lag_days") = 0, py::arg("start_index") = 0, py::arg("allow_borrowing") = false,
          py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("spread_estimator") = py::none(), py::arg("spread_window") = 21, py::arg("spread_min_pairs") = 10,
          py::arg("impact_coefficient") = py::none(), py::arg("impact_window") = 21,
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "The decision of the strategy after the close of as_of, with the same code and the\n"
          "same state as run_allocation on that day: the strategy is replayed on the rows up\n"
          "to as_of, the later rows are cut before they reach the engine.\n\n"
          "as_of: a date of the data (datetime64, datetime.date or 'YYYY-MM-DD').\n"
          "assets: optional names of the columns, to get the weights by name.\n"
          "The other arguments are those of run_allocation.\n\n"
          "Returns a dict: as_of, rebalances (False: nothing to do), weights (fraction of the\n"
          "value after costs per asset; NaN = untouched; None when it does not rebalance),\n"
          "weights_by_asset and held_by_asset (with assets), untouched, reasons (cause, asset,\n"
          "observed, limit), held (weights held in the replay after that close), eligible,\n"
          "in_sample_sharpe, shrinkage, conventions (with decision), quality, build_info.\n"
          "With sizing='decision_close', target_quantities (shares or contracts per column of\n"
          "close, NaN = untouched) and target_quantities_by_asset (with assets, None =\n"
          "untouched): the row of run_allocation's strategy shares after the execution, unless\n"
          "its journal says why not; None otherwise.\n"
          "The positions in shares are those of run_allocation: result['strategy']['shares'].");

#ifdef QB_HAS_HEDGING
    m.def("fit_minimum_variance_delta", &fitMinimumVarianceDelta,
          py::arg("world"),
          py::kw_only(),
          py::arg("strike"), py::arg("maturity"), py::arg("rebalances"), py::arg("paths"), py::arg("seed"),
          py::arg("is_call") = true, py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Coefficients a, b, c of the minimum-variance delta of Hull and White (2017),\n"
          "estimated on simulated paths of the world. Estimate on one seed, hedge on another.\n\n"
          "They hold for one type of option, a call by default: to hedge a put, estimate them\n"
          "with is_call=False. The dict returned names the type in 'is_call', and\n"
          "hedging_backtest() refuses it for an option of the other type.");

    m.def("option_strategy", &optionStrategy,
          py::arg("underlying"), py::arg("chain"), py::arg("terms"), py::arg("settlements") = py::none(),
          py::kw_only(),
          py::arg("spec") = py::none(), py::arg("script") = py::none(), py::arg("facts") = py::none(),
          py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "A strategy on one root of European, cash-settled index options, or of calls written on a\n"
          "stock or an ETF held (facts settlement='physical': American, settled by delivery) (B18).\n\n"
          "Give either `script`, a strategy script over options (underlying, schedule roll ...,\n"
          "options long|short put|call(...), size ..., costs fill(...)), with `facts` for what the\n"
          "data says (multiplier, settlement, max_model_mark_age, max_expiry_days,\n"
          "max_abs_log_moneyness, initial_equity), or `spec`, the same as a dict.\n\n"
          "underlying: {'dates': datetime64, 'close', 'cash_rate' (simple rate of each period, optional),\n"
          "    'dividend' (index points going ex since the previous date; required by the size 'covered')}.\n"
          "chain: {'date', 'expiry' (datetime64), 'is_call' (0/1), 'strike', 'bid', 'ask'}, one row per\n"
          "    (date, contract), sorted by date; a missing quote is NaN.\n"
          "terms: {'date', 'expiry', 'forward', 'discount'}, one row per (date, expiry); for American options,\n"
          "    'parity_forward' (optional): the forward their quotes imply, at whose spot parity is checked.\n"
          "settlements: {'expiry', 'value'}: final settlement values, for settlement 'cash_am'.\n"
          "spec: {'side': 'long' | 'short', 'type': 'call' | 'put',\n"
          "    'expiry': {'rule': 'nearest' | 'first_after', 'days'},\n"
          "    'strike': {'rule': 'atm' | 'atm_below' | 'atm_above' | 'moneyness' | 'delta', 'value', 'within'},\n"
          "    'size': {'rule': 'collateral' | 'collateral_with_premium' | 'covered' | 'notional' | 'contracts', 'value'},\n"
          "    'roll': {'rule': 'at_expiry'} | {'rule': 'every', 'days'},\n"
          "    'half_spread_fraction' (no default), 'multiplier' (100), 'settlement' ('cash_am'),\n"
          "    'max_model_mark_age' (5), 'max_expiry_days', 'max_abs_log_moneyness', 'initial_equity'}.\n\n"
          "Returns a dict: dates, equity, cash, options_value, collateral, underlying_value,\n"
          "underlying_quantity; journal (columnar: date,\n"
          "expiry, type, strike, quantity, price, mid, cost, delta, event in opened, closed,\n"
          "rejected_no_quote, settled, underlying_traded, the last with type 'underlying' and expiry NaT);\n"
          "pnl_parts (premiums, settlements, interest, open_value, underlying_moves, dividends, costs:\n"
          "equity - initial equity = their sum, costs subtracted); marks\n"
          "(mid, model, oldest_model_mark, index, carried); parity_checks; unusable_days (columnar: date,\n"
          "expiry, reason in no_forward, no_quote, parity, forward_off_parity, no_close, action in\n"
          "marked_at_mid, marked_by_model, marked_on_index, mark_carried, opening_postponed,\n"
          "closing_postponed, detail):\n"
          "the days whose data could not be used and what was done; crossed_quotes (ask below bid, not\n"
          "usable); conventions.");

    m.def("hedging_backtest", &hedgingBacktest,
          py::arg("world"),
          py::kw_only(),
          py::arg("strike"), py::arg("maturity"), py::arg("hedge"), py::arg("rebalances"), py::arg("paths"), py::arg("seed"),
          py::arg("is_call") = true, py::arg("hedge_volatility") = py::none(), py::arg("coefficients") = py::none(),
          py::arg("cost_rate") = 0.0, py::arg("confidence") = 0.95,
          py::arg("hedging_options") = py::none(), py::arg("neutralize") = py::none(),
          py::arg("max_option_position") = py::none(), py::arg("option_cost_rate") = py::none(),
          py::arg("shortest_quoted_maturity") = py::none(),
          py::arg("side") = "buyer", py::arg("path_steps") = py::none(), py::arg("loss_probability") = 0.05,
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Hedging backtest in a simulated world: one option bought and delta-hedged,\n"
          "with options too if hedging_options are given.\n\n"
          "world: dict naming the model the market follows and its parameters:\n"
          "    {'model': 'black_scholes', 'spot', 'rate', 'dividend_yield', 'volatility'} or\n"
          "    {'model': 'heston', 'spot', 'rate', 'dividend_yield', 'v0', 'kappa', 'theta',\n"
          "     'xi', 'rho'}; or 'merton' (the first) and 'bates' (the second) with log-normal\n"
          "    jumps: 'jump_intensity' per year, 'jump_mean' and 'jump_deviation' of the log of\n"
          "    the jump. Rates are continuous, per year; maturity is in years.\n"
          "hedge: black_scholes_fixed (needs hedge_volatility), black_scholes_implied,\n"
          "    skew_adjusted, local_volatility, minimum_variance (needs coefficients) or true_model.\n"
          "    local_volatility is Dupire's model recalibrated on each date on the whole smile.\n"
          "shortest_quoted_maturity: for local_volatility, in years: the smile is read from this\n"
          "    maturity on. Required in a world with jumps.\n"
          "coefficients: dict a, b, c, is_call of fit_minimum_variance_delta(). is_call, the type\n"
          "    they were estimated on, must be that of the option hedged: for a put, estimate them\n"
          "    with is_call=False. A hedging option of the other type is corrected by parity.\n"
          "rebalances: number of equally spaced rebalancings over the option's life.\n"
          "paths: at least 4, which the kurtosis needs.\n"
          "hedging_options: one or two dicts {'strike', 'maturity', 'is_call'}, none expiring\n"
          "    before the hedged option; they trade at the world's price. With them, all of:\n"
          "    neutralize, a list among 'gamma' and 'vega', one per hedging option;\n"
          "    max_option_position, the largest quantity of one held per option hedged;\n"
          "    option_cost_rate, the cost of a trade as a fraction of the option's price.\n"
          "side: 'buyer' or 'seller' of the option; both pay the costs of their hedge.\n"
          "path_steps: dates the paths are drawn on, a multiple of rebalances: runs with the\n"
          "    same one see the same paths whatever their rebalances.\n"
          "loss_probability: the tail of the margins.\n\n"
          "Returns a dict: premium; inception_volatility and inception_vega; mean and standard_deviation of the P&L at maturity (each\n"
          "value, standard_error, lower, upper, confidence, method, convention); skewness,\n"
          "kurtosis, quantiles; step_error_autocorrelation; discretisation_noise;\n"
          "costs, of all trades, carried to maturity; margins, to add to the price of an option\n"
          "sold or to take off that of an option bought, in currency at inception: break_even,\n"
          "loss_probability and expected_shortfall;\n"
          "gamma_integral (black_scholes_fixed only, else None); explanation (delta, gamma,\n"
          "theta, vega, unexplained); option_hedge (None without hedging options, else\n"
          "initial_quantities (negative = sold), initial_prices, largest_quantity,\n"
          "largest_net_gamma, largest_net_vega, singular_steps, limited_steps, kept_fraction,\n"
          "share_costs, option_costs, explanation, step_error_deviation); pnl (one value per\n"
          "path);\n"
          "uncalibrated_steps; convention; repricing_error and largest_repricing_error\n"
          "(local_volatility only, else None): the model's price minus the world's, in currency.");

    m.def("hedging_backtests", &hedgingBatch,
          py::arg("world"),
          py::kw_only(),
          py::arg("strike"), py::arg("maturity"), py::arg("runs"), py::arg("paths"), py::arg("seed"),
          py::arg("is_call") = true, py::arg("fit") = py::none(), py::arg("cost_rate") = 0.0, py::arg("confidence") = 0.95,
          py::arg("side") = "buyer", py::arg("path_steps") = py::none(), py::arg("loss_probability") = 0.05,
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Several hedges of one option on the same simulated paths: the results of as many\n"
          "calls of hedging_backtest(), for little more than the cost of one.\n\n"
          "runs: a list of dicts {'hedge', 'rebalances'}, with for some hedges the keys\n"
          "    hedge_volatility, coefficients, shortest_quoted_maturity, hedging_options,\n"
          "    neutralize, max_option_position and option_cost_rate of hedging_backtest(). All\n"
          "    the runs draw their paths on the same dates: one 'rebalances', or 'path_steps'.\n"
          "fit: {'seed', 'rebalances'}: estimates the minimum-variance delta first, as\n"
          "    fit_minimum_variance_delta() on another seed, for the runs 'minimum_variance',\n"
          "    which then take no 'coefficients'.\n"
          "The other arguments are those of hedging_backtest(), common to the runs.\n\n"
          "Returns a dict: results, one per run, each the dict of hedging_backtest();\n"
          "coefficients, the estimates, or None without fit.");

    m.def("hedging_buckets", &hedgingBuckets,
          py::arg("world"),
          py::kw_only(),
          py::arg("options"), py::arg("hedge"), py::arg("dates_per_year"), py::arg("paths"), py::arg("seed"),
          py::arg("moneyness_edges"), py::arg("maturity_edges"),
          py::arg("hedge_volatility") = py::none(), py::arg("coefficients") = py::none(), py::arg("shortest_quoted_maturity") = py::none(),
          py::arg("cost_rate") = 0.0, py::arg("confidence") = 0.95,
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "The hedging error of one interval by moneyness and by time left, for several options\n"
          "hedged with the underlying on the same simulated paths.\n\n"
          "world, hedge and its arguments, cost_rate: those of hedging_backtest().\n"
          "options: list of dicts {'strike', 'maturity', 'is_call'}. The life of each must be a\n"
          "    whole number of intervals at dates_per_year.\n"
          "moneyness_edges: strike over forward, lower edge included; maturity_edges: years left,\n"
          "    upper edge included. Read at the start of each interval.\n\n"
          "Returns a dict: buckets, by maturity then moneyness (moneyness, maturity: the edges;\n"
          "observations, paths; mean and standard_deviation, with errors clustered by path;\n"
          "skewness, kurtosis, quantiles; autocorrelation; discretisation_noise, what a perfect\n"
          "delta leaves; mean_price; None below four paths); outside, the intervals in no bucket;\n"
          "uncalibrated_steps; convention.");
#endif

    m.def("walk_forward", &walkForward,
          py::arg("returns"),
          py::kw_only(),
          py::arg("train"), py::arg("test"),
          py::arg("expanding") = false, py::arg("periods_per_year") = 252.0,
          "Walk-forward selection over a table of returns, one row per period and one\n"
          "column per configuration tried: at each step the configuration with the best\n"
          "Sharpe ratio on the training window is applied to the next `test` periods.\n\n"
          "Returns a dict: folds (train_begin, train_end, test_begin, test_end, chosen,\n"
          "in_sample_sharpe, out_of_sample_sharpe, annualised), first_row, returns (the\n"
          "out-of-sample returns end to end), chosen (configuration held each period).");

    m.def("combinatorial_purged_cv", &combinatorialPurgedCv,
          py::arg("returns"),
          py::kw_only(),
          py::arg("groups"), py::arg("test_groups"), py::arg("purge"), py::arg("embargo"),
          py::arg("periods_per_year") = 252.0,
          "Combinatorial purged cross-validation (Lopez de Prado 2018) over the same table.\n\n"
          "Returns a dict: splits, paths, path_sharpes (annualised, one per rebuilt\n"
          "out-of-sample path), path_returns (paths x periods), in_sample_sharpes,\n"
          "out_of_sample_sharpes and chosen (one per split).");

    m.def("deflated_sharpe", &deflatedSharpe,
          py::arg("returns"),
          py::kw_only(),
          py::arg("other_trials") = 0,
          py::arg("periods_per_year") = 252.0,
          "Deflated Sharpe ratio (Bailey and Lopez de Prado 2014) of the best column of the\n"
          "table, every column counting as one trial.\n\n"
          "other_trials: trials of the same selection that have no column (run on another\n"
          "    window). They add to N, the number of trials of eq. 2, but not to\n"
          "    V[{SR_n}], the variance of the Sharpe ratios, estimated on the columns.\n\n"
          "Returns a dict: best, sharpe, expected_maximum and sharpe_deviation (annualised,\n"
          "the deviation over the columns), trials (N = columns + other_trials), columns,\n"
          "other_trials, deflated_sharpe_ratio (a probability).");

    m.def("backtest_overfitting", &backtestOverfitting,
          py::arg("returns"),
          py::kw_only(),
          py::arg("blocks"),
          py::arg("periods_per_year") = 252.0,
          "Probability of backtest overfitting by combinatorially symmetric cross-validation\n"
          "(Bailey, Borwein, Lopez de Prado and Zhu 2017); `blocks` is even, at most 20.\n\n"
          "Returns a dict: probability, warning (how much the probability varies from one\n"
          "sample to another), splits, logits (one per split), and the champion's\n"
          "mean_in_sample_sharpe and mean_out_of_sample_sharpe (annualised).");

    m.def("data_snooping", &dataSnooping,
          py::arg("returns"), py::arg("benchmark") = py::none(),
          py::kw_only(),
          py::arg("level") = 0.05,
          py::arg("bootstrap_replications"), py::arg("mean_block_length"), py::arg("seed"),
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Data-snooping tests over every trial of a research family (ADR-014): does the best\n"
          "trial beat the benchmark, given every trial made, and which ones do?\n\n"
          "returns: one row per period, one column per trial. benchmark: the benchmark's\n"
          "return each period, or None (zero: returns already in excess of it).\n\n"
          "Returns a dict: trials, observations; reality_check (White 2000: best, statistic,\n"
          "p_value); superior_predictive_ability (Hansen 2005: statistic, p_lower,\n"
          "p_consistent (recommended), p_upper, standard_errors); stepm (Romano and Wolf\n"
          "2005, studentized: rejected, the trials better than the benchmark with the\n"
          "familywise error held at level, critical_values, t_statistics, level).");

    m.def("model_confidence_set", &modelConfidenceSet,
          py::arg("losses"),
          py::kw_only(),
          py::arg("level") = 0.1, py::arg("statistic") = "max",
          py::arg("bootstrap_replications"), py::arg("mean_block_length"), py::arg("seed"),
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Model confidence set of Hansen, Lunde and Nason (2011).\n\n"
          "losses: one row per period, one column per model, smaller is better (pass minus\n"
          "the returns to rank trials by return). statistic: 'max' (T_max) or 'range' (T_R).\n\n"
          "Returns a dict: p_values (MCS p-value of each model), elimination_order (the last\n"
          "one survives), included (the models whose p-value is at least level), level.");

    m.def("adjusted_p_values", &adjustedPValues,
          py::arg("p_values"),
          py::kw_only(),
          py::arg("method"),
          "p-values adjusted for the number of tests, in the order given: reject at level a\n"
          "when the adjusted p-value is at most a. method: 'bonferroni' or 'holm' (familywise\n"
          "error), 'benjamini_hochberg' (false discovery rate, independent or positively\n"
          "dependent tests) or 'benjamini_yekutieli' (false discovery rate, any dependence).");

    m.def("haircut_sharpe", &haircutSharpe,
          py::arg("sharpe"),
          py::kw_only(),
          py::arg("observations"), py::arg("periods_per_year") = 12.0, py::arg("autocorrelation") = 0.0,
          py::arg("tests") = py::none(), py::arg("correlation") = 0.2, py::arg("simulations") = 5000, py::arg("seed") = 0,
          py::arg("other_p_values") = py::none(), py::arg("other_trials") = 0, py::arg("threads") = 1,
          "Haircut Sharpe ratio of Harvey and Liu (2015): the annualised Sharpe ratio once its\n"
          "p-value is adjusted for the number of tests.\n\n"
          "sharpe: annualised; observations at periods_per_year; autocorrelation: first-order,\n"
          "to correct the annualisation (Lo 2002). Either tests (the total number, this one\n"
          "included; the others simulated from the model of Harvey, Liu and Zhu 2016 at the\n"
          "average correlation given) or other_p_values (the real p-values of the other\n"
          "trials, no simulation). other_trials, with other_p_values: trials made whose\n"
          "p-values are not known (run on another window); they count as tests and their\n"
          "p-values are simulated from the same model.\n\n"
          "Returns a dict: sharpe, corrected_sharpe, t_statistic, p_value, tests, and for\n"
          "bonferroni, holm, bhy and average: p_value, sharpe (the haircut Sharpe ratio),\n"
          "haircut (the share taken off).");

    m.def("effective_trials", &effectiveTrials,
          py::arg("returns"),
          py::kw_only(),
          py::arg("seed"), py::arg("initializations") = 10, py::arg("max_clusters") = 0, py::arg("periods_per_year") = 252.0,
          py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "Effective number of trials: the clusters of correlated trials found by the ONC\n"
          "algorithm of Lopez de Prado and Lewis (2019). max_clusters: 0 tries up to N - 1,\n"
          "as the paper does; the cost grows as N^4.\n\n"
          "Returns a dict: trials, clusters (the E[K] that replaces N in the deflated Sharpe\n"
          "ratio), labels, silhouettes, quality, cluster_sharpes and sharpe_deviation\n"
          "(annualised; each cluster's members weighted by inverse variance).");

    m.def("minimum_backtest_length", &qb::minimum_backtest_length,
          py::arg("trials"), py::arg("sharpe"),
          "Years of data under which the best of `trials` strategies of no skill reaches an\n"
          "annualised in-sample Sharpe ratio of `sharpe` on average (Bailey, Borwein, Lopez de\n"
          "Prado and Zhu 2014, theorem 2).");

    m.def("out_of_sample_r2", &outOfSampleR2,
          py::arg("actual"), py::arg("forecast"), py::arg("benchmark") = py::none(),
          py::kw_only(),
          py::arg("truncate_negative") = false, py::arg("confidence") = 0.95,
          py::arg("bootstrap_replications"), py::arg("mean_block_length"), py::arg("seed"), py::arg("threads") = 1,
          "Out-of-sample R^2 of Campbell and Thompson (2008): 1 - MSPE(forecast) /\n"
          "MSPE(benchmark). forecast[t] is made before period t. benchmark: the benchmark\n"
          "forecast; None uses the historical mean of `actual` and drops the first period.\n"
          "truncate_negative: their sign restriction, for forecasts of an excess return.\n"
          "Its significance is Clark-West's test.\n\n"
          "Returns a dict: r_squared (estimate with a stationary bootstrap interval),\n"
          "observations, truncated.");

    m.def("diebold_mariano", &dieboldMariano,
          py::arg("actual"), py::arg("first"), py::arg("second"),
          py::kw_only(),
          py::arg("horizon") = 1, py::arg("loss") = "squared",
          "Diebold-Mariano (1995) test of equal accuracy of two non-nested forecasts, two-sided;\n"
          "loss 'squared' or 'absolute'. Against the historical mean, use clark_west.\n\n"
          "Returns a dict: statistic, p_value (NaN when the variance is not positive),\n"
          "observations, lags, mean_differential (positive: the second is better),\n"
          "corrected_statistic and corrected_p_value (Harvey, Leybourne and Newbold 1997).");

    m.def("clark_west", &clarkWest,
          py::arg("actual"), py::arg("nested"), py::arg("larger"),
          py::kw_only(),
          py::arg("horizon") = 1,
          "Clark-West (2007) test of equal MSPE when `nested` comes from a model nested in\n"
          "that of `larger` (the historical mean against a signal); one-sided, conservative.\n\n"
          "Returns a dict: statistic, p_value, observations, lags, mean_differential.");

    m.def("giacomini_white", &giacominiWhite,
          py::arg("actual"), py::arg("first"), py::arg("second"),
          py::kw_only(),
          py::arg("horizon") = 1, py::arg("loss") = "squared", py::arg("conditional") = true,
          "Giacomini-White (2006) test of conditional predictive ability: test function\n"
          "(1, last known loss differential) when conditional, 1 otherwise; chi-square.\n\n"
          "Returns a dict: statistic, p_value, observations, lags, mean_differential,\n"
          "degrees_of_freedom, second_preferred_share (their decision rule).");

    m.def("capacity_curve", &capacityCurve,
          py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("method"), py::arg("lookback"), py::arg("rebalance"), py::arg("capitals"), py::arg("proportional_cost"), py::arg("impact_coefficient"),
          py::arg("rebalance_anchor") = py::none(), py::arg("triggers") = py::none(), py::arg("min_trade") = 0.0, py::arg("cooldown") = 0,
          py::arg("on_undefined") = "fail",
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("universe") = py::none(), py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(),
          py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("covariance") = "ledoit_wolf", py::arg("expanding") = false, py::arg("min_weight") = 0.0, py::arg("max_weight") = 1.0,
          py::arg("timing") = "next_close", py::arg("extra_lag_days") = 0, py::arg("start_index") = 0, py::arg("allow_borrowing") = false,
          py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("spread_estimator") = py::none(), py::arg("spread_window") = 21, py::arg("spread_min_pairs") = 10,
          py::arg("impact_window") = 21,
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95, py::arg("threads") = 1,
          py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "The capacity curve of an allocation (B16): one run per capital, with the same data,\n"
          "costs and rules, and the square-root impact of impact_coefficient (Y; needs volume).\n"
          "The other arguments are those of run_allocation; initial_capital is each capital.\n\n"
          "capitals: positive, strictly increasing, at least two.\n\n"
          "Returns a dict: points (one per capital: capital, sharpe and excess_return with their\n"
          "intervals, annual_cost_bps, annual_impact_bps, annualized_turnover, participation,\n"
          "not_filled {status: count}, final_value), break_even_capital (the capital at which\n"
          "the net excess return is zero, its interval by test inversion; None when the grid\n"
          "does not bracket it, and break_even_omitted says why), bisection_runs, description,\n"
          "convention, costs.");

    m.def("cost_sensitivity", &costSensitivity,
          py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("method"), py::arg("lookback"), py::arg("rebalance"), py::arg("initial_capital"), py::arg("proportional_costs"),
          py::arg("rebalance_anchor") = py::none(), py::arg("triggers") = py::none(), py::arg("min_trade") = 0.0, py::arg("cooldown") = 0,
          py::arg("on_undefined") = "fail",
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("universe") = py::none(), py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(),
          py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("covariance") = "ledoit_wolf", py::arg("expanding") = false, py::arg("min_weight") = 0.0, py::arg("max_weight") = 1.0,
          py::arg("timing") = "next_close", py::arg("extra_lag_days") = 0, py::arg("start_index") = 0, py::arg("allow_borrowing") = false,
          py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("spread_estimator") = py::none(), py::arg("spread_window") = 21, py::arg("spread_min_pairs") = 10,
          py::arg("impact_coefficient") = py::none(), py::arg("impact_window") = 21,
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95, py::arg("threads") = 1,
          py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "The net result of an allocation against the assumed proportional cost (section 5.2 of\n"
          "the companion): one run per cost, a fraction of the amount traded, on top of the\n"
          "other costs given (spread, impact, cost per unit). The other arguments are those of\n"
          "run_allocation.\n\n"
          "Returns a dict: points (one per cost: proportional_cost and the fields of the points\n"
          "of capacity_curve), description, convention, other_costs.");

    m.def("strategy_capacity_curve", &strategyCapacityCurve,
          py::arg("script"), py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("capitals"),
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(), py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("universes") = py::none(), py::arg("factors") = py::none(), py::arg("groups") = py::none(), py::arg("fundamentals") = py::none(),
          py::arg("start_index") = 0, py::arg("allow_borrowing") = false, py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95, py::arg("threads") = 1,
          py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "capacity_curve for a strategy script, whose costs must declare an impact; the other\n"
          "arguments are those of run_strategy. The result also carries the fingerprint.");

    m.def("strategy_cost_sensitivity", &strategyCostSensitivity,
          py::arg("script"), py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("initial_capital"), py::arg("proportional_costs"),
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(), py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("universes") = py::none(), py::arg("factors") = py::none(), py::arg("groups") = py::none(), py::arg("fundamentals") = py::none(),
          py::arg("start_index") = 0, py::arg("allow_borrowing") = false, py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95, py::arg("threads") = 1,
          py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "cost_sensitivity for a strategy script: the proportional costs of the curve take the\n"
          "place of the one the script declares, its other costs stay. The other arguments are\n"
          "those of run_strategy. The result also carries the fingerprint.");

    m.def("run_allocation_grid", &runAllocationGrid,
          py::arg("dates"), py::arg("close"),
          py::kw_only(),
          py::arg("grid"), py::arg("initial_capital"), py::arg("proportional_cost"),
          py::arg("open") = py::none(), py::arg("high") = py::none(), py::arg("low") = py::none(), py::arg("volume") = py::none(),
          py::arg("universe") = py::none(), py::arg("cash_rate") = py::none(), py::arg("borrow_rate") = py::none(),
          py::arg("dividends") = py::none(), py::arg("splits") = py::none(), py::arg("delistings") = py::none(),
          py::arg("timing") = "next_close", py::arg("extra_lag_days") = 0, py::arg("start_index") = 0, py::arg("allow_borrowing") = false,
          py::arg("allow_short") = false, py::arg("whole_shares") = false, py::arg("sizing") = "execution",
          py::arg("spread_estimator") = py::none(), py::arg("spread_window") = 21, py::arg("spread_min_pairs") = 10,
          py::arg("impact_coefficient") = py::none(), py::arg("impact_window") = 21,
          py::arg("instruments") = py::none(), py::arg("initial_margin_table") = py::none(), py::arg("maintenance_margin_table") = py::none(),
          py::arg("cost_per_unit") = py::none(), py::arg("futures_roots") = py::none(), py::arg("roll_days_before_expiry") = py::none(),
          py::arg("periods_per_year") = 252.0, py::arg("threads") = 1, py::arg("progress") = py::none(), py::arg("cancel") = py::none(),
          "One backtest per configuration, on the same data, costs and execution rules.\n\n"
          "grid: list of dicts, each with method, lookback, rebalance and, optional,\n"
          "    rebalance_anchor, triggers, min_trade, cooldown, covariance, expanding,\n"
          "    min_weight, max_weight. Every configuration tried\n"
          "    belongs in it: the number of columns is the number of trials.\n"
          "The other arguments are those of run_allocation.\n\n"
          "Returns a dict: dates, returns (one row per date, one column per configuration:\n"
          "the table walk_forward, combinatorial_purged_cv, deflated_sharpe and\n"
          "backtest_overfitting take), descriptions, final_values.");

    m.def(
        "pla_test",
        [](const Array &hypothetical, const Array &riskTheoretical)
        {
            const qb::PlaTest r = qb::pla_test(vector(hypothetical, "hypothetical"), vector(riskTheoretical, "risk_theoretical"));
            py::dict out;
            out["observations"] = r.observations;
            out["spearman"] = r.spearman;
            out["kolmogorov_smirnov"] = r.kolmogorov_smirnov;
            out["kolmogorov_smirnov_p_value"] = r.kolmogorov_smirnov_p_value;
            out["zone"] = r.zone ? py::object(py::str(qb::zone_name(*r.zone))) : py::object(py::none());
            return out;
        },
        py::arg("hypothetical"), py::arg("risk_theoretical"),
        "P&L attribution test of the Basel Framework (MAR32.34 to MAR32.43): the\n"
        "hypothetical P&L of a desk against the risk-theoretical P&L of its risk model.\n\n"
        "Returns a dict: observations, spearman, kolmogorov_smirnov,\n"
        "kolmogorov_smirnov_p_value, zone (green, amber or red, for 250 days only, else\n"
        "None).");

    m.def(
        "desk_backtest",
        [](const Array &pnl, const Array &var99, const Array &var975)
        {
            const qb::DeskBacktest r = qb::desk_backtest(vector(pnl, "pnl"), vector(var99, "value_at_risk_99"), vector(var975, "value_at_risk_975"));
            py::dict out;
            out["observations"] = r.observations;
            out["exceptions_99"] = r.exceptions_99;
            out["exceptions_975"] = r.exceptions_975;
            out["within_limits"] = r.within_limits;
            return out;
        },
        py::arg("pnl"), py::arg("value_at_risk_99"), py::arg("value_at_risk_975"),
        "Desk-level backtesting of the Basel Framework (MAR32.19) over the last 12 months:\n"
        "more than 12 exceptions at 99 % or more than 30 at 97.5 % and the desk leaves the\n"
        "internal model.\n\n"
        "Returns a dict: observations, exceptions_99, exceptions_975, within_limits.");

    m.def("factor_regression", &factorRegression,
          py::arg("excess"), py::arg("factors"),
          py::kw_only(),
          py::arg("newey_west_lags"),
          py::arg("periods_per_year") = 252.0, py::arg("confidence") = 0.95,
          "Regression of excess returns on factor returns (one row per period, one column\n"
          "per factor), with Newey-West (1987) standard errors.\n\n"
          "Returns a dict: alpha (annualised: value, standard_error, lower, upper,\n"
          "confidence, method, convention, unit), betas (one such dict per factor),\n"
          "alpha_t_statistic, beta_t_statistics, r_squared, residual_volatility\n"
          "(annualised), observations, newey_west_lags.");
}
