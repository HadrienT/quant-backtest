#include "quantBacktest/report/strategy_report.hpp"

#include "quantBacktest/attribution/factor_regression.hpp"
#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/core/random.hpp"
#include "quantBacktest/inference/sharpe_inference.hpp"
#include "quantBacktest/metrics/performance.hpp"
#include "quantBacktest/validation/cpcv.hpp"
#include "quantBacktest/validation/effective_trials.hpp"
#include "quantBacktest/validation/multiple_testing.hpp"
#include "quantBacktest/validation/overfitting.hpp"
#include "quantBacktest/validation/walk_forward.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        constexpr const char *kRealized = "realized on the run: an observed quantity, not an estimate, so no sampling interval";
        constexpr const char *kBootstrap = "percentile interval of the stationary bootstrap (Politis and Romano 1994)";

        std::string number(Real x)
        {
            std::ostringstream out;
            out.precision(4);
            out << x;
            return out.str();
        }

        // Every figure of the report carries its unit (issue #63), as its
        // charts and tables do.
        Estimate exact(Real value, Real confidence, std::string convention, std::string unit)
        {
            return {value, 0.0, value, value, confidence, kRealized, std::move(convention), std::move(unit)};
        }

        Estimate normal(Real value, Real se, Real confidence, std::string method, std::string convention, std::string unit)
        {
            const Real z = normal_quantile(0.5 + 0.5 * confidence);
            return {value, se, value - z * se, value + z * se, confidence, std::move(method), std::move(convention), std::move(unit)};
        }

        // A probability or a test statistic: the figure is itself the
        // statement of uncertainty.
        Estimate statistic(Real value, Real confidence, std::string method, std::string convention, std::string unit)
        {
            return {value, 0.0, value, value, confidence, std::move(method), std::move(convention), std::move(unit)};
        }

        // "1 trial", "2 trials": the count and its noun agree (issue #76).
        std::string counted(Index n, const std::string &noun)
        {
            return std::to_string(n) + " " + noun + (n == 1 ? "" : "s");
        }

        void omit(ReportSection &section, std::string name, std::string reason)
        {
            section.omitted.push_back({std::move(name), std::move(reason)});
        }

        std::vector<Real> slice(std::span<const Real> series, Index first)
        {
            return {series.begin() + static_cast<std::ptrdiff_t>(first), series.end()};
        }

        Real quantileSorted(const std::vector<Real> &sorted, Real p)
        {
            const Real position = p * static_cast<Real>(sorted.size() - 1);
            const Index below = static_cast<Index>(std::floor(position));
            const Index above = std::min(below + 1, sorted.size() - 1);
            return sorted[below] + (position - static_cast<Real>(below)) * (sorted[above] - sorted[below]);
        }

        std::array<int, 2> yearMonth(Date date)
        {
            const std::chrono::year_month_day ymd{std::chrono::sys_days{std::chrono::days{date}}};
            return {static_cast<int>(ymd.year()), static_cast<int>(static_cast<unsigned>(ymd.month()))};
        }

        // Everything the sections share, computed once.
        struct Context
        {
            const ReportInputs &in;
            const ReportConfig &config;
            const RunControl &control;
            Real confidence = 0.95;
            Real z = 1.96;
            Real ppy = 252.0;
            Index days = 0;
            // Per period, aligned: period k ends on dates[k + 1].
            std::vector<Real> returns;
            std::vector<Real> cash;
            std::vector<Real> excess;
            std::vector<Real> benchmark;
            std::vector<Real> benchmarkExcess;
            std::vector<Date> periodDates;

            Context(const ReportInputs &inputs, const ReportConfig &cfg, const RunControl &ctl)
                : in(inputs), config(cfg), control(ctl)
            {
            }

            Series overTime(std::string name, std::span<const Date> x, std::vector<Real> y, std::string unit, std::string convention,
                            const std::vector<Real> &lower = {}, const std::vector<Real> &upper = {}) const
            {
                Series s;
                s.name = std::move(name);
                s.x_unit = "date";
                s.unit = std::move(unit);
                const std::vector<Index> keep = sample_indices(y, ppy, config.points_per_year);
                std::ostringstream text;
                text << convention << "; sampled to at most " << number(config.points_per_year)
                     << " points a year (the last period of each bucket, plus the first, the last, the minimum and the maximum)";
                s.convention = text.str();
                for (const Index k : keep)
                {
                    s.x.push_back(static_cast<Real>(x[k]));
                    s.y.push_back(y[k]);
                    if (!lower.empty())
                    {
                        s.lower.push_back(lower[k]);
                        s.upper.push_back(upper[k]);
                    }
                }
                return s;
            }
        };

        // ---- Identity ----

        ReportSection identity(const Context &c)
        {
            ReportSection s{"identity", {}, {}, {}, {}};
            Table window{"data_window", "first and last date of the run, number of closes and of returns, length in years", {}};
            window.columns.push_back({"first_date", "date", {static_cast<Real>(c.in.dates.front())}});
            window.columns.push_back({"last_date", "date", {static_cast<Real>(c.in.dates.back())}});
            window.columns.push_back({"closes", "count", {static_cast<Real>(c.days)}});
            window.columns.push_back({"returns", "count", {static_cast<Real>(c.returns.size())}});
            window.columns.push_back({"years", "years", {static_cast<Real>(c.returns.size()) / c.ppy}});
            s.tables.push_back(std::move(window));
            return s;
        }

        // ---- Headline ----

        struct Resampled
        {
            // Bootstrap replications, one row each: Sharpe ratio (annualised),
            // hit rate, gain over loss, MPPM of the strategy, MPPM of the
            // benchmark.
            std::vector<Real> table;
            Index replications = 0;
            static constexpr Index columns = 5;

            std::vector<Real> column(Index j) const
            {
                std::vector<Real> out(replications);
                for (Index b = 0; b < replications; ++b)
                {
                    out[b] = table[b * columns + j];
                }
                return out;
            }
        };

        Resampled resample(const Context &c)
        {
            Resampled out;
            const BootstrapConfig &bootstrap = c.config.performance.bootstrap;
            out.replications = bootstrap.replications;
            if (out.replications == 0)
            {
                return out;
            }
            const Index n = c.returns.size();
            const Real rho = c.config.mppm_risk_aversion;
            const bool withBenchmark = !c.benchmark.empty();
            const BootstrapStatistic statistic = [&c, n, rho, withBenchmark](std::span<const Index> indices, std::span<Real> values)
            {
                std::vector<Real> r(n), rf(n), ex(n), b(withBenchmark ? n : 0);
                for (Index k = 0; k < n; ++k)
                {
                    r[k] = c.returns[indices[k]];
                    rf[k] = c.cash[indices[k]];
                    ex[k] = c.excess[indices[k]];
                    if (withBenchmark)
                    {
                        b[k] = c.benchmark[indices[k]];
                    }
                }
                values[0] = sharpe_ratio(ex) * std::sqrt(c.ppy);
                values[1] = win_rate(r);
                values[2] = gain_loss_ratio(r);
                values[3] = mppm(r, rf, rho, c.ppy);
                values[4] = withBenchmark ? mppm(b, rf, rho, c.ppy) : kNaN;
            };
            out.table = stationary_bootstrap(n, Resampled::columns, statistic, bootstrap, c.control);
            return out;
        }

        // A figure whose only interval is the bootstrap one.
        void bootstrapped(ReportSection &s, const Context &c, const Resampled &boot, Index column, const char *name, Real value,
                          std::string convention, std::string unit)
        {
            if (std::isnan(value))
            {
                omit(s, name, "not defined on this run");
                return;
            }
            if (boot.replications == 0)
            {
                omit(s, name, "no bootstrap replication was asked for: no interval");
                return;
            }
            const BootstrapInterval interval = percentile_interval(boot.column(column), c.confidence);
            if (std::isnan(interval.lower))
            {
                omit(s, name, "not defined on some bootstrap resamples: no interval");
                return;
            }
            s.figures.push_back({name, {value, interval.standard_error, interval.lower, interval.upper, c.confidence, kBootstrap, std::move(convention), std::move(unit)}});
        }

        // Shares of `values` in `bins` bins of equal width between their
        // extremes: x is the centre of each bin.
        Series histogram(std::string name, std::vector<Real> values, Index bins, std::string unit, std::string convention)
        {
            Series s;
            s.name = std::move(name);
            s.x_unit = std::move(unit);
            s.unit = "share of the observations";
            s.convention = std::move(convention);
            values.erase(std::remove_if(values.begin(), values.end(), [](Real v)
                                        { return std::isnan(v); }),
                         values.end());
            if (values.empty())
            {
                return s;
            }
            const auto [lo, hi] = std::minmax_element(values.begin(), values.end());
            const Real low = *lo;
            const Real width = *hi > low ? (*hi - low) / static_cast<Real>(bins) : 1.0;
            std::vector<Real> counts(bins, 0.0);
            for (const Real v : values)
            {
                counts[std::min(bins - 1, static_cast<Index>((v - low) / width))] += 1.0;
            }
            for (Index b = 0; b < bins; ++b)
            {
                s.x.push_back(low + (static_cast<Real>(b) + 0.5) * width);
                s.y.push_back(counts[b] / static_cast<Real>(values.size()));
            }
            return s;
        }

        ReportSection headline(const Context &c, const Resampled &boot)
        {
            ReportSection s{"headline", {}, {}, {}, {}};
            const PerformanceReport report = performance_report(c.returns, c.cash, c.benchmark, c.config.performance, c.control);
            s.figures = report.metrics;
            s.omitted = report.omitted;
            s.figures.push_back({"t_statistic", statistic(report.t_statistic, c.confidence, "mean excess return over its standard error (Lo 2002, Mertens 2002)",
                                                          "per-period Sharpe ratio over its standard error", "t-statistic")});
            s.figures.push_back({"probabilistic_sharpe_ratio",
                                 statistic(report.probabilistic_sharpe_ratio, c.confidence, "Bailey and Lopez de Prado (2012), threshold zero",
                                           "probability that the true Sharpe ratio is positive", "probability")});
            s.figures.push_back({"minimum_track_record_years",
                                 statistic(report.minimum_track_record_years, c.confidence, "Bailey and Lopez de Prado (2012), threshold zero",
                                           "years of history needed for the probabilistic Sharpe ratio to reach the confidence level", "years")});
            if (boot.replications == 0)
            {
                omit(s, "sharpe_bootstrap_distribution", "no bootstrap replication was asked for");
            }
            else
            {
                s.charts.push_back(histogram("sharpe_bootstrap_distribution", boot.column(0), 40, "annualised Sharpe ratio",
                                             "distribution of the annualised Sharpe ratio over the stationary bootstrap resamples, 40 bins"));
            }
            return s;
        }

        // ---- Wealth ----

        std::vector<Real> logWealth(std::span<const Real> values)
        {
            std::vector<Real> out(values.size());
            for (Index t = 0; t < values.size(); ++t)
            {
                out[t] = std::log(values[t] / values[0]);
            }
            return out;
        }

        ReportSection wealth(const Context &c)
        {
            ReportSection s{"wealth", {}, {}, {}, {}};
            constexpr const char *unit = "log of the value over the first value";
            const auto add = [&](const char *name, std::span<const Real> values, const char *what)
            {
                if (values.empty())
                {
                    omit(s, name, what);
                    return;
                }
                s.charts.push_back(c.overTime(name, c.in.dates, logWealth(values), unit, "log wealth at each close"));
            };
            add("strategy", c.in.value, "");
            add("gross", c.in.gross_value, "the run had no cost, or the gross run was not given");
            add("equal_weight", c.in.equal_weight_value, "the equal-weight run was not given");
            add("buy_and_hold", c.in.buy_and_hold_value, "the buy-and-hold run was not given");
            if (c.benchmark.empty())
            {
                omit(s, "benchmark", "no benchmark was given");
            }
            else
            {
                std::vector<Real> path = cumulative_values(c.benchmark);
                s.charts.push_back(c.overTime("benchmark", c.in.dates, logWealth(path), unit, "log wealth of the benchmark, compounded from its returns"));
            }
            return s;
        }

        // ---- Drawdowns ----

        ReportSection drawdownSection(const Context &c, Index threads)
        {
            ReportSection s{"drawdowns", {}, {}, {}, {}};
            const std::vector<Real> under = drawdowns(c.in.value);
            s.charts.push_back(c.overTime("underwater", c.in.dates, under, "return",
                                          "drawdown at each close, V[t] / max(V[s], s <= t) - 1: its minimum is the maximum drawdown, its last point "
                                          "the current drawdown"));
            const Real deepest = *std::min_element(under.begin(), under.end());
            s.figures.push_back({"max_drawdown", exact(deepest, c.confidence, "deepest drawdown of the run, zero or negative", "return")});
            s.figures.push_back({"current_drawdown", exact(under.back(), c.confidence, "drawdown at the last close, zero or negative", "return")});

            const std::vector<DrawdownEpisode> episodes = drawdown_episodes(c.in.value);
            Table table{"deepest", "the five deepest drawdowns: the high before the fall, the low, the first close back at the high (empty if not yet), "
                                   "the depth, and the periods from the high to the low and to the recovery (to the last close if not recovered)",
                        {}};
            table.columns = {{"peak", "date", {}}, {"trough", "date", {}}, {"recovery", "date", {}}, {"depth", "return", {}}, {"periods_to_trough", "periods", {}}, {"length", "periods", {}}};
            for (Index k = 0; k < std::min<Index>(5, episodes.size()); ++k)
            {
                const DrawdownEpisode &e = episodes[k];
                const bool recovered = e.recovery != npos;
                table.columns[0].values.push_back(static_cast<Real>(c.in.dates[e.peak]));
                table.columns[1].values.push_back(static_cast<Real>(c.in.dates[e.trough]));
                table.columns[2].values.push_back(recovered ? static_cast<Real>(c.in.dates[e.recovery]) : kNaN);
                table.columns[3].values.push_back(e.depth);
                table.columns[4].values.push_back(static_cast<Real>(e.trough - e.peak));
                table.columns[5].values.push_back(static_cast<Real>((recovered ? e.recovery : c.days - 1) - e.peak));
            }
            s.tables.push_back(std::move(table));

            if (c.config.drawdown_paths == 0)
            {
                omit(s, "expected_max_drawdown", "no simulated path was asked for");
                omit(s, "max_drawdown_exceedance", "no simulated path was asked for");
                return s;
            }
            std::vector<Real> logReturns(c.returns.size());
            for (Index k = 0; k < logReturns.size(); ++k)
            {
                logReturns[k] = std::log1p(c.returns[k]);
            }
            const Real drift = mean(logReturns);
            const Real volatility = standard_deviation(logReturns);
            if (!(volatility > 0.0))
            {
                omit(s, "expected_max_drawdown", "the run has no volatility");
                omit(s, "max_drawdown_exceedance", "the run has no volatility");
                return s;
            }
            const Index paths = c.config.drawdown_paths;
            const ExpectedDrawdown expected = expected_max_drawdown(drift, volatility, logReturns.size(), -std::log1p(deepest), paths,
                                                                    c.config.performance.bootstrap.seed, threads, c.control);
            std::ostringstream method;
            method << "Monte Carlo over " << paths << " Gaussian random walks of " << logReturns.size()
                   << " steps with the drift and volatility of the log returns (Magdon-Ismail, Atiya, Pratap and Abu-Mostafa 2004, observed once a "
                      "period); the interval is the simulation error alone, the drift and volatility are taken as known";
            s.figures.push_back({"expected_max_drawdown",
                                 normal(std::expm1(-expected.mean), std::exp(-expected.mean) * expected.standard_error, c.confidence, method.str(),
                                        "maximum drawdown expected of a Brownian motion with the run's drift and volatility, as a simple return: "
                                        "exp(-E[D]) - 1 with D the maximum drawdown of the log value",
                                        "return")});
            const Real p = expected.exceedance;
            s.figures.push_back({"max_drawdown_exceedance",
                                 normal(p, std::sqrt(p * (1.0 - p) / static_cast<Real>(paths)), c.confidence, method.str(),
                                        "share of the simulated paths with a maximum drawdown at least as deep as the run's: a small share says the "
                                        "drawdown is deeper than its drift and volatility explain",
                                        "fraction of the paths")});
            return s;
        }

        // ---- Rolling ----

        ReportSection rolling(const Context &c)
        {
            ReportSection s{"rolling", {}, {}, {}, {}};
            const Index w = c.config.rolling_window;
            const Index n = c.returns.size();
            if (w < 3 || n < w)
            {
                const std::string reason = "the run has " + std::to_string(n) + " returns, fewer than the rolling window of " + std::to_string(w);
                for (const char *name : {"sharpe_ratio", "volatility", "beta"})
                {
                    omit(s, name, reason);
                }
                return s;
            }
            const Real annual = std::sqrt(c.ppy);
            const Index points = n - w + 1;
            std::vector<Real> sharpe(points), sharpeLow(points), sharpeHigh(points);
            std::vector<Real> vol(points), volLow(points), volHigh(points);
            const std::span<const Date> dates(c.periodDates.data() + (w - 1), points);
            for (Index k = 0; k < points; ++k)
            {
                const std::span<const Real> ex(c.excess.data() + k, w);
                const std::span<const Real> r(c.returns.data() + k, w);
                const Real sr = sharpe_ratio(ex);
                const Real kurt = kurtosis(r);
                const Real se = std::isnan(sr) ? kNaN : sharpe_standard_error(sr, skewness(ex), kurtosis(ex), w);
                sharpe[k] = sr * annual;
                sharpeLow[k] = (sr - c.z * se) * annual;
                sharpeHigh[k] = (sr + c.z * se) * annual;
                const Real sd = standard_deviation(r);
                const Real seVol = sd * std::sqrt(std::max(0.0, kurt - 1.0) / (4.0 * static_cast<Real>(w)));
                vol[k] = sd * annual;
                volLow[k] = (sd - c.z * seVol) * annual;
                volHigh[k] = (sd + c.z * seVol) * annual;
            }
            const std::string window = "over the last " + std::to_string(w) + " periods";
            s.charts.push_back(c.overTime("sharpe_ratio", dates, sharpe, "annualised Sharpe ratio",
                                          "Sharpe ratio of the excess returns " + window +
                                              "; band: standard error of Lo (2002) with the correction of Mertens (2002), normal",
                                          sharpeLow, sharpeHigh));
            s.charts.push_back(c.overTime("volatility", dates, vol, "annualised volatility",
                                          "standard deviation of the returns " + window +
                                              "; band: standard error sd sqrt((kurtosis - 1) / (4 n)) of the delta method, normal",
                                          volLow, volHigh));
            if (c.benchmarkExcess.empty())
            {
                omit(s, "beta", "no benchmark was given");
                return s;
            }
            std::vector<Real> beta(points), betaLow(points), betaHigh(points);
            for (Index k = 0; k < points; ++k)
            {
                Real mx = 0.0, my = 0.0;
                for (Index j = k; j < k + w; ++j)
                {
                    mx += c.benchmarkExcess[j];
                    my += c.excess[j];
                }
                mx /= static_cast<Real>(w);
                my /= static_cast<Real>(w);
                Real sxx = 0.0, sxy = 0.0;
                for (Index j = k; j < k + w; ++j)
                {
                    sxx += (c.benchmarkExcess[j] - mx) * (c.benchmarkExcess[j] - mx);
                    sxy += (c.benchmarkExcess[j] - mx) * (c.excess[j] - my);
                }
                const Real b = sxx > 0.0 ? sxy / sxx : kNaN;
                Real rss = 0.0;
                for (Index j = k; j < k + w; ++j)
                {
                    const Real e = c.excess[j] - my - b * (c.benchmarkExcess[j] - mx);
                    rss += e * e;
                }
                const Real se = std::sqrt(rss / static_cast<Real>(w - 2) / sxx);
                beta[k] = b;
                betaLow[k] = b - c.z * se;
                betaHigh[k] = b + c.z * se;
            }
            s.charts.push_back(c.overTime("beta", dates, beta, "beta",
                                          "slope of the excess return on the benchmark excess return " + window +
                                              "; band: ordinary least squares standard error, homoskedastic, normal",
                                          betaLow, betaHigh));
            return s;
        }

        // ---- Calendar ----

        ReportSection calendar(const Context &c)
        {
            ReportSection s{"calendar", {}, {}, {}, {}};
            const std::vector<YearReturn> years = calendar_year_returns(c.periodDates, c.returns);
            Table table{"monthly",
                        "return of each month, compounded from the returns of the periods that end in it; a month covered in part is compounded over "
                        "the periods in the data, an empty cell has none. The last column compounds the months of the year",
                        {}};
            static constexpr std::array<const char *, 12> names{"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"};
            table.columns.push_back({"year", "year", {}});
            for (const char *name : names)
            {
                table.columns.push_back({name, "return", {}});
            }
            table.columns.push_back({"year_return", "return", {}});
            for (const YearReturn &year : years)
            {
                table.columns[0].values.push_back(year.year);
                for (Index m = 1; m <= 13; ++m)
                {
                    table.columns[m].values.push_back(kNaN);
                }
                table.columns[13].values.back() = year.value;
            }
            for (Index k = 0; k < c.returns.size(); ++k)
            {
                const auto [year, month] = yearMonth(c.periodDates[k]);
                const Index r = static_cast<Index>(
                    std::lower_bound(years.begin(), years.end(), year, [](const YearReturn &y, int value)
                                     { return y.year < value; }) -
                    years.begin());
                Real &cell = table.columns[static_cast<Index>(month)].values[r];
                cell = std::isnan(cell) ? c.returns[k] : (1.0 + cell) * (1.0 + c.returns[k]) - 1.0;
            }
            s.tables.push_back(std::move(table));
            return s;
        }

        // ---- Distribution ----

        ReportSection distribution(const Context &c, const Resampled &boot)
        {
            ReportSection s{"distribution", {}, {}, {}, {}};
            bootstrapped(s, c, boot, 1, "hit_rate", win_rate(c.returns), "share of the periods with a positive return", "fraction of the periods");
            bootstrapped(s, c, boot, 2, "gain_loss_ratio", gain_loss_ratio(c.returns), "mean gain over mean absolute loss, per period", "ratio");

            std::vector<Real> sorted = c.returns;
            std::sort(sorted.begin(), sorted.end());
            const Index n = sorted.size();
            // Freedman and Diaconis, "On the Histogram as a Density Estimator:
            // L2 Theory", Z. Wahrscheinlichkeitstheorie 57, 1981: bins of
            // width 2 IQR n^(-1/3), here kept between 10 and 100.
            const Real iqr = quantileSorted(sorted, 0.75) - quantileSorted(sorted, 0.25);
            const Real range = sorted.back() - sorted.front();
            Index bins = 10;
            if (iqr > 0.0)
            {
                bins = static_cast<Index>(std::ceil(range / (2.0 * iqr * std::cbrt(static_cast<Real>(n)))));
                bins = std::clamp<Index>(bins, 10, 100);
            }
            Series hist = histogram("histogram", c.returns, bins, "return",
                                    "share of the periods by return, bins of Freedman and Diaconis (1981) kept between 10 and 100");
            // The share a normal law with the same mean and deviation puts
            // in each bin, for comparison.
            const Real m = mean(c.returns);
            const Real sd = standard_deviation(c.returns);
            Series gauss = hist;
            gauss.name = "normal";
            gauss.convention = "share a normal law with the sample mean and standard deviation puts in each bin of the histogram";
            const Real width = hist.x.size() > 1 ? hist.x[1] - hist.x[0] : 1.0;
            for (Index b = 0; b < gauss.x.size(); ++b)
            {
                gauss.y[b] = sd > 0.0 ? normal_cdf((gauss.x[b] + 0.5 * width - m) / sd) - normal_cdf((gauss.x[b] - 0.5 * width - m) / sd) : kNaN;
            }
            s.charts.push_back(std::move(hist));
            s.charts.push_back(std::move(gauss));

            Series qq;
            qq.name = "qq";
            qq.x_unit = "standard normal quantile";
            qq.unit = "standardised return";
            qq.convention = "quantile of the standardised returns (minus the mean, over the standard deviation) against the standard normal quantile, "
                            "at probabilities (j - 1/2) / m, m = min(100, returns): on the diagonal for a normal law";
            const Index points = std::min<Index>(100, n);
            if (sd > 0.0)
            {
                for (Index j = 1; j <= points; ++j)
                {
                    const Real p = (static_cast<Real>(j) - 0.5) / static_cast<Real>(points);
                    qq.x.push_back(normal_quantile(p));
                    qq.y.push_back((quantileSorted(sorted, p) - m) / sd);
                }
                s.charts.push_back(std::move(qq));
            }
            else
            {
                omit(s, "qq", "the returns have no dispersion");
            }
            return s;
        }

        // ---- Smoothing ----

        ReportSection smoothing(const Context &c)
        {
            ReportSection s{"smoothing", {}, {}, {}, {}};
            const Index n = c.returns.size();
            const Index lags = std::min(c.config.autocorrelation_lags, n / 4);
            if (lags == 0)
            {
                omit(s, "autocorrelations", "too few returns");
                omit(s, "smoothed_sharpe_ratio", "too few returns");
                return s;
            }
            const std::vector<Real> rho = autocorrelations(c.returns, lags);
            const Real band = c.z / std::sqrt(static_cast<Real>(n));
            Series chart;
            chart.name = "autocorrelogram";
            chart.x_unit = "lag in periods";
            chart.unit = "autocorrelation";
            chart.convention = "sample autocorrelation of the returns at each lag; band: +/- z / sqrt(T), the interval of an uncorrelated series";
            for (Index k = 0; k < lags; ++k)
            {
                chart.x.push_back(static_cast<Real>(k + 1));
                chart.y.push_back(rho[k]);
                chart.lower.push_back(-band);
                chart.upper.push_back(band);
            }
            s.charts.push_back(std::move(chart));
            s.figures.push_back({"first_autocorrelation",
                                 normal(rho[0], 1.0 / std::sqrt(static_cast<Real>(n)), c.confidence,
                                        "standard error 1 / sqrt(T) of an uncorrelated series (Bartlett 1946)",
                                        "autocorrelation of the returns at lag 1: positive in smoothed or illiquid returns (Getmansky, Lo and Makarov 2004)",
                                        "autocorrelation")});
            const Real p = ljung_box_p_value(rho, n);
            s.figures.push_back({"ljung_box_p_value", statistic(p, c.confidence,
                                                                "Ljung and Box (1978), chi-square with " + std::to_string(lags) + " degrees of freedom",
                                                                "probability of autocorrelations at least this large in an uncorrelated series", "probability")});
            if (!(p < 1.0 - c.confidence))
            {
                omit(s, "smoothed_sharpe_ratio",
                     "the autocorrelations are not significant (Ljung-Box p-value " + number(p) + "): the Sharpe ratio of the headline stands");
                return s;
            }
            const Real sr = sharpe_ratio(c.excess);
            const Real se = sharpe_standard_error(sr, skewness(c.excess), kurtosis(c.excess), n);
            const Real eta = sharpe_time_aggregation(rho, c.ppy);
            s.figures.push_back({"smoothed_sharpe_ratio",
                                 {eta * sr, eta * se, eta * (sr - c.z * se), eta * (sr + c.z * se), c.confidence,
                                  "the interval of the per-period Sharpe ratio (Lo 2002, Mertens 2002) times eta, eta taken as known",
                                  "annualised Sharpe ratio eta(q) SR with q the periods per year and the " + std::to_string(lags) +
                                      " autocorrelations of the returns, zero beyond (Lo 2002; Getmansky, Lo and Makarov 2004, eq. 80)",
                                  "annualised Sharpe ratio"}});
            s.figures.push_back({"time_aggregation_factor",
                                 exact(eta, c.confidence, "eta(q) of Getmansky, Lo and Makarov (2004, eq. 80); sqrt(q) without autocorrelation", "dimensionless")});
            return s;
        }

        // ---- Manipulation-proof ----

        ReportSection manipulationProof(const Context &c, const Resampled &boot)
        {
            ReportSection s{"manipulation_proof", {}, {}, {}, {}};
            const std::string convention = "annualised certainty-equivalent excess return, in log terms, at relative risk aversion " +
                                           number(c.config.mppm_risk_aversion) + " (Goetzmann, Ingersoll, Spiegel and Welch 2007, eq. 18)";
            bootstrapped(s, c, boot, 3, "mppm", mppm(c.returns, c.cash, c.config.mppm_risk_aversion, c.ppy), convention, "annualised log return");
            if (c.benchmark.empty())
            {
                omit(s, "mppm_benchmark", "no benchmark was given");
            }
            else
            {
                bootstrapped(s, c, boot, 4, "mppm_benchmark", mppm(c.benchmark, c.cash, c.config.mppm_risk_aversion, c.ppy), convention + ", of the benchmark", "annualised log return");
            }
            return s;
        }

        // ---- Exposure ----

        // The risk of the book by a factor risk model: its volatility before the
        // fact, where it comes from, and whether what followed agreed.
        void exAnteRisk(const Context &c, ReportSection &s)
        {
            if (c.in.factor_risk == nullptr)
            {
                omit(s, "ex_ante_risk", "the risk of the book was not given: run strategy_factor_risk on this run and pass its result as factor_risk");
                return;
            }
            const FactorRiskPath &risk = *c.in.factor_risk;
            const Index factors = risk.factor_names.size();
            std::vector<Date> known;
            std::vector<Date> held;
            std::vector<Real> volatility;
            // Shares of the volatility: market, industries, styles, specific.
            std::array<std::vector<Real>, 4> shares;
            std::vector<std::vector<Real>> exposures(factors);
            std::vector<std::vector<Real>> contributions(factors + 1);
            for (Index t = 0; t < risk.dates.size(); ++t)
            {
                const Real total = risk.volatility[t];
                if (is_missing(total))
                {
                    continue;
                }
                known.push_back(risk.dates[t]);
                volatility.push_back(total * std::sqrt(c.ppy));
                if (!(total > 0.0))
                {
                    continue;
                }
                held.push_back(risk.dates[t]);
                std::array<Real, 4> day{};
                for (Index k = 0; k < factors; ++k)
                {
                    const Real share = risk.factor_contributions[t * factors + k] / total;
                    day[k == 0 ? 0 : (k <= risk.industries ? 1 : 2)] += share;
                    contributions[k].push_back(share);
                    exposures[k].push_back(risk.exposures[t * factors + k]);
                }
                day[3] = risk.specific_contribution[t] / total;
                contributions[factors].push_back(day[3]);
                for (Index b = 0; b < 4; ++b)
                {
                    shares[b].push_back(day[b]);
                }
            }
            if (held.empty())
            {
                omit(s, "ex_ante_risk", "the risk model covers the book on no date where it held something");
                return;
            }
            const auto average = [](const std::vector<Real> &x)
            { return std::accumulate(x.begin(), x.end(), 0.0) / static_cast<Real>(x.size()); };
            const std::string sample = counted(held.size(), "date") + " held and covered by the model, of the " + counted(risk.dates.size(), "date") + " it was run on";
            Estimate bias = risk.bias;
            bias.convention += "; it leaves out " + counted(risk.omitted, "date") + " with a holding that the model does not cover and " +
                               counted(risk.unrealized, "date") + " with a holding that has no next return";
            s.figures.push_back({"risk_bias_statistic", std::move(bias)});
            s.figures.push_back({"average_ex_ante_volatility", exact(average(volatility), c.confidence,
                                                                     "mean of the volatility forecast at each close for the next period, annualised by the root of the periods per year, zero on a date without a position; " + risk.convention,
                                                                     "annualised volatility")});
            const char *names[] = {"market", "industries", "styles", "specific"};
            const char *unit = "fraction of the ex-ante volatility";
            for (Index b = 0; b < 4; ++b)
            {
                const std::string what = std::string("contribution of ") + (b == 3 ? "the specific risk" : (b == 0 ? "the market" : std::string("the ") + names[b])) +
                                         " to the ex-ante volatility, over that volatility: the four shares sum to one, and a share is negative where it hedges the rest";
                s.figures.push_back({std::string("risk_share_") + names[b], exact(average(shares[b]), c.confidence, "mean " + what + "; " + sample, unit)});
                s.charts.push_back(c.overTime(std::string("risk_share_") + names[b], held, shares[b], unit, what));
            }
            s.charts.push_back(c.overTime("ex_ante_volatility", known, volatility, "annualised volatility",
                                          "volatility forecast at the close for the next period, annualised; " + risk.convention));
            const auto spread = [&](std::string name, const std::vector<std::vector<Real>> &series, const char *of, std::string convention)
            {
                Table table;
                table.name = std::move(name);
                table.convention = std::move(convention) + "; three rows: the mean, the minimum and the maximum over the " + sample;
                for (Index k = 0; k < series.size(); ++k)
                {
                    const auto [low, high] = std::minmax_element(series[k].begin(), series[k].end());
                    table.columns.push_back({k < factors ? risk.factor_names[k] : "specific", of, {average(series[k]), *low, *high}});
                }
                s.tables.push_back(std::move(table));
            };
            spread("factor_exposures", exposures, "exposure", "exposure of the book to each factor: the sum over the assets of weight times exposure");
            spread("factor_risk_shares", contributions, unit, "contribution of each factor to the ex-ante volatility, over that volatility");
        }

        ReportSection exposure(const Context &c)
        {
            ReportSection s{"exposure", {}, {}, {}, {}};
            if (c.in.exposure.empty())
            {
                for (const char *name : {"gross", "net", "positions", "weights", "turnover"})
                {
                    omit(s, name, "the exposure of the book was not given");
                }
                exAnteRisk(c, s);
                return s;
            }
            const Index assets = c.in.exposure.cols();
            std::vector<Real> gross(c.days), net(c.days), positions(c.days), meanAbs(assets, 0.0);
            for (Index t = 0; t < c.days; ++t)
            {
                for (Index i = 0; i < assets; ++i)
                {
                    const Real w = c.in.exposure(t, i) / c.in.value[t];
                    gross[t] += std::abs(w);
                    net[t] += w;
                    positions[t] += c.in.exposure(t, i) != 0.0 ? 1.0 : 0.0;
                    meanAbs[i] += std::abs(w);
                }
            }
            const auto average = [](const std::vector<Real> &x)
            { return std::accumulate(x.begin(), x.end(), 0.0) / static_cast<Real>(x.size()); };
            s.figures.push_back({"average_gross_exposure", exact(average(gross), c.confidence, "mean over the closes of sum |exposure| / value: the leverage", "fraction of the value")});
            s.figures.push_back({"maximum_gross_exposure", exact(*std::max_element(gross.begin(), gross.end()), c.confidence,
                                                                 "largest sum |exposure| / value over the closes", "fraction of the value")});
            s.figures.push_back({"average_net_exposure", exact(average(net), c.confidence, "mean over the closes of sum exposure / value", "fraction of the value")});
            s.figures.push_back({"average_positions", exact(average(positions), c.confidence, "mean number of assets held at the close", "count")});
            if (!c.in.turnover.empty())
            {
                std::vector<Real> turnover(c.in.turnover.begin(), c.in.turnover.end());
                s.figures.push_back({"annualized_turnover", exact(average(turnover) * c.ppy, c.confidence,
                                                                  "mean daily one-way turnover (half the amount traded over the value) times periods per year",
                                                                  "fraction of the value per year")});
            }
            else
            {
                omit(s, "turnover", "the turnover of the run was not given");
            }
            s.charts.push_back(c.overTime("gross", c.in.dates, gross, "fraction of the value", "sum of |exposure| over the value at each close"));
            s.charts.push_back(c.overTime("net", c.in.dates, net, "fraction of the value", "sum of the exposures over the value at each close"));
            s.charts.push_back(c.overTime("positions", c.in.dates, positions, "count", "number of assets held at each close"));

            // The assets with the largest mean |weight| one by one, the rest
            // summed: the chart stays small with a large universe.
            std::vector<Index> order(assets);
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                             { return meanAbs[a] > meanAbs[b]; });
            const Index shown = std::min(c.config.weights_shown, assets);
            std::vector<bool> isShown(assets, false);
            for (Index k = 0; k < shown; ++k)
            {
                const Index i = order[k];
                if (meanAbs[i] == 0.0)
                {
                    break;
                }
                isShown[i] = true;
                std::vector<Real> w(c.days);
                for (Index t = 0; t < c.days; ++t)
                {
                    w[t] = c.in.exposure(t, i) / c.in.value[t];
                }
                const std::string name = i < c.in.asset_names.size() ? c.in.asset_names[i] : std::to_string(i);
                s.charts.push_back(c.overTime("weight " + name, c.in.dates, w, "fraction of the value", "exposure of " + name + " over the value"));
            }
            if (shown < assets)
            {
                std::vector<Real> rest(c.days, 0.0);
                for (Index t = 0; t < c.days; ++t)
                {
                    for (Index i = 0; i < assets; ++i)
                    {
                        rest[t] += isShown[i] ? 0.0 : c.in.exposure(t, i) / c.in.value[t];
                    }
                }
                s.charts.push_back(c.overTime("weight other", c.in.dates, rest, "fraction of the value",
                                              "summed exposure over the value of the " + counted(assets - shown, "other asset")));
            }
            omit(s, "weights_by_sector", "no sector map is an input of the report yet");
            exAnteRisk(c, s);
            return s;
        }

        // ---- Attribution ----

        // Regression of `y` on the columns of `x` (one row per period), its
        // figures named "<prefix>alpha" and "<prefix>beta <name>".
        void regression(ReportSection &s, const Context &c, std::span<const Real> y, const std::vector<std::vector<Real>> &columns,
                        const std::vector<std::string> &names, const std::string &prefix, const std::string &what)
        {
            const Index n = y.size();
            std::vector<Real> x(n * columns.size());
            for (Index k = 0; k < n; ++k)
            {
                for (Index j = 0; j < columns.size(); ++j)
                {
                    x[k * columns.size() + j] = columns[j][k];
                }
            }
            FactorRegressionConfig config;
            config.periods_per_year = c.ppy;
            config.confidence = c.confidence;
            config.newey_west_lags = c.config.newey_west_lags == npos ? newey_west_lag_rule(n) : c.config.newey_west_lags;
            const FactorRegression fit = factor_regression(y, MatrixView(x.data(), n, columns.size()), config);
            std::string method = fit.alpha.method;
            Estimate alpha = fit.alpha;
            alpha.convention = "annualised intercept of the " + what + ": " + alpha.convention;
            s.figures.push_back({prefix + "alpha", alpha});
            for (Index j = 0; j < names.size(); ++j)
            {
                Estimate beta = fit.betas[j];
                beta.convention = "loading on " + names[j] + " in the " + what;
                s.figures.push_back({prefix + "beta " + names[j], beta});
            }
            s.figures.push_back({prefix + "r_squared", exact(fit.r_squared, c.confidence, "share of the variance of the excess return the " + what + " explains", "fraction of the variance")});
        }

        ReportSection attribution(const Context &c)
        {
            ReportSection s{"attribution", {}, {}, {}, {}};
            std::vector<std::vector<Real>> factors;
            std::vector<std::string> names;
            // The regressions run on the periods where every factor is given:
            // published factors often end before the run (issue #63). A NaN
            // row is left out, never filled; the window is stated.
            std::vector<Real> excess = c.excess;
            std::vector<Date> dates = c.periodDates;
            std::string window;
            if (!c.in.factors.empty())
            {
                const Index cols = c.in.factors.cols();
                std::vector<Index> kept;
                for (Index k = 0; k < c.returns.size(); ++k)
                {
                    bool given = true;
                    for (Index j = 0; j < cols; ++j)
                    {
                        given = given && !std::isnan(c.in.factors(k + 1, j));
                    }
                    if (given)
                    {
                        kept.push_back(k);
                    }
                }
                if (kept.size() < cols + 3)
                {
                    const std::string reason = "the factors are given on " + std::to_string(kept.size()) + " of the " + std::to_string(c.returns.size()) +
                                               " periods of the run, too few for a regression on " + counted(cols, "factor");
                    for (const char *name : {"alpha", "timing", "rolling_loadings"})
                    {
                        omit(s, name, reason);
                    }
                    return s;
                }
                excess.clear();
                dates.clear();
                for (const Index k : kept)
                {
                    excess.push_back(c.excess[k]);
                    dates.push_back(c.periodDates[k]);
                }
                for (Index j = 0; j < cols; ++j)
                {
                    std::vector<Real> column;
                    column.reserve(kept.size());
                    for (const Index k : kept)
                    {
                        column.push_back(c.in.factors(k + 1, j));
                    }
                    factors.push_back(std::move(column));
                    names.push_back(j < c.in.factor_names.size() ? c.in.factor_names[j] : "factor " + std::to_string(j));
                }
                if (kept.size() < c.returns.size())
                {
                    window = ", on the " + std::to_string(kept.size()) + " of the " + std::to_string(c.returns.size()) +
                             " periods where every factor is given, from the period ending " + format_date(dates.front()) + " to that ending " +
                             format_date(dates.back());
                }
                regression(s, c, excess, factors, names, "", "factor regression (Fama and French 1993, 2015; Carhart 1997)" + window);
            }
            else if (!c.benchmarkExcess.empty())
            {
                factors.push_back(c.benchmarkExcess);
                names.push_back("benchmark");
                regression(s, c, excess, factors, names, "", "regression on the benchmark excess return (CAPM)");
            }
            else
            {
                for (const char *name : {"alpha", "timing", "rolling_loadings"})
                {
                    omit(s, name, "neither factors nor a benchmark were given");
                }
                return s;
            }

            // Market timing, as Goetzmann et al. (2007, appendix D, eq. D1)
            // set the two side by side: x = g0 + g1 m + g2 w, with w = m^2 for
            // Treynor and Mazuy (1966) and w = max(-m, 0) for Henriksson and
            // Merton (1981). g2 > 0 is timing ability.
            const std::vector<Real> *market = nullptr;
            if (!c.in.factors.empty() && c.in.market_factor != npos)
            {
                market = &factors[c.in.market_factor];
            }
            else if (c.in.factors.empty())
            {
                market = &factors[0];
            }
            if (market == nullptr)
            {
                omit(s, "timing", "no factor was named as the market");
            }
            else
            {
                const Index n = excess.size();
                std::vector<Real> square(n), put(n);
                for (Index k = 0; k < n; ++k)
                {
                    square[k] = (*market)[k] * (*market)[k];
                    put[k] = std::max(-(*market)[k], 0.0);
                }
                const std::string m = c.in.factors.empty() ? "benchmark" : names[c.in.market_factor];
                regression(s, c, excess, {*market, square}, {m, m + " squared"}, "treynor_mazuy ", "Treynor-Mazuy (1966) timing regression" + window);
                regression(s, c, excess, {*market, put}, {m, "max(-" + m + ", 0)"}, "henriksson_merton ", "Henriksson-Merton (1981) timing regression" + window);
            }

            const Index n = excess.size();
            const Index w = c.config.rolling_window;
            if (n < w || w <= factors.size() + 1)
            {
                omit(s, "rolling_loadings", "the run has fewer returns than the rolling window");
                return s;
            }
            std::vector<Real> x(n * factors.size());
            for (Index k = 0; k < n; ++k)
            {
                for (Index j = 0; j < factors.size(); ++j)
                {
                    x[k * factors.size() + j] = factors[j][k];
                }
            }
            const std::vector<Real> betas = rolling_betas(excess, MatrixView(x.data(), n, factors.size()), w);
            const Index points = n - w + 1;
            const std::span<const Date> ends(dates.data() + (w - 1), points);
            for (Index j = 0; j < factors.size(); ++j)
            {
                std::vector<Real> y(points);
                for (Index k = 0; k < points; ++k)
                {
                    y[k] = betas[(k + w - 1) * factors.size() + j];
                }
                s.charts.push_back(c.overTime("rolling_beta " + names[j], ends, y, "loading",
                                              "loading on " + names[j] + " over the last " + std::to_string(w) + " periods, ordinary least squares" +
                                                  (window.empty() ? "" : " (periods without every factor left out)")));
            }
            return s;
        }

        // A curve of work package B16 as a chart: the net Sharpe ratio, or
        // the net excess return, with its interval, against what varies.
        Series alongCosts(std::string name, const std::vector<CostPoint> &points, std::string x_unit, bool excess, std::string convention)
        {
            Series out;
            out.name = std::move(name);
            out.x_unit = std::move(x_unit);
            out.unit = excess ? "annualised return" : "annualised Sharpe ratio";
            out.convention = std::move(convention);
            for (const CostPoint &p : points)
            {
                const Estimate &e = excess ? p.excess_return : p.sharpe;
                out.x.push_back(p.at);
                out.y.push_back(e.value);
                out.lower.push_back(e.lower);
                out.upper.push_back(e.upper);
            }
            return out;
        }

        Table costTable(std::string name, std::string at, std::string at_unit, const std::vector<CostPoint> &points, std::string convention)
        {
            Table out;
            out.name = std::move(name);
            out.convention = std::move(convention);
            const auto column = [&](std::string column_name, std::string unit, Real (*read)(const CostPoint &))
            {
                TableColumn col{std::move(column_name), std::move(unit), {}};
                for (const CostPoint &p : points)
                {
                    col.values.push_back(read(p));
                }
                out.columns.push_back(std::move(col));
            };
            column(std::move(at), std::move(at_unit), [](const CostPoint &p)
                   { return p.at; });
            column("sharpe_ratio", "annualised Sharpe ratio", [](const CostPoint &p)
                   { return p.sharpe.value; });
            column("excess_return", "annualised return", [](const CostPoint &p)
                   { return p.excess_return.value; });
            column("excess_return_lower", "annualised return", [](const CostPoint &p)
                   { return p.excess_return.lower; });
            column("excess_return_upper", "annualised return", [](const CostPoint &p)
                   { return p.excess_return.upper; });
            column("annual_cost_bps", "basis points per year", [](const CostPoint &p)
                   { return p.annual_cost_bps; });
            column("annual_impact_bps", "basis points per year", [](const CostPoint &p)
                   { return p.annual_impact_bps; });
            column("annualized_turnover", "fraction of the value per year", [](const CostPoint &p)
                   { return p.annualized_turnover; });
            column("median_participation", "fraction of the daily traded amount", [](const CostPoint &p)
                   { return p.participation ? p.participation->median : std::numeric_limits<Real>::quiet_NaN(); });
            column("maximum_participation", "fraction of the daily traded amount", [](const CostPoint &p)
                   { return p.participation ? p.participation->maximum : std::numeric_limits<Real>::quiet_NaN(); });
            return out;
        }

        // ---- Costs ----

        ReportSection costs(const Context &c)
        {
            ReportSection s{"costs", {}, {}, {}, {}};
            if (c.in.cost_summary)
            {
                const CostSummary &summary = *c.in.cost_summary;
                s.figures.push_back({"annualized_turnover", exact(summary.annualized_turnover, c.confidence,
                                                                  "mean daily one-way turnover times periods per year (companion, section 5.2)",
                                                                  "fraction of the value per year")});
                s.figures.push_back({"annual_cost_bps", exact(summary.annual_cost_bps, c.confidence, "costs paid over the value, per year, in basis points", "basis points per year")});
                if (summary.break_even_cost)
                {
                    s.figures.push_back({"break_even_cost", *summary.break_even_cost});
                }
                else
                {
                    omit(s, "break_even_cost", "the run did not trade");
                }
            }
            else
            {
                omit(s, "cost_summary", "the cost summary of the run was not given");
            }
            if (!c.in.gross_value.empty())
            {
                const std::vector<Real> grossReturns = simple_returns(c.in.gross_value);
                s.figures.push_back({"cost_drag", exact(cagr(grossReturns, c.ppy) - cagr(c.returns, c.ppy), c.confidence,
                                                        "annualised return of the run without costs minus that of the run with them", "annualised return")});
                s.charts.push_back(c.overTime("gross", c.in.dates, logWealth(c.in.gross_value), "log of the value over the first value", "log wealth without costs"));
                s.charts.push_back(c.overTime("net", c.in.dates, logWealth(c.in.value), "log of the value over the first value", "log wealth with costs"));
            }
            else
            {
                omit(s, "cost_drag", "the run had no cost, or the gross run was not given");
            }
            if (!c.in.costs.empty())
            {
                std::vector<Real> cumulative(c.days);
                Real total = 0.0;
                for (Index t = 0; t < c.days; ++t)
                {
                    total += c.in.costs[t];
                    cumulative[t] = total / c.in.value[0];
                }
                s.charts.push_back(c.overTime("cumulative_costs", c.in.dates, cumulative, "fraction of the initial value",
                                              "costs paid since the start, over the initial value"));
            }
            else
            {
                omit(s, "cumulative_costs", "the costs of the run were not given");
            }
            if (c.in.capacity != nullptr)
            {
                const CapacityCurve &curve = *c.in.capacity;
                if (curve.break_even_capital)
                {
                    s.figures.push_back({"break_even_capital", *curve.break_even_capital});
                }
                else
                {
                    omit(s, "break_even_capital", curve.break_even_omitted);
                }
                const std::string convention = curve.convention + "; the capital is best shown on a log scale";
                s.charts.push_back(alongCosts("capacity", curve.points, "currency", false, convention + ". Net Sharpe ratio against the initial capital"));
                s.charts.push_back(alongCosts("capacity_excess_return", curve.points, "currency", true,
                                              convention + ". Net excess return against the initial capital: the break-even capital is where it crosses zero"));
                s.tables.push_back(costTable("capacity", "capital", "currency", curve.points, curve.convention));
            }
            else
            {
                omit(s, "capacity", "the capacity curve was not given: run capacity_curve on this strategy and pass its result as capacity");
                omit(s, "break_even_capital", "the capacity curve was not given: run capacity_curve on this strategy and pass its result as capacity");
            }
            if (c.in.cost_sensitivity != nullptr)
            {
                const CostSensitivity &curve = *c.in.cost_sensitivity;
                s.charts.push_back(alongCosts("cost_sensitivity", curve.points, "fraction of the amount traded", false,
                                              curve.convention + ". Net Sharpe ratio against the proportional cost (companion, section 5.2)"));
                s.tables.push_back(costTable("cost_sensitivity", "proportional_cost", "fraction of the amount traded", curve.points, curve.convention));
            }
            else
            {
                omit(s, "cost_sensitivity", "the cost sensitivity was not given: run cost_sensitivity on this strategy and pass its result as cost_sensitivity");
            }
            return s;
        }

        // ---- Crises ----

        ReportSection crises(const Context &c)
        {
            ReportSection s{"crises", {}, {}, {}, {}};
            if (c.in.crises.empty())
            {
                omit(s, "windows", "no window was given");
                return s;
            }
            for (const NamedWindow &window : c.in.crises)
            {
                if (window.start < c.in.dates.front() || window.end > c.in.dates.back())
                {
                    omit(s, window.name,
                         "the window " + format_date(window.start) + " to " + format_date(window.end) + " is not covered by the run (" +
                             format_date(c.in.dates.front()) + " to " + format_date(c.in.dates.back()) + ")");
                    continue;
                }
                const Index first = static_cast<Index>(std::lower_bound(c.in.dates.begin(), c.in.dates.end(), window.start) - c.in.dates.begin());
                const Index last = static_cast<Index>(std::upper_bound(c.in.dates.begin(), c.in.dates.end(), window.end) - c.in.dates.begin()) - 1;
                if (last <= first)
                {
                    omit(s, window.name, "the window holds fewer than two closes");
                    continue;
                }
                const std::span<const Real> values = c.in.value.subspan(first, last - first + 1);
                const std::string where = " from the close of " + format_date(c.in.dates[first]) + " to that of " + format_date(c.in.dates[last]);
                s.figures.push_back({window.name + " return", exact(values.back() / values.front() - 1.0, c.confidence, "return of the run" + where, "return")});
                s.figures.push_back({window.name + " max_drawdown", exact(max_drawdown(values), c.confidence, "deepest drawdown of the run" + where, "return")});
                std::vector<Real> path(values.size());
                for (Index t = 0; t < values.size(); ++t)
                {
                    path[t] = values[t] / values[0];
                }
                s.charts.push_back(c.overTime(window.name, c.in.dates.subspan(first, path.size()), path, "value over the first value", "wealth of the run" + where));
                if (c.benchmark.empty())
                {
                    continue;
                }
                // Periods first .. last - 1 of the per-period series end in
                // the window.
                Real growth = 1.0;
                for (Index k = first; k < last; ++k)
                {
                    growth *= 1.0 + c.benchmark[k];
                }
                s.figures.push_back({window.name + " benchmark_return", exact(growth - 1.0, c.confidence, "return of the benchmark" + where, "return")});
                const Index n = last - first;
                if (n < 3)
                {
                    omit(s, window.name + " beta", "fewer than three returns in the window");
                    continue;
                }
                Real mx = 0.0, my = 0.0;
                for (Index k = first; k < last; ++k)
                {
                    mx += c.benchmarkExcess[k];
                    my += c.excess[k];
                }
                mx /= static_cast<Real>(n);
                my /= static_cast<Real>(n);
                Real sxx = 0.0, sxy = 0.0;
                for (Index k = first; k < last; ++k)
                {
                    sxx += (c.benchmarkExcess[k] - mx) * (c.benchmarkExcess[k] - mx);
                    sxy += (c.benchmarkExcess[k] - mx) * (c.excess[k] - my);
                }
                if (!(sxx > 0.0))
                {
                    omit(s, window.name + " beta", "the benchmark did not move in the window");
                    continue;
                }
                const Real b = sxy / sxx;
                Real rss = 0.0;
                for (Index k = first; k < last; ++k)
                {
                    const Real e = c.excess[k] - my - b * (c.benchmarkExcess[k] - mx);
                    rss += e * e;
                }
                s.figures.push_back({window.name + " beta", normal(b, std::sqrt(rss / static_cast<Real>(n - 2) / sxx), c.confidence,
                                                                   "ordinary least squares standard error, homoskedastic, normal interval",
                                                                   "slope of the excess return on the benchmark excess return" + where, "loading")});
            }
            return s;
        }

        // ---- Validation ----

        // Work package B15: the trials against cash, corrected for their
        // number.
        void multipleTesting(ReportSection &s, const Context &c)
        {
            const MatrixView raw = c.in.trials;
            const Index rows = raw.rows();
            const Index cols = raw.cols();
            const Real annual = std::sqrt(c.ppy);
            const Real level = 1.0 - c.confidence;
            const bool withCash = !c.in.cash_rate.empty();
            if (withCash && rows != c.cash.size())
            {
                const std::string reason = "the table of trials does not have one row per period of the run, so the cash rate cannot be subtracted from it";
                for (const char *name : {"data_snooping", "model_confidence_set", "trial_p_values", "haircut_sharpe_ratio", "effective_trials"})
                {
                    omit(s, name, reason);
                }
                return;
            }
            std::vector<Real> excess(raw.data(), raw.data() + rows * cols);
            if (withCash)
            {
                for (Index t = 0; t < rows; ++t)
                {
                    for (Index j = 0; j < cols; ++j)
                    {
                        excess[t * cols + j] -= c.cash[t];
                    }
                }
            }
            const MatrixView trials(excess.data(), rows, cols);
            const std::string against = withCash ? "in excess of the cash rate" : "against zero (no cash rate was given)";

            // Per trial: Sharpe ratio, two-sided p-value of its t-statistic.
            Table table{"trials", "one row per trial: its annualised Sharpe ratio " + against + ", the two-sided p-value of its t-statistic (Student, n - 1 degrees of freedom) and that p-value adjusted for the number of trials", {}};
            std::vector<Real> sharpes(cols), pValues(cols);
            for (Index j = 0; j < cols; ++j)
            {
                std::vector<Real> column(rows);
                for (Index t = 0; t < rows; ++t)
                {
                    column[t] = trials(t, j);
                }
                sharpes[j] = sharpe_ratio(column);
                const Real tStat = sharpes[j] * std::sqrt(static_cast<Real>(rows));
                pValues[j] = std::isfinite(tStat) ? std::min(1.0, 2.0 * student_t_survival(std::abs(tStat), static_cast<Real>(rows - 1))) : 1.0;
            }
            std::vector<Real> trialIndex(cols), annualSharpes(cols);
            for (Index j = 0; j < cols; ++j)
            {
                trialIndex[j] = static_cast<Real>(j);
                annualSharpes[j] = sharpes[j] * annual;
            }
            table.columns.push_back({"trial", "column of the table", trialIndex});
            table.columns.push_back({"sharpe_ratio", "annualised Sharpe ratio", annualSharpes});
            table.columns.push_back({"p_value", "probability", pValues});
            table.columns.push_back({"holm", "probability", adjusted_p_values(pValues, PValueAdjustment::holm)});
            table.columns.push_back({"benjamini_hochberg", "probability", adjusted_p_values(pValues, PValueAdjustment::benjamini_hochberg)});
            table.columns.push_back({"benjamini_yekutieli", "probability", adjusted_p_values(pValues, PValueAdjustment::benjamini_yekutieli)});
            auto significant = [&](const std::vector<Real> &adjusted)
            { return static_cast<Real>(std::count_if(adjusted.begin(), adjusted.end(), [&](Real p)
                                                     { return p <= level; })); };
            s.figures.push_back({"false_discovery_rate_discoveries",
                                 statistic(significant(table.columns[4].values), c.confidence,
                                           "Benjamini and Hochberg (1995): valid for independent or positively dependent trials",
                                           "number of trials whose Sharpe ratio is significant " + against + " with the false discovery rate held at " +
                                               number(level),
                                           "count")});
            s.figures.push_back({"benjamini_yekutieli_discoveries",
                                 statistic(significant(table.columns[5].values), c.confidence, "Benjamini and Yekutieli (2001), theorem 1.3: valid under any dependence",
                                           "number of trials significant with the false discovery rate held at " + number(level) + ", whatever their dependence", "count")});
            s.figures.push_back({"holm_discoveries",
                                 statistic(significant(table.columns[3].values), c.confidence, "Holm (1979): familywise error rate",
                                           "number of trials significant with the familywise error rate held at " + number(level), "count")});

            // The run's haircut Sharpe ratio (Harvey and Liu 2015), on the N of
            // the deflated Sharpe ratio: the real p-values of the other
            // columns, and those of the trials on other windows drawn from the
            // paper's model (quant-modeling #767).
            try
            {
                const Real runSharpe = sharpe_ratio(c.excess) * annual;
                HaircutConfig config;
                config.observations = c.excess.size();
                config.periods_per_year = c.ppy;
                config.seed = c.config.performance.bootstrap.seed;
                config.threads = c.config.performance.bootstrap.threads;
                std::vector<Real> others;
                for (Index j = 0; j < cols; ++j)
                {
                    if (j != c.in.chosen_trial)
                    {
                        others.push_back(pValues[j]);
                    }
                }
                const HaircutSharpe h = haircut_sharpe_ratio(runSharpe, config, others, c.in.other_trials, c.control);
                const std::string how = "Harvey and Liu (2015), from the p-values of the " + counted(others.size(), "other trial") +
                                        (c.in.chosen_trial == npos ? " (the run was not identified among them: it counts as one more test)" : "") +
                                        ", " + counted(h.tests, "test") +
                                        (c.in.other_trials > 0 ? " (the p-values of the " + counted(c.in.other_trials, "trial") +
                                                                     " on other windows are not known on these periods: they are drawn from the model of Harvey, "
                                                                     "Liu and Zhu (2016), average correlation " +
                                                                     number(config.correlation) + ", median of " + counted(config.simulations, "simulation") + ")"
                                                               : "");
                for (const auto &[name, adjustment] :
                     {std::pair<const char *, const HaircutAdjustment *>{"haircut_sharpe_ratio_bonferroni", &h.bonferroni},
                      {"haircut_sharpe_ratio_holm", &h.holm},
                      {"haircut_sharpe_ratio_bhy", &h.bhy}})
                {
                    s.figures.push_back({name, statistic(adjustment->sharpe, c.confidence, how + ", adjusted p-value " + number(adjustment->p_value),
                                                         "annualised Sharpe ratio of the run once its p-value is adjusted for the number of tests; haircut " +
                                                             number(adjustment->haircut),
                                                         "annualised Sharpe ratio")});
                }
            }
            catch (const Error &e)
            {
                omit(s, "haircut_sharpe_ratio", e.what());
            }

            // Minimum backtest length for that many trials: the trials without
            // a column count too, the bound depending on N alone.
            {
                const Real runSharpe = sharpe_ratio(c.excess) * annual;
                const Index n = cols + c.in.other_trials;
                if (runSharpe > 0.0)
                {
                    s.figures.push_back({"minimum_backtest_length",
                                         statistic(minimum_backtest_length(n, runSharpe), c.confidence,
                                                   "Bailey, Borwein, Lopez de Prado and Zhu (2014), theorem 2, for " + counted(n, "trial") +
                                                       (c.in.other_trials > 0 ? " (" + counted(cols, "column") + " and " + counted(c.in.other_trials, "trial") +
                                                                                    " on other windows)"
                                                                              : ""),
                                                   "years of data under which the best of that many trials of no skill reaches the run's annualised Sharpe "
                                                   "ratio on average; the run has " +
                                                       number(static_cast<Real>(c.excess.size()) / c.ppy) + " years",
                                                   "years")});
                }
                else
                {
                    omit(s, "minimum_backtest_length", "the run's Sharpe ratio is not positive: there is no length to reach it by chance");
                }
            }

            // Effective number of trials, and the deflated Sharpe ratio on it.
            try
            {
                EffectiveTrialsConfig config;
                config.seed = c.config.performance.bootstrap.seed;
                config.threads = c.config.performance.bootstrap.threads;
                config.max_clusters = c.config.validation.max_clusters;
                const EffectiveTrials e = effective_number_of_trials(trials, config, c.control);
                const std::string how = "optimal number of clusters of Lopez de Prado and Lewis (2019), " + counted(cols, "trial") + ", quality " +
                                        number(e.quality) +
                                        (c.in.other_trials > 0 ? "; without the " + counted(c.in.other_trials, "trial") +
                                                                     " on other windows, which have no returns to cluster"
                                                               : "");
                s.figures.push_back({"effective_trials",
                                     statistic(static_cast<Real>(e.clusters), c.confidence, how, "number of clusters of correlated trials: the trials that count as independent", "count")});
                std::vector<Real> labels(e.labels.begin(), e.labels.end());
                table.columns.push_back({"cluster", "cluster of correlated trials", labels});
                if (e.clusters >= 2 && std::isfinite(e.sharpe_deviation))
                {
                    const Real sr = sharpe_ratio(c.excess);
                    s.figures.push_back(
                        {"effective_deflated_sharpe_ratio",
                         statistic(deflated_sharpe_ratio(sr, skewness(c.excess), kurtosis(c.excess), c.excess.size(), e.clusters, e.sharpe_deviation),
                                   c.confidence,
                                   how + ", dispersion of the Sharpe ratios of the clusters (inverse-variance weights within each)",
                                   "probability that the run's true Sharpe ratio is positive, with the effective number of trials in place of their count",
                                   "probability")});
                }
                else
                {
                    omit(s, "effective_deflated_sharpe_ratio", "the trials form a single cluster: no dispersion of Sharpe ratios between clusters");
                }
            }
            catch (const Error &e)
            {
                omit(s, "effective_trials", e.what());
            }

            // Data snooping and the model confidence set, by bootstrap.
            const BootstrapConfig &bootstrap = c.config.performance.bootstrap;
            if (bootstrap.replications == 0)
            {
                const std::string reason = "the bootstrap was not run (zero replications)";
                omit(s, "data_snooping", reason);
                omit(s, "model_confidence_set", reason);
                s.tables.push_back(std::move(table));
                return;
            }
            std::ostringstream setup;
            setup << bootstrap.replications << " stationary bootstrap replications of mean block length " << bootstrap.mean_block_length;
            try
            {
                const DataSnooping d = data_snooping(trials, {}, level, bootstrap, c.control);
                s.figures.push_back({"reality_check_p_value",
                                     statistic(d.reality_check.p_value, c.confidence, "White (2000), " + setup.str(),
                                               "probability that the best of the trials looks this good " + against + " when none has a positive mean", "probability")});
                const SuperiorPredictiveAbility &spa = d.superior_predictive_ability;
                s.figures.push_back({"spa_p_value",
                                     statistic(spa.p_consistent, c.confidence,
                                               "Hansen (2005), consistent p-value, " + setup.str() + "; liberal " + number(spa.p_lower) + ", upper " +
                                                   number(spa.p_upper),
                                               "the reality check studentized, less sensitive to poor trials", "probability")});
                s.figures.push_back({"stepm_discoveries",
                                     statistic(static_cast<Real>(d.stepm.rejected.size()), c.confidence,
                                               "Romano and Wolf (2005), studentized StepM, " + setup.str() + ", in " + counted(d.stepm.critical_values.size(), "step"),
                                               "number of trials whose mean return " + against + " is positive, with the familywise error rate held at " +
                                                   number(level),
                                               "count")});
                std::vector<Real> rejected(cols, 0.0);
                for (const Index k : d.stepm.rejected)
                {
                    rejected[k] = 1.0;
                }
                table.columns.push_back({"stepm", "1 when StepM declares the trial better than cash", rejected});
            }
            catch (const Error &e)
            {
                omit(s, "data_snooping", e.what());
            }
            try
            {
                std::vector<Real> losses(excess.size());
                for (Index k = 0; k < excess.size(); ++k)
                {
                    losses[k] = -excess[k];
                }
                const ModelConfidenceSet mcs = model_confidence_set(MatrixView(losses.data(), rows, cols), level, ConfidenceSetStatistic::maximum, bootstrap, c.control);
                s.figures.push_back({"model_confidence_set_size",
                                     statistic(static_cast<Real>(mcs.included.size()), c.confidence,
                                               "Hansen, Lunde and Nason (2011), T_max statistic, loss = minus the return, " + setup.str(),
                                               "number of trials in the set that contains the best one with probability " + number(c.confidence), "count")});
                table.columns.push_back({"mcs_p_value", "probability", mcs.p_values});
            }
            catch (const Error &e)
            {
                omit(s, "model_confidence_set", e.what());
            }
            s.tables.push_back(std::move(table));
        }

        ReportSection validation(const Context &c)
        {
            ReportSection s{"validation", {}, {}, {}, {}};
            const MatrixView trials = c.in.trials;
            if (trials.empty() || trials.cols() < 2)
            {
                // Each omission states its own reason (issue #63).
                const std::string why = trials.empty() ? "no table of trials was given: " : "one trial only: ";
                omit(s, "deflated_sharpe_ratio",
                     why + (trials.empty() ? "a deflated Sharpe ratio needs every trial of the research family"
                            : c.in.other_trials > 0
                                ? counted(c.in.other_trials, "trial") +
                                      " on other windows added to the number of trials, but the dispersion of the Sharpe ratios is estimated on "
                                      "the columns of the table, which needs two"
                                : "there is nothing to correct for, and a deflated Sharpe ratio on one trial would not be a correction"));
                omit(s, "walk_forward",
                     why + "a walk-forward chooses a trial on each training window among several, and applies the choice to the next window");
                omit(s, "cpcv", why + "combinatorial purged cross-validation measures the trial chosen in sample out of sample, which needs several to "
                                      "choose from");
                omit(s, "probability_of_backtest_overfitting",
                     why + "the probability of backtest overfitting ranks out of sample the trial best in sample among several");
                return s;
            }
            const Index rows = trials.rows();
            const Index cols = trials.cols();
            const Real annual = std::sqrt(c.ppy);
            // N of eq. 2 of Bailey and Lopez de Prado (2014): the columns and
            // the trials on other windows (issue #739 of quant-modeling).
            // V[{SR_n}] is estimated on the columns only, one sample of
            // `rows` periods.
            const Index others = c.in.other_trials;
            const Index n = cols + others;
            const std::string family =
                others == 0 ? counted(cols, "trial") + " of " + counted(rows, "period")
                            : counted(n, "trial") + " (" + counted(cols, "column") + " of " + counted(rows, "period") + " and " +
                                  std::to_string(others) + " on other windows, counted in N but not in the dispersion of the Sharpe ratios)";

            // The run's own Sharpe ratio, deflated by the number of trials and
            // the dispersion of their Sharpe ratios (Bailey and Lopez de
            // Prado 2014).
            std::vector<Real> sharpes(cols);
            for (Index j = 0; j < cols; ++j)
            {
                std::vector<Real> column(rows);
                for (Index t = 0; t < rows; ++t)
                {
                    column[t] = trials(t, j);
                }
                sharpes[j] = sharpe_ratio(column);
            }
            const Real deviation = standard_deviation(sharpes);
            const Real sr = sharpe_ratio(c.excess);
            const Real threshold = expected_maximum_sharpe(n, deviation);
            s.figures.push_back({"trials", exact(static_cast<Real>(n), c.confidence,
                                                 others == 0 ? "number of trials of the research family (columns of the table)"
                                                             : "number of trials of the research family: " + counted(cols, "column") + " of the table and " +
                                                                   counted(others, "trial") + " on other windows",
                                                 "count")});
            s.figures.push_back({"expected_maximum_sharpe",
                                 statistic(threshold * annual, c.confidence, "Bailey and Lopez de Prado (2014), from the " + family,
                                           "annualised Sharpe ratio the best of that many trials of no skill reaches on average", "annualised Sharpe ratio")});
            s.figures.push_back({"deflated_sharpe_ratio",
                                 statistic(deflated_sharpe_ratio(sr, skewness(c.excess), kurtosis(c.excess), c.excess.size(), n, deviation), c.confidence,
                                           "Bailey and Lopez de Prado (2014): the probabilistic Sharpe ratio of the run at the expected maximum of the " + family,
                                           "probability that the run's true Sharpe ratio is positive, given the trials made", "probability")});
            try
            {
                const DeflatedSharpe best = deflated_sharpe_of_best(trials, others);
                s.figures.push_back({"best_trial_deflated_sharpe_ratio",
                                     statistic(best.deflated_sharpe_ratio, c.confidence, "Bailey and Lopez de Prado (2014), on the best column of the " + family,
                                               "probability that the true Sharpe ratio of the best trial is positive", "probability")});
            }
            catch (const Error &e)
            {
                omit(s, "best_trial_deflated_sharpe_ratio", e.what());
            }

            const ValidationSettings &v = c.config.validation;
            try
            {
                WalkForwardConfig config;
                config.train = v.train == 0 ? static_cast<Index>(std::lround(c.ppy)) : v.train;
                config.test = v.test == 0 ? std::max<Index>(1, static_cast<Index>(std::lround(c.ppy / 4.0))) : v.test;
                config.periods_per_year = c.ppy;
                const WalkForwardResult wf = walk_forward(trials, config);
                const Estimate oos = sharpe_estimate(wf.returns, c.ppy, c.confidence);
                Estimate figure = oos;
                figure.convention = "annualised Sharpe ratio of the walk-forward returns: the trial chosen on each " + counted(config.train, "period") +
                                    ", applied to the next " + std::to_string(config.test);
                s.figures.push_back({"walk_forward_sharpe_ratio", figure});
                Table folds{"walk_forward_folds", "row of the table where each test starts, trial chosen, annualised Sharpe ratio in and out of sample", {}};
                folds.columns = {{"test_begin", "row", {}}, {"chosen", "trial", {}}, {"in_sample_sharpe", "annualised Sharpe ratio", {}}, {"out_of_sample_sharpe", "annualised Sharpe ratio", {}}};
                for (const WalkForwardFold &fold : wf.folds)
                {
                    folds.columns[0].values.push_back(static_cast<Real>(fold.test_begin));
                    folds.columns[1].values.push_back(static_cast<Real>(fold.chosen));
                    folds.columns[2].values.push_back(fold.in_sample_sharpe);
                    folds.columns[3].values.push_back(fold.out_of_sample_sharpe);
                }
                s.tables.push_back(std::move(folds));
            }
            catch (const Error &e)
            {
                omit(s, "walk_forward", e.what());
            }
            try
            {
                CpcvConfig config;
                config.groups = v.groups;
                config.test_groups = v.test_groups;
                config.purge = v.purge;
                config.embargo = v.embargo;
                config.periods_per_year = c.ppy;
                const CpcvResult cv = combinatorial_purged_cv(trials, config);
                std::vector<Real> sorted = cv.path_sharpes;
                std::sort(sorted.begin(), sorted.end());
                const std::string setup = counted(cv.paths, "path") + " of " + counted(v.groups, "group") + ", " + std::to_string(v.test_groups) +
                                          " held out, purge " + std::to_string(v.purge) + " and embargo " + counted(v.embargo, "period");
                s.figures.push_back({"cpcv_median_path_sharpe",
                                     {quantileSorted(sorted, 0.5), 0.0, quantileSorted(sorted, 0.5 - 0.5 * c.confidence),
                                      quantileSorted(sorted, 0.5 + 0.5 * c.confidence), c.confidence,
                                      "spread of the out-of-sample paths of combinatorial purged cross-validation (Lopez de Prado 2018), " + setup +
                                          ": the paths share their data, so the bounds are quantiles, not a confidence interval",
                                      "median annualised Sharpe ratio of the rebuilt out-of-sample paths", "annualised Sharpe ratio"}});
                Series scatter;
                scatter.name = "in_sample_vs_out_of_sample";
                scatter.x_unit = "annualised Sharpe ratio in sample";
                scatter.unit = "annualised Sharpe ratio out of sample";
                scatter.convention = "for each split of the cross-validation, the Sharpe ratio of the trial chosen, on its training and on its test rows";
                scatter.x = cv.in_sample_sharpes;
                scatter.y = cv.out_of_sample_sharpes;
                s.charts.push_back(std::move(scatter));
            }
            catch (const Error &e)
            {
                omit(s, "cpcv", e.what());
            }
            try
            {
                const BacktestOverfitting pbo = probability_of_backtest_overfitting(trials, v.blocks);
                s.figures.push_back({"probability_of_backtest_overfitting",
                                     statistic(pbo.probability, c.confidence,
                                               "Bailey, Borwein, Lopez de Prado and Zhu (2017), " + counted(pbo.splits, "split") + " of " +
                                                   counted(v.blocks, "block") + ": a frequency over splits that share their data; " + kBacktestOverfittingWarning,
                                               "share of the splits where the trial best in sample ranks below the median out of sample", "probability")});
                s.charts.push_back(histogram("pbo_logits", pbo.logits, 20, "logit of the out-of-sample rank",
                                             "distribution over the splits of ln(w / (1 - w)), w the out-of-sample rank of the in-sample champion"));
            }
            catch (const Error &e)
            {
                omit(s, "probability_of_backtest_overfitting", e.what());
            }
            multipleTesting(s, c);
            return s;
        }

        void check(std::span<const Real> series, Index days, const char *name)
        {
            if (!series.empty() && series.size() != days)
            {
                throw Error(std::string("strategy report: ") + name + " must have one value per date of the run");
            }
        }

    } // namespace

    const Estimate *ReportSection::figure(const std::string &figure_name) const noexcept
    {
        for (const NamedEstimate &f : figures)
        {
            if (f.name == figure_name)
            {
                return &f.estimate;
            }
        }
        return nullptr;
    }

    const Series *ReportSection::chart(const std::string &chart_name) const noexcept
    {
        for (const Series &c : charts)
        {
            if (c.name == chart_name)
            {
                return &c;
            }
        }
        return nullptr;
    }

    const Table *ReportSection::table(const std::string &table_name) const noexcept
    {
        for (const Table &t : tables)
        {
            if (t.name == table_name)
            {
                return &t;
            }
        }
        return nullptr;
    }

    const ReportSection *StrategyReport::section(const std::string &name) const noexcept
    {
        for (const ReportSection &s : sections)
        {
            if (s.name == name)
            {
                return &s;
            }
        }
        return nullptr;
    }

    std::vector<NamedWindow> reference_crises()
    {
        using std::chrono::day;
        using std::chrono::month;
        using std::chrono::year;
        const auto d = [](int y, unsigned m, unsigned dd)
        { return static_cast<Date>(std::chrono::sys_days{year{y} / month{m} / day{dd}}.time_since_epoch().count()); };
        return {
            {"global_financial_crisis", d(2007, 10, 9), d(2009, 3, 9)},
            {"us_downgrade_2011", d(2011, 4, 29), d(2011, 10, 3)},
            {"covid_crash", d(2020, 2, 19), d(2020, 3, 23)},
            {"inflation_2022", d(2022, 1, 3), d(2022, 10, 12)},
        };
    }

    std::vector<Index> sample_indices(std::span<const Real> y, Real periods_per_year, Real points_per_year)
    {
        const Index n = y.size();
        if (n == 0)
        {
            return {};
        }
        if (!(points_per_year > 0.0) || !(periods_per_year > 0.0))
        {
            throw Error("chart sampling: the points per year and the periods per year must be positive");
        }
        const Index bucket = std::max<Index>(1, static_cast<Index>(std::ceil(periods_per_year / points_per_year)));
        std::vector<Index> keep;
        keep.push_back(0);
        for (Index t = bucket - 1; t < n; t += bucket)
        {
            keep.push_back(t);
        }
        keep.push_back(n - 1);
        Index low = npos, high = npos;
        for (Index t = 0; t < n; ++t)
        {
            if (std::isnan(y[t]))
            {
                continue;
            }
            if (low == npos || y[t] < y[low])
            {
                low = t;
            }
            if (high == npos || y[t] > y[high])
            {
                high = t;
            }
        }
        if (low != npos)
        {
            // The first period within kChartExtremeTolerance of each extreme,
            // not the exact argmin / argmax: a series that sits on one level
            // (the gross exposure of a fully invested book, 1 to the last
            // bits) has its extreme chosen by rounding, which two builds of
            // the same code do not share (#84).
            const auto first_near = [&](Real extreme)
            {
                const Real band = kChartExtremeTolerance * std::max<Real>(1.0, std::abs(extreme));
                for (Index t = 0; t < n; ++t)
                {
                    if (!std::isnan(y[t]) && std::abs(y[t] - extreme) <= band)
                    {
                        return t;
                    }
                }
                return npos;
            };
            keep.push_back(first_near(y[low]));
            keep.push_back(first_near(y[high]));
        }
        std::sort(keep.begin(), keep.end());
        keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
        return keep;
    }

    std::vector<DrawdownEpisode> drawdown_episodes(std::span<const Real> values)
    {
        std::vector<DrawdownEpisode> out;
        if (values.empty())
        {
            return out;
        }
        Index peak = 0;
        bool under = false;
        DrawdownEpisode current;
        for (Index t = 1; t < values.size(); ++t)
        {
            if (values[t] >= values[peak])
            {
                if (under)
                {
                    current.recovery = t;
                    out.push_back(current);
                    under = false;
                }
                peak = t;
                continue;
            }
            if (!under)
            {
                under = true;
                current = {peak, t, npos, values[t] / values[peak] - 1.0};
            }
            else if (values[t] < values[current.trough])
            {
                current.trough = t;
                current.depth = values[t] / values[peak] - 1.0;
            }
        }
        if (under)
        {
            out.push_back(current);
        }
        std::stable_sort(out.begin(), out.end(), [](const DrawdownEpisode &a, const DrawdownEpisode &b)
                         { return a.depth < b.depth; });
        return out;
    }

    ExpectedDrawdown expected_max_drawdown(Real drift, Real volatility, Index periods, Real observed, Index paths, std::uint64_t seed, Index threads,
                                           const RunControl &control)
    {
        if (paths < 2 || periods == 0 || !(volatility >= 0.0))
        {
            throw Error("expected maximum drawdown: needs two paths, one period and a volatility that is not negative");
        }
        std::vector<Real> deepest(paths);
        parallel_for(paths, threads, control,
                     [&](Index p)
                     {
                         Random random(seed, p);
                         Real x = 0.0;
                         Real high = 0.0;
                         Real worst = 0.0;
                         for (Index t = 0; t < periods; ++t)
                         {
                             x += drift + volatility * random.normal();
                             high = std::max(high, x);
                             worst = std::max(worst, high - x);
                         }
                         deepest[p] = worst;
                     });
        ExpectedDrawdown out;
        Real exceed = 0.0;
        for (const Real d : deepest)
        {
            exceed += d >= observed ? 1.0 : 0.0;
        }
        out.mean = mean(deepest);
        out.standard_error = standard_deviation(deepest) / std::sqrt(static_cast<Real>(paths));
        out.exceedance = exceed / static_cast<Real>(paths);
        return out;
    }

    std::vector<Real> autocorrelations(std::span<const Real> x, Index lags)
    {
        const Index n = x.size();
        if (lags >= n)
        {
            throw Error("autocorrelations: fewer observations than lags");
        }
        const Real m = mean(x);
        Real variance = 0.0;
        for (const Real v : x)
        {
            variance += (v - m) * (v - m);
        }
        std::vector<Real> out(lags, kNaN);
        if (!(variance > 0.0))
        {
            return out;
        }
        for (Index k = 1; k <= lags; ++k)
        {
            Real sum = 0.0;
            for (Index t = k; t < n; ++t)
            {
                sum += (x[t] - m) * (x[t - k] - m);
            }
            out[k - 1] = sum / variance;
        }
        return out;
    }

    Real ljung_box_p_value(std::span<const Real> autocorrelations, Index observations)
    {
        const Real n = static_cast<Real>(observations);
        Real q = 0.0;
        for (Index k = 0; k < autocorrelations.size(); ++k)
        {
            const Real rho = autocorrelations[k];
            q += rho * rho / (n - static_cast<Real>(k + 1));
        }
        q *= n * (n + 2.0);
        return std::isnan(q) ? kNaN : chi_square_survival(q, static_cast<Real>(autocorrelations.size()));
    }

    Real sharpe_time_aggregation(std::span<const Real> autocorrelations, Real q)
    {
        Real sum = 0.0;
        for (Index k = 1; k <= autocorrelations.size() && static_cast<Real>(k) < q; ++k)
        {
            sum += (q - static_cast<Real>(k)) * autocorrelations[k - 1];
        }
        const Real inside = q + 2.0 * sum;
        return inside > 0.0 ? q / std::sqrt(inside) : kNaN;
    }

    Real mppm(std::span<const Real> returns, std::span<const Real> cash_rate, Real risk_aversion, Real periods_per_year)
    {
        if (returns.size() != cash_rate.size() || returns.empty())
        {
            throw Error("MPPM: one rate per return");
        }
        if (risk_aversion == 1.0)
        {
            throw Error("MPPM: a risk aversion of 1 is the limit of the log; give another");
        }
        Real sum = 0.0;
        for (Index t = 0; t < returns.size(); ++t)
        {
            const Real ratio = (1.0 + returns[t]) / (1.0 + cash_rate[t]);
            if (!(ratio > 0.0))
            {
                return kNaN;
            }
            sum += std::pow(ratio, 1.0 - risk_aversion);
        }
        const Real dt = 1.0 / periods_per_year;
        return std::log(sum / static_cast<Real>(returns.size())) / ((1.0 - risk_aversion) * dt);
    }

    StrategyReport strategy_report(const ReportInputs &in, const ReportConfig &config, const RunControl &control)
    {
        const Index days = in.dates.size();
        if (days < 5 || in.value.size() != days)
        {
            throw Error("strategy report: needs the value of the run at five closes at least, one per date");
        }
        for (Index t = 0; t < days; ++t)
        {
            if (!(in.value[t] > 0.0))
            {
                throw Error("strategy report: the value of the run must stay positive, it is " + number(in.value[t]) + " on " + format_date(in.dates[t]));
            }
            if (t > 0 && in.dates[t] <= in.dates[t - 1])
            {
                throw Error("strategy report: the dates must be increasing");
            }
        }
        check(in.gross_value, days, "the gross run");
        check(in.equal_weight_value, days, "the equal-weight run");
        check(in.buy_and_hold_value, days, "the buy-and-hold run");
        check(in.cash_rate, days, "the cash rate");
        check(in.benchmark, days, "the benchmark");
        check(in.costs, days, "the costs");
        check(in.turnover, days, "the turnover");
        // The curves of B16 are drawn with their intervals as the report's
        // band: they must be at its level.
        const auto curve = [&](const std::vector<CostPoint> &points, const char *what)
        {
            if (points.empty())
            {
                throw Error(std::string("strategy report: ") + what + " has no point");
            }
            for (const CostPoint &p : points)
            {
                if (p.sharpe.confidence != config.performance.confidence || p.excess_return.confidence != config.performance.confidence)
                {
                    throw Error(std::string("strategy report: ") + what + " was computed at a confidence of " + number(p.sharpe.confidence) +
                                ", the report is at " + number(config.performance.confidence) + ": run it again at the report's level");
                }
            }
        };
        if (in.capacity != nullptr)
        {
            curve(in.capacity->points, "the capacity curve");
        }
        if (in.cost_sensitivity != nullptr)
        {
            curve(in.cost_sensitivity->points, "the cost sensitivity");
        }
        if (in.factor_risk != nullptr)
        {
            const FactorRiskPath &risk = *in.factor_risk;
            const Index rows = risk.dates.size();
            const Index factors = risk.factor_names.size();
            if (rows == 0 || factors < 1 + risk.industries || risk.volatility.size() != rows || risk.specific_contribution.size() != rows || (!in.exposure.empty() && risk.weights.size() != rows * in.exposure.cols()) ||
                risk.exposures.size() != rows * factors || risk.factor_contributions.size() != rows * factors)
            {
                throw Error("strategy report: the ex-ante risk must have one row per date, one name per factor and the weights of every asset of the run");
            }
            for (Index t = 0; t < rows; ++t)
            {
                if ((t > 0 && risk.dates[t] <= risk.dates[t - 1]) || !std::binary_search(in.dates.begin(), in.dates.end(), risk.dates[t]))
                {
                    throw Error("strategy report: the ex-ante risk was not computed on this run, " + format_date(risk.dates[t]) + " is not one of its dates in order");
                }
            }
            for (Index k = 0; k < factors; ++k)
            {
                const std::string &name = risk.factor_names[k];
                if ((k == 0) != (name == "market") || name == "specific" || std::count(risk.factor_names.begin(), risk.factor_names.end(), name) > 1)
                {
                    throw Error("strategy report: the factors of the ex-ante risk need different names, the first 'market' and none 'specific': '" + name + "'");
                }
            }
            for (Index t = 0; t < rows; ++t)
            {
                const Index day = static_cast<Index>(std::lower_bound(in.dates.begin(), in.dates.end(), risk.dates[t]) - in.dates.begin());
                for (Index a = 0; a < in.exposure.cols(); ++a)
                {
                    if (!(std::abs(in.exposure(day, a) / in.value[day] - risk.weights[t * in.exposure.cols() + a]) <= 1e-9))
                    {
                        throw Error("strategy report: the ex-ante risk was computed on another book, its weights differ on " + format_date(risk.dates[t]));
                    }
                }
                if (is_missing(risk.volatility[t]))
                {
                    continue;
                }
                Real sum = risk.specific_contribution[t];
                bool finite = risk.volatility[t] >= 0.0 && std::isfinite(risk.volatility[t]);
                for (Index k = 0; k < factors; ++k)
                {
                    sum += risk.factor_contributions[t * factors + k];
                    finite = finite && std::isfinite(risk.exposures[t * factors + k]);
                }
                if (!finite || !(std::abs(sum - risk.volatility[t]) <= 1e-9 * risk.volatility[t]))
                {
                    throw Error("strategy report: the contributions of the ex-ante risk do not sum to its volatility on " + format_date(risk.dates[t]));
                }
            }
            if (!std::isfinite(risk.bias.value))
            {
                throw Error("strategy report: the bias statistic of the ex-ante risk is not a number");
            }
            if (risk.bias.confidence != config.performance.confidence)
            {
                throw Error("strategy report: the ex-ante risk was computed at a confidence of " + number(risk.bias.confidence) + ", the report is at " +
                            number(config.performance.confidence) + ": run it again at the report's level");
            }
        }
        if (!in.exposure.empty() && in.exposure.rows() != days)
        {
            throw Error("strategy report: the exposure must have one row per date of the run");
        }
        if (!in.factors.empty())
        {
            if (in.factors.rows() != days)
            {
                throw Error("strategy report: the factors must have one row per date of the run");
            }
            if (in.market_factor != npos && in.market_factor >= in.factors.cols())
            {
                throw Error("strategy report: the market factor is not a column of the factors");
            }
        }
        if (!(config.performance.confidence > 0.0 && config.performance.confidence < 1.0) || !(config.performance.periods_per_year > 0.0))
        {
            throw Error("strategy report: the confidence level must be strictly between 0 and 1 and the periods per year positive");
        }

        Context c(in, config, control);
        c.confidence = config.performance.confidence;
        c.z = normal_quantile(0.5 + 0.5 * c.confidence);
        c.ppy = config.performance.periods_per_year;
        c.days = days;
        c.returns = simple_returns(in.value);
        c.cash = in.cash_rate.empty() ? std::vector<Real>(days - 1, 0.0) : slice(in.cash_rate, 1);
        c.excess = excess_returns(c.returns, c.cash);
        if (!in.benchmark.empty())
        {
            c.benchmark = slice(in.benchmark, 1);
            c.benchmarkExcess = excess_returns(c.benchmark, c.cash);
        }
        c.periodDates.assign(in.dates.begin() + 1, in.dates.end());

        const Index threads = config.performance.bootstrap.threads;
        StrategyReport report;
        report.sections.push_back(identity(c));
        const Resampled boot = resample(c);
        control.report(0.4);
        report.sections.push_back(headline(c, boot));
        control.report(0.6);
        report.sections.push_back(wealth(c));
        report.sections.push_back(drawdownSection(c, threads));
        control.report(0.8);
        report.sections.push_back(rolling(c));
        report.sections.push_back(calendar(c));
        report.sections.push_back(distribution(c, boot));
        report.sections.push_back(smoothing(c));
        report.sections.push_back(manipulationProof(c, boot));
        report.sections.push_back(exposure(c));
        report.sections.push_back(attribution(c));
        report.sections.push_back(costs(c));
        report.sections.push_back(crises(c));
        report.sections.push_back(validation(c));
        for (const ReportSection &section : report.sections)
        {
            for (const OmittedMetric &o : section.omitted)
            {
                report.omitted.push_back({section.name + "." + o.name, o.reason});
            }
        }
        control.report(1.0);
        return report;
    }

} // namespace quantBacktest
