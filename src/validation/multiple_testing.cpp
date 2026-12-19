#include "quantBacktest/validation/multiple_testing.hpp"

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/core/random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr Real kInfinity = std::numeric_limits<Real>::infinity();
        constexpr Real kEulerMascheroni = 0.5772156649015329;

        void requireTable(MatrixView table, Index minimumRows, const char *what)
        {
            if (table.empty() || table.cols() == 0)
            {
                throw Error(std::string(what) + " needs at least one column");
            }
            if (table.rows() < minimumRows)
            {
                throw Error(std::string(what) + " needs at least " + std::to_string(minimumRows) + " periods");
            }
            for (Index k = 0; k < table.rows() * table.cols(); ++k)
            {
                if (!std::isfinite(table.data()[k]))
                {
                    throw Error(std::string(what) + ": the table holds a missing or infinite value");
                }
            }
        }

        void requireBootstrap(const BootstrapConfig &bootstrap)
        {
            if (bootstrap.replications < 10)
            {
                throw Error("the bootstrap needs at least 10 replications");
            }
            if (!(bootstrap.mean_block_length >= 1.0))
            {
                throw Error("the mean block length must be at least 1");
            }
        }

        void requireLevel(Real level)
        {
            if (!(level > 0.0 && level < 1.0))
            {
                throw Error("the level of a test must be strictly between 0 and 1");
            }
        }

        // Column means of the table on every resample: replications x columns,
        // row-major; with `squares`, the means of the squares follow, in
        // columns m ... 2m - 1. The same index draws serve every column.
        std::vector<Real> resampledMeans(MatrixView table, const BootstrapConfig &bootstrap, const RunControl &control, bool squares = false)
        {
            const Index n = table.rows();
            const Index m = table.cols();
            return stationary_bootstrap(
                n, squares ? 2 * m : m,
                [&](std::span<const Index> indices, std::span<Real> out)
                {
                    std::fill(out.begin(), out.end(), 0.0);
                    for (const Index t : indices)
                    {
                        const Real *row = table.data() + t * m;
                        for (Index k = 0; k < m; ++k)
                        {
                            out[k] += row[k];
                        }
                        if (squares)
                        {
                            for (Index k = 0; k < m; ++k)
                            {
                                out[m + k] += row[k] * row[k];
                            }
                        }
                    }
                    for (Real &x : out)
                    {
                        x /= static_cast<Real>(n);
                    }
                },
                bootstrap, control);
        }

        std::vector<Real> columnMeans(MatrixView table)
        {
            std::vector<Real> means(table.cols(), 0.0);
            for (Index t = 0; t < table.rows(); ++t)
            {
                for (Index k = 0; k < table.cols(); ++k)
                {
                    means[k] += table(t, k);
                }
            }
            for (Real &x : means)
            {
                x /= static_cast<Real>(table.rows());
            }
            return means;
        }

        // Hansen (2005, p. 8): the variance of sqrt(n) times the mean under
        // the stationary bootstrap, in closed form. Lags whose weight is below
        // 1e-14 are skipped.
        Real hansenVariance(std::span<const Real> x, Real meanBlockLength)
        {
            const Index n = x.size();
            const Real q = 1.0 / meanBlockLength;
            Real mean = 0.0;
            for (const Real v : x)
            {
                mean += v;
            }
            mean /= static_cast<Real>(n);
            auto autocovariance = [&](Index lag)
            {
                Real s = 0.0;
                for (Index t = 0; t + lag < n; ++t)
                {
                    s += (x[t] - mean) * (x[t + lag] - mean);
                }
                return s / static_cast<Real>(n);
            };
            Real total = autocovariance(0);
            if (q >= 1.0)
            {
                return total;
            }
            const Real logDecay = std::log1p(-q);
            for (Index i = 1; i < n; ++i)
            {
                const Real near = static_cast<Real>(n - i) / static_cast<Real>(n) * std::exp(static_cast<Real>(i) * logDecay);
                const Real far = static_cast<Real>(i) / static_cast<Real>(n) * std::exp(static_cast<Real>(n - i) * logDecay);
                const Real kappa = near + far;
                if (kappa < 1e-14)
                {
                    continue;
                }
                total += 2.0 * kappa * autocovariance(i);
            }
            return total;
        }

        // inf{x : share of values <= x is at least p}, on sorted values.
        Real upperQuantile(std::vector<Real> values, Real p)
        {
            std::sort(values.begin(), values.end());
            const Real position = std::ceil(p * static_cast<Real>(values.size()) - 1e-12);
            const Index k = static_cast<Index>(std::clamp<Real>(position, 1.0, static_cast<Real>(values.size()))) - 1;
            return values[k];
        }

        std::vector<Index> ascendingOrder(std::span<const Real> p)
        {
            std::vector<Index> order(p.size());
            std::iota(order.begin(), order.end(), Index{0});
            std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                             { return p[a] < p[b]; });
            return order;
        }

        Real harmonic(Index m)
        {
            Real c = 0.0;
            for (Index i = 1; i <= m; ++i)
            {
                c += 1.0 / static_cast<Real>(i);
            }
            return c;
        }

        // Harvey and Liu (2015), appendix: p^BHY_(M) = p_(M), then
        // p^BHY_(i) = min(p^BHY_(i+1), M c(M) / i p_(i)). Returns the adjusted
        // p-value of entry `of`.
        Real harveyLiuBhy(std::span<const Real> p, Index of)
        {
            const Index m = p.size();
            const std::vector<Index> order = ascendingOrder(p);
            const Real c = harmonic(m);
            Real running = p[order[m - 1]];
            Real found = running;
            for (Index r = m; r-- > 0;)
            {
                if (r < m - 1)
                {
                    running = std::min(running, static_cast<Real>(m) * c / static_cast<Real>(r + 1) * p[order[r]]);
                }
                if (order[r] == of)
                {
                    found = running;
                }
            }
            return std::min(found, 1.0);
        }

        Real holmOf(std::span<const Real> p, Index of)
        {
            const Index m = p.size();
            const std::vector<Index> order = ascendingOrder(p);
            Real running = 0.0;
            for (Index r = 0; r < m; ++r)
            {
                running = std::max(running, static_cast<Real>(m - r) * p[order[r]]);
                if (order[r] == of)
                {
                    return std::min(running, 1.0);
                }
            }
            return 1.0;
        }

        Real twoSided(Real t, Real degrees)
        {
            return std::min(1.0, 2.0 * student_t_survival(std::abs(t), degrees));
        }

        // Harvey, Liu and Zhu (2016), table 5 panel A, as exhibit 7 of
        // Harvey and Liu (2015): share of tests without effect and mean of the
        // others (monthly, in percent), by average correlation.
        struct Population
        {
            Real p0 = 0.0;
            Real lambda = 0.0;
        };

        Population populationAt(Real correlation)
        {
            constexpr std::array<Real, 5> rho{0.0, 0.2, 0.4, 0.6, 0.8};
            constexpr std::array<Real, 5> p0{0.396, 0.444, 0.485, 0.601, 0.840};
            constexpr std::array<Real, 5> lambda{0.550, 0.555, 0.554, 0.555, 0.560};
            Index k = 0;
            while (k + 2 < rho.size() && correlation > rho[k + 1])
            {
                ++k;
            }
            // Linear between the two rows around it; beyond 0.8, along the
            // last segment, as the paper prescribes.
            const Real w = (correlation - rho[k]) / (rho[k + 1] - rho[k]);
            return {p0[k] + w * (p0[k + 1] - p0[k]), lambda[k] + w * (lambda[k + 1] - lambda[k])};
        }

        HaircutAdjustment backToSharpe(Real p, Real corrected, Index observations, Real periodsPerYear)
        {
            HaircutAdjustment out;
            out.p_value = std::min(p, 1.0);
            const Real years = static_cast<Real>(observations) / periodsPerYear;
            out.sharpe = out.p_value >= 1.0 ? 0.0 : student_t_quantile(1.0 - 0.5 * out.p_value, static_cast<Real>(observations - 1)) / std::sqrt(years);
            out.haircut = corrected > 0.0 ? (corrected - out.sharpe) / corrected : kNaN;
            return out;
        }

        HaircutSharpe haircutBase(Real annualSharpe, const HaircutConfig &config)
        {
            if (!std::isfinite(annualSharpe))
            {
                throw Error("the haircut needs a finite Sharpe ratio");
            }
            if (config.observations < 2)
            {
                throw Error("the haircut needs at least 2 observations");
            }
            if (!(config.periods_per_year > 0.0))
            {
                throw Error("the number of periods per year must be positive");
            }
            if (!(config.autocorrelation > -1.0 && config.autocorrelation < 1.0))
            {
                throw Error("the autocorrelation must be strictly between -1 and 1");
            }
            HaircutSharpe out;
            out.sharpe = annualSharpe;
            // Lo (2002): SR_annual = SR_period eta(q), eta(q) = q / sqrt(q + 2
            // sum_{k<q} (q - k) rho^k) for AR(1) returns.
            const Index q = std::max<Index>(1, static_cast<Index>(std::lround(config.periods_per_year)));
            Real sum = 0.0;
            Real power = 1.0;
            for (Index k = 1; k < q; ++k)
            {
                power *= config.autocorrelation;
                sum += static_cast<Real>(q - k) * power;
            }
            const Real eta = static_cast<Real>(q) / std::sqrt(static_cast<Real>(q) + 2.0 * sum);
            out.corrected_sharpe = annualSharpe / std::sqrt(config.periods_per_year) * eta;
            out.t_statistic = out.corrected_sharpe * std::sqrt(static_cast<Real>(config.observations) / config.periods_per_year);
            out.p_value = twoSided(out.t_statistic, static_cast<Real>(config.observations - 1));
            return out;
        }

        void finishHaircut(HaircutSharpe &out, const HaircutConfig &config, Real holm, Real bhy)
        {
            const Real bonferroni = std::min(1.0, static_cast<Real>(out.tests) * out.p_value);
            out.bonferroni = backToSharpe(bonferroni, out.corrected_sharpe, config.observations, config.periods_per_year);
            out.holm = backToSharpe(holm, out.corrected_sharpe, config.observations, config.periods_per_year);
            out.bhy = backToSharpe(bhy, out.corrected_sharpe, config.observations, config.periods_per_year);
            out.average = backToSharpe((out.bonferroni.p_value + out.holm.p_value + out.bhy.p_value) / 3.0, out.corrected_sharpe, config.observations,
                                       config.periods_per_year);
        }

    } // namespace

    // ---- Data snooping ----

    DataSnooping data_snooping(MatrixView trials, std::span<const Real> benchmark, Real level, const BootstrapConfig &bootstrap, const RunControl &control)
    {
        requireTable(trials, 10, "the data-snooping tests");
        requireBootstrap(bootstrap);
        requireLevel(level);
        const Index n = trials.rows();
        const Index m = trials.cols();
        if (!benchmark.empty() && benchmark.size() != n)
        {
            throw Error("the benchmark must have one return per row of the table of trials");
        }
        for (const Real b : benchmark)
        {
            if (!std::isfinite(b))
            {
                throw Error("the benchmark holds a missing or infinite value");
            }
        }
        // d_{k,t}: the relative performance, positive is better.
        std::vector<Real> relative(n * m);
        for (Index t = 0; t < n; ++t)
        {
            const Real b = benchmark.empty() ? 0.0 : benchmark[t];
            for (Index k = 0; k < m; ++k)
            {
                relative[t * m + k] = trials(t, k) - b;
            }
        }
        const MatrixView d(relative.data(), n, m);
        const std::vector<Real> mean = columnMeans(d);
        // Means in columns 0 ... m - 1 of each row, means of squares after.
        const std::vector<Real> moments = resampledMeans(d, bootstrap, control, true);
        const Index replications = bootstrap.replications;
        const Index width = 2 * m;
        const Real root = std::sqrt(static_cast<Real>(n));
        auto boot = [&](Index b, Index k)
        { return moments[b * width + k]; };

        DataSnooping out;
        out.trials = m;
        out.observations = n;

        // White's reality check.
        {
            RealityCheck &rc = out.reality_check;
            rc.best = static_cast<Index>(std::max_element(mean.begin(), mean.end()) - mean.begin());
            rc.statistic = root * mean[rc.best];
            Index above = 0;
            for (Index b = 0; b < replications; ++b)
            {
                Real top = -kInfinity;
                for (Index k = 0; k < m; ++k)
                {
                    top = std::max(top, root * (boot(b, k) - mean[k]));
                }
                above += top >= rc.statistic ? 1 : 0;
            }
            rc.p_value = static_cast<Real>(above) / static_cast<Real>(replications);
        }

        // Standard errors of the means, Hansen's closed form.
        std::vector<Real> se(m, 0.0);
        // omega_k / sigma_k: long-run over plain standard deviation.
        std::vector<Real> longRunRatio(m, 0.0);
        {
            std::vector<Real> column(n);
            for (Index k = 0; k < m; ++k)
            {
                for (Index t = 0; t < n; ++t)
                {
                    column[t] = d(t, k);
                }
                const Real omega2 = hansenVariance(column, bootstrap.mean_block_length);
                se[k] = omega2 > 1e-30 ? std::sqrt(omega2 / static_cast<Real>(n)) : 0.0;
                Real gamma0 = 0.0;
                for (const Real v : column)
                {
                    gamma0 += (v - mean[k]) * (v - mean[k]);
                }
                gamma0 /= static_cast<Real>(n);
                longRunRatio[k] = gamma0 > 1e-30 && omega2 > 0.0 ? std::sqrt(omega2 / gamma0) : 0.0;
            }
        }
        std::vector<Index> tested;
        for (Index k = 0; k < m; ++k)
        {
            if (se[k] > 0.0)
            {
                tested.push_back(k);
            }
        }
        if (tested.empty())
        {
            throw Error("every trial is identical to the benchmark: there is nothing to test");
        }

        // Hansen's SPA.
        {
            SuperiorPredictiveAbility &spa = out.superior_predictive_ability;
            spa.standard_errors = se;
            Real t = 0.0;
            for (const Index k : tested)
            {
                t = std::max(t, mean[k] / se[k]);
            }
            spa.statistic = t;
            const Real threshold = n >= 3 ? std::sqrt(2.0 * std::log(std::log(static_cast<Real>(n)))) : 0.0;
            std::array<std::vector<Real>, 3> nullMean;
            for (auto &v : nullMean)
            {
                v.assign(m, 0.0);
            }
            for (const Index k : tested)
            {
                nullMean[0][k] = std::min(mean[k], 0.0);
                nullMean[1][k] = mean[k] / se[k] <= -threshold ? mean[k] : 0.0;
            }
            std::array<Index, 3> above{0, 0, 0};
            for (Index b = 0; b < replications; ++b)
            {
                for (Index v = 0; v < 3; ++v)
                {
                    Real top = 0.0;
                    for (const Index k : tested)
                    {
                        top = std::max(top, (boot(b, k) - mean[k] + nullMean[v][k]) / se[k]);
                    }
                    above[v] += top >= t ? 1 : 0;
                }
            }
            spa.p_lower = static_cast<Real>(above[0]) / static_cast<Real>(replications);
            spa.p_consistent = static_cast<Real>(above[1]) / static_cast<Real>(replications);
            spa.p_upper = static_cast<Real>(above[2]) / static_cast<Real>(replications);
        }

        // Romano and Wolf's StepM, studentized.
        {
            StepM &step = out.stepm;
            step.level = level;
            step.t_statistics.assign(m, kNaN);
            for (const Index k : tested)
            {
                step.t_statistics[k] = mean[k] / se[k];
            }
            std::vector<Index> active = tested;
            std::sort(active.begin(), active.end(), [&](Index a, Index b)
                      { return step.t_statistics[a] > step.t_statistics[b]; });
            // The standard error of each resample: its own standard deviation
            // times the long-run ratio of the sample (algorithm 4.2 of Romano
            // and Wolf: recomputed on every resample, which their footnote 22
            // prefers to keeping the sample one).
            auto resampledError = [&](Index b, Index k)
            {
                const Real mu = boot(b, k);
                const Real variance = std::max(boot(b, m + k) - mu * mu, 0.0);
                return std::sqrt(variance / static_cast<Real>(n)) * longRunRatio[k];
            };
            std::vector<Real> maxima(replications);
            while (!active.empty())
            {
                for (Index b = 0; b < replications; ++b)
                {
                    Real top = -kInfinity;
                    for (const Index k : active)
                    {
                        const Real e = resampledError(b, k);
                        if (e > 0.0)
                        {
                            top = std::max(top, (boot(b, k) - mean[k]) / e);
                        }
                    }
                    maxima[b] = top;
                }
                const Real critical = upperQuantile(maxima, 1.0 - level);
                step.critical_values.push_back(critical);
                std::vector<Index> still;
                for (const Index k : active)
                {
                    (step.t_statistics[k] > critical ? step.rejected : still).push_back(k);
                }
                if (still.size() == active.size())
                {
                    break;
                }
                active = std::move(still);
            }
        }
        return out;
    }

    // ---- Model confidence set ----

    ModelConfidenceSet model_confidence_set(MatrixView losses, Real level, ConfidenceSetStatistic statistic, const BootstrapConfig &bootstrap,
                                            const RunControl &control)
    {
        requireTable(losses, 10, "the model confidence set");
        requireBootstrap(bootstrap);
        requireLevel(level);
        const Index m = losses.cols();
        const Index replications = bootstrap.replications;
        const std::vector<Real> mean = columnMeans(losses);
        const std::vector<Real> boot = resampledMeans(losses, bootstrap, control);
        const Real B = static_cast<Real>(replications);

        ModelConfidenceSet out;
        out.level = level;
        out.p_values.assign(m, 1.0);
        std::vector<bool> alive(m, true);
        Index left = m;
        Real running = 0.0;

        // For the range statistic, the variance of every pairwise mean
        // difference does not depend on the set: computed once.
        std::vector<Real> pairVariance;
        if (statistic == ConfidenceSetStatistic::range)
        {
            pairVariance.assign(m * m, 0.0);
            for (Index i = 0; i < m; ++i)
            {
                for (Index j = i + 1; j < m; ++j)
                {
                    Real s = 0.0;
                    for (Index b = 0; b < replications; ++b)
                    {
                        const Real e = (boot[b * m + i] - boot[b * m + j]) - (mean[i] - mean[j]);
                        s += e * e;
                    }
                    pairVariance[i * m + j] = s / B;
                    pairVariance[j * m + i] = s / B;
                }
            }
        }

        std::vector<Real> starred(replications);
        while (left > 1)
        {
            control.check_cancelled();
            Index eliminated = npos;
            Real observed = -kInfinity;
            if (statistic == ConfidenceSetStatistic::maximum)
            {
                // d_i. = L_i - mean over the set, and its bootstrap version.
                Real centre = 0.0;
                for (Index i = 0; i < m; ++i)
                {
                    centre += alive[i] ? mean[i] : 0.0;
                }
                centre /= static_cast<Real>(left);
                std::vector<Real> bootCentre(replications, 0.0);
                for (Index b = 0; b < replications; ++b)
                {
                    for (Index i = 0; i < m; ++i)
                    {
                        bootCentre[b] += alive[i] ? boot[b * m + i] : 0.0;
                    }
                    bootCentre[b] /= static_cast<Real>(left);
                }
                std::vector<Real> deviation(m, 0.0);
                for (Index i = 0; i < m; ++i)
                {
                    if (!alive[i])
                    {
                        continue;
                    }
                    const Real di = mean[i] - centre;
                    Real s = 0.0;
                    for (Index b = 0; b < replications; ++b)
                    {
                        const Real e = (boot[b * m + i] - bootCentre[b]) - di;
                        s += e * e;
                    }
                    deviation[i] = std::sqrt(s / B);
                    if (deviation[i] > 1e-15)
                    {
                        const Real t = di / deviation[i];
                        if (t > observed)
                        {
                            observed = t;
                            eliminated = i;
                        }
                    }
                }
                if (eliminated == npos)
                {
                    break;
                }
                for (Index b = 0; b < replications; ++b)
                {
                    Real top = -kInfinity;
                    for (Index i = 0; i < m; ++i)
                    {
                        if (alive[i] && deviation[i] > 1e-15)
                        {
                            top = std::max(top, ((boot[b * m + i] - bootCentre[b]) - (mean[i] - centre)) / deviation[i]);
                        }
                    }
                    starred[b] = top;
                }
            }
            else
            {
                Real worstSup = -kInfinity;
                for (Index i = 0; i < m; ++i)
                {
                    if (!alive[i])
                    {
                        continue;
                    }
                    Real sup = -kInfinity;
                    for (Index j = 0; j < m; ++j)
                    {
                        if (j != i && alive[j] && pairVariance[i * m + j] > 1e-30)
                        {
                            const Real t = (mean[i] - mean[j]) / std::sqrt(pairVariance[i * m + j]);
                            sup = std::max(sup, t);
                            observed = std::max(observed, std::abs(t));
                        }
                    }
                    if (sup > worstSup)
                    {
                        worstSup = sup;
                        eliminated = i;
                    }
                }
                if (eliminated == npos || !std::isfinite(worstSup))
                {
                    break;
                }
                for (Index b = 0; b < replications; ++b)
                {
                    Real top = 0.0;
                    for (Index i = 0; i < m; ++i)
                    {
                        if (!alive[i])
                        {
                            continue;
                        }
                        for (Index j = i + 1; j < m; ++j)
                        {
                            if (alive[j] && pairVariance[i * m + j] > 1e-30)
                            {
                                const Real e = (boot[b * m + i] - boot[b * m + j]) - (mean[i] - mean[j]);
                                top = std::max(top, std::abs(e) / std::sqrt(pairVariance[i * m + j]));
                            }
                        }
                    }
                    starred[b] = top;
                }
            }
            Index atLeast = 0;
            for (const Real s : starred)
            {
                atLeast += s >= observed ? 1 : 0;
            }
            running = std::max(running, static_cast<Real>(atLeast) / B);
            out.p_values[eliminated] = running;
            out.elimination_order.push_back(eliminated);
            alive[eliminated] = false;
            --left;
        }
        // The models left (one, or several that cannot be told apart) keep a
        // p-value of one.
        for (Index i = 0; i < m; ++i)
        {
            if (alive[i])
            {
                out.elimination_order.push_back(i);
            }
        }
        for (Index i = 0; i < m; ++i)
        {
            if (out.p_values[i] >= level)
            {
                out.included.push_back(i);
            }
        }
        return out;
    }

    // ---- Adjusted p-values ----

    std::vector<Real> adjusted_p_values(std::span<const Real> p, PValueAdjustment method)
    {
        const Index m = p.size();
        for (const Real v : p)
        {
            if (!(v >= 0.0 && v <= 1.0))
            {
                throw Error("a p-value must lie between 0 and 1");
            }
        }
        std::vector<Real> out(m, 0.0);
        if (m == 0)
        {
            return out;
        }
        const std::vector<Index> order = ascendingOrder(p);
        const Real count = static_cast<Real>(m);
        switch (method)
        {
            case PValueAdjustment::bonferroni:
                for (Index i = 0; i < m; ++i)
                {
                    out[i] = std::min(1.0, count * p[i]);
                }
                break;
            case PValueAdjustment::holm:
            {
                Real running = 0.0;
                for (Index r = 0; r < m; ++r)
                {
                    running = std::max(running, std::min(1.0, (count - static_cast<Real>(r)) * p[order[r]]));
                    out[order[r]] = running;
                }
                break;
            }
            case PValueAdjustment::benjamini_hochberg:
            case PValueAdjustment::benjamini_yekutieli:
            {
                const Real c = method == PValueAdjustment::benjamini_yekutieli ? harmonic(m) : 1.0;
                Real running = 1.0;
                for (Index r = m; r-- > 0;)
                {
                    running = std::min(running, c * count / static_cast<Real>(r + 1) * p[order[r]]);
                    out[order[r]] = running;
                }
                break;
            }
        }
        return out;
    }

    // ---- Haircut Sharpe ratio ----

    HaircutSharpe haircut_sharpe_ratio(Real annualSharpe, const HaircutConfig &config, const RunControl &control)
    {
        if (config.tests == 0)
        {
            throw Error("the haircut needs at least one test");
        }
        return haircut_sharpe_ratio(annualSharpe, config, {}, config.tests - 1, control);
    }

    HaircutSharpe haircut_sharpe_ratio(Real annualSharpe, const HaircutConfig &config, std::span<const Real> otherPValues, Index unobserved,
                                       const RunControl &control)
    {
        HaircutSharpe out = haircutBase(annualSharpe, config);
        std::vector<Real> known{out.p_value};
        for (const Real v : otherPValues)
        {
            if (!(v >= 0.0 && v <= 1.0))
            {
                throw Error("a p-value must lie between 0 and 1");
            }
            known.push_back(v);
        }
        out.tests = known.size() + unobserved;
        if (unobserved == 0)
        {
            finishHaircut(out, config, holmOf(known, 0), harveyLiuBhy(known, 0));
            return out;
        }
        if (!(config.correlation >= 0.0 && config.correlation < 1.0))
        {
            throw Error("the average correlation of the tests must lie in [0, 1)");
        }
        if (config.simulations == 0)
        {
            throw Error("the haircut needs at least one simulation of the other tests");
        }
        const Population population = populationAt(config.correlation);
        // The other tests are simulated over 240 months, the sample on which
        // Harvey, Liu and Zhu fit their model. The paper does not state the
        // length; 240 reproduces its exhibit 5, the length of the strategy
        // (120 there) does not.
        constexpr Real months = 240.0;
        const Real monthlyVolatility = 0.15 / std::sqrt(12.0);
        const Real lambda = population.lambda / 100.0;
        const Real degrees = months - 1.0;
        const Real shared = std::sqrt(config.correlation);
        const Real own = std::sqrt(1.0 - config.correlation);
        std::vector<Real> holm(config.simulations);
        std::vector<Real> bhy(config.simulations);
        parallel_for(config.simulations, std::max<Index>(config.threads, 1), control,
                     [&](Index s)
                     {
                         Random random(config.seed, s);
                         std::vector<Real> p(out.tests);
                         std::copy(known.begin(), known.end(), p.begin());
                         const Real common = random.normal();
                         for (Index i = known.size(); i < p.size(); ++i)
                         {
                             const Real effect = random.uniform() < population.p0 ? 0.0 : -lambda * std::log1p(-random.uniform());
                             const Real t = effect / monthlyVolatility * std::sqrt(months) + shared * common + own * random.normal();
                             p[i] = twoSided(t, degrees);
                         }
                         holm[s] = holmOf(p, 0);
                         bhy[s] = harveyLiuBhy(p, 0);
                     });
        auto median = [](std::vector<Real> v)
        {
            std::sort(v.begin(), v.end());
            const Index h = v.size() / 2;
            return v.size() % 2 == 1 ? v[h] : 0.5 * (v[h - 1] + v[h]);
        };
        finishHaircut(out, config, median(holm), median(bhy));
        return out;
    }

    // ---- Minimum backtest length ----

    Real minimum_backtest_length(Index trials, Real annual_sharpe)
    {
        if (trials == 0)
        {
            throw Error("the minimum backtest length needs at least one trial");
        }
        if (!(annual_sharpe > 0.0))
        {
            throw Error("the minimum backtest length needs a positive Sharpe ratio");
        }
        if (trials == 1)
        {
            return 0.0;
        }
        const Real n = static_cast<Real>(trials);
        const Real expected = (1.0 - kEulerMascheroni) * normal_quantile(1.0 - 1.0 / n) + kEulerMascheroni * normal_quantile(1.0 - 1.0 / (n * std::numbers::e));
        return expected * expected / (annual_sharpe * annual_sharpe);
    }

} // namespace quantBacktest
