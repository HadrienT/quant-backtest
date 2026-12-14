#include "quantBacktest/inference/forecast_evaluation.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        void requireSeries(std::span<const Real> actual, std::span<const Real> a, std::span<const Real> b, Index minimum, const char *what)
        {
            if (a.size() != actual.size() || b.size() != actual.size())
            {
                throw Error(std::string(what) + ": the realised values and the forecasts must have the same length");
            }
            if (actual.size() < minimum)
            {
                throw Error(std::string(what) + " needs at least " + std::to_string(minimum) + " forecasts");
            }
            for (Index t = 0; t < actual.size(); ++t)
            {
                if (!std::isfinite(actual[t]) || !std::isfinite(a[t]) || !std::isfinite(b[t]))
                {
                    throw Error(std::string(what) + ": a realised value or a forecast is missing or infinite (drop the periods without a forecast)");
                }
            }
        }

        void requireHorizon(Index horizon)
        {
            if (horizon == 0)
            {
                throw Error("the forecast horizon must be at least one period");
            }
        }

        Real lossOf(Real error, ForecastLoss loss)
        {
            return loss == ForecastLoss::squared ? error * error : std::abs(error);
        }

        // Long-run variance of a series about its mean: autocovariances
        // divided by `divisor`, weighted by `weight(j)` up to `lags`.
        template <class Weight>
        Real longRunVariance(std::span<const Real> x, Index lags, Real divisor, Weight weight)
        {
            Real mean = 0.0;
            for (const Real v : x)
            {
                mean += v;
            }
            mean /= static_cast<Real>(x.size());
            Real total = 0.0;
            for (Index j = 0; j <= lags && j < x.size(); ++j)
            {
                Real s = 0.0;
                for (Index t = j; t < x.size(); ++t)
                {
                    s += (x[t] - mean) * (x[t - j] - mean);
                }
                total += (j == 0 ? 1.0 : 2.0 * weight(j)) * s / divisor;
            }
            return total;
        }

        Real meanOf(std::span<const Real> x)
        {
            Real s = 0.0;
            for (const Real v : x)
            {
                s += v;
            }
            return s / static_cast<Real>(x.size());
        }

    } // namespace

    std::vector<Real> expanding_mean_forecasts(std::span<const Real> returns)
    {
        std::vector<Real> out(returns.size(), kNaN);
        Real sum = 0.0;
        for (Index t = 0; t < returns.size(); ++t)
        {
            if (t > 0)
            {
                out[t] = sum / static_cast<Real>(t);
            }
            if (!std::isfinite(returns[t]))
            {
                throw Error("the historical mean needs returns without missing values");
            }
            sum += returns[t];
        }
        return out;
    }

    OutOfSampleRSquared out_of_sample_r_squared(std::span<const Real> actual, std::span<const Real> forecast, std::span<const Real> benchmark,
                                                bool truncate_negative, Real confidence, const BootstrapConfig &bootstrap, const RunControl &control)
    {
        requireSeries(actual, forecast, benchmark, 3, "the out-of-sample R^2");
        if (!(confidence > 0.0 && confidence < 1.0))
        {
            throw Error("the confidence level must be strictly between 0 and 1");
        }
        const Index n = actual.size();
        OutOfSampleRSquared out;
        out.observations = n;
        std::vector<Real> model(forecast.begin(), forecast.end());
        if (truncate_negative)
        {
            for (Real &f : model)
            {
                if (f < 0.0)
                {
                    f = 0.0;
                    ++out.truncated;
                }
            }
        }
        std::vector<Real> modelLoss(n);
        std::vector<Real> benchmarkLoss(n);
        for (Index t = 0; t < n; ++t)
        {
            modelLoss[t] = (actual[t] - model[t]) * (actual[t] - model[t]);
            benchmarkLoss[t] = (actual[t] - benchmark[t]) * (actual[t] - benchmark[t]);
        }
        auto ratio = [](Real signal, Real bench)
        { return bench > 0.0 ? 1.0 - signal / bench : kNaN; };
        Real sm = 0.0;
        Real sb = 0.0;
        for (Index t = 0; t < n; ++t)
        {
            sm += modelLoss[t];
            sb += benchmarkLoss[t];
        }
        if (!(sb > 0.0))
        {
            throw Error("the out-of-sample R^2 is not defined: the benchmark forecast has no error");
        }
        Estimate &e = out.r_squared;
        e.value = ratio(sm, sb);
        e.confidence = confidence;
        e.convention = "1 - MSPE(signal) / MSPE(benchmark forecast) over the evaluation periods (Campbell and Thompson 2008, eq. 1)" +
                       std::string(truncate_negative ? ", negative forecasts set to zero" : "");
        if (bootstrap.replications == 0)
        {
            e.standard_error = kNaN;
            e.lower = kNaN;
            e.upper = kNaN;
            e.method = "no bootstrap was run: no interval";
            return out;
        }
        const std::vector<Real> draws = stationary_bootstrap(
            n, 1,
            [&](std::span<const Index> indices, std::span<Real> result)
            {
                Real a = 0.0;
                Real b = 0.0;
                for (const Index t : indices)
                {
                    a += modelLoss[t];
                    b += benchmarkLoss[t];
                }
                result[0] = ratio(a, b);
            },
            bootstrap, control);
        const BootstrapInterval interval = percentile_interval(draws, confidence);
        e.standard_error = interval.standard_error;
        e.lower = interval.lower;
        e.upper = interval.upper;
        std::ostringstream blockLength;
        blockLength << bootstrap.mean_block_length;
        e.method = "percentile interval of the stationary bootstrap of the periods (Politis and Romano 1994), " + std::to_string(bootstrap.replications) +
                   " replications, mean block length " + blockLength.str();
        return out;
    }

    DieboldMariano diebold_mariano(std::span<const Real> actual, std::span<const Real> first, std::span<const Real> second, Index horizon,
                                   ForecastLoss loss)
    {
        requireSeries(actual, first, second, 3, "the Diebold-Mariano test");
        requireHorizon(horizon);
        const Index n = actual.size();
        std::vector<Real> d(n);
        for (Index t = 0; t < n; ++t)
        {
            d[t] = lossOf(actual[t] - first[t], loss) - lossOf(actual[t] - second[t], loss);
        }
        DieboldMariano out;
        ForecastTest &test = out.test;
        test.observations = n;
        test.lags = horizon - 1;
        test.mean_differential = meanOf(d);
        const Real T = static_cast<Real>(n);
        const Real variance = longRunVariance(d, horizon - 1, T, [](Index)
                                              { return 1.0; });
        if (!(variance > 0.0))
        {
            test.statistic = kNaN;
            test.p_value = kNaN;
            out.corrected_statistic = kNaN;
            out.corrected_p_value = kNaN;
            return out;
        }
        test.statistic = test.mean_differential / std::sqrt(variance / T);
        test.p_value = 2.0 * normal_cdf(-std::abs(test.statistic));
        const Real h = static_cast<Real>(horizon);
        const Real factor = (T + 1.0 - 2.0 * h + h * (h - 1.0) / T) / T;
        if (factor > 0.0)
        {
            out.corrected_statistic = test.statistic * std::sqrt(factor);
            out.corrected_p_value = std::min(1.0, 2.0 * student_t_survival(std::abs(out.corrected_statistic), T - 1.0));
        }
        else
        {
            out.corrected_statistic = kNaN;
            out.corrected_p_value = kNaN;
        }
        return out;
    }

    ForecastTest clark_west(std::span<const Real> actual, std::span<const Real> nested, std::span<const Real> larger, Index horizon)
    {
        requireSeries(actual, nested, larger, 3, "the Clark-West test");
        requireHorizon(horizon);
        const Index n = actual.size();
        std::vector<Real> f(n);
        for (Index t = 0; t < n; ++t)
        {
            const Real e1 = actual[t] - nested[t];
            const Real e2 = actual[t] - larger[t];
            const Real gap = nested[t] - larger[t];
            f[t] = e1 * e1 - (e2 * e2 - gap * gap);
        }
        ForecastTest out;
        out.observations = n;
        out.lags = horizon - 1;
        out.mean_differential = meanOf(f);
        const Real lags = static_cast<Real>(horizon);
        const Real variance = longRunVariance(f, horizon - 1, static_cast<Real>(n - 1), [&](Index j)
                                              { return 1.0 - static_cast<Real>(j) / lags; });
        if (!(variance > 0.0))
        {
            out.statistic = kNaN;
            out.p_value = kNaN;
            return out;
        }
        out.statistic = out.mean_differential / std::sqrt(variance / static_cast<Real>(n));
        out.p_value = normal_cdf(-out.statistic);
        return out;
    }

    GiacominiWhite giacomini_white(std::span<const Real> actual, std::span<const Real> first, std::span<const Real> second, Index horizon,
                                   ForecastLoss loss, bool conditional)
    {
        requireSeries(actual, first, second, horizon + 3, "the Giacomini-White test");
        requireHorizon(horizon);
        const Index T = actual.size();
        std::vector<Real> d(T);
        for (Index t = 0; t < T; ++t)
        {
            d[t] = lossOf(actual[t] - first[t], loss) - lossOf(actual[t] - second[t], loss);
        }
        // The test function is known when the forecast is made: the last loss
        // differential realised then is the one `horizon` periods earlier.
        const Index q = conditional ? 2 : 1;
        const Index begin = conditional ? horizon : 0;
        const Index n = T - begin;
        std::vector<std::array<Real, 2>> h(n);
        std::vector<std::array<Real, 2>> z(n);
        for (Index k = 0; k < n; ++k)
        {
            const Index t = begin + k;
            h[k] = {1.0, conditional ? d[t - horizon] : 0.0};
            z[k] = {h[k][0] * d[t], h[k][1] * d[t]};
        }
        std::array<Real, 2> zBar{0.0, 0.0};
        for (const auto &v : z)
        {
            zBar[0] += v[0] / static_cast<Real>(n);
            zBar[1] += v[1] / static_cast<Real>(n);
        }
        // Uncentred second moments, with Newey-West weights beyond lag 0.
        std::array<std::array<Real, 2>, 2> omega{};
        for (Index j = 0; j < horizon; ++j)
        {
            const Real w = j == 0 ? 1.0 : 1.0 - static_cast<Real>(j) / static_cast<Real>(horizon);
            for (Index k = j; k < n; ++k)
            {
                for (Index a = 0; a < q; ++a)
                {
                    for (Index b = 0; b < q; ++b)
                    {
                        const Real term = j == 0 ? z[k][a] * z[k][b] : z[k][a] * z[k - j][b] + z[k - j][a] * z[k][b];
                        omega[a][b] += w * term / static_cast<Real>(n);
                    }
                }
            }
        }
        GiacominiWhite out;
        out.degrees_of_freedom = q;
        ForecastTest &test = out.test;
        test.observations = n;
        test.lags = horizon - 1;
        test.mean_differential = meanOf(std::span<const Real>(d).subspan(begin));
        Real quadratic = kNaN;
        if (q == 1)
        {
            quadratic = omega[0][0] > 0.0 ? zBar[0] * zBar[0] / omega[0][0] : kNaN;
        }
        else
        {
            const Real det = omega[0][0] * omega[1][1] - omega[0][1] * omega[1][0];
            if (det > 1e-300)
            {
                quadratic = (zBar[0] * (omega[1][1] * zBar[0] - omega[0][1] * zBar[1]) + zBar[1] * (-omega[1][0] * zBar[0] + omega[0][0] * zBar[1])) / det;
            }
        }
        test.statistic = static_cast<Real>(n) * quadratic;
        test.p_value = std::isnan(test.statistic) ? kNaN : chi_square_survival(test.statistic, static_cast<Real>(q));

        // Decision rule (their section 3.4): regress the differential on the
        // test function; a positive fitted value favours the second forecast.
        std::array<Real, 2> alpha{test.mean_differential, 0.0};
        if (q == 2)
        {
            Real sx = 0.0;
            Real sy = 0.0;
            Real sxx = 0.0;
            Real sxy = 0.0;
            for (Index k = 0; k < n; ++k)
            {
                const Real x = h[k][1];
                const Real y = d[begin + k];
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
            const Real N = static_cast<Real>(n);
            const Real denominator = N * sxx - sx * sx;
            if (std::abs(denominator) > 1e-300)
            {
                alpha[1] = (N * sxy - sx * sy) / denominator;
                alpha[0] = (sy - alpha[1] * sx) / N;
            }
        }
        Index preferred = 0;
        for (Index k = 0; k < n; ++k)
        {
            preferred += alpha[0] + alpha[1] * h[k][1] > 0.0 ? 1 : 0;
        }
        out.second_preferred_share = static_cast<Real>(preferred) / static_cast<Real>(n);
        return out;
    }

} // namespace quantBacktest
