#include "quantBacktest/inference/sharpe_difference.hpp"

#include "quantBacktest/metrics/performance.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        using Matrix4 = Eigen::Matrix4d;
        using Vector4 = Eigen::Vector4d;

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        // Ledoit and Wolf (2008), section 3.1: v = (mu1, mu2, gamma1, gamma2),
        // the means and the uncentred second moments.
        Vector4 moments(std::span<const Real> first, std::span<const Real> second)
        {
            Real m1 = 0.0, m2 = 0.0, g1 = 0.0, g2 = 0.0;
            for (Index t = 0; t < first.size(); ++t)
            {
                m1 += first[t];
                m2 += second[t];
                g1 += first[t] * first[t];
                g2 += second[t] * second[t];
            }
            const Real n = static_cast<Real>(first.size());
            return {m1 / n, m2 / n, g1 / n, g2 / n};
        }

        // f(a, b, c, d) = a / sqrt(c - a^2) - b / sqrt(d - b^2); NaN without
        // a variance.
        Real sharpeGap(const Vector4 &v)
        {
            const Real first = v(2) - v(0) * v(0);
            const Real second = v(3) - v(1) * v(1);
            return first > 0.0 && second > 0.0 ? v(0) / std::sqrt(first) - v(1) / std::sqrt(second) : kNaN;
        }

        // Its gradient: (c, -d, -a/2, b/2) over the 3/2 powers of the
        // variances.
        Vector4 gradient(const Vector4 &v)
        {
            const Real first = std::pow(v(2) - v(0) * v(0), 1.5);
            const Real second = std::pow(v(3) - v(1) * v(1), 1.5);
            return {v(2) / first, -v(3) / second, -0.5 * v(0) / first, 0.5 * v(1) / second};
        }

        // Rows of four, in plain loops: the estimate is computed on every
        // call, and runs fast without optimisation too.
        using Row = std::array<Real, 4>;
        using Rows = std::vector<Row>;

        // y_t of the paper, one row per observation.
        Rows centred(std::span<const Real> first, std::span<const Real> second, const Vector4 &v)
        {
            Rows y(first.size());
            for (Index t = 0; t < first.size(); ++t)
            {
                y[t] = {first[t] - v(0), second[t] - v(1), first[t] * first[t] - v(2), second[t] * second[t] - v(3)};
            }
            return y;
        }

        // (1/n) sum_t x[t + lag] y[t]', the sum over the rows both cover.
        // Raw pointers and local sums: the loop runs on every call.
        Matrix4 crossProduct(const Rows &x, const Rows &y, Index lag, Real n)
        {
            Real sum[16] = {};
            const Real *a = x.data()->data();
            const Real *b = y.data()->data();
            const Index rows = x.size() - lag;
            for (Index t = 0; t < rows; ++t)
            {
                const Real *u = a + 4 * (t + lag);
                const Real *v = b + 4 * t;
                for (int i = 0; i < 4; ++i)
                {
                    sum[4 * i] += u[i] * v[0];
                    sum[4 * i + 1] += u[i] * v[1];
                    sum[4 * i + 2] += u[i] * v[2];
                    sum[4 * i + 3] += u[i] * v[3];
                }
            }
            Matrix4 out;
            for (int i = 0; i < 4; ++i)
            {
                for (int k = 0; k < 4; ++k)
                {
                    out(i, k) = sum[4 * i + k] / n;
                }
            }
            return out;
        }

        // Parzen kernel (Andrews 1991, section 2).
        Real parzen(Real x)
        {
            x = std::abs(x);
            if (x <= 0.5)
            {
                return 1.0 - 6.0 * x * x + 6.0 * x * x * x;
            }
            return x <= 1.0 ? 2.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) : 0.0;
        }

        // Kernel estimate of the long-run covariance of the rows of `e`,
        // T / (T - 4) sum_j k(j / S) Gamma(j) as in Ledoit and Wolf (2008),
        // with the automatic bandwidth of Andrews (1991, section 6): AR(1)
        // fits rho_a, sigma_a of each column, equal weights,
        //
        //     alpha(2) = sum 4 rho^2 sigma^4 / (1 - rho)^8 / sum sigma^4 / (1 - rho)^4
        //     S = 2.6614 (alpha(2) T)^(1/5)   (Parzen)
        Matrix4 kernelCovariance(const Rows &e)
        {
            const Index n = e.size();
            Real numerator = 0.0;
            Real denominator = 0.0;
            const Real *data = e.data()->data();
            for (Index a = 0; a < 4; ++a)
            {
                Real mean = 0.0;
                for (Index t = 0; t < n; ++t)
                {
                    mean += data[4 * t + a];
                }
                mean /= static_cast<Real>(n);
                Real lagged = 0.0, cross = 0.0;
                for (Index t = 1; t < n; ++t)
                {
                    const Real before = data[4 * (t - 1) + a] - mean;
                    lagged += before * before;
                    cross += (data[4 * t + a] - mean) * before;
                }
                const Real rho = lagged > 0.0 ? cross / lagged : 0.0;
                Real residual = 0.0;
                for (Index t = 1; t < n; ++t)
                {
                    const Real u = (data[4 * t + a] - mean) - rho * (data[4 * (t - 1) + a] - mean);
                    residual += u * u;
                }
                residual /= static_cast<Real>(n - 1);
                const Real sigma4 = residual * residual;
                numerator += 4.0 * rho * rho * sigma4 / std::pow(1.0 - rho, 8);
                denominator += sigma4 / std::pow(1.0 - rho, 4);
            }
            const Real alpha = denominator > 0.0 ? numerator / denominator : 0.0;
            const Real bandwidth = 2.6614 * std::pow(alpha * static_cast<Real>(n), 0.2);
            const Real count = static_cast<Real>(n);
            Matrix4 psi = crossProduct(e, e, 0, count);
            for (Index j = 1; j < n && static_cast<Real>(j) < bandwidth; ++j)
            {
                const Matrix4 gamma = crossProduct(e, e, j, count);
                psi += parzen(static_cast<Real>(j) / bandwidth) * (gamma + gamma.transpose());
            }
            return psi * count / (count - 4.0);
        }

        // Prewhitened (Andrews and Monahan 1992): a VAR(1) y_t = A y_{t-1} + e_t
        // by least squares, its singular values capped at 0.97, the kernel
        // estimate on the residuals, recoloured by (I - A)^-1.
        Matrix4 prewhitenedCovariance(const Rows &y)
        {
            const Index n = y.size();
            const Rows lagged(y.begin(), y.end() - 1);
            const Rows current(y.begin() + 1, y.end());
            const Real count = static_cast<Real>(n - 1);
            const Matrix4 xx = crossProduct(lagged, lagged, 0, count);
            const Matrix4 xy = crossProduct(lagged, current, 0, count);
            Matrix4 a = xx.ldlt().solve(xy).transpose();
            const Eigen::JacobiSVD<Matrix4> svd(a, Eigen::ComputeFullU | Eigen::ComputeFullV);
            const Vector4 capped = svd.singularValues().cwiseMin(0.97);
            a = svd.matrixU() * capped.asDiagonal() * svd.matrixV().transpose();
            Rows residuals(n - 1);
            Real coefficients[16];
            for (int i = 0; i < 4; ++i)
            {
                for (int k = 0; k < 4; ++k)
                {
                    coefficients[4 * i + k] = a(i, k);
                }
            }
            const Real *before = lagged.data()->data();
            const Real *now = current.data()->data();
            Real *out = residuals.data()->data();
            for (Index t = 0; t + 1 < n; ++t)
            {
                for (Index i = 0; i < 4; ++i)
                {
                    const Real *c = coefficients + 4 * i;
                    const Real *x = before + 4 * t;
                    out[4 * t + i] = now[4 * t + i] - (c[0] * x[0] + c[1] * x[1] + c[2] * x[2] + c[3] * x[3]);
                }
            }
            const Matrix4 recolour = (Matrix4::Identity() - a).inverse();
            return recolour * kernelCovariance(residuals) * recolour.transpose();
        }

    } // namespace

    SharpeDifference sharpe_difference(std::span<const Real> first, std::span<const Real> second, Real periods_per_year, Real confidence,
                                       const BootstrapConfig &bootstrap, Index block_size, const RunControl &control)
    {
        if (first.size() != second.size())
        {
            throw Error("the two series of returns must cover the same periods");
        }
        // The prewhitening regresses four series on their lag.
        if (first.size() < 10)
        {
            throw Error("comparing two Sharpe ratios needs at least 10 returns");
        }
        if (!(periods_per_year > 0.0) || !(confidence > 0.0 && confidence < 1.0))
        {
            throw Error("the number of periods per year must be positive and the confidence level strictly between 0 and 1");
        }
        const Real sharpeFirst = sharpe_ratio(first);
        const Real sharpeSecond = sharpe_ratio(second);
        const Real deviationFirst = standard_deviation(first);
        const Real deviationSecond = standard_deviation(second);
        if (is_missing(sharpeFirst) || is_missing(sharpeSecond) || !(deviationFirst > 1e-12) || !(deviationSecond > 1e-12))
        {
            throw Error("comparing two Sharpe ratios needs two series with volatility");
        }
        const Index T = first.size();
        const Real meanFirst = mean(first);
        const Real meanSecond = mean(second);
        Real covariance = 0.0;
        for (Index t = 0; t < T; ++t)
        {
            covariance += (first[t] - meanFirst) * (second[t] - meanSecond);
        }
        covariance /= static_cast<Real>(T - 1);
        const Real rho = covariance / (deviationFirst * deviationSecond);

        const Real annual = std::sqrt(periods_per_year);
        const Real variance = (2.0 - 2.0 * rho + 0.5 * (sharpeFirst * sharpeFirst + sharpeSecond * sharpeSecond - 2.0 * sharpeFirst * sharpeSecond * rho * rho)) / static_cast<Real>(T);
        const Real difference = sharpeFirst - sharpeSecond;
        const Real error = std::sqrt(std::max(variance, 0.0));
        const Real z = normal_quantile(0.5 + 0.5 * confidence);
        const char *convention = "annualised Sharpe ratio of the first series minus the one of the second, on the same periods";

        SharpeDifference out;
        out.correlation = rho;
        out.analytical.value = difference * annual;
        out.analytical.standard_error = error * annual;
        out.analytical.lower = (difference - z * error) * annual;
        out.analytical.upper = (difference + z * error) * annual;
        out.analytical.confidence = confidence;
        out.analytical.method = "Jobson and Korkie (1981) with the correction of Memmel (2003): independent Gaussian returns, normal interval";
        out.analytical.convention = convention;
        out.analytical.unit = "annualised Sharpe ratio";
        if (error > 0.0)
        {
            out.z_statistic = difference / error;
            out.p_value = 2.0 * normal_cdf(-std::abs(out.z_statistic));
        }
        else
        {
            // The same series twice: no difference, and nothing to reject.
            out.z_statistic = 0.0;
            out.p_value = 1.0;
        }

        // Ledoit and Wolf (2008), section 3.1: HAC inference.
        const Vector4 v = moments(first, second);
        const Real delta = sharpeGap(v);
        const Vector4 grad = gradient(v);
        const Real hacError = std::sqrt(grad.dot(prewhitenedCovariance(centred(first, second, v)) * grad) / static_cast<Real>(T));
        const char *lwConvention = "annualised Sharpe ratio of the first series minus the one of the second, on the same periods, each mean over the "
                                   "square root of the uncentred second moment minus the squared mean (Ledoit and Wolf 2008, eq. 2)";
        out.hac.value = delta * annual;
        out.hac.standard_error = hacError * annual;
        out.hac.lower = (delta - z * hacError) * annual;
        out.hac.upper = (delta + z * hacError) * annual;
        out.hac.confidence = confidence;
        out.hac.method = "Ledoit and Wolf (2008), section 3.1: delta method with the prewhitened Parzen kernel estimate of the long-run covariance "
                         "(Andrews 1991, Andrews and Monahan 1992), normal interval";
        out.hac.convention = lwConvention;
        out.hac.unit = "annualised Sharpe ratio";
        out.hac_p_value = hacError > 0.0 ? 2.0 * normal_cdf(-std::abs(delta) / hacError) : 1.0;

        if (bootstrap.replications == 0)
        {
            return out;
        }

        // Section 3.2.2: the studentized circular block bootstrap; a block
        // size of zero skips it.
        if (block_size > T / 2)
        {
            throw Error("the block size of the studentized bootstrap must be at most half the number of returns");
        }
        out.block_size = block_size;
        if (block_size > 0)
        {
            const Index blocks = T / block_size;
            // g' Psi* g = (1/l) sum_j (g' zeta_j)^2: one number per block, no
            // matrix, which keeps the resamples cheap.
            const BootstrapStatistic studentized = [&](std::span<const Index> indices, std::span<Real> result)
            {
                Real m1 = 0.0, m2 = 0.0, g1 = 0.0, g2 = 0.0;
                for (const Index t : indices)
                {
                    m1 += first[t];
                    m2 += second[t];
                    g1 += first[t] * first[t];
                    g2 += second[t] * second[t];
                }
                const Real n = static_cast<Real>(indices.size());
                const Vector4 w(m1 / n, m2 / n, g1 / n, g2 / n);
                const Real resampled = sharpeGap(w);
                if (std::isnan(resampled))
                {
                    result[0] = kNaN;
                    return;
                }
                const Vector4 g = gradient(w);
                Real sum = 0.0;
                for (Index j = 0; j < blocks; ++j)
                {
                    Real projected = 0.0;
                    for (Index k = j * block_size; k < (j + 1) * block_size; ++k)
                    {
                        const Index t = indices[k];
                        projected += g(0) * (first[t] - w(0)) + g(1) * (second[t] - w(1)) + g(2) * (first[t] * first[t] - w(2)) +
                                     g(3) * (second[t] * second[t] - w(3));
                    }
                    sum += projected * projected / static_cast<Real>(block_size);
                }
                const Real se = std::sqrt(sum / static_cast<Real>(blocks) / static_cast<Real>(T));
                result[0] = se > 0.0 ? std::abs(resampled - delta) / se : kNaN;
            };
            std::vector<Real> d = circular_block_bootstrap(T, block_size, 1, studentized, bootstrap, control);
            if (std::none_of(d.begin(), d.end(), [](Real x)
                             { return std::isnan(x); }) &&
                hacError > 0.0)
            {
                std::sort(d.begin(), d.end());
                const Real position = confidence * static_cast<Real>(d.size() - 1);
                const Index below = static_cast<Index>(std::floor(position));
                const Index above = std::min(below + 1, d.size() - 1);
                const Real quantile = d[below] + (position - static_cast<Real>(below)) * (d[above] - d[below]);
                Estimate estimate;
                estimate.value = delta * annual;
                estimate.standard_error = hacError * annual;
                estimate.lower = (delta - quantile * hacError) * annual;
                estimate.upper = (delta + quantile * hacError) * annual;
                estimate.confidence = confidence;
                std::ostringstream method;
                method << "Ledoit and Wolf (2008), section 3.2.2: symmetric studentized interval of the circular block bootstrap (Politis and Romano "
                          "1992), "
                       << bootstrap.replications << " resamples in blocks of " << block_size << ", critical value " << quantile
                       << " in place of the normal one";
                estimate.method = method.str();
                estimate.convention = lwConvention;
                estimate.unit = "annualised Sharpe ratio";
                out.studentized = estimate;
                const Real observed = std::abs(delta) / hacError;
                const auto beyond = std::count_if(d.begin(), d.end(), [&](Real x)
                                                  { return x >= observed; });
                out.studentized_p_value = (static_cast<Real>(beyond) + 1.0) / (static_cast<Real>(d.size()) + 1.0);
            }
        }

        const BootstrapStatistic statistic = [&](std::span<const Index> indices, std::span<Real> result)
        {
            std::vector<Real> a(indices.size());
            std::vector<Real> b(indices.size());
            for (Index k = 0; k < indices.size(); ++k)
            {
                a[k] = first[indices[k]];
                b[k] = second[indices[k]];
            }
            result[0] = (sharpe_ratio(a) - sharpe_ratio(b)) * annual;
        };
        const std::vector<Real> replications = stationary_bootstrap(T, 1, statistic, bootstrap, control);
        const BootstrapInterval interval = percentile_interval(replications, confidence);
        if (is_missing(interval.lower))
        {
            return out;
        }
        Estimate estimate;
        estimate.value = out.analytical.value;
        estimate.standard_error = interval.standard_error;
        estimate.lower = interval.lower;
        estimate.upper = interval.upper;
        estimate.confidence = confidence;
        estimate.method = "percentile interval of the stationary bootstrap (Politis and Romano 1994), the two series resampled together";
        estimate.convention = convention;
        estimate.unit = "annualised Sharpe ratio";
        out.bootstrap = estimate;
        const auto below = std::count_if(replications.begin(), replications.end(), [](Real x)
                                         { return x <= 0.0; });
        const auto above = std::count_if(replications.begin(), replications.end(), [](Real x)
                                         { return x >= 0.0; });
        out.bootstrap_p_value = std::min(1.0, 2.0 * static_cast<Real>(std::min(below, above)) / static_cast<Real>(replications.size()));
        return out;
    }

} // namespace quantBacktest
