#include "quantBacktest/inference/sharpe_difference.hpp"

#include "quantBacktest/metrics/performance.hpp"

#include <Eigen/Dense>

#include <algorithm>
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
        using Rows = Eigen::Matrix<Real, Eigen::Dynamic, 4, Eigen::RowMajor>;

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        // Ledoit and Wolf (2008), section 3.1: v = (mu1, mu2, gamma1, gamma2),
        // the means and the uncentred second moments, over the indices given.
        Vector4 moments(std::span<const Real> first, std::span<const Real> second, std::span<const Index> indices)
        {
            Vector4 v = Vector4::Zero();
            for (const Index k : indices)
            {
                v += Vector4(first[k], second[k], first[k] * first[k], second[k] * second[k]);
            }
            return v / static_cast<Real>(indices.size());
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

        // y_t of the paper, one row per observation.
        Rows centred(std::span<const Real> first, std::span<const Real> second, std::span<const Index> indices, const Vector4 &v)
        {
            Rows y(static_cast<Eigen::Index>(indices.size()), 4);
            for (Index k = 0; k < indices.size(); ++k)
            {
                const Index t = indices[k];
                y.row(static_cast<Eigen::Index>(k)) << first[t] - v(0), second[t] - v(1), first[t] * first[t] - v(2), second[t] * second[t] - v(3);
            }
            return y;
        }

        // Parzen kernel (Andrews 1991, eq. 2.4 of section 2).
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
            const Eigen::Index n = e.rows();
            Real numerator = 0.0;
            Real denominator = 0.0;
            for (Eigen::Index a = 0; a < 4; ++a)
            {
                const Eigen::VectorXd x = e.col(a).array() - e.col(a).mean();
                const Real lagged = x.head(n - 1).squaredNorm();
                const Real rho = lagged > 0.0 ? x.tail(n - 1).dot(x.head(n - 1)) / lagged : 0.0;
                const Real residual = (x.tail(n - 1) - rho * x.head(n - 1)).squaredNorm() / static_cast<Real>(n - 1);
                const Real sigma4 = residual * residual;
                numerator += 4.0 * rho * rho * sigma4 / std::pow(1.0 - rho, 8);
                denominator += sigma4 / std::pow(1.0 - rho, 4);
            }
            const Real alpha = denominator > 0.0 ? numerator / denominator : 0.0;
            const Real bandwidth = 2.6614 * std::pow(alpha * static_cast<Real>(n), 0.2);
            Matrix4 psi = e.transpose() * e / static_cast<Real>(n);
            for (Eigen::Index j = 1; j < n && static_cast<Real>(j) < bandwidth; ++j)
            {
                const Matrix4 gamma = e.bottomRows(n - j).transpose() * e.topRows(n - j) / static_cast<Real>(n);
                psi += parzen(static_cast<Real>(j) / bandwidth) * (gamma + gamma.transpose());
            }
            return psi * static_cast<Real>(n) / static_cast<Real>(n - 4);
        }

        // Prewhitened (Andrews and Monahan 1992): a VAR(1) y_t = A y_{t-1} + e_t
        // by least squares, its singular values capped at 0.97, the kernel
        // estimate on the residuals, recoloured by (I - A)^-1.
        Matrix4 prewhitenedCovariance(const Rows &y)
        {
            const Eigen::Index n = y.rows();
            const Rows lagged = y.topRows(n - 1);
            const Rows current = y.bottomRows(n - 1);
            Matrix4 a = (lagged.transpose() * lagged).ldlt().solve(lagged.transpose() * current).transpose();
            const Eigen::JacobiSVD<Matrix4> svd(a, Eigen::ComputeFullU | Eigen::ComputeFullV);
            const Vector4 capped = svd.singularValues().cwiseMin(0.97);
            a = svd.matrixU() * capped.asDiagonal() * svd.matrixV().transpose();
            const Rows residuals = current - lagged * a.transpose();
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
        std::vector<Index> all(T);
        for (Index t = 0; t < T; ++t)
        {
            all[t] = t;
        }
        const Vector4 v = moments(first, second, all);
        const Real delta = sharpeGap(v);
        const Vector4 grad = gradient(v);
        const Real hacError = std::sqrt(grad.dot(prewhitenedCovariance(centred(first, second, all, v)) * grad) / static_cast<Real>(T));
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

        // Section 3.2.2: the studentized circular block bootstrap.
        if (block_size == 0 || block_size > T / 2)
        {
            throw Error("the block size of the studentized bootstrap must be between 1 and half the number of returns");
        }
        out.block_size = block_size;
        const Index blocks = T / block_size;
        const BootstrapStatistic studentized = [&](std::span<const Index> indices, std::span<Real> result)
        {
            const Vector4 w = moments(first, second, indices);
            const Rows y = centred(first, second, indices, w);
            Matrix4 psi = Matrix4::Zero();
            for (Index j = 0; j < blocks; ++j)
            {
                const Vector4 zeta = y.middleRows(static_cast<Eigen::Index>(j * block_size), static_cast<Eigen::Index>(block_size)).colwise().sum().transpose() /
                                     std::sqrt(static_cast<Real>(block_size));
                psi += zeta * zeta.transpose();
            }
            psi /= static_cast<Real>(blocks);
            const Vector4 g = gradient(w);
            const Real se = std::sqrt(g.dot(psi * g) / static_cast<Real>(T));
            const Real resampled = sharpeGap(w);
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
