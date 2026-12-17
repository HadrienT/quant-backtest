#ifndef QUANTBACKTEST_INFERENCE_SHARPE_DIFFERENCE_HPP
#define QUANTBACKTEST_INFERENCE_SHARPE_DIFFERENCE_HPP

#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/inference/bootstrap.hpp"

#include <optional>
#include <span>

namespace quantBacktest
{

    /// Two Sharpe ratios measured on the same period are correlated: their
    /// intervals are not compared one by one, their difference is tested
    /// (companion, section 8.4). It is the test to run between an optimised
    /// portfolio and the equal-weight one.
    struct SharpeDifference
    {
        /// Sharpe ratio of the first series minus the second, annualised,
        /// with the standard error of Jobson and Korkie, "Performance
        /// Hypothesis Testing with the Sharpe and Treynor Measures", Journal
        /// of Finance 36(4), 1981, as corrected by Memmel, "Performance
        /// Hypothesis Testing with the Sharpe Ratio", Finance Letters 1(1),
        /// 2003. With rho the correlation of the two series, per period:
        ///
        ///     Var = (2 - 2 rho + (SR1^2 + SR2^2 - 2 SR1 SR2 rho^2) / 2) / T
        ///
        /// Valid for independent Gaussian returns.
        Estimate analytical;
        /// difference over its standard error, and the two-sided probability
        /// of a larger one when the two Sharpe ratios are equal.
        Real z_statistic = 0.0;
        Real p_value = 0.0;
        Real correlation = 0.0;

        /// Ledoit and Wolf, "Robust Performance Hypothesis Testing with the
        /// Sharpe Ratio", Journal of Empirical Finance 15(5), 2008, section
        /// 3.1: the difference f(v) of the Sharpe ratios as a function of
        /// v = (mu1, mu2, gamma1, gamma2), the means and uncentred second
        /// moments,
        ///
        ///     f(a, b, c, d) = a / sqrt(c - a^2) - b / sqrt(d - b^2)
        ///
        /// with the standard error sqrt(grad f' Psi grad f / T) of the delta
        /// method, Psi the long-run covariance of
        /// y_t = (r1 - mu1, r2 - mu2, r1^2 - gamma1, r2^2 - gamma2) estimated
        /// by the prewhitened Parzen kernel (the paper proposes the
        /// prewhitened QS kernel and finds the Parzen one "very similar",
        /// footnote 8 and remark 4.1): VAR(1) prewhitening with its singular
        /// values capped at 0.97 (Andrews and Monahan, Econometrica 60(4),
        /// 1992), the automatic bandwidth 2.6614 (alpha(2) T)^(1/5) of
        /// Andrews (Econometrica 59(3), 1991) from AR(1) fits of each
        /// component, and the factor T / (T - 4) of the paper. Normal
        /// interval; liberal in small samples (section 3.1).
        Estimate hac;
        Real hac_p_value = 0.0;

        /// The studentized circular block bootstrap of the same paper,
        /// section 3.2.2: d* = |f(v*) - f(v)| / s*, with s* the "natural"
        /// block standard error of the resample (l = floor(T / b) blocks
        /// of b, Psi* = (1/l) sum_j zeta_j zeta_j'); the symmetric interval
        /// f(v) +/- z* s(f(v)) of eq. (7), z* the quantile of d* at the
        /// confidence level and s the HAC standard error above, and the
        /// p-value (#{d* >= d} + 1) / (M + 1) of eq. (9),
        /// d = |f(v)| / s. Absent when the bootstrap is not run, or when a
        /// resample has no standard error.
        std::optional<Estimate> studentized;
        std::optional<Real> studentized_p_value;
        /// The block size b used. The paper calibrates it (algorithm 3.1);
        /// here it is given.
        Index block_size = 0;

        /// The same difference with a percentile interval from the stationary
        /// bootstrap of the two series resampled together. Not studentized:
        /// no more accurate than the normal approximation (Ledoit and Wolf,
        /// remark 3.3). Absent when the bootstrap is not run.
        std::optional<Estimate> bootstrap;
        /// Two-sided: twice the smaller share of the resampled differences on
        /// one side of zero.
        std::optional<Real> bootstrap_p_value;
    };

    /// The two series are excess returns over the same periods.
    /// `bootstrap.replications` at zero skips both bootstraps; the stationary
    /// one reads `bootstrap.mean_block_length`, the studentized one
    /// `block_size`, which at zero skips it.
    SharpeDifference sharpe_difference(std::span<const Real> first, std::span<const Real> second, Real periods_per_year, Real confidence,
                                       const BootstrapConfig &bootstrap, Index block_size, const RunControl &control = {});

} // namespace quantBacktest

#endif
