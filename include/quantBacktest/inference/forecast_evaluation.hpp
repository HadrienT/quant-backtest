#ifndef QUANTBACKTEST_INFERENCE_FORECAST_EVALUATION_HPP
#define QUANTBACKTEST_INFERENCE_FORECAST_EVALUATION_HPP

#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/inference/bootstrap.hpp"

#include <span>
#include <vector>

namespace quantBacktest
{

    // Evaluation of a signal that forecasts returns (companion, section 9;
    // work package B15, section 2). Every series has one value per period:
    // forecast[t] is made with what was known before period t, actual[t] is
    // what happened in it. The caller builds the forecasts point-in-time.

    /// The historical-mean forecast of Campbell and Thompson: the mean of
    /// returns[0 .. t - 1] for period t, NaN for t = 0.
    std::vector<Real> expanding_mean_forecasts(std::span<const Real> returns);

    struct OutOfSampleRSquared
    {
        /// 1 - sum (r - f)^2 / sum (r - b)^2, with a percentile interval from
        /// the stationary bootstrap of the periods (the three series
        /// resampled together); positive when the signal beats the
        /// benchmark forecast. Under no predictability its expectation is
        /// negative (Clark and West 2007): test it with `clark_west`.
        Estimate r_squared;
        Index observations = 0;
        /// Forecasts set to zero by the sign restriction.
        Index truncated = 0;
    };

    /// Out-of-sample R^2 of Campbell and Thompson, "Predicting Excess Stock
    /// Returns Out of Sample", Review of Financial Studies 21(4), 2008, eq.
    /// (1), p. 8. `truncate_negative` applies their restriction on the sign
    /// of the forecast (section 1.1): a negative forecast of an excess
    /// return becomes zero. The restriction on the slope needs the model and
    /// is the caller's.
    OutOfSampleRSquared out_of_sample_r_squared(std::span<const Real> actual, std::span<const Real> forecast, std::span<const Real> benchmark,
                                                bool truncate_negative, Real confidence, const BootstrapConfig &bootstrap,
                                                const RunControl &control = {});

    enum class ForecastLoss
    {
        squared,
        absolute,
    };

    struct ForecastTest
    {
        Real statistic = 0.0;
        Real p_value = 0.0;
        /// Number of forecasts, and lags of the long-run variance.
        Index observations = 0;
        Index lags = 0;
        /// Mean of the loss differential (first minus second): positive when
        /// the second forecast is better.
        Real mean_differential = 0.0;
    };

    struct DieboldMariano
    {
        /// S1 = d / sqrt(2 pi f_d(0) / T), N(0, 1), two-sided.
        ForecastTest test;
        /// With the small-sample factor of Harvey, Leybourne and Newbold
        /// (1997), sqrt((T + 1 - 2h + h (h - 1) / T) / T), against Student's
        /// t with T - 1 degrees of freedom.
        Real corrected_statistic = 0.0;
        Real corrected_p_value = 0.0;
    };

    /// Test of equal accuracy of two forecasts that are not nested: Diebold
    /// and Mariano, "Comparing Predictive Accuracy", Journal of Business &
    /// Economic Statistics 13(3), 1995, section 2.1. The long-run variance
    /// has the uniform window truncated at h - 1 lags, h the horizon, which
    /// they recommend; when it comes out non-positive (possible for h > 1)
    /// the test is not defined and its statistic and p-values are NaN.
    /// Against the historical mean (a nested benchmark) the statistic is not
    /// normal: use `clark_west`.
    DieboldMariano diebold_mariano(std::span<const Real> actual, std::span<const Real> first, std::span<const Real> second, Index horizon,
                                   ForecastLoss loss);

    /// Test of equal mean squared error when the first forecast comes from a
    /// model nested in the second (typically the historical mean against a
    /// signal): Clark and West, "Approximately Normal Tests for Equal
    /// Predictive Accuracy in Nested Models", Journal of Econometrics 138(1),
    /// 2007, eq. (2.1) and (5.1):
    ///
    ///     f_t = (y - f1)^2 - [(y - f2)^2 - (f1 - f2)^2]
    ///
    /// regressed on a constant; one-sided, the alternative is that the larger
    /// model is better. For h > 1, Newey-West weights over h - 1 lags. The
    /// authors find a true size between 1 and 5 % at the 5 % critical value:
    /// the test is conservative.
    ForecastTest clark_west(std::span<const Real> actual, std::span<const Real> nested, std::span<const Real> larger, Index horizon);

    struct GiacominiWhite
    {
        /// n Z' Omega^-1 Z, chi-square with q degrees of freedom.
        ForecastTest test;
        Index degrees_of_freedom = 0;
        /// Decision rule of their section 3.4, with threshold zero: the share
        /// of the periods on which the regression of the loss differential on
        /// the test function predicts the second forecast to be better.
        Real second_preferred_share = 0.0;
    };

    /// Test of conditional predictive ability of Giacomini and White, "Tests
    /// of Conditional Predictive Ability", Econometrica 74(6), 2006, section
    /// 3: the loss differential dL = L(first) - L(second), the test function
    /// h_t = (1, dL_t) when `conditional` (their choice in the simulations
    /// and the application), h_t = 1 otherwise (the unconditional test).
    /// Omega is uncentred, with Newey-West weights over h - 1 lags for a
    /// horizon h > 1 (their eq. 8). Valid for nested and non-nested models
    /// when the forecasts come from rolling windows of fixed size.
    GiacominiWhite giacomini_white(std::span<const Real> actual, std::span<const Real> first, std::span<const Real> second, Index horizon,
                                   ForecastLoss loss, bool conditional);

} // namespace quantBacktest

#endif
