#ifndef QUANTBACKTEST_RISK_MODELS_BIAS_STATISTIC_HPP
#define QUANTBACKTEST_RISK_MODELS_BIAS_STATISTIC_HPP

#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/types.hpp"

#include <span>

namespace quantBacktest
{

    /// The interval is asymptotic: at this length it is already too narrow
    /// (its measured coverage is in ADR-025), and shorter ones are refused.
    inline constexpr Index kMinimumBiasPeriods = 30;

    struct BiasConfig
    {
        /// Lags of the Newey-West variance of the statistic. There is no
        /// default rule: the choice is the caller's.
        Index newey_west_lags = 0;
        Real confidence = 0.95;
    };

    /// The bias statistic of a volatility forecast (Menchero, Orr and Wang,
    /// "The Barra US Equity Model (USE4), Methodology Notes", MSCI, August
    /// 2011, appendix A, eq. A1 and A2, p. 36): with z[t] = r[t] / sigma[t],
    /// the return of period t over the volatility forecast for it before it
    /// starts,
    ///
    ///     b = sqrt( sum_t (z[t] - mean z)^2 / (T - 1) ).
    ///
    /// It is 1 when the forecasts are right on average, above 1 when the risk
    /// is under-forecast, below 1 when it is over-forecast. Errors that offset
    /// each other through time leave it at 1.
    ///
    /// The reference gives the interval 1 +- sqrt(2 / T) (eq. A3), where b
    /// falls under exact forecasts and normal returns. Here the interval is
    /// around b and holds for fat tails and serial dependence: the delta
    /// method on the variance of z, whose terms ((z - mean)^2 - b^2) / (2 b)
    /// take the variance of Newey and West (1987).
    Estimate bias_statistic(std::span<const Real> returns, std::span<const Real> volatilities, const BiasConfig &config);

} // namespace quantBacktest

#endif
