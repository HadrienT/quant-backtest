#include "quantBacktest/risk_models/bias_statistic.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace quantBacktest
{

    Estimate bias_statistic(std::span<const Real> returns, std::span<const Real> volatilities, const BiasConfig &config)
    {
        const Index periods = returns.size();
        if (volatilities.size() != periods)
        {
            throw Error("the bias statistic needs one volatility per return");
        }
        if (!(config.confidence > 0.0 && config.confidence < 1.0))
        {
            throw Error("the confidence level must be between 0 and 1");
        }
        if (periods < kMinimumBiasPeriods || config.newey_west_lags >= periods)
        {
            throw Error("the bias statistic needs at least " + std::to_string(kMinimumBiasPeriods) + " periods, and more periods than Newey-West lags");
        }
        std::vector<Real> z(periods);
        Real mean = 0.0;
        Real largest = 0.0;
        for (Index t = 0; t < periods; ++t)
        {
            if (!std::isfinite(returns[t]) || !std::isfinite(volatilities[t]) || !(volatilities[t] > 0.0))
            {
                throw Error("the bias statistic needs finite returns and positive, finite volatilities");
            }
            z[t] = returns[t] / volatilities[t];
            mean += z[t];
            largest = std::max(largest, std::abs(z[t]));
        }
        const Real count = static_cast<Real>(periods);
        mean /= count;
        Real squares = 0.0;
        for (const Real x : z)
        {
            squares += (x - mean) * (x - mean);
        }
        const Real bias = std::sqrt(squares / (count - 1.0));
        if (!(bias > 1e-12 * largest))
        {
            throw Error("the bias statistic is not defined: the standardised returns do not move");
        }
        const Real variance = squares / count;
        for (Real &x : z)
        {
            x = ((x - mean) * (x - mean) - variance) / (2.0 * bias);
        }
        Real longRun = 0.0;
        for (Index lag = 0; lag <= config.newey_west_lags; ++lag)
        {
            Real covariance = 0.0;
            for (Index t = lag; t < periods; ++t)
            {
                covariance += z[t] * z[t - lag];
            }
            const Real weight = lag == 0 ? 1.0 : 2.0 * (1.0 - static_cast<Real>(lag) / static_cast<Real>(config.newey_west_lags + 1));
            longRun += weight * covariance / count;
        }

        Estimate out;
        out.value = bias;
        out.standard_error = std::sqrt(longRun / count);
        const Real width = normal_quantile(0.5 + 0.5 * config.confidence) * out.standard_error;
        out.lower = bias - width;
        out.upper = bias + width;
        out.confidence = config.confidence;
        out.method = "delta method on the variance of the standardised returns, Newey-West (1987) variance with " +
                     std::to_string(config.newey_west_lags) + " lags, normal interval";
        out.convention = "standard deviation of the return of a period over the volatility forecast before it; 1 when the forecasts are right on "
                         "average, above 1 when the risk is under-forecast";
        out.unit = "bias statistic";
        return out;
    }

} // namespace quantBacktest
