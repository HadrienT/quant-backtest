#ifndef QUANTBACKTEST_RISK_MODELS_FACTOR_RISK_HPP
#define QUANTBACKTEST_RISK_MODELS_FACTOR_RISK_HPP

#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/risk_models/bias_statistic.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace quantBacktest
{

    // A fundamental factor risk model of equities (ADR-025, proposed): what an
    // asset is exposed to is known (the market, its industry, its styles), the
    // returns of the factors are estimated by one regression across assets per
    // period, and the covariance of the assets follows:
    //
    //     r[t] = X[t-1] f[t] + u[t],     V = X F X' + diag(delta^2).
    //
    // The structure is that of Menchero, Orr and Wang, "The Barra US Equity
    // Model (USE4), Methodology Notes", MSCI, August 2011, called USE4 below.
    // Every volatility here is per period of the returns, never annualised.

    /// The data, one row per period and one column per asset. A row of
    /// `returns` is the return from the close of the row before to that of the
    /// row; a row of the other tables is what is known at that close, so it
    /// explains the returns of the next row. NaN (or a negative industry) is
    /// missing: the asset is left out of that cross-section, never filled in.
    struct FactorMarket
    {
        MatrixView returns;
        /// Market value of each asset, positive.
        MatrixView market_equity;
        /// Industry of each asset, 0, 1, 2...; empty for a model without
        /// industries.
        std::span<const std::int32_t> industries;
        /// Raw style characteristics (size, momentum...), `style_count` per
        /// asset, the style index moving fastest. They are standardised here.
        std::span<const Real> styles;
        Index style_count = 0;
    };

    /// No field has a default that hides a choice: a zero is refused where the
    /// choice matters.
    struct FactorRiskConfig
    {
        /// Number of periods read, the last one included.
        Index lookback = 0;
        /// Half-lives of the exponential weights, in periods: volatilities of
        /// the factors, their correlations, specific volatilities.
        Real volatility_half_life = 0.0;
        Real correlation_half_life = 0.0;
        Real specific_half_life = 0.0;
        /// Newey-West lags, for returns that are autocorrelated. 0: none.
        Index volatility_lags = 0;
        Index correlation_lags = 0;
        Index specific_lags = 0;
        /// An asset with fewer returns than this over the lookback takes the
        /// specific volatility of the assets that look like it.
        Index minimum_observations = 0;
        /// Simulations of the eigenfactor adjustment; 0 leaves it out.
        Index eigenfactor_simulations = 0;
        std::uint64_t seed = 0;
        /// Volatility regime adjustment: periods over which the forecasts of
        /// the model are compared with what followed, 0 to leave it out, and
        /// the half-life of their weights. It needs that many periods of data
        /// before the lookback.
        Index regime_lookback = 0;
        Real regime_half_life = 0.0;

        /// Row of the first possible forecast.
        Index first_forecast() const noexcept { return lookback + regime_lookback; }
    };

    /// The factors are, in order: the market, the industries, the styles.
    struct FactorRiskModel
    {
        Index as_of = 0;
        Index assets = 0;
        Index factors = 0;
        Index industries = 0;
        Index styles = 0;
        /// One row per asset, one column per factor; NaN for an asset that the
        /// model does not cover at `as_of`.
        std::vector<Real> exposures;
        /// factors x factors, row-major, positive semi-definite.
        std::vector<Real> factor_covariance;
        /// Per asset, NaN where not covered.
        std::vector<Real> specific_volatility;
        /// 1 where the specific volatility comes from the structural model.
        std::vector<std::uint8_t> structural;
        /// Estimated returns of the factors, one row per period of the
        /// lookback, oldest first, under the industry constraint of its period.
        std::vector<Real> factor_returns;
        /// Eigenvalues of the factor covariance set to zero because the
        /// estimation noise removed was larger than they were.
        Index clipped_eigenvalues = 0;
        /// Volatility multipliers of the regime adjustment, 1 without it: the
        /// covariance of the factors holds the square of the first, the
        /// specific volatilities the second.
        Real factor_multiplier = 1.0;
        Real specific_multiplier = 1.0;

        MatrixView exposures_view() const noexcept { return {exposures.data(), assets, factors}; }
        MatrixView covariance_view() const noexcept { return {factor_covariance.data(), factors, factors}; }
    };

    /// The model known at the close of row `as_of`: no later row changes it.
    ///
    /// *Exposures.* 1 to the market, 1 to its industry, and each style centred
    /// on its capitalisation-weighted mean and divided by its equal-weighted
    /// standard deviation (USE4, section 2.3, p. 9), over the assets covered.
    ///
    /// *Factor returns.* Weighted least squares with the square root of the
    /// market value as weight, under the constraint that the industry returns,
    /// weighted by market value, sum to zero (USE4, section 3.1, p. 13).
    ///
    /// *Factor covariance.* Exponential weights, one half-life for the
    /// volatilities and one for the correlations, Newey-West lags (USE4,
    /// section 4.1, p. 18). Second moments around zero, since the mean of a
    /// daily return is lost in its noise. The Bartlett sum is taken on the
    /// returns times the square root of their weight, which keeps it positive
    /// semi-definite.
    ///
    /// *Eigenfactor adjustment.* The variance of the smallest eigenvectors of
    /// an estimated covariance is under-estimated. The bias is measured on
    /// histories simulated from the estimate and passed through the same
    /// estimator, then taken off (USE4, appendix B, eq. B1 to B7, B9 and B10,
    /// p. 40-42).
    ///
    /// *Estimation noise.* This departs from USE4. A factor return is a
    /// portfolio return: f_hat = f + B u with B = (X'WX)^-1 X'W, so the
    /// covariance of f_hat holds B diag(delta^2) B', a specific risk that
    /// diag(delta^2) already counts. It is taken off, and an eigenvalue that
    /// falls below zero is set to zero. Likewise the residuals are not u but
    /// (I - H) u with H = X B, whose variance is
    ///
    ///     E[u_hat_i^2] = sum_j (I - H)_ij^2 delta_j^2,
    ///
    /// the equation solved for delta^2 (Hartley, Rao and Kiefer, "Variance
    /// Estimation with One Unit per Stratum", JASA 64, 1969), summed over the
    /// lookback, by a fixed point that keeps the variances non-negative. The
    /// noise taken off the factors is read with the weights and lags of their
    /// volatilities, the specific volatility with its own.
    ///
    /// *Specific volatility.* Exponential weights and Newey-West lags per
    /// asset. An asset with too short a history, or whose residual is no larger
    /// than the noise the others put in it, takes exp(X b), b from the
    /// regression of the log volatility of the others on their exposures,
    /// scaled so that the mean over those others is exact (USE4, eq. 5.3 and
    /// 5.4, p. 29).
    ///
    /// *Volatility regime adjustment.* Exponential weights follow a change of
    /// volatility late. On each of the last `regime_lookback` periods, the
    /// squared returns of the factors are divided by their variance forecast
    /// the day before, and averaged across the factors (USE4, eq. 4.3, p. 25);
    /// the root of the weighted mean of these ratios multiplies every factor
    /// volatility (eq. 4.4 and 4.5), so that the correlations do not change.
    /// The specific volatilities have their own multiplier, from the residuals
    /// averaged by market value (eq. 5.10 to 5.12, p. 32). Estimated returns
    /// are compared with forecasts of estimated returns, both with their noise,
    /// and without Newey-West lags, since one period is judged at a time. An
    /// asset that weighed half of its regression or more is left out.
    ///
    /// The industries are those of the rows read. Throws when one of them has
    /// no asset in a cross-section, when factors are collinear, and when an
    /// asset weighs so much in its industry that its specific risk cannot be
    /// told from the industry's.
    FactorRiskModel factor_risk_model(const FactorMarket &data, Index as_of, const FactorRiskConfig &config);

    /// The risk of one portfolio, and where it comes from. The contributions
    /// are w_i (V w)_i / sigma and x_k (F x)_k / sigma (companion, section
    /// 10.3); those of the assets sum to the volatility, and so do those of
    /// the factors with the specific one.
    struct PortfolioRisk
    {
        Real volatility = 0.0;
        Real factor_volatility = 0.0;
        Real specific_volatility = 0.0;
        std::vector<Real> exposures;
        std::vector<Real> factor_contributions;
        Real specific_contribution = 0.0;
        std::vector<Real> asset_contributions;
    };

    /// `weights` holds one weight per asset; active weights give the active
    /// risk. A non-zero weight on an asset that is not covered is an error.
    PortfolioRisk portfolio_risk(const FactorRiskModel &model, std::span<const Real> weights);

    /// The weights V^-1 alpha, scaled to a gross exposure of one: the
    /// mean-variance portfolio of `alpha`, and the minimum variance one when
    /// alpha is constant. An asset with a NaN alpha, or not covered, weighs 0.
    std::vector<Real> optimized_weights(const FactorRiskModel &model, std::span<const Real> alpha);

    /// Portfolios to test: `count` of them, either one row of weights each,
    /// used at every date, or one table each (periods x assets), read at the
    /// row of the forecast.
    struct TestPortfolios
    {
        std::span<const Real> values;
        Index count = 0;
        bool dated = false;
    };

    struct FactorRiskBacktestConfig
    {
        FactorRiskConfig model;
        /// Row of the first forecast.
        Index first = 0;
        /// Periods covered by a forecast, and between two forecasts: they do
        /// not overlap. The volatility of h periods is sqrt(h) times that of
        /// one, the weights being held still.
        Index horizon = 1;
        BiasConfig bias;
        Index threads = 1;
    };

    struct FactorRiskBacktest
    {
        /// Rows of the forecasts.
        std::vector<Index> as_of;
        /// The portfolios given, then the optimized ones.
        Index portfolios = 0;
        /// One row per forecast, one column per portfolio: the volatility
        /// forecast for the horizon, NaN where the portfolio holds an asset not
        /// covered, and the return that followed, NaN there and where a holding
        /// has no return.
        std::vector<Real> volatility;
        std::vector<Real> realized;
        /// The decomposition of each of these volatilities, as in
        /// `PortfolioRisk`: forecasts x portfolios x factors, and forecasts x
        /// portfolios. NaN where the volatility is.
        Index factors = 0;
        std::vector<Real> exposures;
        std::vector<Real> factor_contributions;
        std::vector<Real> specific_contribution;
        /// Per portfolio, the forecasts that the bias statistic does not count:
        /// without a model for a holding, without a return for one, and those of
        /// a portfolio that held nothing, whose volatility is zero.
        std::vector<Index> omitted;
        std::vector<Index> unrealized;
        std::vector<Index> idle;
        std::vector<Estimate> bias;
        /// Weights of the optimized portfolios: forecasts x portfolios x
        /// assets.
        std::vector<Real> optimized;
    };

    /// One classification must hold over all the rows read, from
    /// `first_forecast()` before the first forecast: an industry that appears on the way is an
    /// error. The regressions of the whole history are kept in memory, 16 bytes
    /// per row, asset and factor.
    ///
    /// Forecasts the volatility of the test portfolios date after date, each
    /// time with the data known then, and compares with what followed.
    /// `alphas` gives portfolios built from the model itself by
    /// `optimized_weights`: the ones whose risk a model under-forecasts first,
    /// because the optimizer looks for its errors.
    FactorRiskBacktest factor_risk_backtest(const FactorMarket &market, const TestPortfolios &portfolios, const TestPortfolios &alphas,
                                            const FactorRiskBacktestConfig &config, const RunControl &control = {});

} // namespace quantBacktest

#endif
