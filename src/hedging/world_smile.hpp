#ifndef QUANTBACKTEST_HEDGING_WORLD_SMILE_HPP
#define QUANTBACKTEST_HEDGING_WORLD_SMILE_HPP

// Private to hedging/: what the simulated world shows of its smile beyond the
// price of one option, for the worlds with jumps and for the hedger who
// recalibrates a local volatility.

#include "quantBacktest/hedging/hedging_backtest.hpp"

#include <complex>
#include <vector>

namespace quantBacktest::world_smile
{

    /// E[Y] - 1 for a jump that multiplies the spot by Y, ln Y ~ N(mean,
    /// deviation^2) (Merton 1976).
    Real mean_jump(const JumpParameters &jumps);
    /// E[(Y - 1)^2].
    Real mean_square_jump(const JumpParameters &jumps);

    /// E[exp(iu ln(S_T / F_T))] in the world: Heston's characteristic function or
    /// the Gaussian one, times that of the compound Poisson jumps. `variance`: the
    /// instantaneous variance of the diffusion on the date.
    std::complex<Real> characteristic(const SimulatedWorld &world, Real variance, Real u, Real ttm);

    /// Prices of European options of one maturity in the world, by the COS
    /// method of quantModeling on its characteristic function. The runs read
    /// SharedSmile, the same prices for less: this one is what it is tested against.
    std::vector<Real> prices(const SimulatedWorld &world, Real variance, Real spot, const std::vector<Real> &strikes, Real ttm, bool is_call);

    /// What one jump does to an option on average, over the law of the jump.
    struct JumpMoments
    {
        Real price = 0.0;          ///< E[C(S Y)]
        Real price_times_jump = 0; ///< E[Y C(S Y)]
    };
    JumpMoments jump_moments(const SimulatedWorld &world, Real variance, Real spot, Real strike, Real ttm, bool is_call);

    /// The option in the local-volatility model of Dupire ("Pricing with a
    /// Smile", Risk 7(1), 1994) calibrated on the whole smile that the world
    /// shows on the date, for every strike and every maturity up to `ttm`. Before the maturity `shortest`, 0 for none, nothing is
    /// quoted: the implied volatility of each log-moneyness is that of `shortest`
    /// (of `ttm` if it is shorter).
    struct LocalVolValue
    {
        /// The model's own price: the world's, to the error of the calibration.
        Real price = 0.0;
        /// Derivatives in the spot with the local volatility function frozen.
        Real delta = 0.0;
        Real gamma = 0.0;
    };
    LocalVolValue local_vol_value(const SimulatedWorld &world, Real variance, Real spot, const HedgedOption &option, Real ttm, Real shortest);

} // namespace quantBacktest::world_smile

#endif
