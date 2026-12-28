#ifndef QUANTBACKTEST_CONSTRUCTION_BLACK_LITTERMAN_HPP
#define QUANTBACKTEST_CONSTRUCTION_BLACK_LITTERMAN_HPP

#include "quantBacktest/core/types.hpp"

#include <span>
#include <vector>

namespace quantBacktest
{

    // Expected excess returns that start from the market portfolio and move
    // with views: Black and Litterman, "Global Portfolio Optimization",
    // Financial Analysts Journal 48(5), 1992, with the uncertainty of the
    // views of He and Litterman, "The Intuition Behind Black-Litterman Model
    // Portfolios", Goldman Sachs, 1999 (ADR-027).

    /// The expected excess returns for which `market` (weights) is the best
    /// portfolio of an investor of that risk aversion: delta Sigma w.
    std::vector<Real> equilibrium_returns(MatrixView covariance, std::span<const Real> market, Real risk_aversion);

    /// The posterior expected excess returns
    ///
    ///     E = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 Pi + P' Omega^-1 Q]
    ///
    /// with Pi the equilibrium returns and one view per asset whose `alpha`
    /// is given (NaN: no view): that its expected excess return is its
    /// equilibrium one plus `alpha`, over the period of the covariance. The
    /// uncertainty of a view is that of the prior on the same asset,
    ///
    ///     Omega = (1 - c) / c diag(P tau Sigma P'),
    ///
    /// with c the `confidence` in the views, in (0, 1]: one half is the
    /// choice of He and Litterman, one makes the views certain. tau then
    /// cancels, and is not a parameter.
    std::vector<Real> black_litterman(MatrixView covariance, std::span<const Real> market, std::span<const Real> alpha, Real risk_aversion, Real confidence);

} // namespace quantBacktest

#endif
