#ifndef QUANTBACKTEST_CONSTRUCTION_SIGNAL_PORTFOLIO_HPP
#define QUANTBACKTEST_CONSTRUCTION_SIGNAL_PORTFOLIO_HPP

#include "quantBacktest/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace quantBacktest
{

    // The portfolios of a cross-sectional signal (B13, section 2;
    // blueprint/wp/B13-signal-construction.md). A score of NaN is an asset
    // that is not a candidate. A long leg sums to +1, a short leg to -1.
    // A day without a portfolio raises `Undefined`.

    /// How the assets of a leg of `long_short` are weighted.
    enum class LegWeighting
    {
        /// 1/k in a leg of k assets.
        Equal,
        /// In proportion to the distance of the rank of the score (ties
        /// averaged) from the mean rank of the candidates: the rank weights
        /// of Frazzini and Pedersen (2014, section 3.2) inside the legs.
        Rank,
        /// In proportion to the distance of the score from the mean score of
        /// the candidates.
        Proportional,
    };

    /// The weights of the legs of a long-short portfolio. `side` is +1 for an
    /// asset of the long leg, -1 for one of the short leg, 0 otherwise; the
    /// candidates are the assets with a score. `long_at_top`: the long leg is
    /// chosen among the highest scores (the short leg among the lowest), or
    /// the reverse. With rank or proportional weights, an asset of a leg on
    /// the other side of the mean weighs zero. Jegadeesh and Titman (1993).
    std::vector<Real> leg_weights(std::span<const Real> score, std::span<const std::int8_t> side, LegWeighting weighting, bool long_at_top);

    /// Frazzini and Pedersen (2014), "Betting against beta", Journal of
    /// Financial Economics 111(1), section 3.2, equation 16: w = k (z - mean
    /// z), z the rank of the score among the candidates (ties averaged), k
    /// such that each leg sums to one in absolute value.
    std::vector<Real> rank_weights(std::span<const Real> score);

    /// The assets with a positive score form the long leg in proportion to
    /// it, those with a negative score the short leg; each leg sums to one
    /// in absolute value.
    std::vector<Real> proportional_weights(std::span<const Real> score);

    /// The ranks of the scores among the candidates, from 1, ties averaged;
    /// NaN for an asset that is not a candidate.
    std::vector<Real> average_ranks(std::span<const Real> score);

} // namespace quantBacktest

#endif
