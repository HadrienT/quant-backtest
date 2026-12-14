#ifndef QUANTBACKTEST_VALIDATION_EFFECTIVE_TRIALS_HPP
#define QUANTBACKTEST_VALIDATION_EFFECTIVE_TRIALS_HPP

#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"

#include <cstdint>
#include <vector>

namespace quantBacktest
{

    struct EffectiveTrialsConfig
    {
        /// Number of times the whole search over k is restarted from a new
        /// random start: 10 in the authors' code.
        Index initializations = 10;
        /// Largest number of clusters tried at the top level; zero means
        /// N - 1, as in the paper. The cost grows as N^4: lower it for
        /// several hundred trials.
        Index max_clusters = 0;
        std::uint64_t seed = 0;
        /// The result does not depend on it.
        Index threads = 1;
    };

    struct EffectiveTrials
    {
        /// Number of trials (columns), and number of clusters of correlated
        /// trials: the E[K] that replaces N in the deflated Sharpe ratio.
        Index trials = 0;
        Index clusters = 0;
        /// Cluster of each trial, numbered 0 ... clusters - 1 in the order of
        /// their first member.
        std::vector<Index> labels;
        /// Silhouette of each trial in the final partition, and the quality
        /// of the partition: mean over standard deviation of the silhouettes.
        std::vector<Real> silhouettes;
        Real quality = 0.0;
        /// Per period: the Sharpe ratio of each cluster's return series (its
        /// members weighted by inverse variance), and their standard
        /// deviation across clusters, the V[{SR_k}] of the deflated Sharpe
        /// ratio. NaN with a single cluster.
        std::vector<Real> cluster_sharpes;
        Real sharpe_deviation = 0.0;
    };

    /// Effective number of trials by the optimal number of clusters (ONC)
    /// algorithm of Lopez de Prado and Lewis, "Detection of False Investment
    /// Strategies Using Unsupervised Learning Methods", Quantitative Finance
    /// 19(9), 2019, sections 8.1 and 8.2 and appendices A.1, A.2 and A.4:
    ///
    /// - the distance between trials i and j is D_ij = sqrt((1 - rho_ij) / 2);
    /// - k-means (k-means++ start, Lloyd iterations) runs on the rows of D,
    ///   for k = 2 ... N - 1, `initializations` times; the partition kept has
    ///   the highest quality q = E[S] / sqrt(V[S]), S the silhouettes of
    ///   Rousseeuw (1987) under the Euclidean distance between rows of D;
    /// - the clusters whose own quality is below the mean are clustered again,
    ///   recursively, when there are more than two of them; the new partition
    ///   is kept if the mean quality of all its clusters exceeds the mean
    ///   quality of the clusters redone (the rule of the authors' code);
    /// - each cluster's return series weights its members by inverse variance
    ///   (the default of the authors' code, A.4).
    ///
    /// Conventions the paper leaves open: fewer than three trials are each
    /// their own cluster; a cluster whose silhouettes have no dispersion (one
    /// member, or members all equally well placed) is never clustered again;
    /// standard deviations divide by n (as numpy does) for the silhouettes
    /// and by n - 1 for the Sharpe ratios. Every trial has the same dates, so
    /// no frequency conversion is needed.
    EffectiveTrials effective_number_of_trials(MatrixView returns, const EffectiveTrialsConfig &config = {}, const RunControl &control = {});

} // namespace quantBacktest

#endif
