#ifndef QUANTBACKTEST_VALIDATION_OVERFITTING_HPP
#define QUANTBACKTEST_VALIDATION_OVERFITTING_HPP

#include "quantBacktest/core/types.hpp"

#include <vector>

namespace quantBacktest
{

    // Correcting a Sharpe ratio for the number of trials (companion, sections
    // 9.1 and 9.3). Sharpe ratios are per period here, not annualised.

    /// Expected maximum of the Sharpe ratios of `trials` independent
    /// strategies of true Sharpe ratio zero, when the Sharpe ratios estimated
    /// across trials have standard deviation `sharpe_deviation`. Bailey and
    /// Lopez de Prado, "The Deflated Sharpe Ratio", Journal of Portfolio
    /// Management 40(5), 2014:
    ///
    ///     sigma [(1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))]
    ///
    /// with g the Euler-Mascheroni constant. Zero for a single trial.
    Real expected_maximum_sharpe(Index trials, Real sharpe_deviation);

    /// Deflated Sharpe Ratio, same reference: the probabilistic Sharpe ratio
    /// (inference/sharpe_inference.hpp) at the threshold above. It is the
    /// probability that the Sharpe ratio retained is positive, given that
    /// `trials` were made.
    Real deflated_sharpe_ratio(Real sharpe, Real skewness, Real kurtosis, Index observations, Index trials, Real sharpe_deviation);

    struct DeflatedSharpe
    {
        /// The configuration with the highest Sharpe ratio, that Sharpe ratio
        /// (per period), and the threshold it is tested against.
        Index best = 0;
        Real sharpe = 0.0;
        Real expected_maximum = 0.0;
        /// N, the number of trials: the columns plus the trials without a
        /// column (`other_trials`). The standard deviation of the Sharpe
        /// ratios, sqrt(V[{SR_n}]), is estimated on the columns only.
        Index trials = 0;
        Index columns = 0;
        Index other_trials = 0;
        Real sharpe_deviation = 0.0;
        /// The probability itself.
        Real deflated_sharpe_ratio = 0.0;
    };

    /// The deflated Sharpe ratio of the best column of a table of returns
    /// (one row per period, one column per configuration tried), every column
    /// counting as one trial. Correlated configurations are fewer independent
    /// trials than their number: the result is then conservative.
    ///
    /// `other_trials` are trials of the same selection whose returns are not
    /// rows of the table (run on another window, issue #739 of
    /// quant-modeling). They raise N in eq. 2 of Bailey and Lopez de Prado
    /// (2014),
    ///
    ///     SR_0 = sqrt(V[{SR_n}]) [(1 - g) Z^-1(1 - 1/N) + g Z^-1(1 - 1/(N e))],
    ///
    /// with N = columns + other_trials, but do not enter V[{SR_n}]: the
    /// variance of the Sharpe ratios is estimated on one sample, the table's
    /// periods, so that it does not mix the sampling noise of windows of
    /// other lengths.
    DeflatedSharpe deflated_sharpe_of_best(MatrixView returns, Index other_trials = 0);

    /// What every place that shows the probability of backtest overfitting says
    /// with it. Measured on simulated returns without any signal (issue #9):
    /// the deviation was 0.17 to 0.21 over the cases tried, and no bootstrap
    /// interval tried had its nominal coverage.
    inline constexpr const char *kBacktestOverfittingWarning =
        "it varies by about 0.2 (one standard deviation) from one sample to another, as measured with 20 configurations without any "
        "signal over 1,000 days in 10 blocks: a single value such as 0.3 does not tell an edge from noise";

    struct BacktestOverfitting
    {
        /// Share of the splits in which the configuration that is best
        /// in-sample ranks below the median out-of-sample. Near one half on
        /// returns without any signal; near zero when one configuration is
        /// really better.
        ///
        /// It is a frequency over splits that share their data: no standard
        /// error is attached to it, and `logits` shows the whole distribution.
        /// It moves a lot from one sample to another: see
        /// `kBacktestOverfittingWarning`, to be shown with it.
        Real probability = 0.0;
        Index splits = 0;
        /// For each split, ln(w / (1 - w)) with w the relative rank
        /// out-of-sample of the in-sample champion (0 worst, 1 best).
        std::vector<Real> logits;
        /// Mean, over the splits, of the champion's Sharpe ratio per period
        /// in-sample and out-of-sample: the performance lost by choosing.
        Real mean_in_sample_sharpe = 0.0;
        Real mean_out_of_sample_sharpe = 0.0;
    };

    /// Probability of backtest overfitting by combinatorially symmetric
    /// cross-validation: Bailey, Borwein, Lopez de Prado and Zhu, "The
    /// Probability of Backtest Overfitting", Journal of Computational Finance
    /// 20(4), 2017. The rows are cut into `blocks` blocks (an even number,
    /// at most 20); every way of taking half of them as in-sample is a split.
    /// Rows beyond a multiple of `blocks` are dropped from the end.
    BacktestOverfitting probability_of_backtest_overfitting(MatrixView returns, Index blocks);

} // namespace quantBacktest

#endif
