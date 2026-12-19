#ifndef QUANTBACKTEST_VALIDATION_MULTIPLE_TESTING_HPP
#define QUANTBACKTEST_VALIDATION_MULTIPLE_TESTING_HPP

#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/inference/bootstrap.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace quantBacktest
{

    // Tests over every trial of a research family (companion, section 9.3;
    // ADR-014). The table of returns has one row per period and one column
    // per trial; every procedure resamples its rows with the stationary
    // bootstrap of inference/bootstrap.hpp, the same index draws for every
    // trial, which keeps their dependence.

    // ---- Data snooping: does a trial beat the benchmark? ----

    struct RealityCheck
    {
        /// The trial with the highest mean relative performance, and
        /// V = max_k sqrt(n) f_k with f_k = mean(trial_k - benchmark).
        Index best = 0;
        Real statistic = 0.0;
        /// Share of the bootstrap statistics max_k sqrt(n) (f*_k - f_k) above
        /// V: the probability, when no trial beats the benchmark, that the
        /// best of them looks as good as it does.
        Real p_value = 0.0;
    };

    struct SuperiorPredictiveAbility
    {
        /// T = max(max_k sqrt(n) d_k / omega_k, 0).
        Real statistic = 0.0;
        /// The p-values of the three null means: liberal (min(d_k, 0)),
        /// consistent (d_k kept when sqrt(n) d_k / omega_k <= -sqrt(2 ln ln n),
        /// zero otherwise) and upper (zero, the least favourable point).
        /// p_lower <= p_consistent <= p_upper; Hansen recommends the
        /// consistent one.
        Real p_lower = 0.0;
        Real p_consistent = 0.0;
        Real p_upper = 0.0;
        /// omega_k / sqrt(n): the standard error of each mean relative
        /// performance, zero for a trial identical to the benchmark (left out
        /// of the test).
        std::vector<Real> standard_errors;
    };

    struct StepM
    {
        /// Trials whose mean relative performance is declared positive, with
        /// the familywise error rate controlled at `level`, in the order of
        /// their rejection; and the critical value of each step on the
        /// studentized scale. The first step alone is White's reality check
        /// used as a joint confidence region.
        std::vector<Index> rejected;
        std::vector<Real> critical_values;
        Real level = 0.0;
        /// z_k = d_k / se_k, the statistic each trial is ranked by.
        std::vector<Real> t_statistics;
    };

    struct DataSnooping
    {
        Index trials = 0;
        Index observations = 0;
        RealityCheck reality_check;
        SuperiorPredictiveAbility superior_predictive_ability;
        StepM stepm;
    };

    /// d_{k,t} = trial_k(t) - benchmark(t): positive is better. An empty
    /// benchmark is zero (returns already in excess of it).
    ///
    /// - Reality check of White, "A Reality Check for Data Snooping",
    ///   Econometrica 68(5), 2000, p. 1103 and p. 1110: the statistic is not
    ///   studentized, the bootstrap is recentred at f_k.
    /// - Superior predictive ability of Hansen, "A Test for Superior
    ///   Predictive Ability", Journal of Business & Economic Statistics
    ///   23(4), 2005, section 2.4: omega_k^2 is his closed form for the
    ///   variance under the stationary bootstrap,
    ///       gamma_0 + 2 sum_{i=1}^{n-1} kappa(n, i) gamma_i,
    ///       kappa(n, i) = (n - i)/n (1 - q)^i + i/n (1 - q)^(n - i),
    ///   with q = 1 / mean_block_length and gamma_i the autocovariances
    ///   divided by n; p-values count bootstrap statistics strictly above.
    /// - StepM of Romano and Wolf, "Stepwise Multiple Testing as Formalized
    ///   Data Snooping", Econometrica 73(4), 2005, algorithms 4.1 and 4.2,
    ///   studentized (the basic version is too liberal on time series, their
    ///   section 6), with theta* = d_k (their remark 3.4). The standard error
    ///   is Hansen's omega_k / sqrt(n), the same on every resample: first
    ///   order valid by their footnote 22.
    DataSnooping data_snooping(MatrixView trials, std::span<const Real> benchmark, Real level, const BootstrapConfig &bootstrap,
                               const RunControl &control = {});

    // ---- Model confidence set ----

    enum class ConfidenceSetStatistic
    {
        /// T_max = max_i t_i., eliminating argmax_i t_i.
        maximum,
        /// T_R = max_{i,j} |t_ij|, eliminating argmax_i sup_j t_ij.
        range,
    };

    struct ModelConfidenceSet
    {
        /// MCS p-value of each model: the running maximum of the p-values of
        /// the tests up to its elimination; one for the last model left.
        std::vector<Real> p_values;
        /// Models in the order they were eliminated, the last one surviving.
        std::vector<Index> elimination_order;
        /// The models whose MCS p-value is at least `level`: the set that
        /// contains the best model with probability 1 - level, in the
        /// limit.
        std::vector<Index> included;
        Real level = 0.0;
    };

    /// Model confidence set of Hansen, Lunde and Nason, "The Model
    /// Confidence Set", Econometrica 79(2), 2011: definitions 2 and 4 (pp.
    /// 459 and 462) and the statistics of section 3.1.2 (p. 465). `losses`
    /// has one row per period and one column per model; a smaller loss is
    /// better (pass minus the returns to rank trials by return). The
    /// variances of the mean loss differentials are the bootstrap ones, and
    /// the bootstrap statistics are recentred at the sample values, as in
    /// their section 3.2.3; the paper leaves the resampling scheme open, the
    /// stationary bootstrap is used here, with the same draws at every step.
    ModelConfidenceSet model_confidence_set(MatrixView losses, Real level, ConfidenceSetStatistic statistic, const BootstrapConfig &bootstrap,
                                            const RunControl &control = {});

    // ---- Adjusting p-values for the number of tests ----

    enum class PValueAdjustment
    {
        /// Familywise error rate: min(m p, 1).
        bonferroni,
        /// Familywise error rate, step-down: Holm (1979).
        holm,
        /// False discovery rate, independent or positively dependent tests:
        /// Benjamini and Hochberg (1995), and Benjamini and Yekutieli (2001),
        /// theorem 1.2.
        benjamini_hochberg,
        /// False discovery rate under any dependence: Benjamini and
        /// Yekutieli (2001), theorem 1.3, with c(m) = sum_{i<=m} 1/i.
        benjamini_yekutieli,
    };

    /// Adjusted p-values, in the order given: a test is rejected at level
    /// alpha when its adjusted p-value is at most alpha. For the step-up
    /// procedures, the cumulative minimum from the largest p-value down of
    /// c m p_(i) / i, capped at one.
    std::vector<Real> adjusted_p_values(std::span<const Real> p_values, PValueAdjustment method);

    // ---- Haircut Sharpe ratio ----

    struct HaircutAdjustment
    {
        /// The p-value adjusted for the number of tests, the annualised
        /// Sharpe ratio it corresponds to, and (corrected - haircut) /
        /// corrected.
        Real p_value = 0.0;
        Real sharpe = 0.0;
        Real haircut = 0.0;
    };

    struct HaircutSharpe
    {
        /// The annualised Sharpe ratio given, and after the correction of
        /// its annualisation for first-order autocorrelation.
        Real sharpe = 0.0;
        Real corrected_sharpe = 0.0;
        /// t = corrected sharpe * sqrt(observations / periods per year), and
        /// its two-sided p-value under Student's t with observations - 1
        /// degrees of freedom.
        Real t_statistic = 0.0;
        Real p_value = 0.0;
        Index tests = 0;
        HaircutAdjustment bonferroni;
        HaircutAdjustment holm;
        HaircutAdjustment bhy;
        /// The mean of the three adjusted p-values, mapped back.
        HaircutAdjustment average;
    };

    struct HaircutConfig
    {
        Index observations = 0;
        Real periods_per_year = 12.0;
        /// First-order autocorrelation of the returns: the annualised Sharpe
        /// ratio is corrected as in Lo, "The Statistics of Sharpe Ratios",
        /// Financial Analysts Journal 58(4), 2002, with q = periods per year.
        Real autocorrelation = 0.0;
        /// Total number of tests, the one tested included.
        Index tests = 1;
        /// Average correlation of the other tests, for their simulation.
        Real correlation = 0.2;
        Index simulations = 5000;
        std::uint64_t seed = 0;
        Index threads = 1;
    };

    /// Haircut Sharpe ratio of Harvey and Liu, "Backtesting", Journal of
    /// Portfolio Management 42(1), 2015 (eqs. 3 to 5 and appendix): the
    /// p-value of the Sharpe ratio is adjusted for the number of tests by
    /// Bonferroni, Holm and BHY, and turned back into a Sharpe ratio.
    ///
    /// Holm and BHY need the p-values of the other tests. They are simulated
    /// as in the paper's appendix, from the model of Harvey, Liu and Zhu
    /// (2016, table 5 panel A, reproduced as exhibit 7): with probability p0
    /// a test has no effect, otherwise its monthly mean is exponential of mean
    /// lambda; volatility 15 % a year; the t-statistics have the average
    /// correlation given (p0 and lambda interpolated linearly in it), over
    /// 240 months: the paper does not give the length, and 240, the sample of
    /// Harvey, Liu and Zhu, is the one that reproduces its exhibit 5. The
    /// adjusted p-value is the median over the simulations. BHY follows the
    /// paper's recursion, which starts from p_(M) itself.
    HaircutSharpe haircut_sharpe_ratio(Real annual_sharpe, const HaircutConfig &config, const RunControl &control = {});

    /// The same with the p-values of the other tests given, when the trials
    /// are known (ADR-014), and `unobserved` more tests that were made but
    /// have no p-value here (a trial of the family run on another window).
    ///
    /// The number of tests of the paper is every strategy tried: "assuming
    /// that N other strategies have been tried", the N + 1 p-values are
    /// adjusted together (Harvey and Liu 2015, "Sharpe Ratio Adjustment for a
    /// New Strategy", p. 8). Hence M = 1 + given + unobserved for the three
    /// adjustments, and `config.tests` is not read. The p-values not observed
    /// are drawn from the model above, as the paper draws those it does not
    /// see, and the median over the simulations is taken; with none, nothing
    /// is simulated.
    HaircutSharpe haircut_sharpe_ratio(Real annual_sharpe, const HaircutConfig &config, std::span<const Real> other_p_values, Index unobserved = 0,
                                       const RunControl &control = {});

    // ---- Minimum backtest length ----

    /// Years of data under which the best of `trials` strategies of no skill
    /// reaches an annualised in-sample Sharpe ratio of `annual_sharpe` on
    /// average: Bailey, Borwein, Lopez de Prado and Zhu, "Pseudo-Mathematics
    /// and Financial Charlatanism", Notices of the AMS 61(5), 2014, theorem 2
    /// (eq. 6):
    ///
    ///     ((1 - g) Z^-1[1 - 1/N] + g Z^-1[1 - 1/(N e)])^2 / SR^2
    ///
    /// with g the Euler-Mascheroni constant. Zero for a single trial.
    Real minimum_backtest_length(Index trials, Real annual_sharpe);

} // namespace quantBacktest

#endif
