#ifndef QUANTBACKTEST_REPORT_STRATEGY_REPORT_HPP
#define QUANTBACKTEST_REPORT_STRATEGY_REPORT_HPP

#include "quantBacktest/construction/capacity.hpp"
#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"
#include "quantBacktest/inference/bootstrap.hpp"
#include "quantBacktest/inference/performance_report.hpp"
#include "quantBacktest/metrics/cost_report.hpp"

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace quantBacktest
{

    // The strategy report of work package B14 (ADR-016): every figure of a
    // run, with its interval and its convention, and every chart as a series
    // of numbers. The engine draws nothing.

    /// A chart as data. `x` holds days since 1970-01-01 when `x_unit` is
    /// "date", plain numbers otherwise. `lower` and `upper`, when not empty,
    /// are the band around `y` at the report's confidence level.
    struct Series
    {
        std::string name;
        std::string x_unit;
        std::vector<Real> x;
        std::vector<Real> y;
        std::vector<Real> lower;
        std::vector<Real> upper;
        std::string unit;
        std::string convention;
    };

    /// A table by columns. A column whose unit is "date" holds days since
    /// 1970-01-01; NaN is an empty cell (a drawdown not recovered yet, a
    /// month outside the data).
    struct TableColumn
    {
        std::string name;
        std::string unit;
        std::vector<Real> values;
    };

    struct Table
    {
        std::string name;
        std::string convention;
        std::vector<TableColumn> columns;
    };

    /// One section of the report. A figure or a chart that cannot be given is
    /// listed in `omitted` with the reason (principle 9), never shown empty.
    struct ReportSection
    {
        std::string name;
        std::vector<NamedEstimate> figures;
        std::vector<Series> charts;
        std::vector<Table> tables;
        std::vector<OmittedMetric> omitted;

        const Estimate *figure(const std::string &figure_name) const noexcept;
        const Series *chart(const std::string &chart_name) const noexcept;
        const Table *table(const std::string &table_name) const noexcept;
    };

    /// A named window, for the crises section: the bounds are included.
    struct NamedWindow
    {
        std::string name;
        Date start = 0;
        Date end = 0;
    };

    /// The reference crises: from the peak to the trough of the S&P 500
    /// each time. The caller may pass its own instead.
    std::vector<NamedWindow> reference_crises();

    /// The ex-ante risk of the run by a factor risk model (ADR-025), computed
    /// by the caller on the holdings of the run (`factor_risk_backtest`).
    struct FactorRiskPath
    {
        /// Dates of the forecasts, among those of the run. A forecast is made
        /// at the close and covers one period.
        std::vector<Date> dates;
        /// Per period, not annualised: NaN where the model does not cover the
        /// book, 0 where the book holds nothing.
        std::vector<Real> volatility;
        /// One row per date: the exposure to each factor, and its contribution
        /// to the volatility. The factors are the market, `industries`
        /// industries, then the styles.
        std::vector<Real> exposures;
        std::vector<Real> factor_contributions;
        std::vector<Real> specific_contribution;
        /// Weights of the book judged, one row per date and one column per
        /// asset: the report compares them with those of the run, and refuses
        /// the risk of another book.
        std::vector<Real> weights;
        /// Dates that `bias` leaves out: a holding without a model, a holding
        /// without a next return.
        Index omitted = 0;
        Index unrealized = 0;
        Index industries = 0;
        std::vector<std::string> factor_names;
        Estimate bias;
        std::string convention;
    };

    /// What the report reads. Every series is aligned with `dates`, the
    /// dates of the run; a per-period series (rates, returns) holds at t the
    /// value of the period that ends on dates[t], and its first entry is not
    /// read.
    struct ReportInputs
    {
        std::span<const Date> dates;
        /// Value of the book, net of everything, at each close.
        std::span<const Real> value;
        /// The same run with no cost, the equal-weight run and the
        /// buy-and-hold run, over the same dates; each may be empty.
        std::span<const Real> gross_value;
        std::span<const Real> equal_weight_value;
        std::span<const Real> buy_and_hold_value;
        /// Simple risk-free rate of each period; empty means zero.
        std::span<const Real> cash_rate;
        /// Returns of a total-return benchmark, or empty.
        std::span<const Real> benchmark;
        /// Exposure of each position at each close, in currency (one row per
        /// date, one column per asset), the costs paid each day and the
        /// day's turnover, as in `BacktestResult`.
        MatrixView exposure;
        std::vector<std::string> asset_names;
        std::span<const Real> costs;
        std::span<const Real> turnover;
        /// From `summarize_costs`, when the caller has it.
        std::optional<CostSummary> cost_summary;
        /// The curves of work package B16, computed by the caller on this
        /// strategy (`capacity_curve`, `cost_sensitivity`), or null. The
        /// report lays them out; it does not run the strategy again. Their
        /// intervals must be at the confidence level of the report.
        const CapacityCurve *capacity = nullptr;
        const CostSensitivity *cost_sensitivity = nullptr;
        /// The ex-ante risk of the book, or null. Its bias statistic must be at
        /// the confidence level of the report.
        const FactorRiskPath *factor_risk = nullptr;
        /// Factor returns, one row per date and one column per factor
        /// (excess or long-short returns), with their names. `market_factor`
        /// is the column of the market excess return, for the timing
        /// regressions; npos if none.
        MatrixView factors;
        std::vector<std::string> factor_names;
        Index market_factor = npos;
        /// The returns of every trial of the research family (ADR-014), one
        /// row per period and one column per trial, or empty. When the table
        /// has one row per period of the run and a cash rate is given, the
        /// tests of multiple testing compare each trial with cash.
        MatrixView trials;
        /// The column of `trials` that is this run, or npos: the run is then
        /// counted as one more test by the haircut Sharpe ratio.
        Index chosen_trial = npos;
        /// Trials of the research family that have no column of `trials`
        /// (run on a window that does not cover the run's periods). They add
        /// to N, the number of trials, in the expected maximum Sharpe ratio,
        /// the deflated Sharpe ratios and the minimum backtest length, and to
        /// the number of tests of the haircut Sharpe ratio (their p-values
        /// drawn from the model of the paper; quant-modeling #767); the
        /// dispersion of the Sharpe ratios stays that of the columns (Bailey
        /// and Lopez de Prado 2014, eq. 2; quant-modeling issue #739). The
        /// clustering of the effective number of trials needs returns on one
        /// window: it stays on the columns, and the report says so.
        Index other_trials = 0;
        std::vector<NamedWindow> crises;
    };

    struct ValidationSettings
    {
        /// Walk-forward: periods to choose on, periods to apply the choice to.
        Index train = 0;
        Index test = 0;
        /// Combinatorial purged cross-validation.
        Index groups = 6;
        Index test_groups = 2;
        Index purge = 0;
        Index embargo = 0;
        /// Blocks of the probability of backtest overfitting (even, at most 20).
        Index blocks = 16;
        /// Largest number of clusters the effective number of trials tries;
        /// zero is N - 1, as in Lopez de Prado and Lewis (2019).
        Index max_clusters = 0;
    };

    struct ReportConfig
    {
        /// The frequency, the confidence level of every interval, the tail of
        /// VaR and ES, and the bootstrap (zero replications leaves out the
        /// figures whose only interval is a bootstrap one).
        PerformanceConfig performance;
        /// Periods of every rolling chart.
        Index rolling_window = 252;
        /// Lags of the autocorrelations and of the Ljung-Box test.
        Index autocorrelation_lags = 10;
        /// Relative risk aversion of the MPPM: 3 in Goetzmann et al. (2007).
        Real mppm_risk_aversion = 3.0;
        /// Charts over time keep this many points per year at most (plus the
        /// first, the last, the minimum and the maximum of each series).
        Real points_per_year = 52.0;
        /// Paths of the simulation of the expected maximum drawdown.
        Index drawdown_paths = 10000;
        /// Assets shown one by one in the weights chart; the rest is summed.
        Index weights_shown = 10;
        /// Newey-West lags of the factor regressions; npos applies
        /// `newey_west_lag_rule`.
        Index newey_west_lags = npos;
        ValidationSettings validation;
    };

    struct StrategyReport
    {
        /// identity (data window and observations only: the rest is the
        /// caller's), headline, wealth, drawdowns, rolling, calendar,
        /// distribution, smoothing, manipulation_proof, exposure, attribution,
        /// costs, crises, validation. Always all of them, in this order.
        std::vector<ReportSection> sections;
        /// Every omission of every section, as "section.figure".
        std::vector<OmittedMetric> omitted;

        const ReportSection *section(const std::string &name) const noexcept;
    };

    StrategyReport strategy_report(const ReportInputs &inputs, const ReportConfig &config, const RunControl &control = {});

    // ---- Building blocks, exposed for their tests ----

    /// Relative tolerance under which two values of a chart count as one
    /// extreme: about 4500 ulps of 1, far above what a change of compiler or
    /// flags moves (#84: 3e-16 on a gross exposure of 1), far below a
    /// difference a reader of the chart could see.
    inline constexpr Real kChartExtremeTolerance = 1e-12;

    /// The indices a chart over time keeps: the last period of every bucket
    /// of ceil(periods_per_year / points_per_year) periods, the first and
    /// the last period, and for the minimum and the maximum of `y` (NaN
    /// ignored) the first period within kChartExtremeTolerance of each
    /// (relative, or absolute below 1). Increasing.
    std::vector<Index> sample_indices(std::span<const Real> y, Real periods_per_year, Real points_per_year);

    struct DrawdownEpisode
    {
        /// Indices into the value path: the high before the fall, the low,
        /// and the first period back at the high (npos if not yet).
        Index peak = 0;
        Index trough = 0;
        Index recovery = npos;
        /// V[trough] / V[peak] - 1: negative.
        Real depth = 0.0;
    };

    /// Every drawdown episode of a value path, deepest first; ties keep the
    /// order of time.
    std::vector<DrawdownEpisode> drawdown_episodes(std::span<const Real> values);

    struct ExpectedDrawdown
    {
        /// Mean of the maximum drawdown of the log value over the simulated
        /// paths, and its Monte Carlo standard error.
        Real mean = 0.0;
        Real standard_error = 0.0;
        /// Share of the paths whose maximum drawdown is at least `observed`.
        Real exceedance = 0.0;
    };

    /// Maximum drawdown of X[t] = X[t-1] + drift + volatility Z[t], X[0] = 0,
    /// over `periods` steps: a Gaussian random walk, the discrete reading of
    /// the Brownian motion of Magdon-Ismail, Atiya, Pratap and Abu-Mostafa,
    /// "On the Maximum Drawdown of a Brownian Motion", Journal of Applied
    /// Probability 41(1), 2004, observed once a period as a backtest is.
    /// Path p draws from stream p of `seed`: the result does not depend on
    /// `threads`.
    ExpectedDrawdown expected_max_drawdown(Real drift, Real volatility, Index periods, Real observed, Index paths, std::uint64_t seed,
                                           Index threads, const RunControl &control = {});

    /// Ljung and Box, "On a Measure of Lack of Fit in Time Series Models",
    /// Biometrika 65(2), 1978: Q = T (T + 2) sum_k rho_k^2 / (T - k), chi-square
    /// with `lags` degrees of freedom under no autocorrelation. Returns the
    /// p-value.
    Real ljung_box_p_value(std::span<const Real> autocorrelations, Index observations);

    /// Sample autocorrelations of lags 1 to `lags`, with the mean removed and
    /// the n denominator (Box and Jenkins).
    std::vector<Real> autocorrelations(std::span<const Real> x, Index lags);

    /// Getmansky, Lo and Makarov, "An Econometric Model of Serial Correlation
    /// and Illiquidity in Hedge Fund Returns", Journal of Financial Economics
    /// 74(3), 2004, eq. (80), after Lo (2002): the factor that turns a
    /// per-period Sharpe ratio into one over q periods,
    ///
    ///     eta(q) = q / sqrt(q + 2 sum_{k=1}^{q-1} (q - k) rho_k)
    ///
    /// with rho_k zero beyond the autocorrelations given. sqrt(q) without any.
    Real sharpe_time_aggregation(std::span<const Real> autocorrelations, Real q);

    /// The manipulation-proof performance measure of Goetzmann, Ingersoll,
    /// Spiegel and Welch, "Portfolio Performance Manipulation and
    /// Manipulation-proof Performance Measures", Review of Financial Studies
    /// 20(5), 2007, eq. (18):
    ///
    ///     Theta = 1 / ((1 - rho) dt) ln( (1/T) sum_t [(1 + r_t) / (1 + rf_t)]^(1 - rho) )
    ///
    /// with dt = 1 / periods_per_year: an annualised certainty-equivalent
    /// excess return, in log terms. `returns` and `cash_rate` are aligned.
    Real mppm(std::span<const Real> returns, std::span<const Real> cash_rate, Real risk_aversion, Real periods_per_year);

} // namespace quantBacktest

#endif
