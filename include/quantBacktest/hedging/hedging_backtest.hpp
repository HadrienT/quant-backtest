#ifndef QUANTBACKTEST_HEDGING_HEDGING_BACKTEST_HPP
#define QUANTBACKTEST_HEDGING_HEDGING_BACKTEST_HPP

#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/core/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace quantBacktest
{

    // The hedging backtest of the companion, section 11, in a simulated world
    // (section 11.5; Hull and Suo, "A Methodology for Assessing Model Risk and
    // Its Application to the Implied Volatility Function Model", Journal of
    // Financial and Quantitative Analysis 37(2), 2002): the market follows a
    // known model, an option is bought and delta-hedged with another one, and
    // what is left in the P&L is measured. It needs no history of option
    // prices, and the truth is known.
    //
    // This is the only module that prices with the quantModeling library.
    // Nothing of that library appears here: the interface is plain data.

    /// Heston (1993) variance process: dv = kappa (theta - v) dt + xi sqrt(v) dW,
    /// correlated by rho with the Brownian motion of the spot.
    struct HestonParameters
    {
        Real v0 = 0.04;
        Real kappa = 1.5;
        Real theta = 0.04;
        Real xi = 0.3;
        Real rho = -0.6;
    };

    /// Jumps of the spot, added to the diffusion of either world: at rate
    /// `intensity`, the spot is multiplied by Y, ln Y ~ N(mean, deviation^2)
    /// (Merton, "Option Pricing When Underlying Stock Returns Are
    /// Discontinuous", Journal of Financial Economics 3, 1976). With Heston it
    /// is the model of Bates ("Jumps and Stochastic Volatility", Review of
    /// Financial Studies 9(1), 1996). Their mean effect is taken off the drift.
    /// The market prices them as they occur: no premium for the risk of jump.
    struct JumpParameters
    {
        Real intensity = 0.0; ///< jumps per year; 0: none
        Real mean = 0.0;      ///< mean of ln Y
        Real deviation = 0.0; ///< standard deviation of ln Y
    };

    enum class WorldKind
    {
        BlackScholes,
        Heston,
    };

    /// The model the market really follows. Rates are continuous, per year.
    struct SimulatedWorld
    {
        WorldKind kind = WorldKind::BlackScholes;
        Real spot = 100.0;
        Real rate = 0.0;
        Real dividend_yield = 0.0;
        /// Realised volatility of the Black-Scholes world.
        Real volatility = 0.2;
        HestonParameters heston;
        /// None by default. The volatility of the world is that of the diffusion.
        JumpParameters jumps;
        /// Simulation steps inside each step of the path, for Heston: each
        /// hedging interval, unless `HedgingConfig::path_steps` is given.
        Index substeps = 8;
    };

    /// A European vanilla option; the maturity is in years.
    struct HedgedOption
    {
        Real strike = 100.0;
        Real maturity = 1.0;
        bool is_call = true;
    };

    /// The delta the option is hedged with (section 11.4).
    enum class HedgeKind
    {
        /// Black-Scholes delta at one fixed volatility, `hedge_volatility`.
        /// The option is bought and marked at that same volatility: the
        /// experiment of the fundamental formula of section 11.1.
        BlackScholesFixed,
        /// Black-Scholes delta at the implied volatility of the day,
        /// recalibrated on the day's market price ("sticky strike").
        BlackScholesImplied,
        /// The same plus vega times the slope of the smile in strike: the
        /// local-volatility rule of thumb of Derman, "Regimes of Volatility",
        /// 1999. It is not a recalibrated Dupire model: `LocalVolatility` is.
        SkewAdjusted,
        /// The delta of the local-volatility model of Dupire ("Pricing with a
        /// Smile", Risk 7(1), 1994), recalibrated on each date on the whole
        /// smile of the world and frozen for the derivative in the spot: the
        /// hedge tested by Dumas, Fleming and Whaley, "Implied Volatility
        /// Functions: Empirical Tests", Journal of Finance 53(6), 1998, and by
        /// Hull and Suo (2002). The smile is read without error, at every
        /// strike and maturity: what is tested is the model, not a fit. With
        /// hedging options, the gamma is the model's; the vega is that of
        /// Black-Scholes, which is the derivative of a recalibrated vanilla
        /// price in a parallel move of the implied volatilities.
        LocalVolatility,
        /// Hull and White, "Optimal Delta Hedging for Options", Journal of
        /// Banking and Finance 82, 2017: the Black-Scholes delta plus
        /// vega / (S sqrt(T)) (a + b delta + c delta^2), with coefficients
        /// estimated on data (`fit_minimum_variance_delta`).
        MinimumVariance,
        /// The minimum-variance delta of the model the world follows: the
        /// Black-Scholes delta at the true volatility, or under Heston
        /// dC/dS + rho xi / S dC/dv. With jumps, the shares that minimise the
        /// variance of the hedged position over the next instant, jumps
        /// included (the quadratic hedging of Cont and Tankov, "Financial
        /// Modelling with Jump Processes", 2004, chapter 10; derived here):
        /// (v dC/dS + rho xi v / S dC/dv + lambda E[(C(SY) - C)(Y - 1)] / S) /
        /// (v + lambda E[(Y - 1)^2]), v being the variance of the diffusion.
        TrueModel,
    };

    struct MinimumVarianceCoefficients
    {
        Real a = 0.0;
        Real b = 0.0;
        Real c = 0.0;
        /// The type of the options they were estimated on: true for calls. A
        /// hedge refuses them without it, or when it is not the type of the
        /// hedged option.
        std::optional<bool> is_call;
    };

    /// The Greeks that options bring to zero at each rebalancing, next to the
    /// delta, which the underlying brings to zero (Hull, "Options, Futures, and
    /// Other Derivatives", 11th edition, sections 19.6 and 19.8). One hedging
    /// option is needed for each.
    enum class NeutralGreeks
    {
        /// Delta only: no hedging option.
        None,
        Gamma,
        Vega,
        GammaVega,
    };

    /// Who holds the position. Both hedge the same way, with opposite trades,
    /// and both pay the costs: without costs, one's P&L is minus the other's.
    enum class HedgingSide
    {
        Buyer,
        Seller,
    };

    struct HedgingConfig
    {
        SimulatedWorld world;
        HedgedOption option;
        HedgingSide side = HedgingSide::Buyer;
        HedgeKind hedge = HedgeKind::BlackScholesImplied;
        /// For BlackScholesFixed only.
        Real hedge_volatility = 0.0;
        /// For MinimumVariance only, estimated on options of the type (call or
        /// put) of the hedged one. A hedging option of the other type is
        /// corrected at the delta of its counterpart by put-call parity.
        MinimumVarianceCoefficients coefficients;
        /// For LocalVolatility only: the shortest maturity quoted, in years. The
        /// hedger reads the smile of the world from there on; before it, the
        /// implied volatility at each log-moneyness is that of this maturity (of
        /// the option's expiry if it is nearer). 0: every maturity is read. A
        /// world with jumps needs it positive: there the local variance off the
        /// money grows as one over the maturity when it falls to zero (Friz,
        /// Gerhold and Yor, "How to make Dupire's local volatility work with
        /// jumps", 2013, equation 1.2), and the frozen surface has no delta at
        /// the spot it was calibrated on.
        Real shortest_quoted_maturity = 0.0;
        /// Number of rebalancings over the life of the option, equally
        /// spaced: 252 a year is daily.
        Index rebalances = 0;
        /// Dates the paths are drawn on, a multiple of `rebalances`; 0: the
        /// rebalancing dates. Runs with the same seed, paths and `path_steps`
        /// see the same market whatever their `rebalances`, so that their
        /// differences come from the frequency and not from the draws.
        Index path_steps = 0;
        Index paths = 0;
        std::uint64_t seed = 0;
        /// The result does not depend on it.
        Index threads = 1;
        /// Proportional cost of each trade in the underlying.
        Real cost_rate = 0.0;
        Real confidence = 0.95;

        /// Options held against the hedged one, as many as `neutralize` has
        /// Greeks. They trade at the price of the simulated world, whatever the
        /// hedger's model; the quantities come from the Greeks of the hedger's
        /// model, `hedge`. A Black-Scholes hedger reads the implied volatility
        /// of each option: neutralising its vega assumes that they all move by
        /// the same amount (Hull, section 19.8), which a Heston world does not
        /// do. None may expire before the hedged option: they are
        /// held until then, sold back at that date (or settled if they expire
        /// on it), and never rolled.
        std::vector<HedgedOption> hedging_options;
        NeutralGreeks neutralize = NeutralGreeks::None;
        /// Largest quantity of one hedging option held for one option hedged.
        /// To be given with hedging options. A rebalancing that would need more
        /// keeps the quantities of the day before, and is counted.
        Real max_option_position = 0.0;
        /// Cost of each trade in a hedging option, as a fraction of its price:
        /// half of the relative bid-ask spread.
        Real option_cost_rate = 0.0;
        /// The tail of `HedgingMargins`, as a probability of loss.
        Real loss_probability = 0.05;
    };

    /// What to add to the fair price, for the seller, or to take off it, for
    /// the buyer, so that the P&L left by the hedge is acceptable. An amount at
    /// inception, in currency, placed at the risk-free rate until the maturity,
    /// which shifts the P&L without changing the hedge. Three meanings of
    /// "acceptable", all read on the simulated paths.
    struct HedgingMargins
    {
        /// The mean P&L is zero: it pays the costs, and no risk.
        Estimate break_even;
        /// The P&L is negative with probability `loss_probability` (the
        /// value-at-risk of the hedged position). The interval is that of the
        /// order statistics, which assumes no law.
        Estimate loss_probability;
        /// The mean of the worst `loss_probability` of the outcomes is zero:
        /// the expected shortfall (Artzner, Delbaen, Eber and Heath, "Coherent
        /// Measures of Risk", Mathematical Finance 9(3), 1999).
        Estimate expected_shortfall;
    };

    /// The decomposition of section 11.7, with the Black-Scholes greeks of the
    /// previous rebalancing date at the volatility the option is marked at.
    /// Each term is summed over the life of the option; the estimates are
    /// their means over the paths. The five terms add up to the change of the
    /// option's value.
    struct PnlExplanation
    {
        Estimate delta;
        Estimate gamma;
        Estimate theta;
        Estimate vega;
        Estimate unexplained;
        /// Standard deviation, per rebalancing interval, of the unexplained
        /// part and of the change of the option's value it is a part of.
        Real unexplained_step_deviation = 0.0;
        Real option_step_deviation = 0.0;
    };

    /// What the hedging options did. Quantities are signed as they are held:
    /// negative for an option sold.
    struct OptionHedge
    {
        /// Quantity of each hedging option at inception, and its price then.
        std::vector<Real> initial_quantities;
        std::vector<Real> initial_prices;
        /// Largest absolute quantity held, over all paths and dates.
        Real largest_quantity = 0.0;
        /// Largest absolute gamma and vega left in the book right after a
        /// rebalancing, over all paths and dates, in the hedger's model (vega:
        /// per unit of volatility, or of variance for the true Heston model).
        /// The dates on which the quantities were kept count: rounding when
        /// there is none (`kept_fraction` = 0), the exposure left open
        /// otherwise. NaN for a Greek that is not neutralised.
        Real largest_net_gamma = 0.0;
        Real largest_net_vega = 0.0;
        /// Rebalancing dates, over all paths, on which the quantities of the day
        /// before were kept: the hedging options had no gamma or vega left, or
        /// were collinear (`singular_steps`); or they would have exceeded
        /// `max_option_position` (`limited_steps`). The delta of the whole book
        /// is still brought to zero.
        Index singular_steps = 0;
        Index limited_steps = 0;
        /// The two together, as a fraction of the rebalancing dates of all
        /// paths, inception included: how often the hedge asked for was not the
        /// one held.
        Real kept_fraction = 0.0;
        /// Costs paid over the life of the option, in currency, at the dates
        /// they are paid.
        Estimate share_costs;
        Estimate option_costs;
        /// `PnlExplanation` of the hedging options held: the same five terms,
        /// which add up to the change of value of these positions.
        PnlExplanation explanation;
        /// Root mean square of the hedging error of one interval: the change of
        /// the hedged position in excess of the risk-free rate.
        Real step_error_deviation = 0.0;
    };

    /// Position: one option bought, hedged by selling delta shares, cash at
    /// the risk-free rate, and the hedging options if any; for the seller, the
    /// opposite of each. The P&L is at maturity, in currency: payoff - hedge +
    /// cash, zero for a perfect hedge of a fairly priced option.
    struct HedgingResult
    {
        /// Price paid for the option.
        Real premium = 0.0;
        /// Volatility the option is marked at at inception, and its
        /// Black-Scholes vega then, per unit of volatility: a margin divided by
        /// it is, to first order, a margin in volatility.
        Real inception_volatility = 0.0;
        Real inception_vega = 0.0;
        /// Mean and standard deviation of the P&L over the paths, with their
        /// Monte-Carlo standard errors. The standard deviation is the main
        /// criterion (section 11.3).
        Estimate mean;
        Estimate standard_deviation;
        Real skewness = 0.0;
        Real kurtosis = 0.0;
        /// Quantiles of the P&L at 1 %, 5 %, 95 % and 99 %.
        Real quantile_01 = 0.0;
        Real quantile_05 = 0.0;
        Real quantile_95 = 0.0;
        Real quantile_99 = 0.0;
        /// First-order autocorrelation of the hedging error of each interval
        /// (change of the hedged position in excess of the risk-free rate),
        /// pooled over paths.
        Real step_error_autocorrelation = 0.0;

        /// The noise floor of discrete hedging (Derman and Kamal, "When You
        /// Cannot Hedge Continuously", 1999): sqrt(pi / 4) vega sigma / sqrt(N)
        /// at inception. A difference between two hedges only means something
        /// next to it. It is the floor of a hedge by the underlying alone.
        Real discretisation_noise = 0.0;

        /// Costs of all the trades, hedging options included, carried to the
        /// maturity at the risk-free rate: what they take off the P&L.
        Estimate costs;
        HedgingMargins margins;

        /// For BlackScholesFixed: the mean over the paths of the integral of
        /// section 11.1, sum of e^{r(T-t)} (1/2) Gamma S^2 (sigma_t^2 -
        /// sigma_hedge^2) dt, which the mean P&L must match. With jumps, the
        /// integral of e^{r(T-t)} lambda E[C(SY) - C - delta S (Y - 1)] dt is
        /// added, C and delta being those of the hedging volatility.
        std::optional<Estimate> gamma_integral;

        /// Of the change of value of the hedged option alone, whoever holds it;
        /// `option_hedge` has the hedging options'.
        PnlExplanation explanation;

        /// With hedging options only.
        std::optional<OptionHedge> option_hedge;

        /// For LocalVolatility: root mean square and largest absolute value,
        /// over the dates of all paths on which it was calibrated, of the model's
        /// price of the hedged option minus the world's, in currency. It is what
        /// the calibration and the finite differences leave; the position is
        /// marked at the world's price.
        std::optional<Real> repricing_error;
        std::optional<Real> largest_repricing_error;

        /// One value per path.
        std::vector<Real> pnl;
        /// Rebalancing dates, over all paths, on which no implied volatility
        /// could be read: the option was worth its intrinsic value, to the
        /// accuracy of the pricer. It is then hedged as the forward it has
        /// become (or not at all), and marked at the last volatility read.
        Index uncalibrated_steps = 0;

        std::string convention;
    };

    /// Throws `Error` on an inconsistent configuration, `Cancelled` if asked
    /// to stop.
    HedgingResult run_hedging_backtest(const HedgingConfig &config, const RunControl &control = {});

    /// Several hedges of one option on the same paths, in one call: the paths are
    /// drawn once, and each price of the world is computed once whatever the
    /// number of runs that read it.
    struct HedgingBatch
    {
        /// They share the world, the hedged option, the seed, the paths, the
        /// threads and the dates the paths are drawn on (`path_steps`, or
        /// `rebalances` without it). All the rest is free.
        std::vector<HedgingConfig> runs;
        /// Estimates the minimum-variance delta first, on paths of another seed
        /// and on the same prices, for the runs that hedge with it: their
        /// `coefficients` are not read. The estimates are those of
        /// fit_minimum_variance_delta() for the same `path_steps`.
        struct Fit
        {
            std::uint64_t seed = 0;
            Index rebalances = 0;
        };
        std::optional<Fit> fit;
    };

    struct HedgingBatchResult
    {
        /// In the order of the runs, each that of run_hedging_backtest() to the
        /// accuracy of the prices (kTableTolerance of hedging/shared_smile.hpp):
        /// a table is built where the runs together read enough prices.
        std::vector<HedgingResult> results;
        /// With `fit` only.
        std::optional<MinimumVarianceCoefficients> coefficients;
    };
    HedgingBatchResult run_hedging_batch(const HedgingBatch &batch, const RunControl &control = {});

    /// The table of section 11.3: several options hedged in one world, and the
    /// hedging error of one interval by moneyness and by time left.
    struct HedgingBucketsConfig
    {
        /// The world, the hedge, the paths, the seed, the threads, the cost and
        /// the confidence. Its `option` and `rebalances` are not read, and it
        /// takes no hedging options and no `path_steps`.
        HedgingConfig base;
        /// The options followed. All see the same paths.
        std::vector<HedgedOption> options;
        /// Rebalancing dates per year, the same interval for all options: the
        /// life of each must be a whole number of intervals.
        Real dates_per_year = 0.0;
        /// Edges of the buckets, strictly increasing, at least two of each. In
        /// strike over forward of the option's expiry, lower edge included; in
        /// years left, upper edge included. Both are read at the start of the
        /// interval, so an option changes bucket as it lives.
        std::vector<Real> moneyness_edges;
        std::vector<Real> maturity_edges;
    };

    /// The errors of one bucket: the change of the hedged position over one
    /// interval, in excess of the risk-free rate, in currency, for one option
    /// bought. The errors of one path are not independent (one option on two
    /// dates, two options on one date), so the standard errors are clustered by
    /// path.
    struct HedgingBucket
    {
        Real moneyness_lower = 0.0;
        Real moneyness_upper = 0.0;
        Real maturity_lower = 0.0;
        Real maturity_upper = 0.0;
        /// Intervals in the bucket, and paths they come from.
        Index observations = 0;
        Index paths = 0;
        /// Fewer than four paths give no interval: everything below is NaN.
        Estimate mean;
        Estimate standard_deviation;
        Real skewness = 0.0;
        Real kurtosis = 0.0;
        Real quantile_01 = 0.0;
        Real quantile_05 = 0.0;
        Real quantile_95 = 0.0;
        Real quantile_99 = 0.0;
        /// Of the errors of one option on two dates in a row, both in the bucket.
        Real autocorrelation = 0.0;
        /// Root mean square of Gamma S^2 sigma^2 dt / sqrt(2), at the
        /// Black-Scholes gamma and the implied volatility of the start of each
        /// interval: the standard deviation of (1/2) Gamma (dS^2 - sigma^2 S^2
        /// dt), all that a perfect delta leaves in a Black-Scholes world. Summed
        /// over a life it is the noise floor of section 11.2.
        Real discretisation_noise = 0.0;
        /// Mean price of the options at the start of the intervals.
        Real mean_price = 0.0;
    };

    struct HedgingBuckets
    {
        /// By maturity, then by moneyness; empty buckets included.
        std::vector<HedgingBucket> buckets;
        /// Intervals that fall in no bucket.
        Index outside = 0;
        Index uncalibrated_steps = 0;
        std::string convention;
    };

    /// Throws `Error` on an inconsistent configuration, `Cancelled` if asked to
    /// stop.
    HedgingBuckets run_hedging_buckets(const HedgingBucketsConfig &config, const RunControl &control = {});

    /// Estimates the coefficients of the minimum-variance delta on simulated
    /// paths of the world, by least squares of the change of the option's
    /// price left by a Black-Scholes delta hedge on vega / (S sqrt(T)) dS
    /// times 1, delta and delta squared (Hull and White 2017, equation 5).
    /// Uses `world`, `option`, `rebalances`, `path_steps`, `paths`, `seed` and
    /// `threads` of the configuration, not its hedging options. The result holds the type
    /// of `option`. Estimate on one seed and hedge on another.
    MinimumVarianceCoefficients fit_minimum_variance_delta(const HedgingConfig &config, const RunControl &control = {});

} // namespace quantBacktest

#endif
