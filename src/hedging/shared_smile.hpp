#ifndef QUANTBACKTEST_HEDGING_SHARED_SMILE_HPP
#define QUANTBACKTEST_HEDGING_SHARED_SMILE_HPP

// Private to hedging/: the prices of one simulated world on the dates of a
// run, with what does not depend on the path computed once (issue #127).

#include "quantBacktest/core/run_control.hpp"
#include "quantBacktest/hedging/hedging_backtest.hpp"

#include "quantModeling/engines/analytic/heston_cos.hpp"

#include <atomic>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace quantBacktest
{

    /// European options in a world whose log return has a characteristic
    /// function affine in the instantaneous variance v of the date (Heston 1993,
    /// with or without jumps, and Merton's world, of a constant v):
    ///   E[exp(iu ln(S_T / F_T))] = E(u) exp(D(u) v).
    /// All the paths of a run stand at the same distance from the maturity on a
    /// date, so E and D are computed once per date, and a path pays one
    /// exponential per term of the series.
    ///
    /// The series is the COS method of Fang and Oosterlee (2008), with the range
    /// and the largest number of terms of quantModeling. The range
    /// depends on v: the axis of v is cut into bands, and a band takes a range
    /// that holds those of its two ends.
    ///
    /// A price depends on the arguments of the call only: neither on the calls
    /// before it nor on the thread.
    ///
    /// When many prices are wanted on a date, tabulate() replaces the series by a
    /// table of it. The undiscounted put in units of its strike is then a smooth
    /// function of two numbers, ln(F / K) and v, read on Chebyshev polynomials
    /// (Gass, Glau, Mahlstedt and Mair, "Chebyshev interpolation for parametric
    /// option pricing", Finance and Stochastics 22, 2018). A piece of the table
    /// whose last coefficients are not below kTableTolerance is cut in two; what
    /// stays above it after the last cut is left to the series, as is a price
    /// that falls outside the pieces.
    class SharedSmile
    {
      public:
        /// `maturities`: the times to maturity, in years, whose coefficients are
        /// kept. Any other can be asked for, and is computed at each call. Keeps
        /// a reference to `world`. `widening`: variance of a Gaussian added to the
        /// log return, its mean keeping the forward (what one more jump does).
        SharedSmile(const SimulatedWorld &world, std::vector<Real> maturities, Real widening = 0.0);
        ~SharedSmile();

        /// Prices for each strike, into `out`. `varianceSlope`, if given,
        /// receives the derivative in v of the first one, term by term.
        void prices(Real variance, Real spot, std::span<const Real> strikes, Real ttm, bool is_call, std::span<Real> out, Real *varianceSlope = nullptr) const;

        /// Says that a price will be asked for, for tabulate() to know where a
        /// table pays. From any thread. Without effect at a maturity not kept.
        /// `withSlope`: with the derivative in the variance; asked for without
        /// having been expected, it is summed.
        void expect(Real variance, Real spot, Real strike, Real ttm, bool withSlope = false);

        /// Builds the tables where enough prices are expected. Not while another
        /// thread reads prices. The tables depend on what was expected, not on the
        /// order nor on the number of threads.
        void tabulate(Index threads, const RunControl &control = {});

        /// The last coefficients of a piece of a table are below this, in units of
        /// the discounted strike. They estimate its error and do not bound it: the
        /// tests hold a table to 1e-8 for a strike of 100, 20 times this, which is
        /// what the series itself is held to.
        static constexpr Real kTableTolerance = 5e-12;
        /// The same for the derivative in the variance, per unit of variance: it
        /// enters the delta of the true model times xi / spot.
        static constexpr Real kSlopeTolerance = 1e-7;

      private:
        struct Band;
        struct Table;
        struct Terms;
        struct Slot
        {
            std::once_flag once;
            std::unique_ptr<const Band> band;   // null: over the memory allowed
            std::unique_ptr<const Table> table; // null: the series is summed
        };
        // Equal parts of the range of a band, the first cut of its table.
        static constexpr Index kPanels = 32;

        std::unique_ptr<const Band> build(Index band, Index lowest, Real variance, Real ttm) const;
        std::unique_ptr<const Table> tableOf(const Band &band, Real low, Real high, std::span<const std::atomic<std::uint32_t>> expected, bool withSlope) const;
        static void sumTerms(const Band &band, Real variance, bool withSlope, Terms &terms);
        std::complex<Real> characteristic(const SimulatedWorld &world, Real variance, Real u, Real ttm) const;
        quantModeling::COSGrid gridAt(Real variance, Real ttm) const;
        quantModeling::COSGrid rangeOf(Real low, Real high, Real ttm, Real *narrowest = nullptr) const;
        std::pair<Real, Real> ends(Index band, Index lowest, Real variance) const;
        Index bandOf(Real variance, Index lowest) const;
        Real edge(Index band) const;
        /// The band that starts at no variance on a date.
        Index lowestBand(Real ttm) const;

        const SimulatedWorld &world_;
        SimulatedWorld diffusion_;     // the world without its jumps
        std::vector<Real> maturities_; // increasing
        std::vector<Index> lowest_;    // of each maturity
        Real widening_;
        mutable std::vector<Slot> slots_;
        // By slot: its range, and the prices expected in each panel.
        std::vector<std::once_flag> ranged_;
        std::vector<std::pair<Real, Real>> ranges_; // c1, half width
        std::vector<std::atomic<std::uint32_t>> expected_;
        std::vector<std::atomic<bool>> slopes_;
        mutable std::atomic<Index> terms_{0};
    };

} // namespace quantBacktest

#endif
