#ifndef QUANTBACKTEST_HEDGING_SHARED_SMILE_HPP
#define QUANTBACKTEST_HEDGING_SHARED_SMILE_HPP

// Private to hedging/: the prices of one simulated world on the dates of a
// run, with what does not depend on the path computed once (issue #127).

#include "quantBacktest/hedging/hedging_backtest.hpp"

#include "quantModeling/engines/analytic/heston_cos.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <span>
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
    class SharedSmile
    {
      public:
        /// `maturities`: the times to maturity, in years, whose coefficients are
        /// kept. Any other can be asked for, and is computed at each call. Keeps
        /// a reference to `world`.
        SharedSmile(const SimulatedWorld &world, std::vector<Real> maturities);
        ~SharedSmile();

        /// Prices for each strike, into `out`. `varianceSlope`, if given,
        /// receives the derivative in v of the first one, term by term.
        void prices(Real variance, Real spot, std::span<const Real> strikes, Real ttm, bool is_call, std::span<Real> out, Real *varianceSlope = nullptr) const;

      private:
        struct Band;
        struct Slot
        {
            std::once_flag once;
            std::unique_ptr<const Band> band; // null: over the memory allowed
        };

        std::unique_ptr<const Band> build(Index band, Index lowest, Real variance, Real ttm) const;
        quantModeling::COSGrid gridAt(Real variance, Real ttm) const;
        Real edge(Index band) const;
        /// The band that starts at no variance on a date.
        Index lowestBand(Real ttm) const;

        const SimulatedWorld &world_;
        SimulatedWorld diffusion_;     // the world without its jumps
        std::vector<Real> maturities_; // increasing
        std::vector<Index> lowest_;    // of each maturity
        mutable std::vector<Slot> slots_;
        mutable std::atomic<Index> terms_{0};
    };

} // namespace quantBacktest

#endif
