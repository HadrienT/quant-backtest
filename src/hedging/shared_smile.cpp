#include "shared_smile.hpp"

#include "world_smile.hpp"

#include "quantModeling/engines/analytic/heston_cos.hpp"
#include "quantModeling/models/equity/heston.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <utility>

namespace quantBacktest
{

    namespace
    {

        namespace qm = quantModeling;
        using Complex = std::complex<Real>;

        // Band j goes from theta kRatio^(j - 1 - kBelow) to kRatio times that. The
        // lowest one of a date (lowestBand) starts at no variance. The last one
        // ends at 56,815 theta; above it, a variance is its own band.
        constexpr Real kRatio = 1.5;
        constexpr Index kBelow = 24;
        constexpr Index kBands = kBelow + 28;
        // The range stops shrinking with the variance when the variance to come
        // makes most of it. The bands whose range is at most this many times that
        // of no variance are one.
        constexpr Real kSameRange = 1.25;
        // The size of a term, |phi(w)| / w^2, at which the series stops. Tighter
        // than quantModeling's 1e-12, whose number of terms doubles and so goes
        // well past it; here it grows by a quarter.
        constexpr Real kTailTolerance = 1e-13;
        constexpr Real kMoreTerms = 1.25;
        // Terms kept in memory over all the dates and bands: 128 MB. A band beyond
        // is computed again at each call, with the same result.
        constexpr Index kMaximumTerms = 4'000'000;
        // Terms between two exact values of the rotation, which is otherwise a
        // recurrence, and between two looks at the size of the terms.
        constexpr Index kRestart = 64;

        // Upper bound of the factor of the jumps in |phi(w)|, that falls with w. The
        // factor itself comes back up when the jumps have nearly one size: near
        // w = pi / |mean| it dips, and a series stopped there misses all that
        // follows.
        Real jumpEnvelope(const SimulatedWorld &world, Real w, Real ttm)
        {
            const JumpParameters &j = world.jumps;
            return std::exp(j.intensity * ttm * std::expm1(-0.5 * j.deviation * j.deviation * w * w));
        }

        // D(u) of the class comment, read on quantModeling's characteristic
        // function. With theta = 0 it is exp(D(u) v) alone. D solves
        //   D' = -(u^2 + iu) / 2 - (kappa - i rho xi u) D + (xi^2 / 2) D^2,
        // with D(0) = 0 and Re D <= 0, so that |D|' <= (u^2 + |u|) / 2. A variance
        // under 1 / (T (u^2 + |u|)) thus keeps the logarithm on its principal
        // branch. The second reading, at the variance 1 / |D|, loses no digit to
        // a small logarithm.
        Complex varianceExponent(const SimulatedWorld &world, Real u, Real ttm)
        {
            if (u == 0.0)
            {
                return 0.0;
            }
            if (world.kind == WorldKind::BlackScholes)
            {
                return -0.5 * ttm * Complex(u * u, u);
            }
            qm::HestonParams p;
            p.kappa = world.heston.kappa;
            p.theta = 0.0;
            p.xi = world.heston.xi;
            p.rho = world.heston.rho;
            const auto at = [&](Real variance)
            {
                p.v0 = variance;
                return std::log(qm::heston_log_return_characteristic_function(u, ttm, p)) / variance;
            };
            const Complex first = at(1.0 / (ttm * (u * u + std::abs(u))));
            return std::abs(first) > 0.0 ? at(1.0 / std::abs(first)) : first;
        }

    } // namespace

    struct SharedSmile::Band
    {
        qm::COSGrid grid;
        // Per term: E(w) e^{iw (x - a)}, x - a being the same for every strike,
        // then D(w).
        std::vector<Real> levelReal, levelImag, slopeReal, slopeImag;
        // Every kRestart terms: a bound of |E(w)| that falls with w.
        std::vector<Real> bound;
    };

    SharedSmile::SharedSmile(const SimulatedWorld &world, std::vector<Real> maturities)
        : world_(world), diffusion_(world), maturities_(std::move(maturities))
    {
        diffusion_.jumps = {};
        std::sort(maturities_.begin(), maturities_.end());
        maturities_.erase(std::unique(maturities_.begin(), maturities_.end()), maturities_.end());
        slots_ = std::vector<Slot>(maturities_.size() * kBands);
        for (const Real ttm : maturities_)
        {
            lowest_.push_back(lowestBand(ttm));
        }
    }

    SharedSmile::~SharedSmile() = default;

    // Upper end of a band.
    Real SharedSmile::edge(Index band) const
    {
        return world_.heston.theta * std::pow(kRatio, static_cast<Real>(band) - static_cast<Real>(kBelow));
    }

    qm::COSGrid SharedSmile::gridAt(Real variance, Real ttm) const
    {
        return qm::cos_grid([&](Real u)
                            { return world_smile::characteristic(world_, variance, u, ttm); });
    }

    Index SharedSmile::lowestBand(Real ttm) const
    {
        if (world_.kind != WorldKind::Heston || !(ttm > 0.0))
        {
            return 0;
        }
        const Real narrowest = gridAt(0.0, ttm).half_width;
        Index band = 0;
        while (band + 1 < kBands && gridAt(edge(band + 1), ttm).half_width <= kSameRange * narrowest)
        {
            ++band;
        }
        return band;
    }

    std::unique_ptr<const SharedSmile::Band> SharedSmile::build(Index band, Index lowest, Real variance, Real ttm) const
    {
        // Merton's variance never moves: one band, at that variance.
        Real low = world_.kind == WorldKind::Heston ? variance : world_.volatility * world_.volatility;
        Real high = low;
        if (world_.kind == WorldKind::Heston && band < kBands)
        {
            low = band == lowest ? 0.0 : edge(band - 1);
            high = edge(band);
        }
        const qm::COSGrid first = gridAt(low, ttm);
        const qm::COSGrid last = low == high ? first : gridAt(high, ttm);

        auto out = std::make_unique<Band>();
        qm::COSGrid &grid = out->grid;
        grid.c1 = 0.5 * (first.c1 + last.c1);
        grid.half_width = std::max(first.half_width, last.half_width) + 0.5 * std::abs(first.c1 - last.c1);
        // Re D <= 0: the characteristic function decays the slowest at the
        // lowest variance.
        const qm::HestonCOSSettings settings;
        // The range is wider than that of one variance: with more terms in
        // proportion, the series reaches the frequencies that quantModeling does.
        const Index maximum = static_cast<Index>(std::ceil(static_cast<Real>(settings.max_terms) * grid.half_width / first.half_width));
        grid.n_terms = settings.n_terms;
        while (grid.n_terms < maximum)
        {
            const Real w = grid.omega(grid.n_terms);
            if (std::abs(world_smile::characteristic(diffusion_, low, w, ttm)) * jumpEnvelope(world_, w, ttm) / (w * w) <= kTailTolerance)
            {
                break;
            }
            grid.n_terms = std::min(static_cast<Index>(kMoreTerms * static_cast<Real>(grid.n_terms)), maximum);
        }

        for (std::vector<Real> *values : {&out->levelReal, &out->levelImag, &out->slopeReal, &out->slopeImag})
        {
            values->resize(grid.n_terms);
        }
        for (Index n = 0; n < grid.n_terms; ++n)
        {
            const Real w = grid.omega(n);
            const Complex level = world_smile::characteristic(world_, 0.0, w, ttm) * std::polar(1.0, w * (grid.half_width - grid.c1));
            const Complex slope = varianceExponent(world_, w, ttm);
            if (n % kRestart == 0)
            {
                out->bound.push_back(std::abs(world_smile::characteristic(diffusion_, 0.0, w, ttm)) * jumpEnvelope(world_, w, ttm));
            }
            out->levelReal[n] = level.real();
            out->levelImag[n] = level.imag();
            out->slopeReal[n] = slope.real();
            out->slopeImag[n] = slope.imag();
        }
        return out;
    }

    void SharedSmile::prices(Real variance, Real spot, std::span<const Real> strikes, Real ttm, bool is_call, std::span<Real> out, Real *varianceSlope) const
    {
        const auto found = std::lower_bound(maturities_.begin(), maturities_.end(), ttm);
        const bool known = found != maturities_.end() && *found == ttm;
        const Index date = static_cast<Index>(found - maturities_.begin());
        const Index lowest = known ? lowest_[date] : lowestBand(ttm);
        Index index = lowest;
        if (world_.kind == WorldKind::Heston && variance > 0.0)
        {
            const Real position = std::ceil(std::log(variance / world_.heston.theta) / std::log(kRatio)) + static_cast<Real>(kBelow);
            index = static_cast<Index>(std::clamp(position, static_cast<Real>(lowest), static_cast<Real>(kBands)));
        }
        const Band *band = nullptr;
        std::unique_ptr<const Band> own;
        if (known && index < kBands)
        {
            Slot &slot = slots_[date * kBands + index];
            std::call_once(slot.once, [&]
                           {
                               auto built = build(index, lowest, variance, ttm);
                               const Index size = built->grid.n_terms;
                               if (terms_.fetch_add(size) + size <= kMaximumTerms)
                               {
                                   slot.band = std::move(built);
                               } });
            band = slot.band.get();
        }
        if (band == nullptr)
        {
            own = build(index, lowest, variance, ttm);
            band = own.get();
        }

        // The terms that no strike changes.
        Index terms = band->grid.n_terms;
        thread_local std::vector<Real> value;
        thread_local std::vector<Real> derivative;
        value.resize(terms);
        derivative.resize(varianceSlope != nullptr ? terms : 0);
        for (Index n = 0; n < terms; ++n)
        {
            // The first term of the series counts for one half.
            const Real size = (n == 0 ? 0.5 : 1.0) * std::exp(band->slopeReal[n] * variance);
            if (n % kRestart == 0 && n > 0)
            {
                // The number of terms is that of the lowest variance of the band:
                // above it, the same rule stops earlier.
                const Real w = band->grid.omega(n);
                if (size * band->bound[n / kRestart] <= kTailTolerance * w * w)
                {
                    terms = n;
                    break;
                }
            }
            const Real cosine = std::cos(band->slopeImag[n] * variance);
            const Real sine = std::sin(band->slopeImag[n] * variance);
            const Real real = size * (band->levelReal[n] * cosine - band->levelImag[n] * sine);
            value[n] = real;
            if (varianceSlope != nullptr)
            {
                const Real imag = size * (band->levelReal[n] * sine + band->levelImag[n] * cosine);
                derivative[n] = band->slopeReal[n] * real - band->slopeImag[n] * imag;
            }
        }

        // Fang and Oosterlee (2008), equations (22), (23) and (29): the put,
        // integrated over the part of the range [a, b] below the strike, then the
        // parity and the floor at the intrinsic value, as in quantModeling.
        const Real discount = std::exp(-world_.rate * ttm);
        const Real forward = spot * std::exp((world_.rate - world_.dividend_yield) * ttm);
        const Real halfWidth = band->grid.half_width;
        const Real step = band->grid.omega(1);
        for (Index j = 0; j < strikes.size(); ++j)
        {
            const Real strike = strikes[j];
            const Real a = std::log(forward / strike) + band->grid.c1 - halfWidth;
            const Real d = std::clamp(Real{0.0}, a, a + 2.0 * halfWidth);
            const Real atA = std::exp(a);
            const Real atD = std::exp(d);
            const Complex turn = std::polar(1.0, step * (d - a));
            const bool wantsSlope = j == 0 && varianceSlope != nullptr;
            Complex rotation = 1.0; // e^{iw (d - a)}
            Real put = 0.0;
            Real slope = 0.0;
            for (Index n = 0; n < terms; ++n)
            {
                const Real w = step * static_cast<Real>(n);
                if (n % kRestart == 0)
                {
                    rotation = std::polar(1.0, w * (d - a));
                }
                const Real chi = (atD * (rotation.real() + w * rotation.imag()) - atA) / (1.0 + w * w);
                const Real psi = n == 0 ? d - a : rotation.imag() / w;
                put += value[n] * (psi - chi);
                if (wantsSlope)
                {
                    slope += derivative[n] * (psi - chi);
                }
                rotation = {rotation.real() * turn.real() - rotation.imag() * turn.imag(), rotation.real() * turn.imag() + rotation.imag() * turn.real()};
            }
            const Real unit = discount * strike / halfWidth;
            const Real price = unit * put + (is_call ? discount * (forward - strike) : 0.0);
            const Real intrinsic = discount * std::max(is_call ? forward - strike : strike - forward, 0.0);
            out[j] = std::max(price, intrinsic);
            if (wantsSlope)
            {
                // At the floor, the time value is the rounding of the series.
                *varianceSlope = price > intrinsic ? unit * slope : 0.0;
            }
        }
    }

} // namespace quantBacktest
