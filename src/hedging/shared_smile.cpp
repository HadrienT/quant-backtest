#include "shared_smile.hpp"

#include "world_smile.hpp"

#include "quantBacktest/core/parallel.hpp"

#include "quantModeling/engines/analytic/heston_cos.hpp"
#include "quantModeling/models/equity/heston.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <cstring>
#include <numbers>
#include <numeric>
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

        // A table. Its nodes in the variance and in ln(F / K) for one piece, how
        // often a panel may be cut in two, and the prices expected under which
        // neither a band nor a panel is worth its table: about what the nodes cost,
        // and as measured on a steep world (10 against 40 and 150).
        constexpr Index kVarianceNodes = 16;
        constexpr Index kMoneynessNodes = 18;
        constexpr int kCuts = 6;
        constexpr std::uint32_t kWorthBand = 10;
        constexpr std::uint32_t kWorthPanel = 1;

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
        // branch. Read at the variance 1 / |D|, it loses no digit to a small
        // logarithm. `previous`: D at the frequency before, 0 if there is none; D
        // moves little from one to the next, so its size there tells where to read,
        // and the reading at the small variance is left for when it does not.
        Complex varianceExponent(const SimulatedWorld &world, Real u, Real ttm, Complex previous)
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
            if (std::abs(previous) > 0.0)
            {
                const Complex out = at(1.0 / std::abs(previous));
                if (std::abs(out - previous) <= 0.5 * std::abs(previous))
                {
                    return out;
                }
            }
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

    SharedSmile::SharedSmile(const SimulatedWorld &world, std::vector<Real> maturities, Real widening)
        : world_(world), diffusion_(world), maturities_(std::move(maturities)), widening_(widening)
    {
        diffusion_.jumps = {};
        std::sort(maturities_.begin(), maturities_.end());
        maturities_.erase(std::unique(maturities_.begin(), maturities_.end()), maturities_.end());
        slots_ = std::vector<Slot>(maturities_.size() * kBands);
        ranged_ = std::vector<std::once_flag>(slots_.size());
        ranges_.resize(slots_.size());
        expected_ = std::vector<std::atomic<std::uint32_t>>(slots_.size() * kPanels);
        slopes_ = std::vector<std::atomic<bool>>(slots_.size());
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

    Complex SharedSmile::characteristic(const SimulatedWorld &world, Real variance, Real u, Real ttm) const
    {
        const Complex phi = world_smile::characteristic(world, variance, u, ttm);
        return widening_ > 0.0 ? phi * std::exp(-0.5 * widening_ * Complex(u * u, u)) : phi;
    }

    qm::COSGrid SharedSmile::gridAt(Real variance, Real ttm) const
    {
        return qm::cos_grid([&](Real u)
                            { return characteristic(world_, variance, u, ttm); });
    }

    // The range that holds those of two variances.
    qm::COSGrid SharedSmile::rangeOf(Real low, Real high, Real ttm, Real *narrowest) const
    {
        const qm::COSGrid first = gridAt(low, ttm);
        const qm::COSGrid last = low == high ? first : gridAt(high, ttm);
        qm::COSGrid grid;
        grid.c1 = 0.5 * (first.c1 + last.c1);
        grid.half_width = std::max(first.half_width, last.half_width) + 0.5 * std::abs(first.c1 - last.c1);
        if (narrowest != nullptr)
        {
            *narrowest = first.half_width;
        }
        return grid;
    }

    // The ends of a band. `variance`: that of the date, its own band above the
    // last one.
    std::pair<Real, Real> SharedSmile::ends(Index band, Index lowest, Real variance) const
    {
        if (world_.kind != WorldKind::Heston)
        {
            // Merton's variance never moves: one band, at that variance.
            const Real constant = world_.volatility * world_.volatility;
            return {constant, constant};
        }
        if (band >= kBands)
        {
            return {variance, variance};
        }
        return {band == lowest ? 0.0 : edge(band - 1), edge(band)};
    }

    Index SharedSmile::bandOf(Real variance, Index lowest) const
    {
        if (world_.kind != WorldKind::Heston || !(variance > 0.0))
        {
            return lowest;
        }
        const Real position = std::ceil(std::log(variance / world_.heston.theta) / std::log(kRatio)) + static_cast<Real>(kBelow);
        return static_cast<Index>(std::clamp(position, static_cast<Real>(lowest), static_cast<Real>(kBands)));
    }

    Index SharedSmile::lowestBand(Real ttm) const
    {
        if (world_.kind != WorldKind::Heston || !(ttm > 0.0))
        {
            return 0;
        }
        // Of the diffusion alone: jumps widen the range, not the scale on which a
        // price moves with the variance.
        const auto width = [&](Real variance)
        { return qm::cos_grid([&](Real u)
                              { return characteristic(diffusion_, variance, u, ttm); })
              .half_width; };
        const Real narrowest = width(0.0);
        Index band = 0;
        while (band + 1 < kBands && width(edge(band + 1)) <= kSameRange * narrowest)
        {
            ++band;
        }
        return band;
    }

    std::unique_ptr<const SharedSmile::Band> SharedSmile::build(Index band, Index lowest, Real variance, Real ttm) const
    {
        const auto [low, high] = ends(band, lowest, variance);
        auto out = std::make_unique<Band>();
        qm::COSGrid &grid = out->grid;
        Real narrowest = 0.0;
        grid = rangeOf(low, high, ttm, &narrowest);
        // Re D <= 0: the characteristic function decays the slowest at the
        // lowest variance.
        const qm::HestonCOSSettings settings;
        // The range is wider than that of one variance: with more terms in
        // proportion it reaches the frequencies that quantModeling does, and
        // half as many on top leave its error below, not beside, the library's.
        const Index maximum = static_cast<Index>(std::ceil(1.5 * static_cast<Real>(settings.max_terms) * grid.half_width / narrowest));
        grid.n_terms = settings.n_terms;
        while (grid.n_terms < maximum)
        {
            const Real w = grid.omega(grid.n_terms);
            if (std::abs(characteristic(diffusion_, low, w, ttm)) * jumpEnvelope(world_, w, ttm) / (w * w) <= kTailTolerance)
            {
                break;
            }
            grid.n_terms = std::min(static_cast<Index>(kMoreTerms * static_cast<Real>(grid.n_terms)), maximum);
        }

        for (std::vector<Real> *values : {&out->levelReal, &out->levelImag, &out->slopeReal, &out->slopeImag})
        {
            values->resize(grid.n_terms);
        }
        Complex slope = 0.0;
        for (Index n = 0; n < grid.n_terms; ++n)
        {
            const Real w = grid.omega(n);
            const Complex level = characteristic(world_, 0.0, w, ttm) * std::polar(1.0, w * (grid.half_width - grid.c1));
            slope = varianceExponent(world_, w, ttm, slope);
            if (n % kRestart == 0)
            {
                out->bound.push_back(std::abs(characteristic(diffusion_, 0.0, w, ttm)) * jumpEnvelope(world_, w, ttm));
            }
            out->levelReal[n] = level.real();
            out->levelImag[n] = level.imag();
            out->slopeReal[n] = slope.real();
            out->slopeImag[n] = slope.imag();
        }
        return out;
    }

    // The terms of the series at one variance, that no strike changes.
    struct SharedSmile::Terms
    {
        Index count = 0;
        std::vector<Real> value, derivative;
    };

    void SharedSmile::sumTerms(const Band &band, Real variance, bool withSlope, Terms &out)
    {
        Index terms = band.grid.n_terms;
        out.value.resize(terms);
        out.derivative.resize(withSlope ? terms : 0);
        Real *const value = out.value.data();
        Real *const derivative = out.derivative.data();
        for (Index n = 0; n < terms; ++n)
        {
            // The first term of the series counts for one half.
            const Real size = (n == 0 ? 0.5 : 1.0) * std::exp(band.slopeReal[n] * variance);
            if (n % kRestart == 0 && n > 0)
            {
                // The number of terms is that of the lowest variance of the band:
                // above it, the same rule stops earlier.
                const Real w = band.grid.omega(n);
                if (size * band.bound[n / kRestart] <= kTailTolerance * w * w)
                {
                    terms = n;
                    break;
                }
            }
            const Real cosine = std::cos(band.slopeImag[n] * variance);
            const Real sine = std::sin(band.slopeImag[n] * variance);
            const Real real = size * (band.levelReal[n] * cosine - band.levelImag[n] * sine);
            value[n] = real;
            if (withSlope)
            {
                const Real imag = size * (band.levelReal[n] * sine + band.levelImag[n] * cosine);
                derivative[n] = band.slopeReal[n] * real - band.slopeImag[n] * imag;
            }
        }
        out.count = terms;
    }

    namespace
    {

        using InVariance = std::array<Real, kVarianceNodes>;
        using InMoneyness = std::array<Real, kMoneynessNodes>;
        using Values = std::array<InVariance, kMoneynessNodes>; // [node in y][node in variance]

        // Four numbers side by side: one register of AVX2, two of SSE2.
        typedef Real Four __attribute__((vector_size(4 * sizeof(Real))));
        constexpr Index kFours = kVarianceNodes / 4;
        static_assert(kVarianceNodes % 4 == 0);

        // The build is for any x86-64: the sums below also have a version in
        // vectors of four. Without fused multiply-add, it gives the same bits.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define QB_VECTORS_OF_FOUR __attribute__((target_clones("avx2", "default")))
#else
#define QB_VECTORS_OF_FOUR
#endif

        // Adds the terms `start` to `stop` of the series at the nodes y: the psi -
        // chi of prices(), at d = 0 and a = -y, times the term of each variance.
        // `cosine` and `sine`: of w y, turned from one term to the next.
        QB_VECTORS_OF_FOUR void addTerms(Real step, Index start, Index stop, const InMoneyness &y, const InMoneyness &atLower, const InMoneyness &turnCosine,
                                         const InMoneyness &turnSine, InMoneyness &cosine, InMoneyness &sine, const Four *terms, Four *sums)
        {
            for (Index n = start; n < stop; ++n)
            {
                const Real w = step * static_cast<Real>(n);
                const Real damping = 1.0 / (1.0 + w * w);
                const Real inverse = n == 0 ? 0.0 : 1.0 / w;
                InMoneyness payoff;
                for (Index j = 0; j < kMoneynessNodes; ++j)
                {
                    payoff[j] = sine[j] * inverse - (cosine[j] + w * sine[j] - atLower[j]) * damping;
                    const Real next = cosine[j] * turnCosine[j] - sine[j] * turnSine[j];
                    sine[j] = cosine[j] * turnSine[j] + sine[j] * turnCosine[j];
                    cosine[j] = next;
                }
                if (n == 0)
                {
                    for (Index j = 0; j < kMoneynessNodes; ++j)
                    {
                        payoff[j] += y[j];
                    }
                }
                const Four *const term = terms + n * kFours;
                for (Index j = 0; j < kMoneynessNodes; ++j)
                {
                    Four *const sum = sums + j * kFours;
                    for (Index v = 0; v < kFours; ++v)
                    {
                        sum[v] += payoff[j] * term[v];
                    }
                }
            }
        }

        // cos(i acos(t)) for i < n.
        void chebyshev(Real t, std::span<Real> out)
        {
            out[0] = 1.0;
            out[1] = t;
            for (Index i = 2; i < out.size(); ++i)
            {
                out[i] = 2.0 * t * out[i - 1] - out[i - 2];
            }
        }

        // N nodes on [-1, 1], the zeros of the polynomial of degree N, and the
        // matrix that takes the values there to the coefficients.
        template <Index N>
        struct Chebyshev
        {
            std::array<Real, N> nodes{};
            std::array<std::array<Real, N>, N> toCoefficients{}; // [degree][node]

            Chebyshev()
            {
                for (Index j = 0; j < N; ++j)
                {
                    const Real angle = std::numbers::pi * (static_cast<Real>(j) + 0.5) / static_cast<Real>(N);
                    nodes[j] = std::cos(angle);
                    for (Index i = 0; i < N; ++i)
                    {
                        toCoefficients[i][j] = (i == 0 ? 1.0 : 2.0) / static_cast<Real>(N) * std::cos(static_cast<Real>(i) * angle);
                    }
                }
            }
        };

        const Chebyshev<kVarianceNodes> &inVariance()
        {
            static const Chebyshev<kVarianceNodes> out;
            return out;
        }

        const Chebyshev<kMoneynessNodes> &inMoneyness()
        {
            static const Chebyshev<kMoneynessNodes> out;
            return out;
        }

    } // namespace

    // A band, cut along y = (c1's share of the range below the strike), the
    // distance from the lower end of the range to the strike.
    struct SharedSmile::Table
    {
        struct Piece
        {
            Real low = 0.0;
            Real high = 0.0;
            bool good = false;
            bool withSlope = false;
            // By degree in y then in the variance: the put, and its derivative in
            // the variance, both divided by the discounted strike.
            Values put{}, slope{};
        };

        Real c1 = 0.0;
        Real halfWidth = 0.0;
        Real middle = 0.0;         // of the variances
        Real halfLength = 0.0;     // 0 for a single variance
        std::vector<Piece> pieces; // increasing

        const Piece *at(Real y) const
        {
            const auto after = std::upper_bound(pieces.begin(), pieces.end(), y, [](Real value, const Piece &piece)
                                                { return value < piece.high; });
            return after != pieces.end() && y >= after->low && after->good ? &*after : nullptr;
        }
    };

    std::unique_ptr<const SharedSmile::Table> SharedSmile::tableOf(const Band &band, Real low, Real high, std::span<const std::atomic<std::uint32_t>> expected,
                                                                   bool withSlope) const
    {
        using Piece = Table::Piece;
        auto out = std::make_unique<Table>();
        out->c1 = band.grid.c1;
        out->halfWidth = band.grid.half_width;
        out->middle = 0.5 * (low + high);
        out->halfLength = 0.5 * (high - low);
        const Index variances = low == high ? 1 : kVarianceNodes;
        std::vector<Terms> terms(variances);
        Index longest = 0;
        for (Index i = 0; i < variances; ++i)
        {
            sumTerms(band, variances == 1 ? low : out->middle + out->halfLength * inVariance().nodes[i], withSlope, terms[i]);
            longest = std::max(longest, terms[i].count);
        }
        const Real step = band.grid.omega(1);

        // By term then by node in the variance.
        std::vector<Four> values(longest * kFours), derivatives(withSlope ? longest * kFours : 0);
        for (Index v = 0; v < variances; ++v)
        {
            for (Index n = 0; n < terms[v].count; ++n)
            {
                values[n * kFours + v / 4][v % 4] = terms[v].value[n];
                if (withSlope)
                {
                    derivatives[n * kFours + v / 4][v % 4] = terms[v].derivative[n];
                }
            }
        }

        // The largest of the last coefficients of a piece, in each direction.
        struct Tail
        {
            Real moneyness = 0.0;
            Real variance = 0.0;
        };
        // From the values on the nodes of one piece to their coefficients. Returns
        // the largest of the last ones.
        const auto transform = [&](const Values &at, Values &coefficients)
        {
            Values half{};
            for (Index i = 0; i < kMoneynessNodes; ++i)
            {
                for (Index j = 0; j < kMoneynessNodes; ++j)
                {
                    for (Index v = 0; v < variances; ++v)
                    {
                        half[i][v] += inMoneyness().toCoefficients[i][j] * at[j][v];
                    }
                }
            }
            if (variances == 1)
            {
                coefficients = half;
            }
            else
            {
                for (Index i = 0; i < kMoneynessNodes; ++i)
                {
                    for (Index k = 0; k < kVarianceNodes; ++k)
                    {
                        coefficients[i][k] = 0.0;
                        for (Index v = 0; v < kVarianceNodes; ++v)
                        {
                            coefficients[i][k] += inVariance().toCoefficients[k][v] * half[i][v];
                        }
                    }
                }
            }
            Tail last;
            for (Index i = 0; i < kMoneynessNodes; ++i)
            {
                for (Index k = 0; k < variances; ++k)
                {
                    const Real size = std::abs(coefficients[i][k]);
                    if (i + 2 >= kMoneynessNodes)
                    {
                        last.moneyness = std::max(last.moneyness, size);
                    }
                    if (variances > 1 && k + 2 >= kVarianceNodes)
                    {
                        last.variance = std::max(last.variance, size);
                    }
                }
            }
            return last;
        };
        const auto fill = [&](Piece &piece)
        {
            InMoneyness y{}, atLower{}, cosine{}, sine{}, turnCosine{}, turnSine{};
            for (Index j = 0; j < kMoneynessNodes; ++j)
            {
                y[j] = 0.5 * (piece.low + piece.high) + 0.5 * (piece.high - piece.low) * inMoneyness().nodes[j];
                atLower[j] = std::exp(-y[j]);
                turnCosine[j] = std::cos(step * y[j]);
                turnSine[j] = std::sin(step * y[j]);
            }
            std::array<Four, kMoneynessNodes * kFours> putSums{}, slopeSums{};
            for (Index start = 0; start < longest; start += kRestart)
            {
                const Index stop = std::min(start + kRestart, longest);
                for (Index j = 0; j < kMoneynessNodes; ++j)
                {
                    const Real w = step * static_cast<Real>(start);
                    cosine[j] = std::cos(w * y[j]);
                    sine[j] = std::sin(w * y[j]);
                }
                addTerms(step, start, stop, y, atLower, turnCosine, turnSine, cosine, sine, values.data(), putSums.data());
                if (withSlope)
                {
                    for (Index j = 0; j < kMoneynessNodes; ++j)
                    {
                        const Real w = step * static_cast<Real>(start);
                        cosine[j] = std::cos(w * y[j]);
                        sine[j] = std::sin(w * y[j]);
                    }
                    addTerms(step, start, stop, y, atLower, turnCosine, turnSine, cosine, sine, derivatives.data(), slopeSums.data());
                }
            }
            Values puts{}, slopes{};
            std::memcpy(&puts, putSums.data(), sizeof puts);
            std::memcpy(&slopes, slopeSums.data(), sizeof slopes);
            for (Values *sums : {&puts, &slopes})
            {
                for (auto &row : *sums)
                {
                    for (Real &x : row)
                    {
                        x /= out->halfWidth;
                    }
                }
            }
            piece.withSlope = withSlope;
            const Tail put = transform(puts, piece.put);
            const Tail slope = withSlope ? transform(slopes, piece.slope) : Tail{};
            return Tail{std::max(put.moneyness / kTableTolerance, slope.moneyness / kSlopeTolerance),
                        std::max(put.variance / kTableTolerance, slope.variance / kSlopeTolerance)};
        };
        // `before`: the last coefficients in the variance of the piece cut.
        const auto cut = [&](const auto &self, Real from, Real to, int cuts, Real before) -> void
        {
            Piece piece;
            piece.low = from;
            piece.high = to;
            const Tail last = fill(piece);
            piece.good = std::max(last.moneyness, last.variance) <= 1.0;
            // Shorter pieces converge in ln(F / K), not always in the variance.
            const bool helps = last.variance <= std::max(1.0, 0.5 * before);
            if (piece.good || cuts == 0 || !helps)
            {
                out->pieces.push_back(piece);
                return;
            }
            const Real half = 0.5 * (from + to);
            self(self, from, half, cuts - 1, last.variance);
            self(self, half, to, cuts - 1, last.variance);
        };
        const Real width = 2.0 * out->halfWidth / static_cast<Real>(kPanels);
        for (Index panel = 0; panel < kPanels; ++panel)
        {
            if (expected[panel].load(std::memory_order_relaxed) >= kWorthPanel)
            {
                cut(cut, width * static_cast<Real>(panel), width * static_cast<Real>(panel + 1), kCuts, std::numeric_limits<Real>::infinity());
            }
        }
        return out;
    }

    void SharedSmile::expect(Real variance, Real spot, Real strike, Real ttm, bool withSlope)
    {
        const auto found = std::lower_bound(maturities_.begin(), maturities_.end(), ttm);
        if (!(ttm > 0.0) || found == maturities_.end() || *found != ttm)
        {
            return;
        }
        const Index date = static_cast<Index>(found - maturities_.begin());
        const Index band = bandOf(variance, lowest_[date]);
        if (band >= kBands)
        {
            return;
        }
        const Index slot = date * kBands + band;
        std::call_once(ranged_[slot], [&]
                       {
                           const auto [low, high] = ends(band, lowest_[date], variance);
                           const qm::COSGrid grid = rangeOf(low, high, ttm);
                           ranges_[slot] = {grid.c1, grid.half_width}; });
        const auto [c1, halfWidth] = ranges_[slot];
        const Real y = halfWidth - c1 - std::log(spot / strike) - (world_.rate - world_.dividend_yield) * ttm;
        const Real panel = std::floor(y / (2.0 * halfWidth) * static_cast<Real>(kPanels));
        if (panel >= 0.0 && panel < static_cast<Real>(kPanels))
        {
            expected_[slot * kPanels + static_cast<Index>(panel)].fetch_add(1, std::memory_order_relaxed);
            if (withSlope)
            {
                slopes_[slot].store(true, std::memory_order_relaxed);
            }
        }
    }

    void SharedSmile::tabulate(Index threads, const RunControl &control)
    {
        std::vector<Index> worth;
        for (Index slot = 0; slot < slots_.size(); ++slot)
        {
            std::uint64_t sum = 0;
            for (Index panel = 0; panel < kPanels; ++panel)
            {
                const std::uint32_t count = expected_[slot * kPanels + panel].load(std::memory_order_relaxed);
                sum += count >= kWorthPanel ? count : 0;
            }
            if (sum >= kWorthBand && slots_[slot].table == nullptr)
            {
                worth.push_back(slot);
            }
        }
        parallel_for(worth.size(), threads, control, [&](Index job)
                     {
                         const Index slot = worth[job];
                         const Index date = slot / kBands;
                         const Index band = slot % kBands;
                         const auto [low, high] = ends(band, lowest_[date], 0.0);
                         const std::unique_ptr<const Band> series = build(band, lowest_[date], 0.0, maturities_[date]);
                         slots_[slot].table = tableOf(*series, low, high, std::span(expected_).subspan(slot * kPanels, kPanels), slopes_[slot].load(std::memory_order_relaxed)); });
    }

    void SharedSmile::prices(Real variance, Real spot, std::span<const Real> strikes, Real ttm, bool is_call, std::span<Real> out, Real *varianceSlope) const
    {
        const auto found = std::lower_bound(maturities_.begin(), maturities_.end(), ttm);
        const bool known = found != maturities_.end() && *found == ttm;
        const Index date = static_cast<Index>(found - maturities_.begin());
        const Index lowest = known ? lowest_[date] : lowestBand(ttm);
        const Index index = bandOf(variance, lowest);

        // From the put in units of the discounted strike: the parity and the floor
        // at the intrinsic value, as in quantModeling.
        const Real discount = std::exp(-world_.rate * ttm);
        const Real forward = spot * std::exp((world_.rate - world_.dividend_yield) * ttm);
        const auto finish = [&](Index j, Real put, Real slope)
        {
            const Real strike = strikes[j];
            const Real price = discount * strike * put + (is_call ? discount * (forward - strike) : 0.0);
            const Real intrinsic = discount * std::max(is_call ? forward - strike : strike - forward, 0.0);
            out[j] = std::max(price, intrinsic);
            if (j == 0 && varianceSlope != nullptr)
            {
                // At the floor, the time value is the rounding of the series.
                *varianceSlope = price > intrinsic ? discount * strike * slope : 0.0;
            }
        };

        // The strikes that the table holds.
        const Table *table = known && index < kBands ? slots_[date * kBands + index].table.get() : nullptr;
        Index left = strikes.size();
        const auto pieceOf = [&](Index j, Real y) -> const Table::Piece *
        {
            const Table::Piece *piece = table->at(y);
            return piece != nullptr && (piece->withSlope || j > 0 || varianceSlope == nullptr) ? piece : nullptr;
        };
        thread_local std::vector<char> done;
        done.assign(strikes.size(), 0);
        if (table != nullptr)
        {
            InVariance inV{};
            const Index variances = table->halfLength > 0.0 ? kVarianceNodes : 1;
            if (variances == 1)
            {
                inV[0] = 1.0;
            }
            else
            {
                chebyshev((std::max(variance, 0.0) - table->middle) / table->halfLength, inV);
            }
            // The coefficients at this variance, the same for all the strikes of a
            // piece: they are mostly next to each other.
            const auto atVariance = [&](const Values &coefficients, InMoneyness &sums)
            {
                for (Index i = 0; i < kMoneynessNodes; ++i)
                {
                    sums[i] = 0.0;
                    for (Index k = 0; k < variances; ++k)
                    {
                        sums[i] += coefficients[i][k] * inV[k];
                    }
                }
            };
            const auto dot = [](const InMoneyness &a, const InMoneyness &b)
            { return std::inner_product(a.begin(), a.end(), b.begin(), Real{0.0}); };
            const Table::Piece *held = nullptr;
            InMoneyness puts{}, inY{};
            for (Index j = 0; j < strikes.size(); ++j)
            {
                const Real y = table->halfWidth - table->c1 - std::log(forward / strikes[j]);
                const Table::Piece *piece = pieceOf(j, y);
                if (piece == nullptr)
                {
                    continue;
                }
                done[j] = 1;
                chebyshev((2.0 * y - piece->low - piece->high) / (piece->high - piece->low), inY);
                if (piece != held)
                {
                    atVariance(piece->put, puts);
                    held = piece;
                }
                Real slope = 0.0;
                if (j == 0 && varianceSlope != nullptr)
                {
                    InMoneyness slopes{};
                    atVariance(piece->slope, slopes);
                    slope = dot(slopes, inY);
                }
                finish(j, dot(puts, inY), slope);
                --left;
            }
            if (left == 0)
            {
                return;
            }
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
        thread_local Terms terms;
        sumTerms(*band, variance, varianceSlope != nullptr, terms);

        // Fang and Oosterlee (2008), equations (22), (23) and (29): the put,
        // integrated over the part of the range [a, b] below the strike.
        const Real halfWidth = band->grid.half_width;
        const Real step = band->grid.omega(1);
        const Real *const value = terms.value.data();
        const Real *const derivative = terms.derivative.data();
        for (Index j = 0; j < strikes.size(); ++j)
        {
            if (done[j] != 0)
            {
                continue;
            }
            const Real a = std::log(forward / strikes[j]) + band->grid.c1 - halfWidth;
            const Real d = std::clamp(Real{0.0}, a, a + 2.0 * halfWidth);
            const Real atA = std::exp(a);
            const Real atD = std::exp(d);
            const Complex turn = std::polar(1.0, step * (d - a));
            const bool wantsSlope = j == 0 && varianceSlope != nullptr;
            Complex rotation = 1.0; // e^{iw (d - a)}
            Real put = 0.0;
            Real slope = 0.0;
            for (Index n = 0; n < terms.count; ++n)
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
            finish(j, put / halfWidth, slope / halfWidth);
        }
    }

} // namespace quantBacktest
