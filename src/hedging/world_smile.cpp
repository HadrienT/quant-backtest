#include "world_smile.hpp"

#include "quantModeling/engines/analytic/heston_cos.hpp"
#include "quantModeling/engines/pde/pde_model_1d.hpp"
#include "quantModeling/engines/pde/pde_solver_1d.hpp"
#include "quantModeling/market/forward_curve.hpp"
#include "quantModeling/models/equity/heston.hpp"
#include "quantModeling/models/equity/sabr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <utility>

namespace quantBacktest::world_smile
{

    namespace
    {

        namespace qm = quantModeling;
        using Complex = std::complex<Real>;

        // Columns of the local volatility, evenly spaced in the square root of
        // time, and its nodes in strike, in standard deviations.
        constexpr Index kColumns = 16;
        constexpr Index kColumnsBefore = 8;
        // Relative distance of the two columns around the first maturity.
        constexpr Real kRightLimit = 1e-9;
        constexpr Index kNodes = 97;
        constexpr Real kNodeRange = 6.0;
        // Density of the log return, times its standard deviation, under which
        // the ratio of Dupire's formula is rounding: such a node takes the
        // value of its neighbour.
        constexpr Real kMinimumDensity = 1e-7;
        // Bounds of a local volatility, those of quantModeling's own Dupire
        // grid (market/dupire_from_svi.hpp).
        constexpr Real kMinimumLocalVol = 0.01;
        constexpr Real kMaximumLocalVol = 4.0;
        // Smallest out-of-the-money value, in units of the forward, from which an
        // implied volatility is read, and smallest denominator of the formula in
        // implied variances (quantModeling's).
        constexpr Real kMinimumOptionValue = 1e-9;
        constexpr Real kMinimumDenominator = 0.05;
        // Relative step of the derivative in maturity.
        constexpr Real kMaturityBump = 1e-3;
        // The PDE of the option.
        constexpr Index kSpaceIntervals = 200;
        constexpr Index kTimeSteps = 50;

        // E[exp(iu ln(S_T / F_T))] in the world.
        Complex characteristic(const SimulatedWorld &world, Real variance, Real u, Real ttm)
        {
            const Complex i(0.0, 1.0);
            Complex phi;
            if (world.kind == WorldKind::Heston)
            {
                const HestonParameters &h = world.heston;
                qm::HestonParams p;
                p.v0 = variance;
                p.kappa = h.kappa;
                p.theta = h.theta;
                p.xi = h.xi;
                p.rho = h.rho;
                phi = qm::heston_log_return_characteristic_function(u, ttm, p);
            }
            else
            {
                phi = std::exp(-0.5 * variance * ttm * (u * u + i * u));
            }
            const JumpParameters &j = world.jumps;
            if (j.intensity > 0.0)
            {
                // Merton (1976): Poisson jumps and their compensator.
                phi *= std::exp(j.intensity * ttm * (std::exp(i * u * j.mean - 0.5 * j.deviation * j.deviation * u * u) - 1.0 - i * u * mean_jump(j)));
            }
            return phi;
        }

        // Variance of ln(S_T) in the world, but for the noise of the variance
        // itself: it only sizes grids.
        Real logVariance(const SimulatedWorld &world, Real variance, Real ttm)
        {
            Real out = variance * ttm;
            if (world.kind == WorldKind::Heston)
            {
                const HestonParameters &h = world.heston;
                out = h.theta * ttm + (variance - h.theta) * -std::expm1(-h.kappa * ttm) / h.kappa;
            }
            const JumpParameters &j = world.jumps;
            return out + j.intensity * ttm * (j.mean * j.mean + j.deviation * j.deviation);
        }

        // The law of X = ln(S_T / F_T) at one maturity: its density, its
        // distribution function and the undiscounted puts of a unit forward, by
        // the cosine series of Fang and Oosterlee (2008) on the range and with
        // the number of terms of quantModeling, and the flow h of Dupire's
        // equation (below).
        class Law
        {
          public:
            Law(const SimulatedWorld &world, Real variance, Real ttm, bool withFlow)
                : grid_(qm::cos_grid([&](Real u)
                                     { return characteristic(world, variance, u, ttm); })),
                  lower_(grid_.c1 - grid_.half_width),
                  density_(grid_.n_terms),
                  flow_(withFlow ? grid_.n_terms : 0)
            {
                const Real bump = kMaturityBump * ttm;
                for (Index n = 0; n < grid_.n_terms; ++n)
                {
                    // The first term of the series counts for one half.
                    const Real weight = (n == 0 ? 0.5 : 1.0) / grid_.half_width;
                    const Complex toLower = std::polar(weight, -grid_.omega(n) * lower_);
                    density_[n] = (characteristic(world, variance, grid_.omega(n), ttm) * toLower).real();
                    if (withFlow)
                    {
                        // The transform of h has a finite limit at zero, read next to it.
                        const Real u = n == 0 ? 1e-3 * grid_.omega(1) : grid_.omega(n);
                        const Complex slope = (characteristic(world, variance, u, ttm + bump) - characteristic(world, variance, u, ttm - bump)) / (2.0 * bump);
                        flow_[n] = (-slope / Complex(u * u, u) * toLower).real();
                    }
                }
            }

            struct Point
            {
                Real density = 0.0;
                Real below = 0.0; // P(X <= k)
                Real put = 0.0;   // E[(e^k - e^X)^+]
                Real flow = 0.0;
            };

            Point at(Real k) const
            {
                Point out;
                if (k <= lower_ || k >= lower_ + 2.0 * grid_.half_width)
                {
                    return out;
                }
                const Real theta = grid_.omega(1);
                const Real strike = std::exp(k);
                const Real start = std::exp(lower_);
                const Complex step = std::polar(1.0, theta * (k - lower_));
                Complex rotation = 1.0; // e^{i w_n (k - a)}
                Real partial = 0.0;     // E[e^X; X <= k]
                for (Index n = 0; n < grid_.n_terms; ++n)
                {
                    const Real w = theta * static_cast<Real>(n);
                    out.density += density_[n] * rotation.real();
                    out.below += density_[n] * (n == 0 ? k - lower_ : rotation.imag() / w);
                    partial += density_[n] * (strike * (rotation.real() + w * rotation.imag()) - start) / (1.0 + w * w);
                    out.flow += flow_.empty() ? 0.0 : flow_[n] * rotation.real();
                    rotation *= step;
                }
                out.put = strike * out.below - partial;
                return out;
            }

          private:
            qm::COSGrid grid_;
            Real lower_;
            std::vector<Real> density_;
            std::vector<Real> flow_;
        };

        // Dupire's local volatility, read on the characteristic function phi of
        // the log return X = ln(S_T / F_T). In log-moneyness k = ln(K / F_T) and
        // in units of the forward, Dupire's equation is
        //   dc/dT = (1/2) sigma^2 (c_kk - c_k),   c_kk - c_k = e^k p(k),
        // p being the density of X. With dc/dT = e^k h, h'' + h' = dp/dT: the
        // Fourier transform of h is -dphi/dT / (u^2 + iu), and
        //   sigma^2(k, T) = 2 h(k) / p(k).
        // Under Black-Scholes h = (1/2) sigma^2 p term by term.
        //
        // Before `shortest`, the first maturity quoted, the smile is that of this
        // maturity: the total implied variance w(k, T) is linear in T at fixed k,
        // as in quantModeling's surfaces, and (Gatheral, "The Volatility Surface",
        // 2006, equation 1.10)
        //   sigma^2 = dw/dT / g,
        //   g = (1 - k w' / (2 w))^2 - w'^2 / 4 (1 / w + 1 / 4) + w'' / 2.
        //
        // The model is written in the time s = sqrt(t), dU/ds = 2 s dU/dt, in
        // which the smile near today keeps its width in standard deviations.
        class LocalVol final : public qm::pde::IPdeModel1D
        {
          public:
            LocalVol(const SimulatedWorld &world, Real variance, Real forward, Real ttm, Real shortest)
                : curve_(qm::ForwardCurve::flat(forward, 0.0, 0.0)), last_(std::sqrt(ttm)), first_(std::sqrt(std::min(shortest, ttm)))
            {
                // A deviation of zero would leave no grid at all.
                scale_ = kMinimumLocalVol;
                for (const Real t : {first_ * first_, 0.25 * ttm, ttm})
                {
                    scale_ = t > 0.0 ? std::max(scale_, std::sqrt(logVariance(world, variance, t) / t)) : scale_;
                }
                if (first_ > 0.0)
                {
                    const Law law(world, variance, first_ * first_, false);
                    for (Index j = 1; j <= kColumnsBefore; ++j)
                    {
                        addColumn(first_ * static_cast<Real>(j) / static_cast<Real>(kColumnsBefore), [&](Real k, Real s)
                                  { return before(law, k, s); });
                    }
                }
                if (first_ < last_)
                {
                    // The local volatility jumps at the first maturity: two
                    // columns, its left and right limits.
                    for (Index j = first_ > 0.0 ? 0 : 1; j <= kColumns; ++j)
                    {
                        const Real s = j == 0 ? first_ * (1.0 + kRightLimit) : first_ + (last_ - first_) * static_cast<Real>(j) / static_cast<Real>(kColumns);
                        const Law law(world, variance, s * s, true);
                        addColumn(s, [&](Real k, Real)
                                  {
                                      const Law::Point point = law.at(k);
                                      return point.density * scale_ * s > kMinimumDensity ? 2.0 * point.flow / point.density : 0.0; });
                    }
                }
            }

            const qm::ForwardCurve &forward_curve() const override { return curve_; }
            bool time_homogeneous() const override { return false; }
            Real reference_vol(qm::Time) const override { return scale_ * std::sqrt(last_); }
            std::vector<std::pair<qm::Time, qm::Time>> time_jumps() const override
            {
                if (first_ > 0.0 && first_ < last_)
                {
                    return {{first_, first_ * (1.0 + kRightLimit)}};
                }
                return {};
            }

            void coefficients(qm::Time s, const std::vector<Real> &x, std::vector<Real> &a, std::vector<Real> &b, std::vector<Real> &c) const override
            {
                // Linear in s at a fixed number of standard deviations, on the
                // logarithm of the volatility: with jumps it grows exponentially
                // away from the money. Flat before the first column.
                const auto after = std::lower_bound(columns_.begin(), columns_.end(), s, [](const Column &column, Real time)
                                                    { return column.time < time; });
                const Column &right = after == columns_.end() ? columns_.back() : *after;
                const Column &left = after == columns_.begin() ? columns_.front() : *(after - 1);
                const Real w = right.time > left.time ? std::min((s - left.time) / (right.time - left.time), 1.0) : 1.0;
                std::array<Real, kNodes> now;
                for (Index n = 0; n < kNodes; ++n)
                {
                    now[n] = (1.0 - w) * left.logSigma[n] + w * right.logSigma[n];
                }
                const Real width = scale_ * std::max(s, 1e-6 * last_);
                for (Index i = 0; i < x.size(); ++i)
                {
                    const Real node = std::clamp((x[i] / width + kNodeRange) / (2.0 * kNodeRange), 0.0, 1.0) * static_cast<Real>(kNodes - 1);
                    const Index n = std::min(static_cast<Index>(node), kNodes - 2);
                    const Real v = node - static_cast<Real>(n);
                    a[i] = s * std::exp(2.0 * ((1.0 - v) * now[n] + v * now[n + 1]));
                    b[i] = 0.0;
                    c[i] = 0.0;
                }
            }

          private:
            struct Column
            {
                Real time = 0.0; // s
                std::array<Real, kNodes> logSigma{};
            };

            // Local variance at time s before the first maturity; not positive
            // where it cannot be read.
            Real before(const Law &law, Real k, Real s) const
            {
                const Law::Point point = law.at(k);
                const Real strike = std::exp(k);
                const Real call = point.put + 1.0 - strike;
                if (!(point.density * scale_ * first_ > kMinimumDensity) || !(std::min(call, point.put) > kMinimumOptionValue))
                {
                    return 0.0;
                }
                // Total variance at the first maturity, and its derivatives in k:
                // the first from the distribution function (the digital), the
                // second from the density, which is
                // g e^{-d2^2 / 2} / sqrt(2 pi w) (Gatheral and Jacquier,
                // "Arbitrage-free SVI volatility surfaces", 2014, section 2.1).
                const Real root = qm::black76_implied_vol(call, 1.0, strike, 1.0, 1.0);
                if (!(root > 0.0))
                {
                    return 0.0;
                }
                const Real w = root * root;
                const Real d2 = -k / root - 0.5 * root;
                const Real gaussian = std::exp(-0.5 * d2 * d2) / std::sqrt(2.0 * std::numbers::pi);
                const Real slope = 2.0 * root * (point.below - 0.5 * std::erfc(d2 / std::numbers::sqrt2)) / gaussian;
                const Real middle = 1.0 - 0.5 * k * slope / w;
                const Real gFirst = point.density * root / gaussian;
                const Real halfCurvature = gFirst - middle * middle + 0.25 * slope * slope * (1.0 / w + 0.25);
                // At time t, w and its derivatives are t / T times these.
                const Real r = s * s / (first_ * first_);
                const Real g = middle * middle - 0.25 * slope * slope * (r / w + 0.25 * r * r) + r * halfCurvature;
                return g > kMinimumDenominator ? w / (first_ * first_) / g : 0.0;
            }

            // `variance(k, s)`: the local variance, not positive where it cannot
            // be read.
            template <typename Variance>
            void addColumn(Real s, Variance &&variance)
            {
                Column column;
                column.time = s;
                std::array<bool, kNodes> valid{};
                for (Index i = 0; i < kNodes; ++i)
                {
                    const Real k = scale_ * s * kNodeRange * (2.0 * static_cast<Real>(i) / static_cast<Real>(kNodes - 1) - 1.0);
                    const Real value = variance(k, s);
                    if (value > 0.0)
                    {
                        valid[i] = true;
                        column.logSigma[i] = std::log(std::clamp(std::sqrt(value), kMinimumLocalVol, kMaximumLocalVol));
                    }
                }
                fill(valid, column.logSigma);
                columns_.push_back(column);
            }

            // A node where nothing can be read takes the nearest one that has a
            // value.
            static void fill(const std::array<bool, kNodes> &valid, std::array<Real, kNodes> &values)
            {
                for (Index i = 0; i < kNodes; ++i)
                {
                    if (valid[i])
                    {
                        continue;
                    }
                    Index distance = 1;
                    while (distance < kNodes && !(i >= distance && valid[i - distance]) && !(i + distance < kNodes && valid[i + distance]))
                    {
                        ++distance;
                    }
                    if (distance == kNodes)
                    {
                        throw Error("no local volatility can be read from the smile of the simulated world");
                    }
                    values[i] = i >= distance && valid[i - distance] ? values[i - distance] : values[i + distance];
                }
            }

            qm::ForwardCurve curve_;
            Real last_;  // square root of the expiry
            Real first_; // square root of the first maturity quoted, 0 if all are
            Real scale_ = 0.0;
            std::vector<Column> columns_;
        };

    } // namespace

    Real mean_jump(const JumpParameters &jumps)
    {
        return std::expm1(jumps.mean + 0.5 * jumps.deviation * jumps.deviation);
    }

    Real mean_square_jump(const JumpParameters &jumps)
    {
        const Real mean = mean_jump(jumps);
        return (1.0 + mean) * (1.0 + mean) * std::expm1(jumps.deviation * jumps.deviation) + mean * mean;
    }

    std::vector<Real> prices(const SimulatedWorld &world, Real variance, Real spot, const std::vector<Real> &strikes, Real ttm, bool is_call)
    {
        return qm::cos_prices([&](Real u)
                              { return characteristic(world, variance, u, ttm); },
                              spot * std::exp((world.rate - world.dividend_yield) * ttm), strikes, std::exp(-world.rate * ttm), is_call);
    }

    JumpMoments jump_moments(const SimulatedWorld &world, Real variance, Real spot, Real strike, Real ttm, bool is_call)
    {
        // The law of S_T after one more jump is that of the world with a forward
        // multiplied by E[Y] and a log return widened by N(-d^2/2, d^2). Under
        // the weight Y / E[Y], ln Y ~ N(mean + d^2, d^2): the same with a forward
        // multiplied by E[Y] e^{d^2}. A price is homogeneous of degree one in
        // (forward, strike), so the two are two strikes of one smile.
        const JumpParameters &j = world.jumps;
        const Real d2 = j.deviation * j.deviation;
        const Real first = 1.0 + mean_jump(j);
        const Real second = first * std::exp(d2);
        const std::vector<Real> out = qm::cos_prices(
            [&](Real u)
            { return characteristic(world, variance, u, ttm) * std::exp(-0.5 * d2 * Complex(u * u, u)); },
            spot * std::exp((world.rate - world.dividend_yield) * ttm), {strike / first, strike / second}, std::exp(-world.rate * ttm), is_call);
        return {first * out[0], first * second * out[1]};
    }

    LocalVolValue local_vol_value(const SimulatedWorld &world, Real variance, Real spot, const HedgedOption &option, Real ttm, Real shortest)
    {
        // On ln(S / F(t)) and in units of the bond, the rates only appear in the
        // forward and in the discount factor at expiry: the equation is that of
        // a martingale started at the forward.
        const Real growth = std::exp((world.rate - world.dividend_yield) * ttm);
        const Real discount = std::exp(-world.rate * ttm);
        const LocalVol model(world, variance, spot * growth, ttm, shortest);
        qm::pde::PdeProblem1D problem;
        problem.maturity = std::sqrt(ttm);
        const Real strike = option.strike;
        const Real sign = option.is_call ? 1.0 : -1.0;
        problem.payoff = [strike, sign](Real s)
        { return std::max(sign * (s - strike), 0.0); };
        problem.kinks = {strike};
        qm::pde::PdeSettings1D settings;
        settings.space_intervals = kSpaceIntervals;
        settings.time_steps = kTimeSteps;
        const qm::pde::PdeSolution1D solution = qm::pde::solve_pde_1d(problem, model, settings);
        return {discount * solution.value, discount * growth * solution.delta, discount * growth * growth * solution.gamma};
    }

} // namespace quantBacktest::world_smile
