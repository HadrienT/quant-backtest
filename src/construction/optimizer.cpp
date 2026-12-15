#include "quantBacktest/construction/optimizer.hpp"

#include "quantBacktest/core/error.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>

namespace quantBacktest
{

    namespace
    {

        using Matrix = Eigen::MatrixXd;
        using Vector = Eigen::VectorXd;

        Matrix toMatrix(MatrixView covariance)
        {
            if (covariance.empty() || covariance.rows() == 0 || covariance.rows() != covariance.cols())
            {
                throw Error("the covariance must be a square matrix with one row per asset");
            }
            const Eigen::Index n = static_cast<Eigen::Index>(covariance.rows());
            Matrix sigma(n, n);
            Real scale = 0.0;
            for (Index i = 0; i < covariance.rows(); ++i)
            {
                for (Index j = 0; j < covariance.cols(); ++j)
                {
                    const Real value = covariance(i, j);
                    if (!std::isfinite(value))
                    {
                        throw Error("the covariance holds a missing or infinite value");
                    }
                    sigma(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = value;
                    scale = std::max(scale, std::abs(value));
                }
            }
            for (Eigen::Index i = 0; i < n; ++i)
            {
                for (Eigen::Index j = 0; j < i; ++j)
                {
                    if (std::abs(sigma(i, j) - sigma(j, i)) > 1e-9 * scale)
                    {
                        throw Error("the covariance is not symmetric");
                    }
                }
            }
            if (Eigen::LLT<Matrix>(sigma).info() != Eigen::Success)
            {
                throw Error("the covariance is not positive definite: with no more periods than assets, use the shrunk estimator");
            }
            return sigma;
        }

        Vector toVector(std::span<const Real> x, Index size, const char *name)
        {
            if (x.size() != size)
            {
                throw Error(std::string("'") + name + "' must have one value per asset");
            }
            const Vector out = Eigen::Map<const Vector>(x.data(), static_cast<Eigen::Index>(size));
            if (!out.allFinite())
            {
                throw Error(std::string("'") + name + "' holds a missing or infinite value");
            }
            return out;
        }

        std::vector<Real> toStd(const Vector &x)
        {
            return {x.data(), x.data() + x.size()};
        }

        void requireFeasible(const Vector &lower, const Vector &upper)
        {
            if ((lower.array() > upper.array()).any())
            {
                throw Error("infeasible: a lower bound is above its upper bound");
            }
            if (lower.sum() > 1.0 + 1e-12)
            {
                throw Error("infeasible: the lower bounds add up to more than 100 %");
            }
            if (upper.sum() < 1.0 - 1e-12)
            {
                throw Error("infeasible: the upper bounds add up to less than 100 %; with a cap per asset, the cap times the number of assets must reach 100 %");
            }
        }

        enum class State
        {
            Free,
            Lower,
            Upper,
        };

        // A portfolio on the bounds, all weights at their lower bound and then
        // filled in order up to the budget: at most one weight is strictly
        // inside.
        Vector vertex(const Vector &lower, const Vector &upper)
        {
            Vector w = lower;
            Real rest = 1.0 - lower.sum();
            for (Eigen::Index i = 0; i < w.size() && rest > 0.0; ++i)
            {
                const Real add = std::min(upper(i) - lower(i), rest);
                w(i) += add;
                rest -= add;
            }
            return w;
        }

        // min (1/2) w' S w - c' w  subject to  sum(w) = 1,  lower <= w <= upper.
        //
        // Primal active-set method (Nocedal and Wright, "Numerical
        // Optimization", 2nd ed., 2006, section 16.5): the weights at a bound
        // are held there, the others solve the equality-constrained problem; a
        // step stops at the first bound it meets, and a bound whose multiplier
        // has the wrong sign is released. S is positive definite.
        Vector solveQp(const Matrix &s, const Vector &c, const Vector &lower, const Vector &upper, const Vector *start)
        {
            const Eigen::Index n = s.rows();
            requireFeasible(lower, upper);
            Vector w = vertex(lower, upper);
            if (start != nullptr)
            {
                const bool admissible = std::abs(start->sum() - 1.0) <= 1e-9 &&
                                        ((start->array() >= lower.array() - 1e-12) && (start->array() <= upper.array() + 1e-12)).all();
                if (admissible)
                {
                    w = start->cwiseMax(lower).cwiseMin(upper);
                }
            }
            std::vector<State> state(static_cast<std::size_t>(n));
            for (Eigen::Index i = 0; i < n; ++i)
            {
                state[static_cast<std::size_t>(i)] = w(i) <= lower(i) ? State::Lower : (w(i) >= upper(i) ? State::Upper : State::Free);
            }
            const auto movable = [&](Eigen::Index i)
            { return upper(i) > lower(i); };

            const int maxIterations = 200 * static_cast<int>(n) + 1000;
            std::vector<Eigen::Index> freeSet;
            for (int iteration = 0; iteration < maxIterations; ++iteration)
            {
                freeSet.clear();
                for (Eigen::Index i = 0; i < n; ++i)
                {
                    if (state[static_cast<std::size_t>(i)] == State::Free)
                    {
                        freeSet.push_back(i);
                    }
                }
                const Eigen::Index f = static_cast<Eigen::Index>(freeSet.size());
                const Vector gradient = s * w - c;
                const Real scale = 1.0 + gradient.cwiseAbs().maxCoeff();
                Real multiplier = 0.0;

                if (f > 0)
                {
                    // The equality-constrained problem on the free weights.
                    Matrix sFree(f, f);
                    Vector rhs(f);
                    Vector current(f);
                    for (Eigen::Index a = 0; a < f; ++a)
                    {
                        const Eigen::Index i = freeSet[static_cast<std::size_t>(a)];
                        current(a) = w(i);
                        // c_F - S_FB w_B = -(gradient_F - S_FF w_F)
                        rhs(a) = -gradient(i);
                        for (Eigen::Index b = 0; b < f; ++b)
                        {
                            sFree(a, b) = s(i, freeSet[static_cast<std::size_t>(b)]);
                        }
                    }
                    rhs += sFree * current;
                    const Eigen::LLT<Matrix> factor(sFree);
                    const Vector a = factor.solve(rhs);
                    const Vector b = factor.solve(Vector::Ones(f));
                    multiplier = (current.sum() - a.sum()) / b.sum();
                    const Vector target = a + multiplier * b;
                    const Vector step = target - current;

                    if (step.cwiseAbs().maxCoeff() > 1e-13 * (1.0 + current.cwiseAbs().maxCoeff()))
                    {
                        Real length = 1.0;
                        Eigen::Index blocking = -1;
                        for (Eigen::Index k = 0; k < f; ++k)
                        {
                            const Eigen::Index i = freeSet[static_cast<std::size_t>(k)];
                            Real limit = std::numeric_limits<Real>::infinity();
                            if (step(k) < 0.0)
                            {
                                limit = (lower(i) - w(i)) / step(k);
                            }
                            else if (step(k) > 0.0)
                            {
                                limit = (upper(i) - w(i)) / step(k);
                            }
                            if (limit < length)
                            {
                                length = std::max(limit, 0.0);
                                blocking = k;
                            }
                        }
                        for (Eigen::Index k = 0; k < f; ++k)
                        {
                            w(freeSet[static_cast<std::size_t>(k)]) = blocking < 0 ? target(k) : current(k) + length * step(k);
                        }
                        if (blocking >= 0)
                        {
                            // Exactly on the bound, not a rounding away from it.
                            const Eigen::Index i = freeSet[static_cast<std::size_t>(blocking)];
                            const bool down = step(blocking) < 0.0;
                            w(i) = down ? lower(i) : upper(i);
                            state[static_cast<std::size_t>(i)] = down ? State::Lower : State::Upper;
                        }
                        continue;
                    }
                }

                // The free weights are optimal for the current bounds: check
                // the multipliers of the bounds. With no free weight, any
                // multiplier of the budget between the gradients of the two
                // sides is admissible.
                Eigen::Index worst = -1;
                Real violation = 1e-10 * scale;
                if (f > 0)
                {
                    for (Eigen::Index i = 0; i < n; ++i)
                    {
                        if (!movable(i) || state[static_cast<std::size_t>(i)] == State::Free)
                        {
                            continue;
                        }
                        const Real reduced = gradient(i) - multiplier;
                        const Real excess = state[static_cast<std::size_t>(i)] == State::Lower ? -reduced : reduced;
                        if (excess > violation)
                        {
                            violation = excess;
                            worst = i;
                        }
                    }
                    if (worst < 0)
                    {
                        return w;
                    }
                    state[static_cast<std::size_t>(worst)] = State::Free;
                    continue;
                }
                Eigen::Index cheapest = -1;
                Eigen::Index dearest = -1;
                for (Eigen::Index i = 0; i < n; ++i)
                {
                    if (!movable(i))
                    {
                        continue;
                    }
                    if (state[static_cast<std::size_t>(i)] == State::Lower && (cheapest < 0 || gradient(i) < gradient(cheapest)))
                    {
                        cheapest = i;
                    }
                    if (state[static_cast<std::size_t>(i)] == State::Upper && (dearest < 0 || gradient(i) > gradient(dearest)))
                    {
                        dearest = i;
                    }
                }
                if (cheapest < 0 || dearest < 0 || gradient(dearest) - gradient(cheapest) <= violation)
                {
                    return w;
                }
                // Moving weight from the dearest to the cheapest lowers the
                // objective: free both.
                state[static_cast<std::size_t>(cheapest)] = State::Free;
                state[static_cast<std::size_t>(dearest)] = State::Free;
            }
            throw Error("the portfolio optimisation did not converge");
        }

        // One constraint of the dual method, written n'w >= b: an equality
        // (oriented so that it is violated when it enters), a lower bound
        // w_i >= l_i, or an upper bound -w_i >= -u_i.
        struct Constraint
        {
            enum class Kind
            {
                Equality,
                Lower,
                Upper,
            };
            Kind kind = Kind::Equality;
            Eigen::Index index = 0;
            Real sign = 1.0;
        };

        // min (1/2) w' G w - c' w  subject to  A w = b,  lower <= w <= upper.
        //
        // Dual active-set method of Goldfarb and Idnani (1983), section 3:
        // from the unconstrained minimum, add the most violated constraint;
        // the step is the full primal step that satisfies it, or a partial
        // one that stops where the multiplier of an active inequality would
        // turn negative, which is then dropped. J = L^-T Q and the triangle R
        // of J'N = [R; 0] (N the normals of the active constraints) are
        // updated by Givens rotations. G is positive definite.
        Vector solveDual(const Matrix &g, const Vector &c, const Matrix &a, const Vector &b, const Vector &lower, const Vector &upper)
        {
            const Eigen::Index n = g.rows();
            const Eigen::Index m = a.rows();
            if ((lower.array() > upper.array()).any())
            {
                throw Undefined("infeasible: a lower bound is above its upper bound");
            }
            const Eigen::LLT<Matrix> cholesky(g);
            if (cholesky.info() != Eigen::Success)
            {
                throw Error("the quadratic form is not positive definite");
            }
            Matrix j = cholesky.matrixU().solve(Matrix(Matrix::Identity(n, n)));
            Matrix r = Matrix::Zero(n, n);
            Vector w = cholesky.solve(c);
            Eigen::Index q = 0;
            std::vector<Constraint> active;
            std::vector<Real> u;

            const auto slack = [&](const Constraint &k) -> Real
            {
                switch (k.kind)
                {
                    case Constraint::Kind::Equality:
                        return k.sign * (a.row(k.index).dot(w) - b(k.index));
                    case Constraint::Kind::Lower:
                        return w(k.index) - lower(k.index);
                    case Constraint::Kind::Upper:
                        return upper(k.index) - w(k.index);
                }
                return 0.0;
            };
            // d = J' n.
            const auto project = [&](const Constraint &k) -> Vector
            {
                switch (k.kind)
                {
                    case Constraint::Kind::Equality:
                        return k.sign * (j.transpose() * a.row(k.index).transpose());
                    case Constraint::Kind::Lower:
                        return j.row(k.index).transpose();
                    case Constraint::Kind::Upper:
                        return -j.row(k.index).transpose();
                }
                return Vector::Zero(n);
            };
            const auto rotate = [](Real &x, Real &y, Real cosine, Real sine)
            {
                const Real first = cosine * x + sine * y;
                y = -sine * x + cosine * y;
                x = first;
            };
            // The constraint enters: rotate d so that only its first q + 1
            // entries remain, and append them to R.
            const auto add = [&](Vector d)
            {
                for (Eigen::Index k = n - 1; k > q; --k)
                {
                    if (d(k) == 0.0)
                    {
                        continue;
                    }
                    const Real h = std::hypot(d(k - 1), d(k));
                    const Real cosine = d(k - 1) / h;
                    const Real sine = d(k) / h;
                    d(k - 1) = h;
                    d(k) = 0.0;
                    for (Eigen::Index i = 0; i < n; ++i)
                    {
                        rotate(j(i, k - 1), j(i, k), cosine, sine);
                    }
                }
                r.col(q).head(q + 1) = d.head(q + 1);
                ++q;
            };
            // The active constraint at position `k` leaves: remove its column
            // of R and restore the triangle.
            const auto drop = [&](Eigen::Index k)
            {
                for (Eigen::Index col = k; col + 1 < q; ++col)
                {
                    r.col(col).head(q) = r.col(col + 1).head(q);
                }
                r.col(q - 1).setZero();
                for (Eigen::Index row = k; row + 1 < q; ++row)
                {
                    const Real h = std::hypot(r(row, row), r(row + 1, row));
                    if (h == 0.0)
                    {
                        continue;
                    }
                    const Real cosine = r(row, row) / h;
                    const Real sine = r(row + 1, row) / h;
                    for (Eigen::Index col = row; col + 1 < q; ++col)
                    {
                        rotate(r(row, col), r(row + 1, col), cosine, sine);
                    }
                    r(row + 1, row) = 0.0;
                    for (Eigen::Index i = 0; i < n; ++i)
                    {
                        rotate(j(i, row), j(i, row + 1), cosine, sine);
                    }
                }
                --q;
                active.erase(active.begin() + k);
                u.erase(u.begin() + k);
            };

            // Satisfies the constraint `p`, violated by w; false when it is
            // linearly dependent on the active ones and already satisfied.
            const auto enter = [&](Constraint p)
            {
                Real plus = 0.0;
                for (int step = 0; step < 4 * static_cast<int>(n + m) + 100; ++step)
                {
                    const Vector d = project(p);
                    const Vector z = j.rightCols(n - q) * d.tail(n - q);
                    const Real curvature = d.tail(n - q).squaredNorm();
                    Vector rr = Vector::Zero(q);
                    if (q > 0)
                    {
                        rr = r.topLeftCorner(q, q).triangularView<Eigen::Upper>().solve(d.head(q));
                    }
                    const bool dependent = curvature <= 1e-24 * std::max(d.squaredNorm(), 1e-300);
                    const Real violation = slack(p);
                    // The size of the terms of the slack, for its rounding.
                    Real size = 1.0;
                    if (p.kind == Constraint::Kind::Equality)
                    {
                        size += std::abs(b(p.index)) + a.row(p.index).cwiseAbs().dot(w.cwiseAbs());
                    }
                    else
                    {
                        size += std::abs(w(p.index));
                    }
                    // The dual step: the active inequality whose multiplier
                    // reaches zero first.
                    Real partial = std::numeric_limits<Real>::infinity();
                    Eigen::Index leaving = -1;
                    for (Eigen::Index k = 0; k < q; ++k)
                    {
                        if (active[static_cast<std::size_t>(k)].kind != Constraint::Kind::Equality && rr(k) > 0.0)
                        {
                            const Real ratio = u[static_cast<std::size_t>(k)] / rr(k);
                            if (ratio < partial)
                            {
                                partial = ratio;
                                leaving = k;
                            }
                        }
                    }
                    const Real full = dependent ? std::numeric_limits<Real>::infinity() : -violation / curvature;
                    if (dependent && violation >= -1e-11 * size)
                    {
                        return;
                    }
                    if (!std::isfinite(partial) && !std::isfinite(full))
                    {
                        throw Undefined("infeasible: no portfolio satisfies every constraint at once");
                    }
                    const Real t = std::min(partial, full);
                    if (std::isfinite(full))
                    {
                        w += t * z;
                    }
                    for (Eigen::Index k = 0; k < q; ++k)
                    {
                        u[static_cast<std::size_t>(k)] -= t * rr(k);
                    }
                    plus += t;
                    if (full <= partial)
                    {
                        // A bound that enters holds exactly, not to a rounding.
                        if (p.kind == Constraint::Kind::Lower)
                        {
                            w(p.index) = lower(p.index);
                        }
                        else if (p.kind == Constraint::Kind::Upper)
                        {
                            w(p.index) = upper(p.index);
                        }
                        add(d);
                        active.push_back(p);
                        u.push_back(plus);
                        return;
                    }
                    u[static_cast<std::size_t>(leaving)] = 0.0;
                    drop(leaving);
                }
                throw Error("the quadratic program did not converge");
            };

            for (Eigen::Index k = 0; k < m; ++k)
            {
                Constraint p{Constraint::Kind::Equality, k, 1.0};
                if (slack(p) > 0.0)
                {
                    p.sign = -1.0;
                }
                enter(p);
            }
            const int maxIterations = 50 * static_cast<int>(n + m) + 100;
            for (int iteration = 0;; ++iteration)
            {
                if (iteration >= maxIterations)
                {
                    throw Error("the quadratic program did not converge");
                }
                const Real tolerance = 1e-13 * (1.0 + w.cwiseAbs().maxCoeff());
                Constraint worst;
                Real most = -tolerance;
                bool found = false;
                for (Eigen::Index i = 0; i < n; ++i)
                {
                    for (const Constraint candidate : {Constraint{Constraint::Kind::Lower, i, 1.0}, Constraint{Constraint::Kind::Upper, i, 1.0}})
                    {
                        const Real bound = candidate.kind == Constraint::Kind::Lower ? lower(i) : upper(i);
                        if (!std::isfinite(bound))
                        {
                            continue;
                        }
                        const Real s = slack(candidate);
                        if (s < most && !std::any_of(active.begin(), active.end(), [&](const Constraint &k)
                                                     { return k.kind != Constraint::Kind::Equality && k.index == i; }))
                        {
                            most = s;
                            worst = candidate;
                            found = true;
                        }
                    }
                }
                if (!found)
                {
                    break;
                }
                enter(worst);
            }
            // Exactly on the active bounds.
            for (const Constraint &k : active)
            {
                if (k.kind == Constraint::Kind::Lower)
                {
                    w(k.index) = lower(k.index);
                }
                else if (k.kind == Constraint::Kind::Upper)
                {
                    w(k.index) = upper(k.index);
                }
            }
            w = w.cwiseMax(lower).cwiseMin(upper);
            if (m > 0)
            {
                const Real scale = 1.0 + a.cwiseAbs().maxCoeff() * w.cwiseAbs().sum() + b.cwiseAbs().maxCoeff();
                if ((a * w - b).cwiseAbs().maxCoeff() > 1e-9 * scale)
                {
                    throw Error("the quadratic program did not converge: an equality is not met");
                }
            }
            return w;
        }

        struct Problem
        {
            Matrix sigma;
            Vector lower;
            Vector upper;
        };

        Problem problem(MatrixView covariance, std::span<const Real> lower, std::span<const Real> upper)
        {
            Problem p;
            p.sigma = toMatrix(covariance);
            p.lower = toVector(lower, covariance.rows(), "lower");
            p.upper = toVector(upper, covariance.rows(), "upper");
            return p;
        }

    } // namespace

    std::vector<Real> equal_weights(Index assets)
    {
        if (assets == 0)
        {
            throw Error("an equal-weight portfolio needs at least one asset");
        }
        return std::vector<Real>(assets, 1.0 / static_cast<Real>(assets));
    }

    Real portfolio_variance(MatrixView covariance, std::span<const Real> weights)
    {
        if (covariance.rows() != covariance.cols() || covariance.rows() != weights.size())
        {
            throw Error("the covariance must be square, with one row per weight");
        }
        Real variance = 0.0;
        for (Index i = 0; i < weights.size(); ++i)
        {
            Real row = 0.0;
            for (Index j = 0; j < weights.size(); ++j)
            {
                row += covariance(i, j) * weights[j];
            }
            variance += weights[i] * row;
        }
        return variance;
    }

    std::vector<Real> risk_contributions(MatrixView covariance, std::span<const Real> weights)
    {
        const Real variance = portfolio_variance(covariance, weights);
        if (!(variance > 0.0))
        {
            throw Error("risk contributions are not defined for a portfolio without variance");
        }
        std::vector<Real> contributions(weights.size());
        for (Index i = 0; i < weights.size(); ++i)
        {
            Real row = 0.0;
            for (Index j = 0; j < weights.size(); ++j)
            {
                row += covariance(i, j) * weights[j];
            }
            contributions[i] = weights[i] * row / variance;
        }
        return contributions;
    }

    std::vector<Real> mean_variance(MatrixView covariance, std::span<const Real> linear, std::span<const Real> lower, std::span<const Real> upper,
                                    std::span<const Real> start)
    {
        const Problem p = problem(covariance, lower, upper);
        const Vector c = linear.empty() ? Vector(Vector::Zero(p.sigma.rows())) : toVector(linear, covariance.rows(), "linear");
        if (start.empty())
        {
            return toStd(solveQp(p.sigma, c, p.lower, p.upper, nullptr));
        }
        const Vector from = toVector(start, covariance.rows(), "start");
        return toStd(solveQp(p.sigma, c, p.lower, p.upper, &from));
    }

    std::vector<Real> minimum_variance(MatrixView covariance, std::span<const Real> lower, std::span<const Real> upper)
    {
        return mean_variance(covariance, {}, lower, upper);
    }

    std::vector<Real> quadratic_program(MatrixView g, std::span<const Real> linear, MatrixView equalities, std::span<const Real> values,
                                        std::span<const Real> lower, std::span<const Real> upper)
    {
        if (g.empty() || g.rows() == 0 || g.rows() != g.cols())
        {
            throw Error("the quadratic form must be a square matrix with one row per variable");
        }
        const Index n = g.rows();
        const Matrix gm = Eigen::Map<const Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(g.data(), static_cast<Eigen::Index>(n),
                                                                                                                 static_cast<Eigen::Index>(n));
        if (!gm.allFinite())
        {
            throw Error("the quadratic form holds a missing or infinite value");
        }
        const Vector c = linear.empty() ? Vector(Vector::Zero(static_cast<Eigen::Index>(n))) : toVector(linear, n, "linear");
        const Index m = equalities.empty() ? 0 : equalities.rows();
        if (m > 0 && equalities.cols() != n)
        {
            throw Error("each equality must have one coefficient per variable");
        }
        if (values.size() != m)
        {
            throw Error("each equality needs its value");
        }
        Matrix a(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
        for (Index k = 0; k < m; ++k)
        {
            for (Index i = 0; i < n; ++i)
            {
                a(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(i)) = equalities(k, i);
            }
        }
        const Vector b = m == 0 ? Vector() : Vector(Eigen::Map<const Vector>(values.data(), static_cast<Eigen::Index>(m)));
        if (!a.allFinite() || !b.allFinite())
        {
            throw Error("an equality holds a missing or infinite value");
        }
        if (lower.size() != n || upper.size() != n)
        {
            throw Error("'lower' and 'upper' must have one value per variable");
        }
        const Vector l = Eigen::Map<const Vector>(lower.data(), static_cast<Eigen::Index>(n));
        const Vector h = Eigen::Map<const Vector>(upper.data(), static_cast<Eigen::Index>(n));
        if (l.array().isNaN().any() || h.array().isNaN().any())
        {
            throw Error("a bound is missing");
        }
        // A variable whose bounds are equal is fixed: it leaves the problem,
        // whose two opposite bounds would be linearly dependent.
        std::vector<Eigen::Index> movable;
        Vector out = l;
        for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); ++i)
        {
            if (l(i) < h(i))
            {
                movable.push_back(i);
            }
            else if (l(i) > h(i))
            {
                throw Undefined("infeasible: a lower bound is above its upper bound");
            }
        }
        const auto f = static_cast<Eigen::Index>(movable.size());
        if (f == static_cast<Eigen::Index>(n))
        {
            return toStd(solveDual(gm, c, a, b, l, h));
        }
        Matrix gf(f, f);
        Vector cf(f);
        Matrix af(a.rows(), f);
        Vector lf(f);
        Vector hf(f);
        Vector bf = b - a * out;
        for (Eigen::Index x = 0; x < f; ++x)
        {
            const Eigen::Index i = movable[static_cast<std::size_t>(x)];
            for (Eigen::Index y = 0; y < f; ++y)
            {
                gf(x, y) = gm(i, movable[static_cast<std::size_t>(y)]);
            }
            af.col(x) = a.col(i);
            lf(x) = l(i);
            hf(x) = h(i);
            bf += a.col(i) * out(i);
        }
        // c_F - G_FX w_X: the gradient of the fixed weights moves to the
        // linear term, as their part of A w moved to the right side above.
        for (Eigen::Index x = 0; x < f; ++x)
        {
            const Eigen::Index i = movable[static_cast<std::size_t>(x)];
            Real fixed = 0.0;
            for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(n); ++j)
            {
                if (!(l(j) < h(j)))
                {
                    fixed += gm(i, j) * out(j);
                }
            }
            cf(x) = c(i) - fixed;
        }
        if (f == 0)
        {
            if (a.rows() > 0 && bf.cwiseAbs().maxCoeff() > 1e-11 * (1.0 + b.cwiseAbs().maxCoeff()))
            {
                throw Undefined("infeasible: no portfolio satisfies every constraint at once");
            }
            return toStd(out);
        }
        const Vector solved = solveDual(gf, cf, af, bf, lf, hf);
        for (Eigen::Index x = 0; x < f; ++x)
        {
            out(movable[static_cast<std::size_t>(x)]) = solved(x);
        }
        return toStd(out);
    }

    std::vector<Real> minimum_variance(MatrixView covariance, std::span<const Real> lower, std::span<const Real> upper, MatrixView exposures,
                                       std::span<const Real> values)
    {
        (void)problem(covariance, lower, upper);
        const Index n = covariance.rows();
        const Index k = exposures.empty() ? 0 : exposures.rows();
        if (k > 0 && exposures.cols() != n)
        {
            throw Error("each exposure must have one value per asset");
        }
        if (values.size() != k)
        {
            throw Error("each exposure needs the value the portfolio must have");
        }
        // The budget, then the exposures.
        std::vector<Real> rows((k + 1) * n, 1.0);
        std::vector<Real> targets(k + 1, 1.0);
        for (Index r = 0; r < k; ++r)
        {
            for (Index i = 0; i < n; ++i)
            {
                rows[(r + 1) * n + i] = exposures(r, i);
            }
            targets[r + 1] = values[r];
        }
        try
        {
            return quadratic_program(covariance, {}, MatrixView{rows.data(), k + 1, n}, targets, lower, upper);
        }
        catch (const Undefined &)
        {
            throw Undefined("infeasible: no portfolio within the bounds has the exposures asked for");
        }
    }

    std::vector<Real> neutralize(std::span<const Real> signal, MatrixView exposures, Real max_weight)
    {
        if (!(max_weight > 0.0))
        {
            throw Error("the largest weight of an asset must be positive");
        }
        const Index k = exposures.empty() ? 0 : exposures.rows();
        if (k > 0 && exposures.cols() != signal.size())
        {
            throw Error("each exposure must have one value per asset");
        }
        // The variables are the assets of the legs.
        std::vector<Index> held;
        Real gross = 0.0;
        for (Index i = 0; i < signal.size(); ++i)
        {
            if (!std::isfinite(signal[i]))
            {
                throw Error("the signal portfolio holds a missing weight");
            }
            if (signal[i] != 0.0)
            {
                held.push_back(i);
                gross += std::abs(signal[i]);
            }
        }
        std::vector<Real> out(signal.size(), 0.0);
        if (held.empty())
        {
            throw Undefined("the signal portfolio holds nothing to neutralise");
        }
        const Index n = held.size();
        std::vector<Real> identity(n * n, 0.0);
        std::vector<Real> start(n);
        std::vector<Real> lower(n);
        std::vector<Real> upper(n);
        // The exposures, then the gross exposure, linear on fixed signs.
        std::vector<Real> rows((k + 1) * n);
        std::vector<Real> targets(k + 1, 0.0);
        for (Index j = 0; j < n; ++j)
        {
            const Index i = held[j];
            identity[j * n + j] = 1.0;
            start[j] = signal[i];
            const bool isLong = signal[i] > 0.0;
            lower[j] = isLong ? 0.0 : -max_weight;
            upper[j] = isLong ? max_weight : 0.0;
            for (Index r = 0; r < k; ++r)
            {
                const Real e = exposures(r, i);
                if (!std::isfinite(e))
                {
                    throw Error("the exposure of an asset held by the signal is missing");
                }
                rows[r * n + j] = e;
            }
            rows[k * n + j] = isLong ? 1.0 : -1.0;
        }
        targets[k] = gross;
        try
        {
            const std::vector<Real> w = quadratic_program(MatrixView{identity.data(), n, n}, start, MatrixView{rows.data(), k + 1, n}, targets, lower, upper);
            for (Index j = 0; j < n; ++j)
            {
                out[held[j]] = w[j];
            }
        }
        catch (const Undefined &)
        {
            throw Undefined("infeasible: no portfolio with the legs and the gross exposure of the signal is neutral");
        }
        return out;
    }

    std::vector<Real> maximum_sharpe(MatrixView covariance, std::span<const Real> expected_excess, std::span<const Real> lower, std::span<const Real> upper)
    {
        const Problem p = problem(covariance, lower, upper);
        const Vector mu = toVector(expected_excess, covariance.rows(), "expected_excess");
        requireFeasible(p.lower, p.upper);

        // The highest expected return within the bounds: fill the best assets
        // first.
        std::vector<Eigen::Index> order(static_cast<std::size_t>(mu.size()));
        std::iota(order.begin(), order.end(), Eigen::Index{0});
        std::stable_sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b)
                         { return mu(a) > mu(b); });
        Vector best = p.lower;
        Real rest = 1.0 - p.lower.sum();
        for (const Eigen::Index i : order)
        {
            const Real add = std::min(p.upper(i) - p.lower(i), rest);
            best(i) += add;
            rest -= add;
        }
        if (!(mu.dot(best) > 0.0))
        {
            throw Undefined("no admissible portfolio has a positive expected excess return: the maximum Sharpe ratio is not defined");
        }

        // Along the efficient frontier w(k) = argmin (1/2) w'Sw - k mu'w, the
        // Sharpe ratio rises while variance - k x return is positive and
        // falls after: its maximum is the root of that difference in k.
        Vector w = solveQp(p.sigma, Vector::Zero(mu.size()), p.lower, p.upper, nullptr);
        const auto gap = [&](Real k, Vector &weights)
        {
            weights = solveQp(p.sigma, k * mu, p.lower, p.upper, &weights);
            return weights.dot(p.sigma * weights) - k * mu.dot(weights);
        };
        Real low = 0.0;
        Real high = w.dot(p.sigma * w) / mu.dot(best);
        Vector atHigh = w;
        int doublings = 0;
        while (gap(high, atHigh) > 0.0)
        {
            low = high;
            w = atHigh;
            high *= 2.0;
            if (++doublings > 200)
            {
                throw Error("the maximum Sharpe ratio search did not find the end of the efficient frontier");
            }
        }
        for (int iteration = 0; iteration < 200 && high - low > 1e-14 * high; ++iteration)
        {
            const Real middle = 0.5 * (low + high);
            Vector candidate = w;
            if (gap(middle, candidate) > 0.0)
            {
                low = middle;
                w = candidate;
            }
            else
            {
                high = middle;
            }
        }
        Vector result = w;
        gap(0.5 * (low + high), result);
        return toStd(result);
    }

    std::vector<Real> risk_parity(MatrixView covariance)
    {
        const Matrix sigma = toMatrix(covariance);
        const Eigen::Index n = sigma.rows();
        const Real budget = 1.0 / static_cast<Real>(n);

        // Spinu, "An Algorithm for Computing Risk Parity Weights", 2013: the
        // equal-risk portfolio is, up to a scale, the minimiser of the convex
        // function (1/2) y'Sy - (1/n) sum ln y_i. Damped Newton iterations.
        const auto objective = [&](const Vector &y)
        { return 0.5 * y.dot(sigma * y) - budget * y.array().log().sum(); };
        Vector y = sigma.diagonal().cwiseSqrt().cwiseInverse() * std::sqrt(budget);
        for (int iteration = 0; iteration < 200; ++iteration)
        {
            const Vector gradient = sigma * y - budget * y.cwiseInverse();
            if (gradient.cwiseAbs().maxCoeff() <= 1e-14 * (1.0 + (sigma * y).cwiseAbs().maxCoeff()))
            {
                break;
            }
            Matrix hessian = sigma;
            hessian.diagonal() += budget * y.cwiseInverse().cwiseAbs2();
            const Vector step = -Eigen::LLT<Matrix>(hessian).solve(gradient);
            // Stay positive, and decrease.
            Real length = 1.0;
            for (Eigen::Index i = 0; i < n; ++i)
            {
                if (step(i) < 0.0)
                {
                    length = std::min(length, -0.95 * y(i) / step(i));
                }
            }
            const Real value = objective(y);
            const Real slope = gradient.dot(step);
            while (length > 1e-12 && objective(y + length * step) > value + 1e-4 * length * slope)
            {
                length *= 0.5;
            }
            if (length <= 1e-12)
            {
                break;
            }
            y += length * step;
        }
        const Vector w = y / y.sum();
        const Vector contribution = w.cwiseProduct(sigma * w) / w.dot(sigma * w);
        if (!w.allFinite() || (contribution.array() - budget).abs().maxCoeff() > 1e-8)
        {
            throw Error("the risk parity portfolio did not converge");
        }
        return toStd(w);
    }

} // namespace quantBacktest
