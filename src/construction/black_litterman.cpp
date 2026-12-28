#include "quantBacktest/construction/black_litterman.hpp"

#include "quantBacktest/core/error.hpp"

#include <Eigen/Dense>

#include <cmath>

namespace quantBacktest
{

    std::vector<Real> equilibrium_returns(MatrixView covariance, std::span<const Real> market, Real risk_aversion)
    {
        const Index n = market.size();
        if (n == 0 || covariance.rows() != n || covariance.cols() != n)
        {
            throw Error("the covariance must be square, with one row per market weight");
        }
        if (!(risk_aversion > 0.0) || !std::isfinite(risk_aversion))
        {
            throw Error("the risk aversion must be positive");
        }
        std::vector<Real> out(n, 0.0);
        for (Index i = 0; i < n; ++i)
        {
            for (Index j = 0; j < n; ++j)
            {
                out[i] += covariance(i, j) * market[j];
            }
            out[i] *= risk_aversion;
            if (!std::isfinite(out[i]))
            {
                throw Error("the covariance or the market portfolio holds a missing or infinite value");
            }
        }
        return out;
    }

    std::vector<Real> black_litterman(MatrixView covariance, std::span<const Real> market, std::span<const Real> alpha, Real risk_aversion, Real confidence)
    {
        std::vector<Real> out = equilibrium_returns(covariance, market, risk_aversion);
        if (alpha.size() != out.size())
        {
            throw Error("the views must have one value per asset, NaN for no view");
        }
        if (!(confidence > 0.0 && confidence <= 1.0))
        {
            throw Error("the confidence in the views must be above 0 % and at most 100 %");
        }
        std::vector<Index> views;
        for (Index i = 0; i < alpha.size(); ++i)
        {
            if (std::isinf(alpha[i]))
            {
                throw Error("a view is infinite");
            }
            if (!std::isnan(alpha[i]))
            {
                views.push_back(i);
            }
        }
        if (views.empty())
        {
            return out;
        }
        // The same posterior without the inverse of the prior:
        // E = Pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P Pi),
        // where Q - P Pi is alpha. tau divides out.
        const auto k = static_cast<Eigen::Index>(views.size());
        Eigen::MatrixXd inner(k, k);
        Eigen::VectorXd gap(k);
        for (Eigen::Index a = 0; a < k; ++a)
        {
            const Index i = views[static_cast<std::size_t>(a)];
            gap(a) = alpha[i];
            for (Eigen::Index b = 0; b < k; ++b)
            {
                inner(a, b) = covariance(i, views[static_cast<std::size_t>(b)]);
            }
            inner(a, a) += (1.0 - confidence) / confidence * covariance(i, i);
        }
        const Eigen::LLT<Eigen::MatrixXd> factor(inner);
        if (factor.info() != Eigen::Success)
        {
            throw Error("the covariance is not positive definite: with no more periods than assets, use the shrunk estimator");
        }
        const Eigen::VectorXd x = factor.solve(gap);
        for (Index i = 0; i < out.size(); ++i)
        {
            for (Eigen::Index b = 0; b < k; ++b)
            {
                out[i] += covariance(i, views[static_cast<std::size_t>(b)]) * x(b);
            }
        }
        return out;
    }

} // namespace quantBacktest
