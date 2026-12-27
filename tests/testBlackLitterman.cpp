#include <gtest/gtest.h>

#include "quantBacktest/construction/black_litterman.hpp"
#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();

        const std::vector<Real> kSigma = {0.040, 0.012, 0.006, 0.010,
                                          0.012, 0.090, 0.015, 0.020,
                                          0.006, 0.015, 0.025, 0.004,
                                          0.010, 0.020, 0.004, 0.060};
        const std::vector<Real> kMarket = {0.4, 0.3, 0.2, 0.1};

        // How far `e` is from solving the equations of the formula as it is
        // printed, with its tau: [(tau Sigma)^-1 + P' Omega^-1 P] E =
        // (tau Sigma)^-1 Pi + P' Omega^-1 Q, both sides times tau Sigma.
        Real residual(const std::vector<Real> &e, const std::vector<Real> &pi, const std::vector<Real> &alpha, Real confidence, Real tau)
        {
            Real worst = 0.0;
            for (Index i = 0; i < 4; ++i)
            {
                Real gap = e[i] - pi[i];
                for (Index v = 0; v < 4; ++v)
                {
                    if (!std::isnan(alpha[v]))
                    {
                        const Real omega = (1.0 - confidence) / confidence * tau * kSigma[v * 4 + v];
                        const Real q = pi[v] + alpha[v];
                        gap += tau * kSigma[i * 4 + v] / omega * (e[v] - q);
                    }
                }
                worst = std::max(worst, std::abs(gap));
            }
            return worst;
        }

    } // namespace

    // The formula of Black and Litterman, whatever tau is: with an uncertainty
    // of the views proportional to that of the prior, it cancels.
    TEST(BlackLitterman, IsThePrintedFormulaForEveryTau)
    {
        for (const std::vector<Real> &alpha : {std::vector<Real>{0.02, kNaN, -0.01, kNaN}, std::vector<Real>{0.02, 0.01, -0.01, 0.03}})
        {
            for (const Real confidence : {0.1, 0.5, 0.9})
            {
                const std::vector<Real> e = black_litterman({kSigma.data(), 4, 4}, kMarket, alpha, 2.5, confidence);
                const std::vector<Real> pi = equilibrium_returns({kSigma.data(), 4, 4}, kMarket, 2.5);
                for (const Real tau : {0.01, 0.05, 1.0})
                {
                    EXPECT_LT(residual(e, pi, alpha, confidence, tau), 1e-14) << "tau " << tau;
                    EXPECT_GT(residual(pi, pi, alpha, confidence, tau), 1e-4);
                }
            }
        }
    }

    TEST(BlackLitterman, WithoutAViewIsTheEquilibrium)
    {
        const std::vector<Real> pi = equilibrium_returns({kSigma.data(), 4, 4}, kMarket, 2.5);
        // 2.5 x (0.04 x 0.4 + 0.012 x 0.3 + 0.006 x 0.2 + 0.01 x 0.1).
        EXPECT_NEAR(pi[0], 0.0545, 1e-15);
        EXPECT_EQ(black_litterman({kSigma.data(), 4, 4}, kMarket, std::vector<Real>(4, kNaN), 2.5, 0.5), pi);
        // A view that agrees with the equilibrium moves nothing.
        EXPECT_EQ(black_litterman({kSigma.data(), 4, 4}, kMarket, std::vector<Real>(4, 0.0), 2.5, 0.5), pi);
    }

    // One view with half confidence moves its asset half way, and the others
    // by their beta to it; a certain view is met.
    TEST(BlackLitterman, OneViewMovesTheOthersByTheirBeta)
    {
        const std::vector<Real> alpha = {0.02, kNaN, kNaN, kNaN};
        const std::vector<Real> pi = equilibrium_returns({kSigma.data(), 4, 4}, kMarket, 2.5);
        for (const Real confidence : {0.5, 1.0})
        {
            const std::vector<Real> e = black_litterman({kSigma.data(), 4, 4}, kMarket, alpha, 2.5, confidence);
            for (Index i = 0; i < 4; ++i)
            {
                EXPECT_NEAR(e[i] - pi[i], confidence * 0.02 * kSigma[i] / kSigma[0], 1e-16);
            }
        }
    }

    TEST(BlackLitterman, RefusesWhatHasNoMeaning)
    {
        const MatrixView sigma{kSigma.data(), 4, 4};
        const std::vector<Real> alpha(4, 0.01);
        EXPECT_THROW(black_litterman(sigma, kMarket, alpha, 0.0, 0.5), Error);
        EXPECT_THROW(black_litterman(sigma, kMarket, alpha, 2.5, 0.0), Error);
        EXPECT_THROW(black_litterman(sigma, kMarket, alpha, 2.5, 1.1), Error);
        EXPECT_THROW(black_litterman(sigma, kMarket, std::vector<Real>(3, 0.01), 2.5, 0.5), Error);
        EXPECT_THROW(black_litterman(sigma, std::vector<Real>{0.5, 0.5, kNaN, 0.0}, alpha, 2.5, 0.5), Error);
    }

} // namespace quantBacktest
