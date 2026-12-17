#ifndef QUANTBACKTEST_CORE_ESTIMATE_HPP
#define QUANTBACKTEST_CORE_ESTIMATE_HPP

#include "quantBacktest/core/types.hpp"

#include <string>

namespace quantBacktest
{

    /// A figure as it is returned: with its uncertainty and with what it
    /// means. A metric that cannot be bracketed is not returned at all
    /// (companion, section 14).
    struct Estimate
    {
        Real value = 0.0;
        Real standard_error = 0.0;
        /// Bounds of the confidence interval at level `confidence`.
        Real lower = 0.0;
        Real upper = 0.0;
        Real confidence = 0.0;
        /// How the uncertainty was obtained. In English, ready to be shown.
        std::string method;
        /// Units, annualisation and definition of the value.
        std::string convention;
        /// The unit of `value`, `lower` and `upper`, short, ready to label an
        /// axis or a cell ("annualised Sharpe ratio", "return", "probability",
        /// "count"...). Empty where the caller states it elsewhere.
        std::string unit;
    };

    /// Standard normal distribution function, and its inverse for p in (0, 1).
    Real normal_cdf(Real x) noexcept;
    Real normal_quantile(Real p);

    /// Survival function of the chi-square law with `degrees` degrees of
    /// freedom: the regularised upper incomplete gamma Q(k/2, x/2), by its
    /// series below a + 1 and its continued fraction above (Press, Teukolsky,
    /// Vetterling and Flannery, "Numerical Recipes", 3rd ed., 2007,
    /// section 6.2). One for x <= 0.
    Real chi_square_survival(Real x, Real degrees);

    /// Survival function P(T > t) of Student's t law with `degrees` degrees
    /// of freedom, through the regularised incomplete beta function
    /// I_x(a, b) evaluated by its continued fraction (same reference,
    /// section 6.4), and its inverse for p in (0, 1), by bisection.
    Real student_t_survival(Real t, Real degrees);
    Real student_t_quantile(Real p, Real degrees);

} // namespace quantBacktest

#endif
