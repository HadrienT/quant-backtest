#include "quantBacktest/core/estimate.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace quantBacktest
{

    Real normal_cdf(Real x) noexcept
    {
        return 0.5 * std::erfc(-x / std::numbers::sqrt2);
    }

    Real normal_quantile(Real p)
    {
        if (!(p > 0.0 && p < 1.0))
        {
            throw Error("a probability must be strictly between 0 and 1");
        }
        // Bisection on the distribution function: slow next to a rational
        // approximation, exact to the last bit that matters, and called a
        // handful of times per run.
        Real low = -40.0;
        Real high = 40.0;
        for (int iteration = 0; iteration < 200; ++iteration)
        {
            const Real middle = 0.5 * (low + high);
            (normal_cdf(middle) < p ? low : high) = middle;
        }
        return 0.5 * (low + high);
    }

    Real chi_square_survival(Real x, Real degrees)
    {
        const Real a = 0.5 * degrees;
        const Real z = 0.5 * x;
        if (z <= 0.0)
        {
            return 1.0;
        }
        const Real logPrefix = a * std::log(z) - z - std::lgamma(a);
        if (z < a + 1.0)
        {
            Real term = 1.0 / a;
            Real sum = term;
            for (int n = 1; n < 1000; ++n)
            {
                term *= z / (a + n);
                sum += term;
                if (std::abs(term) < std::abs(sum) * 1e-16)
                {
                    break;
                }
            }
            return std::max(0.0, 1.0 - sum * std::exp(logPrefix));
        }
        // Lentz's method.
        constexpr Real tiny = 1e-300;
        Real b = z + 1.0 - a;
        Real c = 1.0 / tiny;
        Real d = 1.0 / b;
        Real h = d;
        for (int i = 1; i < 1000; ++i)
        {
            const Real an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            d = std::abs(d) < tiny ? tiny : d;
            c = b + an / c;
            c = std::abs(c) < tiny ? tiny : c;
            d = 1.0 / d;
            const Real step = d * c;
            h *= step;
            if (std::abs(step - 1.0) < 1e-16)
            {
                break;
            }
        }
        return std::exp(logPrefix) * h;
    }

    namespace
    {

        // Continued fraction of the incomplete beta function, by Lentz's
        // method (Numerical Recipes, 3rd ed., section 6.4, betacf).
        Real betaFraction(Real a, Real b, Real x)
        {
            constexpr Real tiny = 1e-300;
            const Real qab = a + b;
            const Real qap = a + 1.0;
            const Real qam = a - 1.0;
            Real c = 1.0;
            Real d = 1.0 - qab * x / qap;
            d = std::abs(d) < tiny ? tiny : d;
            d = 1.0 / d;
            Real h = d;
            for (int m = 1; m < 10000; ++m)
            {
                const Real m2 = 2.0 * m;
                Real aa = m * (b - m) * x / ((qam + m2) * (a + m2));
                d = 1.0 + aa * d;
                d = std::abs(d) < tiny ? tiny : d;
                c = 1.0 + aa / c;
                c = std::abs(c) < tiny ? tiny : c;
                d = 1.0 / d;
                h *= d * c;
                aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
                d = 1.0 + aa * d;
                d = std::abs(d) < tiny ? tiny : d;
                c = 1.0 + aa / c;
                c = std::abs(c) < tiny ? tiny : c;
                d = 1.0 / d;
                const Real step = d * c;
                h *= step;
                if (std::abs(step - 1.0) < 1e-15)
                {
                    break;
                }
            }
            return h;
        }

        // Regularised incomplete beta I_x(a, b).
        Real incompleteBeta(Real a, Real b, Real x)
        {
            if (x <= 0.0)
            {
                return 0.0;
            }
            if (x >= 1.0)
            {
                return 1.0;
            }
            const Real front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x));
            if (x < (a + 1.0) / (a + b + 2.0))
            {
                return front * betaFraction(a, b, x) / a;
            }
            return 1.0 - front * betaFraction(b, a, 1.0 - x) / b;
        }

    } // namespace

    Real student_t_survival(Real t, Real degrees)
    {
        if (!(degrees > 0.0))
        {
            throw Error("Student's t law needs a positive number of degrees of freedom");
        }
        if (std::isnan(t))
        {
            return t;
        }
        // P(|T| > |t|) = I_{v / (v + t^2)}(v / 2, 1 / 2).
        const Real tail = 0.5 * incompleteBeta(0.5 * degrees, 0.5, degrees / (degrees + t * t));
        return t >= 0.0 ? tail : 1.0 - tail;
    }

    Real student_t_quantile(Real p, Real degrees)
    {
        if (!(p > 0.0 && p < 1.0))
        {
            throw Error("a probability must be strictly between 0 and 1");
        }
        Real low = -1.0;
        Real high = 1.0;
        while (1.0 - student_t_survival(low, degrees) > p)
        {
            low *= 2.0;
        }
        while (1.0 - student_t_survival(high, degrees) < p)
        {
            high *= 2.0;
        }
        for (int iteration = 0; iteration < 200; ++iteration)
        {
            const Real middle = 0.5 * (low + high);
            (1.0 - student_t_survival(middle, degrees) < p ? low : high) = middle;
        }
        return 0.5 * (low + high);
    }

} // namespace quantBacktest
