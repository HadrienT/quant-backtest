#include "quantBacktest/construction/signal_portfolio.hpp"

#include "quantBacktest/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace quantBacktest
{

    namespace
    {

        // Scales the positive weights to sum to `up` and the negative ones to
        // `-down`; a leg that should exist and weighs nothing is a day
        // without a portfolio.
        void normalise(std::vector<Real> &w, bool needLong, bool needShort, const char *what)
        {
            Real positive = 0.0;
            Real negative = 0.0;
            for (const Real x : w)
            {
                (x > 0.0 ? positive : negative) += x > 0.0 ? x : -x;
            }
            if ((needLong && !(positive > 0.0)) || (needShort && !(negative > 0.0)))
            {
                throw Undefined(std::string(what) + ": a leg holds no weight on this day");
            }
            for (Real &x : w)
            {
                if (x > 0.0)
                {
                    x /= positive;
                }
                else if (x < 0.0)
                {
                    x /= negative;
                }
            }
        }

    } // namespace

    std::vector<Real> average_ranks(std::span<const Real> score)
    {
        std::vector<Index> order;
        for (Index i = 0; i < score.size(); ++i)
        {
            if (!std::isnan(score[i]))
            {
                order.push_back(i);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](Index a, Index b)
                         { return score[a] < score[b]; });
        std::vector<Real> rank(score.size(), std::nan(""));
        for (Index k = 0; k < order.size();)
        {
            Index end = k + 1;
            while (end < order.size() && score[order[end]] == score[order[k]])
            {
                ++end;
            }
            // Positions k..end-1, ranks k+1..end: their mean.
            const Real mean = 0.5 * static_cast<Real>(k + 1 + end);
            for (Index j = k; j < end; ++j)
            {
                rank[order[j]] = mean;
            }
            k = end;
        }
        return rank;
    }

    std::vector<Real> leg_weights(std::span<const Real> score, std::span<const std::int8_t> side, LegWeighting weighting, bool long_at_top)
    {
        if (side.size() != score.size())
        {
            throw Error("one leg per asset is needed");
        }
        bool hasLong = false;
        bool hasShort = false;
        for (Index i = 0; i < side.size(); ++i)
        {
            if (side[i] != 0 && std::isnan(score[i]))
            {
                throw Error("an asset of a leg has no score");
            }
            hasLong = hasLong || side[i] > 0;
            hasShort = hasShort || side[i] < 0;
        }
        if (!hasLong)
        {
            throw Undefined("the long leg is empty on this day");
        }
        std::vector<Real> w(score.size(), 0.0);
        if (weighting == LegWeighting::Equal)
        {
            for (Index i = 0; i < side.size(); ++i)
            {
                w[i] = static_cast<Real>(side[i]);
            }
            normalise(w, true, hasShort, "long_short");
            return w;
        }
        // The distance from the centre of the candidates, toward the end the
        // leg is chosen at.
        const std::vector<Real> value = weighting == LegWeighting::Rank ? average_ranks(score) : std::vector<Real>(score.begin(), score.end());
        Real centre = 0.0;
        Index count = 0;
        for (const Real v : value)
        {
            if (!std::isnan(v))
            {
                centre += v;
                ++count;
            }
        }
        centre /= static_cast<Real>(count);
        for (Index i = 0; i < side.size(); ++i)
        {
            if (side[i] == 0)
            {
                continue;
            }
            const Real towardTop = value[i] - centre;
            const bool atTop = (side[i] > 0) == long_at_top;
            w[i] = static_cast<Real>(side[i]) * std::max(0.0, atTop ? towardTop : -towardTop);
        }
        normalise(w, true, hasShort, "long_short");
        return w;
    }

    std::vector<Real> rank_weights(std::span<const Real> score)
    {
        const std::vector<Real> rank = average_ranks(score);
        Real mean = 0.0;
        Index count = 0;
        for (const Real z : rank)
        {
            if (!std::isnan(z))
            {
                mean += z;
                ++count;
            }
        }
        if (count < 2)
        {
            throw Undefined("rank_weights: fewer than two assets have a score on this day");
        }
        mean /= static_cast<Real>(count);
        std::vector<Real> w(score.size(), 0.0);
        for (Index i = 0; i < score.size(); ++i)
        {
            w[i] = std::isnan(rank[i]) ? 0.0 : rank[i] - mean;
        }
        normalise(w, true, true, "rank_weights");
        return w;
    }

    std::vector<Real> proportional_weights(std::span<const Real> score)
    {
        std::vector<Real> w(score.size(), 0.0);
        bool any = false;
        for (Index i = 0; i < score.size(); ++i)
        {
            if (!std::isnan(score[i]) && score[i] != 0.0)
            {
                if (!std::isfinite(score[i]))
                {
                    throw Error("proportional: a score is infinite");
                }
                w[i] = score[i];
                any = true;
            }
        }
        if (!any)
        {
            throw Undefined("proportional: no asset has a score other than zero on this day");
        }
        normalise(w, false, false, "proportional");
        return w;
    }

} // namespace quantBacktest
