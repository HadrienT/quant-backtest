#include "quantBacktest/validation/effective_trials.hpp"

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/core/random.hpp"
#include "quantBacktest/metrics/performance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>

namespace quantBacktest
{

    namespace
    {

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        constexpr Real kInfinity = std::numeric_limits<Real>::infinity();

        // A square symmetric matrix, row-major.
        struct Square
        {
            Index n = 0;
            std::vector<Real> values;

            Real operator()(Index i, Index j) const { return values[i * n + j]; }
            Real &operator()(Index i, Index j) { return values[i * n + j]; }
        };

        Square correlationOf(MatrixView returns)
        {
            const Index rows = returns.rows();
            const Index cols = returns.cols();
            std::vector<Real> means(cols, 0.0);
            for (Index t = 0; t < rows; ++t)
            {
                for (Index j = 0; j < cols; ++j)
                {
                    means[j] += returns(t, j);
                }
            }
            for (Real &m : means)
            {
                m /= static_cast<Real>(rows);
            }
            Square covariance{cols, std::vector<Real>(cols * cols, 0.0)};
            for (Index t = 0; t < rows; ++t)
            {
                for (Index i = 0; i < cols; ++i)
                {
                    const Real a = returns(t, i) - means[i];
                    for (Index j = i; j < cols; ++j)
                    {
                        covariance(i, j) += a * (returns(t, j) - means[j]);
                    }
                }
            }
            Square correlation{cols, std::vector<Real>(cols * cols, 0.0)};
            for (Index i = 0; i < cols; ++i)
            {
                for (Index j = i; j < cols; ++j)
                {
                    const Real scale = std::sqrt(covariance(i, i) * covariance(j, j));
                    // A trial without variance has no correlation: zero, as
                    // the authors' code fills it.
                    Real rho = i == j ? 1.0 : (scale > 0.0 ? covariance(i, j) / scale : 0.0);
                    rho = std::clamp(rho, -1.0, 1.0);
                    correlation(i, j) = rho;
                    correlation(j, i) = rho;
                }
            }
            return correlation;
        }

        // Population mean and standard deviation, as numpy computes them.
        std::pair<Real, Real> meanAndDeviation(const std::vector<Real> &x)
        {
            const Real n = static_cast<Real>(x.size());
            const Real m = std::accumulate(x.begin(), x.end(), 0.0) / n;
            Real s = 0.0;
            for (const Real v : x)
            {
                s += (v - m) * (v - m);
            }
            return {m, std::sqrt(s / n)};
        }

        // Mean over standard deviation; with no dispersion, a sign.
        Real qualityOf(const std::vector<Real> &silhouettes)
        {
            const auto [m, s] = meanAndDeviation(silhouettes);
            if (s > 1e-12)
            {
                return m / s;
            }
            return m > 0.0 ? kInfinity : (m < 0.0 ? -kInfinity : 0.0);
        }

        // The ONC problem on a subset of the trials: the rows of the distance
        // matrix D are the points, and their Euclidean distances the D~ of the
        // paper.
        struct Problem
        {
            Index n = 0;
            std::vector<Real> points; // n x n, row i is D_i.
            Square between;           // D~, n x n.

            explicit Problem(const Square &correlation)
                : n(correlation.n), points(n * n), between{n, std::vector<Real>(n * n, 0.0)}
            {
                for (Index i = 0; i < n; ++i)
                {
                    for (Index j = 0; j < n; ++j)
                    {
                        points[i * n + j] = std::sqrt(std::max(0.0, 0.5 * (1.0 - correlation(i, j))));
                    }
                }
                for (Index i = 0; i < n; ++i)
                {
                    for (Index j = i + 1; j < n; ++j)
                    {
                        Real s = 0.0;
                        for (Index c = 0; c < n; ++c)
                        {
                            const Real d = points[i * n + c] - points[j * n + c];
                            s += d * d;
                        }
                        between(i, j) = std::sqrt(s);
                        between(j, i) = between(i, j);
                    }
                }
            }

            Real squaredToCentre(Index i, const Real *centre) const
            {
                Real s = 0.0;
                for (Index c = 0; c < n; ++c)
                {
                    const Real d = points[i * n + c] - centre[c];
                    s += d * d;
                }
                return s;
            }
        };

        // Silhouettes of Rousseeuw (1987): zero for a trial alone in its
        // cluster, as scikit-learn sets it.
        std::vector<Real> silhouettesOf(const Square &between, const std::vector<Index> &labels, Index clusters)
        {
            const Index n = labels.size();
            std::vector<Index> sizes(clusters, 0);
            for (const Index l : labels)
            {
                ++sizes[l];
            }
            std::vector<Real> out(n, 0.0);
            std::vector<Real> sums(clusters);
            for (Index i = 0; i < n; ++i)
            {
                if (sizes[labels[i]] < 2)
                {
                    continue;
                }
                std::fill(sums.begin(), sums.end(), 0.0);
                for (Index j = 0; j < n; ++j)
                {
                    sums[labels[j]] += between(i, j);
                }
                const Real a = sums[labels[i]] / static_cast<Real>(sizes[labels[i]] - 1);
                Real b = kInfinity;
                for (Index k = 0; k < clusters; ++k)
                {
                    if (k != labels[i] && sizes[k] > 0)
                    {
                        b = std::min(b, sums[k] / static_cast<Real>(sizes[k]));
                    }
                }
                const Real scale = std::max(a, b);
                out[i] = scale > 0.0 && std::isfinite(b) ? (b - a) / scale : 0.0;
            }
            return out;
        }

        // Clusters numbered in the order of their first member.
        Index renumber(std::vector<Index> &labels)
        {
            std::vector<Index> map(labels.size() + 1, npos);
            Index next = 0;
            for (Index &l : labels)
            {
                if (map[l] == npos)
                {
                    map[l] = next++;
                }
                l = map[l];
            }
            return next;
        }

        // k-means with the k-means++ start of Arthur and Vassilvitskii (2007)
        // and Lloyd's iterations. An emptied cluster takes the point farthest
        // from its centre.
        std::vector<Index> kMeans(const Problem &p, Index k, Random &random)
        {
            const Index n = p.n;
            std::vector<Real> centres(k * n);
            std::vector<Real> nearest(n, kInfinity);
            Index first = random.uniform_index(n);
            std::copy_n(p.points.begin() + static_cast<std::ptrdiff_t>(first * n), n, centres.begin());
            for (Index c = 1; c < k; ++c)
            {
                Real total = 0.0;
                for (Index i = 0; i < n; ++i)
                {
                    nearest[i] = std::min(nearest[i], p.squaredToCentre(i, &centres[(c - 1) * n]));
                    total += nearest[i];
                }
                Index chosen = n - 1;
                if (total > 0.0)
                {
                    Real draw = random.uniform() * total;
                    for (Index i = 0; i < n; ++i)
                    {
                        draw -= nearest[i];
                        if (draw < 0.0)
                        {
                            chosen = i;
                            break;
                        }
                    }
                }
                else
                {
                    chosen = random.uniform_index(n);
                }
                std::copy_n(p.points.begin() + static_cast<std::ptrdiff_t>(chosen * n), n, centres.begin() + static_cast<std::ptrdiff_t>(c * n));
            }
            std::vector<Index> labels(n, npos);
            std::vector<Real> distance(n);
            std::vector<Index> sizes(k);
            for (int iteration = 0; iteration < 300; ++iteration)
            {
                bool changed = false;
                for (Index i = 0; i < n; ++i)
                {
                    Index best = 0;
                    Real bestDistance = kInfinity;
                    for (Index c = 0; c < k; ++c)
                    {
                        const Real d = p.squaredToCentre(i, &centres[c * n]);
                        if (d < bestDistance)
                        {
                            bestDistance = d;
                            best = c;
                        }
                    }
                    distance[i] = bestDistance;
                    changed = changed || labels[i] != best;
                    labels[i] = best;
                }
                if (!changed && iteration > 0)
                {
                    break;
                }
                std::fill(centres.begin(), centres.end(), 0.0);
                std::fill(sizes.begin(), sizes.end(), 0);
                for (Index i = 0; i < n; ++i)
                {
                    ++sizes[labels[i]];
                    for (Index c = 0; c < n; ++c)
                    {
                        centres[labels[i] * n + c] += p.points[i * n + c];
                    }
                }
                for (Index c = 0; c < k; ++c)
                {
                    if (sizes[c] == 0)
                    {
                        const Index far = static_cast<Index>(std::max_element(distance.begin(), distance.end()) - distance.begin());
                        distance[far] = 0.0;
                        --sizes[labels[far]];
                        labels[far] = c;
                        sizes[c] = 1;
                        std::copy_n(p.points.begin() + static_cast<std::ptrdiff_t>(far * n), n, centres.begin() + static_cast<std::ptrdiff_t>(c * n));
                        continue;
                    }
                    for (Index d = 0; d < n; ++d)
                    {
                        centres[c * n + d] /= static_cast<Real>(sizes[c]);
                    }
                }
                // A point taken by an emptied cluster leaves its old centre a
                // sum, not a mean, for one iteration: recompute them all.
                std::fill(centres.begin(), centres.end(), 0.0);
                std::fill(sizes.begin(), sizes.end(), 0);
                for (Index i = 0; i < n; ++i)
                {
                    ++sizes[labels[i]];
                    for (Index c = 0; c < n; ++c)
                    {
                        centres[labels[i] * n + c] += p.points[i * n + c];
                    }
                }
                for (Index c = 0; c < k; ++c)
                {
                    for (Index d = 0; d < n; ++d)
                    {
                        centres[c * n + d] /= static_cast<Real>(std::max<Index>(sizes[c], 1));
                    }
                }
            }
            return labels;
        }

        struct Partition
        {
            std::vector<Index> labels;
            Index clusters = 0;
            std::vector<Real> silhouettes;
            Real quality = -kInfinity;
        };

        struct Search
        {
            const EffectiveTrialsConfig &config;
            const RunControl &control;
            // Each call to the base clustering draws from its own streams,
            // numbered in the order of the calls, which is sequential.
            std::uint64_t calls = 0;

            // clusterKMeansBase of the authors (appendix A.1).
            Partition base(const Problem &p, Index maxClusters)
            {
                const Index n = p.n;
                const Index largest = std::min(maxClusters, n - 1);
                Partition kept;
                if (n < 3 || largest < 2)
                {
                    kept.labels.resize(n);
                    std::iota(kept.labels.begin(), kept.labels.end(), Index{0});
                    kept.clusters = n;
                    kept.silhouettes.assign(n, 0.0);
                    kept.quality = 0.0;
                    return kept;
                }
                const Index perStart = largest - 1;
                const Index runs = config.initializations * perStart;
                std::vector<Partition> results(runs);
                const std::uint64_t call = calls++;
                parallel_for(runs, std::max<Index>(config.threads, 1), control,
                             [&](Index r)
                             {
                                 const Index k = 2 + r % perStart;
                                 Random random(config.seed, (call << 32) + r);
                                 Partition &out = results[r];
                                 out.labels = kMeans(p, k, random);
                                 out.clusters = renumber(out.labels);
                                 out.silhouettes = silhouettesOf(p.between, out.labels, out.clusters);
                                 out.quality = qualityOf(out.silhouettes);
                             });
                // The order of the authors' loops: starts outside, k inside;
                // a later partition replaces the kept one only if better.
                for (Partition &candidate : results)
                {
                    if (candidate.quality > kept.quality)
                    {
                        kept = std::move(candidate);
                    }
                }
                return kept;
            }

            // clusterKMeansTop of the authors (appendix A.2).
            Partition top(const Square &correlation, Index maxClusters)
            {
                control.check_cancelled();
                const Problem p(correlation);
                Partition first = base(p, maxClusters);
                if (first.clusters < 2)
                {
                    return first;
                }
                std::vector<std::vector<Index>> members(first.clusters);
                for (Index i = 0; i < p.n; ++i)
                {
                    members[first.labels[i]].push_back(i);
                }
                auto clusterQuality = [](const std::vector<Index> &group, const std::vector<Real> &silhouettes)
                {
                    std::vector<Real> s;
                    for (const Index i : group)
                    {
                        s.push_back(silhouettes[i]);
                    }
                    return qualityOf(s);
                };
                // A cluster without dispersion of its silhouettes has an
                // infinite or undefined quality: it is left as it is and does
                // not enter the mean.
                std::vector<Real> qualities(first.clusters);
                Real sum = 0.0;
                Index finite = 0;
                for (Index k = 0; k < first.clusters; ++k)
                {
                    qualities[k] = clusterQuality(members[k], first.silhouettes);
                    if (std::isfinite(qualities[k]) && members[k].size() > 1)
                    {
                        sum += qualities[k];
                        ++finite;
                    }
                }
                if (finite == 0)
                {
                    return first;
                }
                const Real meanQuality = sum / static_cast<Real>(finite);
                std::vector<Index> redo;
                for (Index k = 0; k < first.clusters; ++k)
                {
                    if (std::isfinite(qualities[k]) && members[k].size() > 1 && qualities[k] < meanQuality)
                    {
                        redo.push_back(k);
                    }
                }
                if (redo.size() <= 2)
                {
                    return first;
                }
                std::vector<Index> subset;
                Real redoMean = 0.0;
                for (const Index k : redo)
                {
                    subset.insert(subset.end(), members[k].begin(), members[k].end());
                    redoMean += qualities[k];
                }
                redoMean /= static_cast<Real>(redo.size());
                Square inner{subset.size(), std::vector<Real>(subset.size() * subset.size())};
                for (Index a = 0; a < subset.size(); ++a)
                {
                    for (Index b = 0; b < subset.size(); ++b)
                    {
                        inner(a, b) = correlation(subset[a], subset[b]);
                    }
                }
                const Partition again = top(inner, subset.size() - 1);

                Partition merged;
                merged.labels.assign(p.n, npos);
                Index next = 0;
                for (Index k = 0; k < first.clusters; ++k)
                {
                    if (std::find(redo.begin(), redo.end(), k) == redo.end())
                    {
                        for (const Index i : members[k])
                        {
                            merged.labels[i] = next;
                        }
                        ++next;
                    }
                }
                for (Index a = 0; a < subset.size(); ++a)
                {
                    merged.labels[subset[a]] = next + again.labels[a];
                }
                merged.clusters = renumber(merged.labels);
                merged.silhouettes = silhouettesOf(p.between, merged.labels, merged.clusters);
                merged.quality = qualityOf(merged.silhouettes);
                std::vector<std::vector<Index>> newMembers(merged.clusters);
                for (Index i = 0; i < p.n; ++i)
                {
                    newMembers[merged.labels[i]].push_back(i);
                }
                Real newSum = 0.0;
                Index newCount = 0;
                for (const std::vector<Index> &group : newMembers)
                {
                    const Real q = clusterQuality(group, merged.silhouettes);
                    if (std::isfinite(q) && group.size() > 1)
                    {
                        newSum += q;
                        ++newCount;
                    }
                }
                const Real newMean = newCount == 0 ? -kInfinity : newSum / static_cast<Real>(newCount);
                if (newMean <= redoMean)
                {
                    return first;
                }
                return merged;
            }
        };

    } // namespace

    EffectiveTrials effective_number_of_trials(MatrixView returns, const EffectiveTrialsConfig &config, const RunControl &control)
    {
        if (returns.empty() || returns.cols() == 0)
        {
            throw Error("the effective number of trials needs at least one trial");
        }
        if (returns.rows() < 3)
        {
            throw Error("the effective number of trials needs at least 3 periods");
        }
        for (Index k = 0; k < returns.rows() * returns.cols(); ++k)
        {
            if (!std::isfinite(returns.data()[k]))
            {
                throw Error("the table of returns holds a missing or infinite value");
            }
        }
        if (config.initializations == 0)
        {
            throw Error("the effective number of trials needs at least one initialization");
        }
        const Index n = returns.cols();
        const Square correlation = correlationOf(returns);
        Search search{config, control};
        const Partition partition = search.top(correlation, config.max_clusters == 0 ? n - 1 : config.max_clusters);

        EffectiveTrials out;
        out.trials = n;
        out.clusters = partition.clusters;
        out.labels = partition.labels;
        out.silhouettes = partition.silhouettes;
        out.quality = partition.quality;

        // Each cluster's returns, its members weighted by inverse variance.
        const Index rows = returns.rows();
        std::vector<Real> variance(n);
        for (Index j = 0; j < n; ++j)
        {
            std::vector<Real> column(rows);
            for (Index t = 0; t < rows; ++t)
            {
                column[t] = returns(t, j);
            }
            const Real s = standard_deviation(column);
            variance[j] = s * s;
        }
        out.cluster_sharpes.assign(out.clusters, kNaN);
        for (Index k = 0; k < out.clusters; ++k)
        {
            std::vector<Real> weights(n, 0.0);
            Real total = 0.0;
            bool flat = false;
            for (Index j = 0; j < n; ++j)
            {
                if (out.labels[j] == k)
                {
                    flat = flat || !(variance[j] > 0.0);
                    weights[j] = variance[j] > 0.0 ? 1.0 / variance[j] : 0.0;
                    total += weights[j];
                }
            }
            if (flat || !(total > 0.0))
            {
                continue;
            }
            std::vector<Real> series(rows, 0.0);
            for (Index t = 0; t < rows; ++t)
            {
                for (Index j = 0; j < n; ++j)
                {
                    series[t] += weights[j] / total * returns(t, j);
                }
            }
            out.cluster_sharpes[k] = sharpe_ratio(series);
        }
        std::vector<Real> defined;
        for (const Real s : out.cluster_sharpes)
        {
            if (!is_missing(s))
            {
                defined.push_back(s);
            }
        }
        out.sharpe_deviation = defined.size() < 2 ? kNaN : standard_deviation(defined);
        return out;
    }

} // namespace quantBacktest
