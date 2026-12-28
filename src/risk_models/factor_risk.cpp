#include "quantBacktest/risk_models/factor_risk.hpp"

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/core/random.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace quantBacktest
{

    namespace
    {

        using Matrix = Eigen::MatrixXd;
        using Vector = Eigen::VectorXd;
        using RowMatrix = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
        /// Under this fraction of the largest, an eigenvalue is a zero: the
        /// industry constraint makes one when the market values do not move.
        constexpr Real kZeroEigenvalue = 1e-10;

        Eigen::Index idx(Index i)
        {
            return static_cast<Eigen::Index>(i);
        }

        /// Industries of the rows `first` to `last`, both included: one more
        /// than the largest code.
        Index industry_count(const FactorMarket &market, Index first, Index last)
        {
            if (market.industries.empty())
            {
                return 0;
            }
            const Index assets = market.returns.cols();
            Index count = 0;
            for (const std::int32_t code : market.industries.subspan(first * assets, (last + 1 - first) * assets))
            {
                count = std::max(count, code < 0 ? Index{0} : static_cast<Index>(code) + 1);
            }
            if (count > assets)
            {
                throw Error("there are more industries than assets: number the industries 0, 1, 2...");
            }
            if (count < 2)
            {
                throw Error("a single industry is the market: give at least two industries, or none");
            }
            return count;
        }

        void validate(const FactorMarket &market)
        {
            const Index rows = market.returns.rows();
            const Index assets = market.returns.cols();
            if (market.returns.empty() || rows == 0 || assets == 0)
            {
                throw Error("a factor risk model needs returns");
            }
            if (market.market_equity.empty() || market.market_equity.rows() != rows || market.market_equity.cols() != assets)
            {
                throw Error("the market values must have the shape of the returns");
            }
            if (!market.industries.empty() && market.industries.size() != rows * assets)
            {
                throw Error("the industries must have the shape of the returns");
            }
            if (market.styles.size() != rows * assets * market.style_count)
            {
                throw Error("the styles must have one value per period, asset and style");
            }
            for (Index k = 0; k < rows * assets; ++k)
            {
                if (std::isinf(market.returns.data()[k]))
                {
                    throw Error("a return is infinite");
                }
                const Real value = market.market_equity.data()[k];
                if (std::isinf(value) || value <= 0.0)
                {
                    throw Error("a market value must be positive and finite, or NaN where it is missing");
                }
            }
            for (const Real x : market.styles)
            {
                if (std::isinf(x))
                {
                    throw Error("a style is infinite");
                }
            }
        }

        void validate(const FactorRiskConfig &config)
        {
            for (const Real halfLife : {config.volatility_half_life, config.correlation_half_life, config.specific_half_life})
            {
                if (!(halfLife > 0.0) || !std::isfinite(halfLife))
                {
                    throw Error("a half-life must be a positive number of periods");
                }
            }
            if (config.lookback < 2 || config.volatility_lags >= config.lookback || config.correlation_lags >= config.lookback ||
                config.specific_lags >= config.lookback)
            {
                throw Error("the lookback must hold at least two periods, and more periods than Newey-West lags");
            }
            if (config.minimum_observations < 1 || config.minimum_observations > config.lookback)
            {
                throw Error("the minimum number of observations must be between 1 and the lookback");
            }
            if (config.regime_lookback > 0 ? !(config.regime_half_life > 0.0) || !std::isfinite(config.regime_half_life) : config.regime_half_life != 0.0)
            {
                throw Error("the volatility regime adjustment needs a lookback and a positive half-life, or zero for both");
            }
        }

        /// The exposures known at one close.
        struct Design
        {
            std::vector<Index> assets;
            std::vector<Index> industry;
            Matrix exposures;
            Vector weights;
            /// f = expansion * g, where g leaves out the industry of largest
            /// market value: the constraint on the industry returns.
            Matrix expansion;
            /// Moves the mean of the industry returns, under the market values
            /// of this close, to the market. It changes the return of no asset.
            Matrix centre;
        };

        Design design_at(const FactorMarket &market, Index row, Index industries)
        {
            const Index assets = market.returns.cols();
            const Index styles = market.style_count;
            const std::string at = " at row " + std::to_string(row);
            Design d;
            for (Index i = 0; i < assets; ++i)
            {
                const Index cell = row * assets + i;
                bool covered = !is_missing(market.market_equity(row, i)) && (industries == 0 || market.industries[cell] >= 0);
                for (Index s = 0; covered && s < styles; ++s)
                {
                    covered = !is_missing(market.styles[cell * styles + s]);
                }
                if (covered)
                {
                    d.assets.push_back(i);
                    d.industry.push_back(industries == 0 ? 0 : static_cast<Index>(market.industries[cell]));
                }
            }
            const Eigen::Index n = idx(d.assets.size());
            if (n == 0)
            {
                throw Error("no asset has a market value, an industry and every style" + at);
            }
            const Index factors = 1 + industries + styles;
            d.exposures = Matrix::Zero(n, idx(factors));
            Vector equity(n);
            for (Eigen::Index a = 0; a < n; ++a)
            {
                equity(a) = market.market_equity(row, d.assets[static_cast<Index>(a)]);
            }
            d.weights = equity.cwiseSqrt();
            d.exposures.col(0).setOnes();
            Vector industryEquity = Vector::Zero(idx(industries));
            if (industries > 0)
            {
                for (Eigen::Index a = 0; a < n; ++a)
                {
                    const Eigen::Index j = idx(d.industry[static_cast<Index>(a)]);
                    d.exposures(a, 1 + j) = 1.0;
                    industryEquity(j) += equity(a);
                }
            }
            for (Index s = 0; s < styles; ++s)
            {
                Vector x(n);
                for (Eigen::Index a = 0; a < n; ++a)
                {
                    x(a) = market.styles[(row * assets + d.assets[static_cast<Index>(a)]) * styles + s];
                }
                const Real spread = std::sqrt((x.array() - x.mean()).square().mean());
                if (!(spread > 1e-12 * x.cwiseAbs().maxCoeff()))
                {
                    throw Error("style " + std::to_string(s) + " is the same for every asset" + at);
                }
                d.exposures.col(idx(1 + industries + s)) = (x.array() - equity.dot(x) / equity.sum()) / spread;
            }
            if (industries == 0)
            {
                d.expansion = Matrix::Identity(idx(factors), idx(factors));
                d.centre = d.expansion;
                return d;
            }
            d.centre = Matrix::Identity(idx(factors), idx(factors));
            const Eigen::RowVectorXd share = industryEquity.transpose() / industryEquity.sum();
            d.centre.row(0).segment(1, idx(industries)) = share;
            d.centre.block(1, 1, idx(industries), idx(industries)).rowwise() -= share;
            Eigen::Index largest = 0;
            industryEquity.maxCoeff(&largest);
            d.expansion = Matrix::Zero(idx(factors), idx(factors) - 1);
            Eigen::Index column = 0;
            for (Eigen::Index k = 0; k < idx(factors); ++k)
            {
                if (k == 1 + largest)
                {
                    continue;
                }
                d.expansion(k, column) = 1.0;
                if (k >= 1 && k <= idx(industries))
                {
                    d.expansion(1 + largest, column) = -industryEquity(k - 1) / industryEquity(largest);
                }
                ++column;
            }
            return d;
        }

        /// The regression across assets that explains the returns of one row.
        struct CrossSection
        {
            std::vector<Index> assets;
            /// Exposures, weights and (X'WX)^-1 in the reduced factors g.
            Matrix exposures;
            Vector weights;
            Matrix inverse;
            Matrix expansion;
            Matrix centre;
            Vector factors;
            Vector residuals;
            Vector leverage;

            /// X (X'WX)^-1.
            Matrix projection;

            /// X' diag(w^2 variance) X. `variance` holds one value per asset of
            /// the market. (X'WX)^-1 on both sides makes it B diag(variance) B'
            /// for the reduced factors, B = (X'WX)^-1 X'W.
            Matrix inner_noise(const Vector &variance) const
            {
                Vector scaled(weights.size());
                for (Eigen::Index a = 0; a < scaled.size(); ++a)
                {
                    scaled(a) = weights(a) * weights(a) * variance(idx(assets[static_cast<Index>(a)]));
                }
                return exposures.transpose() * (scaled.asDiagonal() * exposures);
            }
        };

        CrossSection cross_section(const FactorMarket &market, Index row, Index industries)
        {
            const Design d = design_at(market, row - 1, industries);
            std::vector<Eigen::Index> kept;
            CrossSection c;
            std::vector<bool> present(industries, false);
            for (Index a = 0; a < d.assets.size(); ++a)
            {
                if (!is_missing(market.returns(row, d.assets[a])))
                {
                    kept.push_back(idx(a));
                    c.assets.push_back(d.assets[a]);
                    if (industries > 0)
                    {
                        present[d.industry[a]] = true;
                    }
                }
            }
            const std::string at = " in the cross-section of row " + std::to_string(row);
            for (Index j = 0; j < industries; ++j)
            {
                if (!present[j])
                {
                    throw Error("industry " + std::to_string(j) + " has no asset" + at);
                }
            }
            const Eigen::Index n = idx(kept.size());
            c.expansion = d.expansion;
            c.centre = d.centre;
            if (n <= c.expansion.cols())
            {
                throw Error("there are not more assets than factors" + at);
            }
            c.exposures = d.exposures(kept, Eigen::placeholders::all) * d.expansion;
            c.weights = d.weights(kept);
            // Only their proportions matter; this keeps X'WX well scaled.
            c.weights /= c.weights.mean();
            Vector returns(n);
            for (Eigen::Index a = 0; a < n; ++a)
            {
                returns(a) = market.returns(row, c.assets[static_cast<Index>(a)]);
            }
            Eigen::ColPivHouseholderQR<Matrix> rank(c.weights.cwiseSqrt().asDiagonal() * c.exposures);
            rank.setThreshold(1e-9);
            if (rank.rank() < c.exposures.cols())
            {
                throw Error("the factors are collinear" + at);
            }
            const Matrix normal = c.exposures.transpose() * c.weights.asDiagonal() * c.exposures;
            c.inverse = normal.ldlt().solve(Matrix::Identity(normal.rows(), normal.cols()));
            const Vector reduced = c.inverse * (c.exposures.transpose() * c.weights.cwiseProduct(returns));
            c.factors = c.expansion * reduced;
            c.residuals = returns - c.exposures * reduced;
            c.projection = c.exposures * c.inverse;
            c.leverage = c.weights.cwiseProduct(c.projection.cwiseProduct(c.exposures).rowwise().sum());
            return c;
        }

        /// Exponential weights of `count` periods, the last one the heaviest,
        /// summing to one.
        Vector decay_weights(Index count, Real halfLife)
        {
            Vector w(idx(count));
            for (Index t = 0; t < count; ++t)
            {
                w(idx(t)) = std::exp2(-static_cast<Real>(count - 1 - t) / halfLife);
            }
            return w / w.sum();
        }

        /// The Bartlett sum of Newey and West on the rows of `x`, each already
        /// multiplied by the square root of its weight.
        Matrix long_run(const Matrix &x, Index lags)
        {
            Matrix out = x.transpose() * x;
            for (Index lag = 1; lag <= lags; ++lag)
            {
                const Eigen::Index kept = x.rows() - idx(lag);
                const Matrix cross = x.bottomRows(kept).transpose() * x.topRows(kept);
                out += (1.0 - static_cast<Real>(lag) / static_cast<Real>(lags + 1)) * (cross + cross.transpose());
            }
            return out;
        }

        struct CovarianceEstimator
        {
            Vector volatilityWeights;
            Vector rootVolatility;
            Vector rootCorrelation;
            Index volatilityLags;
            Index correlationLags;

            explicit CovarianceEstimator(const FactorRiskConfig &config)
                : volatilityWeights(decay_weights(config.lookback, config.volatility_half_life)),
                  rootVolatility(volatilityWeights.cwiseSqrt()),
                  rootCorrelation(decay_weights(config.lookback, config.correlation_half_life).cwiseSqrt()),
                  volatilityLags(config.volatility_lags),
                  correlationLags(config.correlation_lags)
            {
            }

            Matrix operator()(const Matrix &factors) const
            {
                const Vector variance = long_run(rootVolatility.asDiagonal() * factors, volatilityLags).diagonal();
                const Matrix covariance = long_run(rootCorrelation.asDiagonal() * factors, correlationLags);
                Vector scale(variance.size());
                for (Eigen::Index k = 0; k < scale.size(); ++k)
                {
                    scale(k) = covariance(k, k) > 0.0 ? std::sqrt(std::max(variance(k), 0.0) / covariance(k, k)) : 0.0;
                }
                return scale.asDiagonal() * covariance * scale.asDiagonal();
            }
        };

        template <typename Estimator>
        Matrix eigenfactor_adjusted(const Matrix &covariance, const Estimator &estimate, const FactorRiskConfig &config)
        {
            const Eigen::SelfAdjointEigenSolver<Matrix> truth(covariance);
            const Vector variances = truth.eigenvalues().cwiseMax(0.0);
            const Eigen::Index size = variances.size();
            Eigen::Index zeros = 0;
            while (zeros < size && variances(zeros) <= kZeroEigenvalue * variances(size - 1))
            {
                ++zeros;
            }
            const Matrix root = variances.cwiseSqrt().asDiagonal() * truth.eigenvectors().transpose();
            Vector ratio = Vector::Zero(size);
            Matrix draws(idx(config.lookback), size);
            for (Index m = 0; m < config.eigenfactor_simulations; ++m)
            {
                Random random(config.seed, m);
                for (Eigen::Index t = 0; t < draws.rows(); ++t)
                {
                    for (Eigen::Index k = 0; k < size; ++k)
                    {
                        draws(t, k) = random.normal();
                    }
                }
                const Eigen::SelfAdjointEigenSolver<Matrix> simulated(estimate(draws * root));
                const Matrix &u = simulated.eigenvectors();
                for (Eigen::Index k = zeros; k < size; ++k)
                {
                    ratio(k) += u.col(k).dot(covariance * u.col(k)) / simulated.eigenvalues()(k);
                }
            }
            ratio /= static_cast<Real>(config.eigenfactor_simulations);
            ratio.head(zeros).setOnes();
            return truth.eigenvectors() * variances.cwiseProduct(ratio).asDiagonal() * truth.eigenvectors().transpose();
        }

        /// The specific returns read with one set of weights and lags.
        struct SpecificVariance
        {
            /// Variance of the residuals of each asset, zero without any.
            Vector observed;
            /// Solution delta^2 >= 0 of
            ///
            ///     observed_i = sum_j (I - H)_ij^2 delta_j^2,
            ///
            /// averaged over the periods. The sum over j is
            /// (1 - 2 h_i) delta_i^2 + x_i' N x_i, N the noise of the factor
            /// returns, so no assets x assets matrix is formed.
            Vector variance;
        };

        SpecificVariance specific_variance(std::span<const CrossSection> sections, Index assets, Real halfLife, Index lags)
        {
            const Index periods = sections.size();
            const Vector weights = decay_weights(periods, halfLife);
            Matrix residuals = Matrix::Zero(idx(periods), idx(assets));
            Vector total = Vector::Zero(idx(assets));
            Vector leverage = Vector::Zero(idx(assets));
            Vector own = Vector::Zero(idx(assets));
            for (Index t = 0; t < periods; ++t)
            {
                const Real weight = weights(idx(t));
                for (Index a = 0; a < sections[t].assets.size(); ++a)
                {
                    const Eigen::Index i = idx(sections[t].assets[a]);
                    const Real h = sections[t].leverage(idx(a));
                    residuals(idx(t), i) = std::sqrt(weight) * sections[t].residuals(idx(a));
                    total(i) += weight;
                    leverage(i) += weight * h;
                    own(i) += weight * h * h;
                }
            }
            SpecificVariance out;
            out.observed = residuals.colwise().squaredNorm();
            for (Index lag = 1; lag <= lags; ++lag)
            {
                const Eigen::Index kept = idx(periods - lag);
                const Real bartlett = 2.0 * (1.0 - static_cast<Real>(lag) / static_cast<Real>(lags + 1));
                out.observed += bartlett * residuals.bottomRows(kept).cwiseProduct(residuals.topRows(kept)).colwise().sum().transpose();
            }
            // Share of its own variance that the residual of an asset keeps;
            // nothing is left of an asset alone in its industry.
            Vector kept = Vector::Zero(idx(assets));
            for (Eigen::Index i = 0; i < total.size(); ++i)
            {
                if (total(i) > 0.0)
                {
                    out.observed(i) = std::max(out.observed(i), 0.0) / total(i);
                    kept(i) = 1.0 + (own(i) - 2.0 * leverage(i)) / total(i);
                    own(i) /= total(i);
                }
            }
            out.variance = out.observed;
            for (int iteration = 0; iteration < 500; ++iteration)
            {
                Vector spill = Vector::Zero(idx(assets));
                for (Index t = 0; t < periods; ++t)
                {
                    const CrossSection &c = sections[t];
                    const Vector noise = (c.projection * c.inner_noise(out.variance)).cwiseProduct(c.projection).rowwise().sum();
                    for (Index a = 0; a < c.assets.size(); ++a)
                    {
                        spill(idx(c.assets[a])) += weights(idx(t)) * noise(idx(a));
                    }
                }
                bool settled = true;
                for (Eigen::Index i = 0; i < total.size(); ++i)
                {
                    if (!(kept(i) > 1e-6))
                    {
                        continue;
                    }
                    // The variance that solves equation i, the others held
                    // still. A residual smaller than the noise the others put
                    // in it says zero.
                    const Real others = spill(i) / total(i) - own(i) * out.variance(i);
                    const Real next = std::max((out.observed(i) - others) / kept(i), 0.0);
                    settled = settled && std::abs(next - out.variance(i)) <= 1e-9 * std::max(out.observed(i), others);
                    // Two assets alone in an industry only tell the sum of
                    // their variances, and the plain step swings around it for
                    // ever. Half a step stops the swing; one in ten is enough,
                    // and does not slow the rest.
                    out.variance(i) = iteration % 10 != 9 ? next : 0.5 * (out.variance(i) + next);
                }
                if (settled)
                {
                    return out;
                }
            }
            throw Error("the specific variances cannot be told from the factor returns: too few assets per factor, or an asset that dominates its industry");
        }

        /// Specific volatility of the assets of `d` marked structural, from
        /// that of the others.
        void fill_structural(const Design &d, Index industries, FactorRiskModel &model)
        {
            std::vector<Eigen::Index> full;
            std::vector<Eigen::Index> brief;
            std::vector<bool> present(industries, false);
            for (Index a = 0; a < d.assets.size(); ++a)
            {
                const bool enough = model.structural[d.assets[a]] == 0;
                (enough ? full : brief).push_back(idx(a));
                if (enough && industries > 0)
                {
                    present[d.industry[a]] = true;
                }
            }
            if (brief.empty())
            {
                return;
            }
            const Eigen::Index n = idx(full.size());
            if (n <= d.exposures.cols())
            {
                throw Error("not enough assets have a specific volatility of their own to give one to the others");
            }
            for (const Eigen::Index a : brief)
            {
                if (industries > 0 && !present[d.industry[static_cast<Index>(a)]])
                {
                    throw Error("industry " + std::to_string(d.industry[static_cast<Index>(a)]) +
                                " has no asset with a specific volatility of its own");
                }
            }
            Vector volatility(n);
            for (Eigen::Index a = 0; a < n; ++a)
            {
                volatility(a) = model.specific_volatility[d.assets[static_cast<Index>(full[static_cast<Index>(a)])]];
            }
            const Matrix x = d.exposures(full, Eigen::placeholders::all);
            const Vector logs = volatility.array().log();
            const Vector b = x.completeOrthogonalDecomposition().solve(logs);
            const Real scale = volatility.sum() / (x * b).array().exp().sum();
            for (const Eigen::Index a : brief)
            {
                const Index i = d.assets[static_cast<Index>(a)];
                model.specific_volatility[i] = scale * std::exp(d.exposures.row(a).dot(b));
                model.structural[i] = 1;
            }
        }

        /// Squared returns of one period over their variance forecast the period
        /// before: the mean over the factors, and over the assets by market
        /// value.
        struct RegimeRatio
        {
            Real factor = 0.0;
            Real specific = 0.0;
        };

        /// `sections` ends with the period judged; the forecast reads the
        /// `lookback` periods before it.
        RegimeRatio regime_ratio(std::span<const CrossSection> sections, Index assets, const FactorRiskConfig &config)
        {
            const CrossSection &now = sections.back();
            const std::span<const CrossSection> past = sections.first(sections.size() - 1);
            const Vector factorWeights = decay_weights(past.size(), config.volatility_half_life);
            const Vector specificWeights = decay_weights(past.size(), config.specific_half_life);
            Vector factors = Vector::Zero(now.factors.size());
            Vector residuals = Vector::Zero(idx(assets));
            Vector total = Vector::Zero(idx(assets));
            Vector leverage = Vector::Zero(idx(assets));
            std::vector<Index> observations(assets, 0);
            for (Index t = 0; t < past.size(); ++t)
            {
                // Under the industry constraint of the period judged, as the
                // covariance of a model is under that of its date.
                factors += factorWeights(idx(t)) * (now.centre * past[t].factors).cwiseAbs2();
                for (Index a = 0; a < past[t].assets.size(); ++a)
                {
                    const Index i = past[t].assets[a];
                    const Real u = past[t].residuals(idx(a));
                    residuals(idx(i)) += specificWeights(idx(t)) * u * u;
                    total(idx(i)) += specificWeights(idx(t));
                    leverage(idx(i)) += past[t].leverage(idx(a));
                    ++observations[i];
                }
            }
            RegimeRatio out;
            Index counted = 0;
            for (Eigen::Index k = 0; k < factors.size(); ++k)
            {
                if (factors(k) > 0.0)
                {
                    out.factor += now.factors(k) * now.factors(k) / factors(k);
                    ++counted;
                }
            }
            Real equity = 0.0;
            for (Index a = 0; a < now.assets.size(); ++a)
            {
                const Index i = now.assets[a];
                // An asset that made its industry has no residual to compare
                // with: the model refuses it at the same leverage.
                if (observations[i] >= config.minimum_observations && residuals(idx(i)) > 0.0 &&
                    leverage(idx(i)) < 0.5 * static_cast<Real>(observations[i]))
                {
                    const Real u = now.residuals(idx(a));
                    // The regression weights are the roots of the market values.
                    const Real value = now.weights(idx(a)) * now.weights(idx(a));
                    out.specific += value * u * u * total(idx(i)) / residuals(idx(i));
                    equity += value;
                }
            }
            if (counted == 0 || !(equity > 0.0))
            {
                throw Error("no factor or no asset has a past variance to compare with what followed: the volatility regime cannot be read");
            }
            out.factor /= static_cast<Real>(counted);
            out.specific /= equity;
            return out;
        }

        /// The volatility multipliers of the last of `ratios`.
        void adjust_to_regime(std::span<const RegimeRatio> ratios, Real halfLife, FactorRiskModel &model)
        {
            const Vector weights = decay_weights(ratios.size(), halfLife);
            RegimeRatio mean;
            for (Index t = 0; t < ratios.size(); ++t)
            {
                mean.factor += weights(idx(t)) * ratios[t].factor;
                mean.specific += weights(idx(t)) * ratios[t].specific;
            }
            model.factor_multiplier = std::sqrt(mean.factor);
            model.specific_multiplier = std::sqrt(mean.specific);
            for (Real &x : model.factor_covariance)
            {
                x *= mean.factor;
            }
            for (Real &x : model.specific_volatility)
            {
                x *= model.specific_multiplier;
            }
        }

        /// `sections` are the cross-sections of the lookback, oldest first, and
        /// `ratios` those of the regime lookback.
        FactorRiskModel estimate(const FactorMarket &market, Index industries, std::span<const CrossSection> sections,
                                 std::span<const RegimeRatio> ratios, Index as_of, const FactorRiskConfig &config)
        {
            const Index assets = market.returns.cols();
            const Index periods = sections.size();
            const Design d = design_at(market, as_of, industries);
            const Eigen::Index factors = d.exposures.cols();

            if (idx(periods) <= factors)
            {
                throw Error("the lookback must hold more periods than there are factors");
            }

            Matrix factorReturns(idx(periods), factors);
            std::vector<Index> observations(assets, 0);
            Vector leverage = Vector::Zero(idx(assets));
            for (Index t = 0; t < periods; ++t)
            {
                factorReturns.row(idx(t)) = sections[t].factors.transpose();
                for (Index a = 0; a < sections[t].assets.size(); ++a)
                {
                    leverage(idx(sections[t].assets[a])) += sections[t].leverage(idx(a));
                    ++observations[sections[t].assets[a]];
                }
            }
            for (const Index i : d.assets)
            {
                if (observations[i] >= config.minimum_observations && leverage(idx(i)) >= 0.5 * static_cast<Real>(observations[i]))
                {
                    throw Error("asset " + std::to_string(i) +
                                " weighs too much in its industry for its specific risk to be told from the industry's: merge that industry with another");
                }
            }
            const SpecificVariance specific = specific_variance(sections, assets, config.specific_half_life, config.specific_lags);
            // The noise to take off the factor covariance is the one it holds,
            // so it is read with the weights and lags of the factors.
            const bool same = config.specific_half_life == config.volatility_half_life && config.specific_lags == config.volatility_lags;
            const Vector noise = same ? specific.variance : specific_variance(sections, assets, config.volatility_half_life, config.volatility_lags).variance;

            const CovarianceEstimator estimator(config);
            // Each period has its own constraint on the industries, since the
            // market values move: the factor returns are first written under
            // that of `as_of`. Volatilities and correlations read with
            // different weights then break it, so the covariance is centred
            // again. Every industry keeps its own volatility this way; leaving
            // one out and deducing it from the others would lose its shocks.
            const auto covariance_of = [&](const Matrix &returns) -> Matrix
            { return d.centre * estimator(returns * d.centre.transpose()) * d.centre.transpose(); };
            Matrix covariance = covariance_of(factorReturns);
            if (config.eigenfactor_simulations > 0)
            {
                covariance = eigenfactor_adjusted(covariance, covariance_of, config);
            }
            for (Index t = 0; t < periods; ++t)
            {
                const CrossSection &c = sections[t];
                const Matrix loading = d.centre * c.expansion * c.inverse;
                covariance -= estimator.volatilityWeights(idx(t)) * (loading * c.inner_noise(noise) * loading.transpose());
            }
            const Eigen::SelfAdjointEigenSolver<Matrix> solver(0.5 * (covariance + covariance.transpose()));

            FactorRiskModel model;
            const Real largest = solver.eigenvalues().maxCoeff();
            for (Eigen::Index k = 0; k < factors; ++k)
            {
                model.clipped_eigenvalues += solver.eigenvalues()(k) < -kZeroEigenvalue * std::abs(largest) ? 1 : 0;
            }
            covariance = solver.eigenvectors() * solver.eigenvalues().cwiseMax(0.0).asDiagonal() * solver.eigenvectors().transpose();

            model.as_of = as_of;
            model.assets = assets;
            model.factors = static_cast<Index>(factors);
            model.industries = industries;
            model.styles = market.style_count;
            model.factor_covariance.resize(model.factors * model.factors);
            Eigen::Map<RowMatrix>(model.factor_covariance.data(), factors, factors) = 0.5 * (covariance + covariance.transpose());
            model.factor_returns.resize(periods * model.factors);
            Eigen::Map<RowMatrix>(model.factor_returns.data(), idx(periods), factors) = factorReturns;
            model.exposures.assign(assets * model.factors, kNaN);
            model.specific_volatility.assign(assets, kNaN);
            model.structural.assign(assets, 0);
            for (Index a = 0; a < d.assets.size(); ++a)
            {
                const Index i = d.assets[a];
                for (Index k = 0; k < model.factors; ++k)
                {
                    model.exposures[i * model.factors + k] = d.exposures(idx(a), idx(k));
                }
                // Too short a history, or a residual that the noise of the
                // factor returns explains alone: the other assets say more.
                if (observations[i] >= config.minimum_observations && specific.variance(idx(i)) > 1e-6 * specific.observed(idx(i)))
                {
                    model.specific_volatility[i] = std::sqrt(specific.variance(idx(i)));
                }
                else
                {
                    model.structural[i] = 1;
                }
            }
            fill_structural(d, industries, model);
            if (!ratios.empty())
            {
                adjust_to_regime(ratios, config.regime_half_life, model);
            }
            return model;
        }

        void check_history(Index as_of, const FactorRiskConfig &config)
        {
            // The oldest cross-section needs the exposures of the row before.
            if (as_of < config.lookback || as_of - config.lookback < config.regime_lookback)
            {
                throw Error("the lookback of " + std::to_string(config.lookback) + " periods" +
                            (config.regime_lookback > 0 ? ", after the " + std::to_string(config.regime_lookback) + " of the volatility regime," : "") +
                            " starts before the data: the first possible forecast is at row " + std::to_string(config.first_forecast()));
            }
        }

        bool covers(const FactorRiskModel &model, std::span<const Real> weights)
        {
            for (Index i = 0; i < model.assets; ++i)
            {
                if (weights[i] != 0.0 && is_missing(model.specific_volatility[i]))
                {
                    return false;
                }
            }
            return true;
        }

        std::span<const Real> portfolio_row(const TestPortfolios &p, Index portfolio, Index row, Index rows, Index assets)
        {
            return p.values.subspan((p.dated ? portfolio * rows + row : portfolio) * assets, assets);
        }

    } // namespace

    FactorRiskModel factor_risk_model(const FactorMarket &data, Index as_of, const FactorRiskConfig &config)
    {
        if (as_of >= data.returns.rows())
        {
            throw Error("the date of the model is after the data");
        }
        validate(data);
        validate(config);
        check_history(as_of, config);
        // What comes after the date is cut before anything is read: an
        // industry that appears later would otherwise change the factors.
        FactorMarket market = data;
        const Index cells = (as_of + 1) * data.returns.cols();
        market.returns = data.returns.first_rows(as_of + 1);
        market.market_equity = data.market_equity.first_rows(as_of + 1);
        market.industries = data.industries.empty() ? data.industries : data.industries.first(cells);
        market.styles = data.styles.first(cells * data.style_count);
        const Index read = config.first_forecast();
        const Index industries = industry_count(market, as_of - read, as_of);
        std::vector<CrossSection> sections;
        sections.reserve(read);
        for (Index row = as_of + 1 - read; row <= as_of; ++row)
        {
            sections.push_back(cross_section(market, row, industries));
        }
        const std::span<const CrossSection> all(sections);
        std::vector<RegimeRatio> ratios(config.regime_lookback);
        for (Index t = 0; t < ratios.size(); ++t)
        {
            ratios[t] = regime_ratio(all.subspan(t, config.lookback + 1), market.returns.cols(), config);
        }
        return estimate(market, industries, all.last(config.lookback), ratios, as_of, config);
    }

    PortfolioRisk portfolio_risk(const FactorRiskModel &model, std::span<const Real> weights)
    {
        if (weights.size() != model.assets)
        {
            throw Error("a portfolio needs one weight per asset");
        }
        for (const Real w : weights)
        {
            if (!std::isfinite(w))
            {
                throw Error("the weights of a portfolio must be finite");
            }
        }
        if (!covers(model, weights))
        {
            throw Error("the portfolio holds an asset that the risk model does not cover on its date");
        }
        const Eigen::Index factors = idx(model.factors);
        const Eigen::Map<const RowMatrix> exposures(model.exposures.data(), idx(model.assets), factors);
        const Eigen::Map<const RowMatrix> covariance(model.factor_covariance.data(), factors, factors);
        Vector x = Vector::Zero(factors);
        Real specific = 0.0;
        for (Index i = 0; i < model.assets; ++i)
        {
            if (weights[i] != 0.0)
            {
                x += weights[i] * exposures.row(idx(i)).transpose();
                specific += std::pow(weights[i] * model.specific_volatility[i], 2);
            }
        }
        const Vector marginal = covariance * x;
        const Real common = std::max(x.dot(marginal), 0.0);

        PortfolioRisk out;
        out.volatility = std::sqrt(common + specific);
        out.factor_volatility = std::sqrt(common);
        out.specific_volatility = std::sqrt(specific);
        out.exposures.assign(x.data(), x.data() + x.size());
        out.factor_contributions.assign(model.factors, 0.0);
        out.asset_contributions.assign(model.assets, 0.0);
        if (!(out.volatility > 0.0))
        {
            return out;
        }
        for (Index k = 0; k < model.factors; ++k)
        {
            out.factor_contributions[k] = x(idx(k)) * marginal(idx(k)) / out.volatility;
        }
        out.specific_contribution = specific / out.volatility;
        for (Index i = 0; i < model.assets; ++i)
        {
            if (weights[i] != 0.0)
            {
                const Real own = weights[i] * model.specific_volatility[i] * model.specific_volatility[i];
                out.asset_contributions[i] = weights[i] * (exposures.row(idx(i)).dot(marginal) + own) / out.volatility;
            }
        }
        return out;
    }

    std::vector<Real> optimized_weights(const FactorRiskModel &model, std::span<const Real> alpha)
    {
        if (alpha.size() != model.assets)
        {
            throw Error("an optimized portfolio needs one alpha per asset");
        }
        std::vector<Eigen::Index> held;
        for (Index i = 0; i < model.assets; ++i)
        {
            if (std::isinf(alpha[i]))
            {
                throw Error("an alpha is infinite");
            }
            if (!is_missing(alpha[i]) && !is_missing(model.specific_volatility[i]))
            {
                if (!(model.specific_volatility[i] > 0.0))
                {
                    throw Error("an asset has a specific volatility of zero: the optimized portfolio does not exist");
                }
                held.push_back(idx(i));
            }
        }
        if (held.empty())
        {
            throw Error("no asset covered by the risk model has an alpha");
        }
        const Eigen::Index factors = idx(model.factors);
        const Matrix exposures = Eigen::Map<const RowMatrix>(model.exposures.data(), idx(model.assets), factors)(held, Eigen::placeholders::all);
        const Matrix covariance = Eigen::Map<const RowMatrix>(model.factor_covariance.data(), factors, factors);
        const Eigen::SelfAdjointEigenSolver<Matrix> solver(covariance);
        const Matrix loadings = exposures * solver.eigenvectors() * solver.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
        Vector precision(idx(held.size()));
        Vector target(idx(held.size()));
        for (Eigen::Index a = 0; a < precision.size(); ++a)
        {
            const Index i = static_cast<Index>(held[static_cast<Index>(a)]);
            precision(a) = 1.0 / (model.specific_volatility[i] * model.specific_volatility[i]);
            target(a) = precision(a) * alpha[i];
        }
        // Woodbury: the inverse of L L' + diag(delta^2), for any rank of L.
        const Matrix scaled = precision.asDiagonal() * loadings;
        const Matrix inner = Matrix::Identity(factors, factors) + loadings.transpose() * scaled;
        const Vector weights = target - scaled * inner.ldlt().solve(loadings.transpose() * target);
        const Real gross = weights.cwiseAbs().sum();
        if (!(gross > 0.0))
        {
            throw Error("the optimized portfolio is empty: every alpha is zero");
        }
        std::vector<Real> out(model.assets, 0.0);
        for (Eigen::Index a = 0; a < weights.size(); ++a)
        {
            out[static_cast<Index>(held[static_cast<Index>(a)])] = weights(a) / gross;
        }
        return out;
    }

    FactorRiskBacktest factor_risk_backtest(const FactorMarket &market, const TestPortfolios &portfolios, const TestPortfolios &alphas,
                                            const FactorRiskBacktestConfig &config, const RunControl &control)
    {
        validate(market);
        validate(config.model);
        const Index rows = market.returns.rows();
        const Index assets = market.returns.cols();
        for (const TestPortfolios *p : {&portfolios, &alphas})
        {
            if (p->values.size() != p->count * assets * (p->dated ? rows : 1))
            {
                throw Error("the test portfolios must have one value per asset, and per period when they are dated");
            }
        }
        for (const Real w : portfolios.values)
        {
            if (!std::isfinite(w))
            {
                throw Error("the weights of a portfolio must be finite");
            }
        }
        if (portfolios.count + alphas.count == 0)
        {
            throw Error("a backtest of a risk model needs at least one portfolio");
        }
        if (config.horizon == 0)
        {
            throw Error("the horizon must be at least one period");
        }
        check_history(config.first, config.model);

        FactorRiskBacktest out;
        for (Index row = config.first; row + config.horizon < rows; row += config.horizon)
        {
            out.as_of.push_back(row);
        }
        const Index forecasts = out.as_of.size();
        if (forecasts < kMinimumBiasPeriods)
        {
            throw Error("the data hold fewer than " + std::to_string(kMinimumBiasPeriods) + " forecasts after the first date");
        }
        out.portfolios = portfolios.count + alphas.count;
        out.volatility.assign(forecasts * out.portfolios, kNaN);
        out.realized.assign(forecasts * out.portfolios, kNaN);
        out.optimized.assign(forecasts * alphas.count * assets, 0.0);
        out.specific_contribution.assign(forecasts * out.portfolios, kNaN);

        const Index industries = industry_count(market, config.first - config.model.first_forecast(), out.as_of.back());
        out.factors = 1 + industries + market.style_count;
        out.exposures.assign(forecasts * out.portfolios * out.factors, kNaN);
        out.factor_contributions.assign(forecasts * out.portfolios * out.factors, kNaN);
        const Index threads = std::max<Index>(config.threads, 1);
        const Index oldest = config.first + 1 - config.model.first_forecast();
        std::vector<CrossSection> sections(out.as_of.back() + 1 - oldest);
        RunControl quiet;
        quiet.cancel = control.cancel;
        parallel_for(sections.size(), threads, quiet, [&](Index s)
                     { sections[s] = cross_section(market, oldest + s, industries); });
        // The ratio of a period does not depend on the date of the model.
        const std::span<const CrossSection> all(sections);
        std::vector<RegimeRatio> ratios(config.model.regime_lookback > 0 ? sections.size() - config.model.lookback : 0);
        parallel_for(ratios.size(), threads, quiet, [&](Index t)
                     { ratios[t] = regime_ratio(all.subspan(t, config.model.lookback + 1), assets, config.model); });

        parallel_for(forecasts, threads, control, [&](Index f)
                     {
            const Index row = out.as_of[f];
            const Index end = row + 1 - oldest;
            const std::span<const CrossSection> window = all.subspan(end - config.model.lookback, config.model.lookback);
            const std::span<const RegimeRatio> regime =
                ratios.empty() ? std::span<const RegimeRatio>() : std::span<const RegimeRatio>(ratios).subspan(end - config.model.first_forecast(), config.model.regime_lookback);
            const FactorRiskModel model = estimate(market, industries, window, regime, row, config.model);
            for (Index p = 0; p < out.portfolios; ++p)
            {
                std::span<const Real> weights;
                if (p < portfolios.count)
                {
                    weights = portfolio_row(portfolios, p, row, rows, assets);
                    if (!covers(model, weights))
                    {
                        continue;
                    }
                }
                else
                {
                    const Index a = p - portfolios.count;
                    const std::vector<Real> built = optimized_weights(model, portfolio_row(alphas, a, row, rows, assets));
                    const std::span<Real> slot(out.optimized.data() + (f * alphas.count + a) * assets, assets);
                    std::copy(built.begin(), built.end(), slot.begin());
                    weights = slot;
                }
                Real realized = 0.0;
                for (Index i = 0; i < assets; ++i)
                {
                    for (Index h = 1; weights[i] != 0.0 && h <= config.horizon; ++h)
                    {
                        realized += weights[i] * market.returns(row + h, i);
                    }
                }
                const Index cell = f * out.portfolios + p;
                const Real scale = std::sqrt(static_cast<Real>(config.horizon));
                const PortfolioRisk risk = portfolio_risk(model, weights);
                out.volatility[cell] = risk.volatility * scale;
                out.realized[cell] = realized;
                out.specific_contribution[cell] = risk.specific_contribution * scale;
                for (Index k = 0; k < out.factors; ++k)
                {
                    out.exposures[cell * out.factors + k] = risk.exposures[k];
                    out.factor_contributions[cell * out.factors + k] = risk.factor_contributions[k] * scale;
                }
            } });

        for (Index p = 0; p < out.portfolios; ++p)
        {
            std::vector<Real> returns;
            std::vector<Real> volatilities;
            Index idle = 0;
            Index omitted = 0;
            Index unrealized = 0;
            for (Index f = 0; f < forecasts; ++f)
            {
                if (out.volatility[f * out.portfolios + p] == 0.0)
                {
                    ++idle;
                }
                else if (is_missing(out.volatility[f * out.portfolios + p]))
                {
                    ++omitted;
                }
                else if (is_missing(out.realized[f * out.portfolios + p]))
                {
                    ++unrealized;
                }
                else
                {
                    returns.push_back(out.realized[f * out.portfolios + p]);
                    volatilities.push_back(out.volatility[f * out.portfolios + p]);
                }
            }
            out.idle.push_back(idle);
            out.omitted.push_back(omitted);
            out.unrealized.push_back(unrealized);
            if (returns.size() < kMinimumBiasPeriods || returns.size() <= config.bias.newey_west_lags)
            {
                throw Error("portfolio " + std::to_string(p) + " has " + std::to_string(returns.size()) + " forecasts to judge, and the bias statistic needs " +
                            std::to_string(kMinimumBiasPeriods) + " at least, and more than its Newey-West lags: it holds nothing on " + std::to_string(idle) +
                            " dates, an asset without a model on " + std::to_string(omitted) + " and an asset without a return on " + std::to_string(unrealized));
            }
            out.bias.push_back(bias_statistic(returns, volatilities, config.bias));
        }
        return out;
    }

} // namespace quantBacktest
