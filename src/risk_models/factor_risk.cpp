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

        Index industry_count(const FactorMarket &market)
        {
            Index count = 0;
            for (const std::int32_t code : market.industries)
            {
                count = std::max(count, code < 0 ? Index{0} : static_cast<Index>(code) + 1);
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
            if (industry_count(market) > assets)
            {
                throw Error("there are more industries than assets: number the industries 0, 1, 2...");
            }
            if (!market.industries.empty() && industry_count(market) < 2)
            {
                throw Error("a single industry is the market: give at least two industries, or none");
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
                return d;
            }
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

        Matrix eigenfactor_adjusted(const Matrix &covariance, const CovarianceEstimator &estimate, Index periods, const FactorRiskConfig &config)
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
            Matrix draws(idx(periods), size);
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

        /// Solves E[u_hat^2] = sum_j (I - H)_ij^2 delta_j^2 for delta^2, given
        /// the variance `observed` of the residuals of each asset. The sum over
        /// j is (1 - 2 h_i) delta_i^2 + x_i' N x_i, N the noise of the factor
        /// returns, so no assets x assets matrix is formed. `observed` is zero
        /// for an asset without any residual.
        Vector specific_variance(std::span<const CrossSection> sections, const Vector &weights, const Vector &observed)
        {
            Vector total = Vector::Zero(observed.size());
            Vector leverage = Vector::Zero(observed.size());
            Vector own = Vector::Zero(observed.size());
            for (Index t = 0; t < sections.size(); ++t)
            {
                for (Index a = 0; a < sections[t].assets.size(); ++a)
                {
                    const Eigen::Index i = idx(sections[t].assets[a]);
                    const Real h = sections[t].leverage(idx(a));
                    total(i) += weights(idx(t));
                    leverage(i) += weights(idx(t)) * h;
                    own(i) += weights(idx(t)) * h * h;
                }
            }
            for (Eigen::Index i = 0; i < total.size(); ++i)
            {
                if (total(i) > 0.0)
                {
                    leverage(i) /= total(i);
                    own(i) /= total(i);
                }
                if (leverage(i) >= 0.5)
                {
                    throw Error("asset " + std::to_string(i) +
                                " weighs too much in its industry for its specific risk to be told from the industry's: merge that industry with another");
                }
            }
            Vector variance = observed;
            for (int iteration = 0; iteration < 200; ++iteration)
            {
                Vector expected = Vector::Zero(observed.size());
                for (Index t = 0; t < sections.size(); ++t)
                {
                    const CrossSection &c = sections[t];
                    const Vector spill = (c.projection * c.inner_noise(variance)).cwiseProduct(c.projection).rowwise().sum();
                    for (Index a = 0; a < c.assets.size(); ++a)
                    {
                        expected(idx(c.assets[a])) += weights(idx(t)) * spill(idx(a));
                    }
                }
                bool settled = true;
                for (Eigen::Index i = 0; i < observed.size(); ++i)
                {
                    if (!(variance(i) > 0.0))
                    {
                        continue;
                    }
                    // The variance that solves equation i, the others held
                    // still; when it is negative, a step that keeps the sign.
                    const Real spill = expected(i) / total(i);
                    const Real alone = (observed(i) - spill + own(i) * variance(i)) / (1.0 - 2.0 * leverage(i) + own(i));
                    const Real next = alone > 0.1 * variance(i) ? alone : variance(i) * std::max(0.1, observed(i) / ((1.0 - 2.0 * leverage(i)) * variance(i) + spill));
                    settled = settled && std::abs(next - variance(i)) <= 1e-9 * observed(i);
                    variance(i) = next;
                }
                if (settled)
                {
                    return variance;
                }
            }
            throw Error("the specific variances cannot be told from the factor returns: there are too few assets per factor");
        }

        /// Specific volatility of the assets of `d` that have too short a
        /// history, from those that have a long one.
        void fill_structural(const Design &d, Index industries, const std::vector<Index> &observations, Index minimum, FactorRiskModel &model)
        {
            std::vector<Eigen::Index> full;
            std::vector<Eigen::Index> brief;
            std::vector<bool> present(industries, false);
            for (Index a = 0; a < d.assets.size(); ++a)
            {
                const bool enough = observations[d.assets[a]] >= minimum;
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
                throw Error("not enough assets have the minimum number of observations to give a specific volatility to the others");
            }
            for (const Eigen::Index a : brief)
            {
                if (industries > 0 && !present[d.industry[static_cast<Index>(a)]])
                {
                    throw Error("industry " + std::to_string(d.industry[static_cast<Index>(a)]) +
                                " has no asset with the minimum number of observations");
                }
            }
            Vector volatility(n);
            for (Eigen::Index a = 0; a < n; ++a)
            {
                volatility(a) = model.specific_volatility[d.assets[static_cast<Index>(full[static_cast<Index>(a)])]];
                if (!(volatility(a) > 0.0))
                {
                    throw Error("an asset has a specific volatility of zero");
                }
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

        /// `sections` are the cross-sections of the lookback, oldest first.
        FactorRiskModel estimate(const FactorMarket &market, Index industries, std::span<const CrossSection> sections, Index as_of,
                                 const FactorRiskConfig &config)
        {
            const Index assets = market.returns.cols();
            const Index periods = sections.size();
            const Design d = design_at(market, as_of, industries);
            const Eigen::Index factors = d.exposures.cols();

            Matrix factorReturns(idx(periods), factors);
            Matrix residuals = Matrix::Zero(idx(periods), idx(assets));
            std::vector<Index> observations(assets, 0);
            const Vector specificWeights = decay_weights(periods, config.specific_half_life);
            Vector total = Vector::Zero(idx(assets));
            for (Index t = 0; t < periods; ++t)
            {
                factorReturns.row(idx(t)) = sections[t].factors.transpose();
                for (Index a = 0; a < sections[t].assets.size(); ++a)
                {
                    const Index i = sections[t].assets[a];
                    residuals(idx(t), idx(i)) = std::sqrt(specificWeights(idx(t))) * sections[t].residuals(idx(a));
                    total(idx(i)) += specificWeights(idx(t));
                    ++observations[i];
                }
            }
            Vector observed = residuals.colwise().squaredNorm();
            for (Index lag = 1; lag <= config.specific_lags; ++lag)
            {
                const Eigen::Index kept = idx(periods - lag);
                const Real bartlett = 2.0 * (1.0 - static_cast<Real>(lag) / static_cast<Real>(config.specific_lags + 1));
                observed += bartlett * residuals.bottomRows(kept).cwiseProduct(residuals.topRows(kept)).colwise().sum().transpose();
            }
            for (Eigen::Index i = 0; i < observed.size(); ++i)
            {
                observed(i) = total(i) > 0.0 ? std::max(observed(i), 0.0) / total(i) : 0.0;
            }
            const Vector variance = specific_variance(sections, specificWeights, observed);

            const CovarianceEstimator estimator(config);
            Matrix covariance = estimator(factorReturns);
            if (config.eigenfactor_simulations > 0)
            {
                covariance = eigenfactor_adjusted(covariance, estimator, periods, config);
            }
            for (Index t = 0; t < periods; ++t)
            {
                const CrossSection &c = sections[t];
                const Matrix loading = c.expansion * c.inverse;
                covariance -= estimator.volatilityWeights(idx(t)) * (loading * c.inner_noise(variance) * loading.transpose());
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
                if (observations[i] >= config.minimum_observations)
                {
                    if (!(variance(idx(i)) > 1e-6 * observed(idx(i))))
                    {
                        throw Error("the specific risk of asset " + std::to_string(i) + " cannot be told from the noise of the factor returns");
                    }
                    model.specific_volatility[i] = std::sqrt(variance(idx(i)));
                }
            }
            fill_structural(d, industries, observations, config.minimum_observations, model);
            return model;
        }

        void check_history(Index as_of, Index lookback)
        {
            // The oldest cross-section needs the exposures of the row before.
            if (as_of < lookback)
            {
                throw Error("the lookback of " + std::to_string(lookback) + " periods starts before the data: the first possible forecast is at row " +
                            std::to_string(lookback));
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
        check_history(as_of, config.lookback);
        // What comes after the date is cut before anything is read: an
        // industry that appears later would otherwise change the factors.
        FactorMarket market = data;
        const Index cells = (as_of + 1) * data.returns.cols();
        market.returns = data.returns.first_rows(as_of + 1);
        market.market_equity = data.market_equity.first_rows(as_of + 1);
        market.industries = data.industries.empty() ? data.industries : data.industries.first(cells);
        market.styles = data.styles.first(cells * data.style_count);
        const Index industries = industry_count(market);
        std::vector<CrossSection> sections;
        sections.reserve(config.lookback);
        for (Index row = as_of + 1 - config.lookback; row <= as_of; ++row)
        {
            sections.push_back(cross_section(market, row, industries));
        }
        return estimate(market, industries, sections, as_of, config);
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
        check_history(config.first, config.model.lookback);

        FactorRiskBacktest out;
        for (Index row = config.first; row + config.horizon < rows; row += config.horizon)
        {
            out.as_of.push_back(row);
        }
        const Index forecasts = out.as_of.size();
        if (forecasts < 2)
        {
            throw Error("the data hold fewer than two forecasts after the first date");
        }
        out.portfolios = portfolios.count + alphas.count;
        out.volatility.assign(forecasts * out.portfolios, kNaN);
        out.realized.assign(forecasts * out.portfolios, kNaN);
        out.optimized.assign(forecasts * alphas.count * assets, 0.0);

        const Index industries = industry_count(market);
        const Index threads = std::max<Index>(config.threads, 1);
        const Index oldest = config.first + 1 - config.model.lookback;
        std::vector<CrossSection> sections(out.as_of.back() + 1 - oldest);
        RunControl quiet;
        quiet.cancel = control.cancel;
        parallel_for(sections.size(), threads, quiet, [&](Index s)
                     { sections[s] = cross_section(market, oldest + s, industries); });

        parallel_for(forecasts, threads, control, [&](Index f)
                     {
            const Index row = out.as_of[f];
            const std::span<const CrossSection> window(sections.data() + (row + 1 - config.model.lookback - oldest), config.model.lookback);
            const FactorRiskModel model = estimate(market, industries, window, row, config.model);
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
                if (is_missing(realized))
                {
                    continue;
                }
                out.volatility[f * out.portfolios + p] = portfolio_risk(model, weights).volatility * std::sqrt(static_cast<Real>(config.horizon));
                out.realized[f * out.portfolios + p] = realized;
            } });

        for (Index p = 0; p < out.portfolios; ++p)
        {
            std::vector<Real> returns;
            std::vector<Real> volatilities;
            for (Index f = 0; f < forecasts; ++f)
            {
                if (!is_missing(out.realized[f * out.portfolios + p]))
                {
                    returns.push_back(out.realized[f * out.portfolios + p]);
                    volatilities.push_back(out.volatility[f * out.portfolios + p]);
                }
            }
            out.omitted.push_back(forecasts - returns.size());
            if (returns.size() < 2 || returns.size() <= config.bias.newey_west_lags)
            {
                throw Error("test portfolio " + std::to_string(p) + " has too few forecasts: it holds assets without a model or without a return");
            }
            out.bias.push_back(bias_statistic(returns, volatilities, config.bias));
        }
        return out;
    }

} // namespace quantBacktest
