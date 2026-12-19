#include <gtest/gtest.h>

#include "quantBacktest/core/error.hpp"
#include "quantBacktest/core/estimate.hpp"
#include "quantBacktest/core/parallel.hpp"
#include "quantBacktest/inference/forecast_evaluation.hpp"
#include "quantBacktest/validation/effective_trials.hpp"
#include "quantBacktest/validation/multiple_testing.hpp"
#include "quantBacktest/validation/overfitting.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace quantBacktest
{

    namespace
    {

#if defined(__SANITIZE_ADDRESS__)
        constexpr bool kSanitized = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
        constexpr bool kSanitized = true;
#else
        constexpr bool kSanitized = false;
#endif
#else
        constexpr bool kSanitized = false;
#endif

        // Replications of a size or power study; each draws from its own
        // generator, so the study does not depend on the thread count. The
        // sanitizer build looks for memory errors, not for the size of a
        // test, and runs a hundred times slower: it runs a tenth of the
        // replications, and the band widens with them. The ±1 point of the
        // work package is held by the optimised builds.
        constexpr Index kReplications = kSanitized ? 200 : 2000;
        // Periods of a size study: a year of daily returns.
        constexpr Index kRows = 250;

        Index studyThreads()
        {
            return std::max<Index>(1, std::thread::hardware_concurrency());
        }

        // Monte Carlo band of a rejection rate around `level`: two standard
        // errors plus the one point the work package allows.
        Real band(Real level, Index replications)
        {
            return 2.0 * std::sqrt(level * (1.0 - level) / static_cast<Real>(replications));
        }

        // Independent standard normal returns, one column per trial: every
        // true mean is zero. Column `planted` (if any) gets mean `shift`.
        std::vector<Real> nullTable(Index rows, Index columns, std::mt19937_64 &rng, Index planted = npos, Real shift = 0.0)
        {
            std::normal_distribution<Real> normal;
            std::vector<Real> out(rows * columns);
            for (Index t = 0; t < rows; ++t)
            {
                for (Index k = 0; k < columns; ++k)
                {
                    out[t * columns + k] = normal(rng) + (k == planted ? shift : 0.0);
                }
            }
            return out;
        }

        BootstrapConfig smallBootstrap(std::uint64_t seed)
        {
            BootstrapConfig b;
            b.replications = 200;
            b.mean_block_length = 1.0;
            b.seed = seed;
            return b;
        }

        // The model confidence set studentizes by bootstrap variances: they
        // need the 1000 replications of Hansen, Lunde and Nason (2011,
        // section 5.1) to be precise enough.
        BootstrapConfig paperBootstrap(std::uint64_t seed)
        {
            BootstrapConfig b = smallBootstrap(seed);
            b.replications = 1000;
            return b;
        }

        // Rejection rate of a statistic computed on `replications` tables.
        template <class Reject>
        Real rejectionRate(Index replications, Reject reject)
        {
            std::vector<int> rejected(replications, 0);
            parallel_for(replications, studyThreads(), {}, [&](Index r)
                         { rejected[r] = reject(r) ? 1 : 0; });
            return static_cast<Real>(std::accumulate(rejected.begin(), rejected.end(), 0)) / static_cast<Real>(replications);
        }

    } // namespace

    // ---- Adjusted p-values ----

    TEST(AdjustedPValues, ReproduceTheWorkedExampleOfHarveyAndLiu)
    {
        // Harvey and Liu (2015), pp. 15-16: six strategies.
        const std::vector<Real> p{0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06};
        const std::vector<Real> bonferroni = adjusted_p_values(p, PValueAdjustment::bonferroni);
        const std::vector<Real> holm = adjusted_p_values(p, PValueAdjustment::holm);
        const std::vector<Real> by = adjusted_p_values(p, PValueAdjustment::benjamini_yekutieli);
        const std::vector<Real> expectedBonferroni{0.03, 0.054, 0.0768, 0.081, 0.27, 0.36};
        const std::vector<Real> expectedHolm{0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09};
        for (Index i = 0; i < p.size(); ++i)
        {
            EXPECT_NEAR(bonferroni[i], expectedBonferroni[i], 1e-12);
            EXPECT_NEAR(holm[i], expectedHolm[i], 1e-12);
        }
        // Their BHY column, 0.0496 for the first four: c(6) = 2.45.
        for (Index i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(by[i], 0.0496, 5e-5);
        }
        // Significant at 5 %: 1 under Bonferroni, 2 under Holm, 4 under BHY.
        auto count = [](const std::vector<Real> &a)
        { return std::count_if(a.begin(), a.end(), [](Real x)
                               { return x <= 0.05; }); };
        EXPECT_EQ(count(bonferroni), 1);
        EXPECT_EQ(count(holm), 2);
        EXPECT_EQ(count(by), 4);
    }

    TEST(AdjustedPValues, StepUpIsMonotoneAndKeepsTheOrderGiven)
    {
        const std::vector<Real> p{0.06, 0.005, 0.045, 0.0128, 0.009, 0.0135};
        const std::vector<Real> bh = adjusted_p_values(p, PValueAdjustment::benjamini_hochberg);
        // 6 p_(i) / i from the top: 0.06, 0.054, then 0.02025 for the rest.
        EXPECT_NEAR(bh[0], 0.06, 1e-12);
        EXPECT_NEAR(bh[2], 0.054, 1e-12);
        for (const Index i : {1, 3, 4, 5})
        {
            EXPECT_NEAR(bh[i], 0.02025, 1e-12);
        }
        EXPECT_THROW(adjusted_p_values(std::vector<Real>{1.5}, PValueAdjustment::holm), Error);
    }

    TEST(AdjustedPValues, BenjaminiHochbergHasItsSizeUnderTheGlobalNull)
    {
        // Independent uniform p-values: the false discovery rate is then the
        // familywise error rate, alpha exactly (Benjamini and Hochberg 1995,
        // theorem 1).
        for (const Index tests : {1, 10, 100})
        {
            const Real rate = rejectionRate(10 * kReplications,
                                            [&](Index r)
                                            {
                                                std::mt19937_64 rng(1000 + r);
                                                std::uniform_real_distribution<Real> u;
                                                std::vector<Real> p(tests);
                                                for (Real &x : p)
                                                {
                                                    x = u(rng);
                                                }
                                                const std::vector<Real> q = adjusted_p_values(p, PValueAdjustment::benjamini_hochberg);
                                                return *std::min_element(q.begin(), q.end()) <= 0.05;
                                            });
            EXPECT_NEAR(rate, 0.05, band(0.05, 10 * kReplications) + 0.01) << tests << " tests";
        }
    }

    // ---- Haircut Sharpe ratio and minimum backtest length ----

    TEST(HaircutSharpe, ReproducesExhibit5OfHarveyAndLiu)
    {
        // Monthly, 120 observations, Sharpe ratio 1.0 annualised,
        // autocorrelation 0.1, 100 tests of average correlation 0.4.
        HaircutConfig config;
        config.observations = 120;
        config.periods_per_year = 12.0;
        config.autocorrelation = 0.1;
        config.tests = 100;
        config.correlation = 0.4;
        config.simulations = 5000;
        config.seed = 7;
        config.threads = studyThreads();
        const HaircutSharpe h = haircut_sharpe_ratio(1.0, config);
        EXPECT_NEAR(h.corrected_sharpe, 0.912, 5e-4);
        EXPECT_NEAR(h.bonferroni.p_value, 0.465, 5e-4);
        EXPECT_NEAR(h.bonferroni.sharpe, 0.232, 5e-4);
        EXPECT_NEAR(h.bonferroni.haircut, 0.746, 5e-4);
        // Holm and BHY rest on a simulation of the other tests: the paper's
        // 0.409 and 0.169 within simulation noise.
        EXPECT_NEAR(h.holm.p_value, 0.409, 0.015);
        EXPECT_NEAR(h.holm.haircut, 0.713, 0.02);
        EXPECT_NEAR(h.bhy.p_value, 0.169, 0.015);
        EXPECT_NEAR(h.bhy.haircut, 0.520, 0.02);
        EXPECT_NEAR(h.average.p_value, (h.bonferroni.p_value + h.holm.p_value + h.bhy.p_value) / 3.0, 1e-12);
        EXPECT_NEAR(h.average.p_value, 0.348, 0.02);

        config.threads = 1;
        const HaircutSharpe again = haircut_sharpe_ratio(1.0, config);
        EXPECT_EQ(again.holm.p_value, h.holm.p_value);
        EXPECT_EQ(again.bhy.p_value, h.bhy.p_value);
    }

    TEST(HaircutSharpe, WithTheOtherPValuesGivenItNeedsNoSimulation)
    {
        HaircutConfig config;
        config.observations = 120;
        config.periods_per_year = 12.0;
        const HaircutSharpe alone = haircut_sharpe_ratio(1.0, config, std::vector<Real>{});
        EXPECT_EQ(alone.tests, 1);
        EXPECT_NEAR(alone.bonferroni.sharpe, 1.0, 1e-9);
        EXPECT_NEAR(alone.holm.haircut, 0.0, 1e-9);
        const HaircutSharpe among = haircut_sharpe_ratio(1.0, config, std::vector<Real>(9, 0.5));
        EXPECT_EQ(among.tests, 10);
        EXPECT_NEAR(among.bonferroni.p_value, 10.0 * among.p_value, 1e-12);
        EXPECT_NEAR(among.holm.p_value, 10.0 * among.p_value, 1e-12);
        // BHY from the top: the nine others stay at 0.5, the strategy gets
        // min(0.5, 10 c(10) p).
        EXPECT_NEAR(among.bhy.p_value, std::min(0.5, 10.0 * 2.9289682539682538 * among.p_value), 1e-12);
        EXPECT_GT(among.bonferroni.haircut, 0.0);
    }

    // Trials made but not observed on this sample (quant-modeling #767) are
    // tests: M = 1 + the p-values given + them, and the p-values not given
    // are drawn from the model of the paper.
    TEST(HaircutSharpe, TrialsWithoutAPValueCountAsTests)
    {
        HaircutConfig config;
        config.observations = 120;
        config.periods_per_year = 12.0;
        config.simulations = 2000;
        config.seed = 3;
        const std::vector<Real> given(4, 0.5);
        const HaircutSharpe aligned = haircut_sharpe_ratio(1.0, config, given);
        const HaircutSharpe none = haircut_sharpe_ratio(1.0, config, given, 0);
        EXPECT_EQ(none.bhy.p_value, aligned.bhy.p_value);
        const HaircutSharpe wider = haircut_sharpe_ratio(1.0, config, given, 15);
        EXPECT_EQ(wider.tests, 20);
        EXPECT_DOUBLE_EQ(wider.bonferroni.p_value, 20.0 * wider.p_value);
        EXPECT_GT(wider.holm.p_value, aligned.holm.p_value);
        EXPECT_LE(wider.holm.p_value, wider.bonferroni.p_value);
        EXPECT_LT(wider.bonferroni.sharpe, aligned.bonferroni.sharpe);

        // With no p-value given, it is the simulation of the paper, to the bit.
        config.tests = 16;
        const HaircutSharpe simulated = haircut_sharpe_ratio(1.0, config);
        const HaircutSharpe unobserved = haircut_sharpe_ratio(1.0, config, {}, 15);
        EXPECT_EQ(unobserved.tests, simulated.tests);
        EXPECT_EQ(unobserved.holm.p_value, simulated.holm.p_value);
        EXPECT_EQ(unobserved.bhy.p_value, simulated.bhy.p_value);

        // Whatever the number of threads.
        config.threads = 4;
        EXPECT_EQ(haircut_sharpe_ratio(1.0, config, given, 15).bhy.p_value, wider.bhy.p_value);
    }

    TEST(MinimumBacktestLength, ReproducesBaileyEtAl)
    {
        // Notices of the AMS 61(5), 2014, pp. 5-6: an in-sample Sharpe ratio
        // of 1 is expected from 7 trials after about 2 years, from 45 after
        // about 5.
        EXPECT_NEAR(minimum_backtest_length(7, 1.0), 1.923, 1e-3);
        EXPECT_NEAR(minimum_backtest_length(45, 1.0), 4.998, 1e-3);
        EXPECT_NEAR(std::sqrt(minimum_backtest_length(10, 1.0)), 1.5746, 1e-4);
        EXPECT_EQ(minimum_backtest_length(1, 1.0), 0.0);
        EXPECT_NEAR(minimum_backtest_length(45, 2.0), 4.998 / 4.0, 1e-3);
        EXPECT_LT(minimum_backtest_length(1000, 1.0), 2.0 * std::log(1000.0));
    }

    // ---- Data snooping ----

    TEST(DataSnooping, EachTestHasItsSizeOnTrialsWithoutSkill)
    {
        // Trials of true mean zero against a zero benchmark: the least
        // favourable point of the null, where the reality check, SPA and
        // StepM reject at their level.
        for (const Index trials : {1, 10, 100})
        {
            std::vector<int> rc(kReplications), spa(kReplications), stepm(kReplications);
            parallel_for(kReplications, studyThreads(), {},
                         [&](Index r)
                         {
                             std::mt19937_64 rng(r * 7919 + trials);
                             const std::vector<Real> table = nullTable(kRows, trials, rng);
                             const DataSnooping d = data_snooping(MatrixView(table.data(), kRows, trials), {}, 0.05, smallBootstrap(r));
                             rc[r] = d.reality_check.p_value <= 0.05;
                             spa[r] = d.superior_predictive_ability.p_consistent <= 0.05;
                             stepm[r] = !d.stepm.rejected.empty();
                         });
            auto rate = [](const std::vector<int> &x)
            { return static_cast<Real>(std::accumulate(x.begin(), x.end(), 0)) / static_cast<Real>(x.size()); };
            const Real tolerance = band(0.05, kReplications) + 0.01;
            EXPECT_NEAR(rate(rc), 0.05, tolerance) << trials << " trials, reality check";
            EXPECT_NEAR(rate(spa), 0.05, tolerance) << trials << " trials, SPA";
            EXPECT_NEAR(rate(stepm), 0.05, tolerance) << trials << " trials, StepM familywise error";
        }
    }

    TEST(DataSnooping, PoorTrialsMakeTheRealityCheckConservativeButNotTheSpa)
    {
        // Hansen's point: trials far below the benchmark inflate the reality
        // check's p-value; SPA_c drops them from the null distribution.
        std::mt19937_64 rng(3);
        const Index rows = 250;
        const Index trials = 40;
        std::vector<Real> table = nullTable(rows, trials, rng, 0, 0.18);
        for (Index t = 0; t < rows; ++t)
        {
            for (Index k = 1; k < trials; ++k)
            {
                table[t * trials + k] -= 0.5;
            }
        }
        BootstrapConfig b = smallBootstrap(11);
        b.replications = 2000;
        const DataSnooping d = data_snooping(MatrixView(table.data(), rows, trials), {}, 0.05, b);
        const SuperiorPredictiveAbility &spa = d.superior_predictive_ability;
        EXPECT_LE(spa.p_lower, spa.p_consistent);
        EXPECT_LE(spa.p_consistent, spa.p_upper);
        EXPECT_LT(spa.p_consistent, 0.05);
        EXPECT_EQ(d.reality_check.best, 0);
    }

    TEST(DataSnooping, StepMFindsThePlantedTrial)
    {
        // One trial of mean 0.3 (t of about 4.7 over 250 periods) among 19 of
        // mean zero. StepM's power is at least that of Bonferroni, whose
        // one-sided power at 5 % / 20 is Phi(4.74 - 2.81), about 0.97.
        const Index rows = 250;
        const Index trials = 20;
        const Real shift = 0.3;
        const Real bonferroniPower = normal_cdf(shift * std::sqrt(static_cast<Real>(rows)) - normal_quantile(1.0 - 0.05 / trials));
        std::vector<int> found(kReplications / 4), falseFound(kReplications / 4), kept(kReplications / 4);
        parallel_for(found.size(), studyThreads(), {},
                     [&](Index r)
                     {
                         std::mt19937_64 rng(r + 99);
                         std::vector<Real> table = nullTable(rows, trials, rng, 5, shift);
                         const DataSnooping d = data_snooping(MatrixView(table.data(), rows, trials), {}, 0.05, smallBootstrap(r));
                         found[r] = std::find(d.stepm.rejected.begin(), d.stepm.rejected.end(), 5) != d.stepm.rejected.end();
                         falseFound[r] = std::any_of(d.stepm.rejected.begin(), d.stepm.rejected.end(), [](Index k)
                                                     { return k != 5; });
                         for (Real &x : table)
                         {
                             x = -x;
                         }
                         const ModelConfidenceSet mcs =
                             model_confidence_set(MatrixView(table.data(), rows, trials), 0.1, ConfidenceSetStatistic::maximum, smallBootstrap(r));
                         kept[r] = std::find(mcs.included.begin(), mcs.included.end(), 5) != mcs.included.end();
                     });
        auto rate = [](const std::vector<int> &x)
        { return static_cast<Real>(std::accumulate(x.begin(), x.end(), 0)) / static_cast<Real>(x.size()); };
        const Real tolerance = band(0.5, found.size());
        EXPECT_GE(rate(found), bonferroniPower - tolerance);
        // The other trials are null: StepM keeps its familywise error rate.
        EXPECT_LE(rate(falseFound), 0.05 + band(0.05, found.size()) + 0.01);
        // The best trial stays in the 90 % model confidence set at least 90 %
        // of the time (Hansen, Lunde and Nason 2011, theorem 1).
        EXPECT_GE(rate(kept), 0.90 - band(0.1, kept.size()));
    }

    TEST(DataSnooping, SameSeedSameResultWhateverTheThreads)
    {
        std::mt19937_64 rng(5);
        const std::vector<Real> table = nullTable(150, 12, rng, 2, 0.2);
        BootstrapConfig b = smallBootstrap(42);
        b.mean_block_length = 5.0;
        b.threads = 1;
        const DataSnooping one = data_snooping(MatrixView(table.data(), 150, 12), {}, 0.05, b);
        b.threads = 4;
        const DataSnooping four = data_snooping(MatrixView(table.data(), 150, 12), {}, 0.05, b);
        EXPECT_EQ(one.reality_check.p_value, four.reality_check.p_value);
        EXPECT_EQ(one.superior_predictive_ability.p_consistent, four.superior_predictive_ability.p_consistent);
        EXPECT_EQ(one.stepm.rejected, four.stepm.rejected);
        EXPECT_EQ(one.stepm.critical_values, four.stepm.critical_values);
    }

    TEST(DataSnooping, ABenchmarkIsSubtractedAndValidated)
    {
        std::mt19937_64 rng(8);
        const std::vector<Real> table = nullTable(60, 3, rng);
        const std::vector<Real> benchmark(60, 1.0);
        const DataSnooping d = data_snooping(MatrixView(table.data(), 60, 3), benchmark, 0.05, smallBootstrap(1));
        EXPECT_GT(d.reality_check.p_value, 0.99);
        EXPECT_TRUE(d.stepm.rejected.empty());
        EXPECT_THROW(data_snooping(MatrixView(table.data(), 60, 3), std::vector<Real>(59, 0.0), 0.05, smallBootstrap(1)), Error);
        const std::vector<Real> same(60 * 2, 0.0);
        EXPECT_THROW(data_snooping(MatrixView(same.data(), 60, 2), {}, 0.05, smallBootstrap(1)), Error);
    }

    // ---- Model confidence set ----

    TEST(ModelConfidenceSet, HasItsSizeWhenEveryModelIsEquallyGood)
    {
        // Equal expected losses: the whole set is M*, and the first test
        // rejects, removing a model wrongly, at the level.
        // The sanitizer build skips the 100 models: the same code as 10, at
        // a cost in B m^2 per replication.
        const std::vector<Index> sizes = kSanitized ? std::vector<Index>{2, 10} : std::vector<Index>{2, 10, 100};
        for (const Index models : sizes)
        {
            const Real rate = rejectionRate(kReplications,
                                            [&](Index r)
                                            {
                                                std::mt19937_64 rng(r * 31 + models);
                                                const std::vector<Real> table = nullTable(kRows, models, rng);
                                                const ModelConfidenceSet mcs = model_confidence_set(
                                                    MatrixView(table.data(), kRows, models), 0.05, ConfidenceSetStatistic::maximum, paperBootstrap(r));
                                                return mcs.included.size() < models;
                                            });
            EXPECT_NEAR(rate, 0.05, band(0.05, kReplications) + 0.01) << models << " models";
        }
        const Real range = rejectionRate(kReplications,
                                         [&](Index r)
                                         {
                                             std::mt19937_64 rng(r * 17 + 3);
                                             const std::vector<Real> table = nullTable(kRows, 10, rng);
                                             const ModelConfidenceSet mcs =
                                                 model_confidence_set(MatrixView(table.data(), kRows, 10), 0.05, ConfidenceSetStatistic::range, paperBootstrap(r));
                                             return mcs.included.size() < 10;
                                         });
        EXPECT_NEAR(range, 0.05, band(0.05, kReplications) + 0.01) << "range statistic";
    }

    TEST(ModelConfidenceSet, PValuesAreARunningMaximumAndTheLastIsOne)
    {
        std::mt19937_64 rng(4);
        std::vector<Real> table = nullTable(300, 6, rng);
        for (Index t = 0; t < 300; ++t)
        {
            for (Index k = 0; k < 6; ++k)
            {
                table[t * 6 + k] += 0.25 * static_cast<Real>(k);
            }
        }
        BootstrapConfig b = smallBootstrap(9);
        b.replications = 1000;
        const ModelConfidenceSet mcs = model_confidence_set(MatrixView(table.data(), 300, 6), 0.1, ConfidenceSetStatistic::maximum, b);
        ASSERT_EQ(mcs.elimination_order.size(), 6);
        Real previous = 0.0;
        for (const Index model : mcs.elimination_order)
        {
            EXPECT_GE(mcs.p_values[model], previous);
            previous = mcs.p_values[model];
        }
        EXPECT_EQ(mcs.p_values[mcs.elimination_order.back()], 1.0);
        // Model 0 has the smallest loss: never eliminated before model 5.
        EXPECT_EQ(mcs.elimination_order.front(), 5);
        EXPECT_NE(std::find(mcs.included.begin(), mcs.included.end(), 0), mcs.included.end());
    }

    // ---- Effective number of trials ----

    TEST(EffectiveTrials, RecoversTheBlocksOfCorrelatedTrials)
    {
        // Lopez de Prado and Lewis (2019), section 9: K blocks, each a common
        // series plus noise of standard deviation 0.5.
        for (const Index blocks : {2, 4, 6})
        {
            const Index perBlock = 5;
            const Index trials = blocks * perBlock;
            const Index rows = 500;
            std::mt19937_64 rng(blocks);
            std::normal_distribution<Real> normal;
            std::vector<Real> table(rows * trials);
            for (Index t = 0; t < rows; ++t)
            {
                for (Index b = 0; b < blocks; ++b)
                {
                    const Real common = normal(rng);
                    for (Index j = 0; j < perBlock; ++j)
                    {
                        // Interleaved, so that the blocks are not contiguous.
                        table[t * trials + j * blocks + b] = 0.01 * (common + 0.5 * normal(rng));
                    }
                }
            }
            EffectiveTrialsConfig config;
            config.seed = 3;
            config.threads = studyThreads();
            const EffectiveTrials e = effective_number_of_trials(MatrixView(table.data(), rows, trials), config);
            EXPECT_EQ(e.clusters, blocks);
            for (Index j = 0; j < perBlock; ++j)
            {
                for (Index b = 0; b < blocks; ++b)
                {
                    EXPECT_EQ(e.labels[j * blocks + b], e.labels[b]);
                }
            }
            EXPECT_EQ(e.cluster_sharpes.size(), blocks);
            EXPECT_GT(e.sharpe_deviation, 0.0);

            config.threads = 1;
            const EffectiveTrials again = effective_number_of_trials(MatrixView(table.data(), rows, trials), config);
            EXPECT_EQ(again.labels, e.labels);
            EXPECT_EQ(again.quality, e.quality);
        }
    }

    TEST(EffectiveTrials, FewTrialsAreTheirOwnClusters)
    {
        std::mt19937_64 rng(1);
        const std::vector<Real> table = nullTable(50, 2, rng);
        const EffectiveTrials e = effective_number_of_trials(MatrixView(table.data(), 50, 2));
        EXPECT_EQ(e.clusters, 2);
        EXPECT_THROW(effective_number_of_trials(MatrixView(table.data(), 2, 2)), Error);
    }

    // ---- Forecast evaluation ----

    TEST(ForecastEvaluation, OutOfSampleRSquaredAgainstTheHistoricalMean)
    {
        std::mt19937_64 rng(2);
        std::normal_distribution<Real> normal;
        const Index n = 600;
        std::vector<Real> signal(n), actual(n);
        for (Index t = 0; t < n; ++t)
        {
            signal[t] = normal(rng);
            actual[t] = 0.3 * signal[t] + normal(rng);
        }
        std::vector<Real> mean = expanding_mean_forecasts(actual);
        EXPECT_TRUE(std::isnan(mean[0]));
        EXPECT_NEAR(mean[3], (actual[0] + actual[1] + actual[2]) / 3.0, 1e-15);
        std::vector<Real> forecast(n);
        for (Index t = 0; t < n; ++t)
        {
            forecast[t] = 0.3 * signal[t];
        }
        BootstrapConfig b = smallBootstrap(1);
        b.replications = 500;
        const auto tail = [&](const std::vector<Real> &x)
        { return std::span<const Real>(x).subspan(1); };
        const OutOfSampleRSquared r = out_of_sample_r_squared(tail(actual), tail(forecast), tail(mean), false, 0.95, b);
        // True R^2 of the signal: 0.09 / 1.09.
        EXPECT_NEAR(r.r_squared.value, 0.09 / 1.09, 0.04);
        EXPECT_GT(r.r_squared.lower, 0.0);
        EXPECT_LT(r.r_squared.lower, r.r_squared.value);
        EXPECT_GT(r.r_squared.upper, r.r_squared.value);
        const OutOfSampleRSquared truncated = out_of_sample_r_squared(tail(actual), tail(forecast), tail(mean), true, 0.95, b);
        EXPECT_GT(truncated.truncated, 0);
        const ForecastTest cw = clark_west(tail(actual), tail(mean), tail(forecast), 1);
        EXPECT_LT(cw.p_value, 0.01);
    }

    TEST(ForecastEvaluation, TestsHaveTheirSizeUnderEqualAccuracy)
    {
        // Diebold-Mariano and Giacomini-White: two forecasts with errors of
        // the same law, independent of the past.
        const Index n = 200;
        std::vector<int> dm(4 * kReplications), gw(4 * kReplications), gwUnconditional(4 * kReplications);
        parallel_for(dm.size(), studyThreads(), {},
                     [&](Index r)
                     {
                         std::mt19937_64 rng(r + 5);
                         std::normal_distribution<Real> normal;
                         std::vector<Real> y(n), a(n), b(n);
                         for (Index t = 0; t < n; ++t)
                         {
                             y[t] = normal(rng);
                             a[t] = y[t] + normal(rng);
                             b[t] = y[t] + normal(rng);
                         }
                         dm[r] = diebold_mariano(y, a, b, 1, ForecastLoss::squared).test.p_value <= 0.05;
                         gw[r] = giacomini_white(y, a, b, 1, ForecastLoss::squared, true).test.p_value <= 0.05;
                         gwUnconditional[r] = giacomini_white(y, a, b, 1, ForecastLoss::absolute, false).test.p_value <= 0.05;
                     });
        auto rate = [](const std::vector<int> &x)
        { return static_cast<Real>(std::accumulate(x.begin(), x.end(), 0)) / static_cast<Real>(x.size()); };
        const Real tolerance = band(0.05, dm.size()) + 0.01;
        EXPECT_NEAR(rate(dm), 0.05, tolerance);
        EXPECT_NEAR(rate(gw), 0.05, tolerance);
        EXPECT_NEAR(rate(gwUnconditional), 0.05, tolerance);
    }

    TEST(ForecastEvaluation, ClarkWestIsAtMostItsLevelWhenTheSignalIsUseless)
    {
        // The historical mean against a rolling regression on a predictor of
        // no value, as in Clark and West (2007): their true size at the 5 %
        // critical value lies between 1 and 5 %.
        const Index window = 60;
        const Index n = 300;
        std::vector<int> rejected(4 * kReplications);
        parallel_for(rejected.size(), studyThreads(), {},
                     [&](Index r)
                     {
                         std::mt19937_64 rng(r + 77);
                         std::normal_distribution<Real> normal;
                         std::vector<Real> y(n + window), x(n + window);
                         for (Index t = 0; t < y.size(); ++t)
                         {
                             y[t] = normal(rng);
                             x[t] = normal(rng);
                         }
                         std::vector<Real> actual(n), nested(n), larger(n);
                         for (Index k = 0; k < n; ++k)
                         {
                             const Index t = window + k;
                             Real sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                             for (Index s = t - window; s < t; ++s)
                             {
                                 // y[s] regressed on x[s - 1]: x known one period earlier.
                                 const Real lagged = s == 0 ? 0.0 : x[s - 1];
                                 sx += lagged;
                                 sy += y[s];
                                 sxx += lagged * lagged;
                                 sxy += lagged * y[s];
                             }
                             const Real w = static_cast<Real>(window);
                             const Real beta = (w * sxy - sx * sy) / (w * sxx - sx * sx);
                             const Real alpha = (sy - beta * sx) / w;
                             actual[k] = y[t];
                             nested[k] = sy / w;
                             larger[k] = alpha + beta * x[t - 1];
                         }
                         rejected[r] = clark_west(actual, nested, larger, 1).p_value <= 0.05;
                     });
        const Real rate = static_cast<Real>(std::accumulate(rejected.begin(), rejected.end(), 0)) / static_cast<Real>(rejected.size());
        EXPECT_LE(rate, 0.05 + band(0.05, rejected.size()));
        EXPECT_GE(rate, 0.01 - band(0.01, rejected.size()));
    }

    TEST(ForecastEvaluation, DieboldMarianoUndefinedWhenTheVarianceIsNotPositive)
    {
        // An alternating differential with h = 2: gamma_0 + 2 gamma_1 = 0.
        std::vector<Real> y(40, 0.0), a(40), b(40, 0.0);
        for (Index t = 0; t < 40; ++t)
        {
            a[t] = t % 2 == 0 ? 1.0 : 0.0;
        }
        const DieboldMariano d = diebold_mariano(y, a, b, 2, ForecastLoss::absolute);
        EXPECT_TRUE(std::isnan(d.test.p_value));
        EXPECT_THROW(diebold_mariano(y, a, std::vector<Real>(39, 0.0), 1, ForecastLoss::squared), Error);
    }

    TEST(StudentT, MatchesKnownQuantiles)
    {
        EXPECT_NEAR(student_t_quantile(0.975, 10.0), 2.228138852, 1e-8);
        EXPECT_NEAR(student_t_quantile(0.95, 1.0), 6.313751515, 1e-8);
        EXPECT_NEAR(student_t_survival(0.0, 5.0), 0.5, 1e-15);
        EXPECT_NEAR(2.0 * student_t_survival(2.8848, 119.0), 0.0046512, 2e-6);
        EXPECT_NEAR(student_t_quantile(0.975, 1e6), 1.959964, 1e-5);
    }

} // namespace quantBacktest
